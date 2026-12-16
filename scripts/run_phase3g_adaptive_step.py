"""Phase 3G: Isolated-k-Space Adaptive-Step Eulerian GD-FISTA Benchmark.

Resumable, atomic-checkpointed, deterministic runner over all n=36 locked OCMR
scans at R8x_vista and R12x_vista comparing fixed step sizes (0.50, 0.70, 0.95)
against strictly isolated-k-space adaptive step selection on 100% of acquired data.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if os.path.isdir(SRC_DIR) and SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from scripts.phase3_protocol import file_sha256, provenance, resume, seal
from inr4d.data.ocmr import load_ocmr_h5
from inr4d.models.nnunet2d import (
    ensure_nnunet_acdc_2d_checkpoint,
    load_nnunet_acdc_2d,
    predict_slice_2dt_nnunet,
)
from inr4d.recon.multicoil import ifft2c_torch, make_vista_kt_mask, prewhiten_multicoil_kspace
from inr4d.recon.vamp import llr_gd_fista_adaptive_step_recon, llr_gd_fista_step_recon
from scripts.run_phase2_ocmr_benchmark import ensure_ocmr_file, prepare_case_whitened
from scripts.run_phase3a_ocmr_downstream import (
    _compute_dc_residual,
    _evaluate_downstream_method,
    _extract_gt_reference,
    _rss_from_xhat,
)
from scripts.run_phase3d_promptmr_and_prospective import (
    _atomic_write_json,
    _bootstrap_ci,
    _compute_metrics_rss_from_rss,
    _load_records,
)
from scripts.run_phase3e_dmoco_benchmark import (
    _empty_cache_if_cuda,
    _peak_vram_mb,
    _sense_mets,
    _stat_entry,
)

STEPS = (0.35, 0.50, 0.70, 0.95)
REGIMES = ["R8x_vista", "R12x_vista"]
METHODS = ["fixed_0.50", "fixed_0.70", "fixed_0.95", "adaptive_step"]
FIXED_STEPS = {"fixed_0.50": 0.50, "fixed_0.70": 0.70, "fixed_0.95": 0.95}
COMPARATORS = ["fixed_0.95", "fixed_0.70", "fixed_0.50", "llr_gd_vamp", "promptmr_plus"]
DEV_SCANS = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5", "fs_0038_3T.h5")
MAX_ITER = 36
PATCH_SIZE = 12
VAL_FRAC = 0.10
ACS_HALF_WIDTH = 6
REL_TOL = 0.001

METRIC_DIRECTIONS = {
    "psnr_roi": 1.0,
    "psnr_full": 1.0,
    "ssim_roi": 1.0,
    "xt_ssim": 1.0,
    "nrmse_roi": -1.0,
    "hfen_roi": -1.0,
    "sense_psnr_roi": 1.0,
    "sense_ssim_roi": 1.0,
    "sense_hfen_roi": -1.0,
    "mean_dice_edes": 1.0,
    "lv_dice_edes": 1.0,
    "myo_dice_edes": 1.0,
    "lv_myo_hd95_mm": -1.0,
    "abs_lv_fac_err_auto_pp": -1.0,
}
SENSE_METRICS = {"sense_psnr_roi", "sense_ssim_roi", "sense_hfen_roi"}
DOWNSTREAM_METRICS = {
    "mean_dice_edes",
    "lv_dice_edes",
    "myo_dice_edes",
    "lv_myo_hd95_mm",
    "abs_lv_fac_err_auto_pp",
}


def _paired_stats(model_vals: np.ndarray, ref_vals: np.ndarray, direction: float) -> dict:
    m = np.asarray(model_vals, dtype=np.float64)
    r = np.asarray(ref_vals, dtype=np.float64)
    ok = np.isfinite(m) & np.isfinite(r)
    mm, rr = m[ok], r[ok]
    n = int(len(mm))
    if n == 0:
        return {
            "n": 0,
            "adaptive_mean": float("nan"),
            "ref_mean": float("nan"),
            "delta_mean": float("nan"),
            "delta_ci95": [float("nan"), float("nan")],
            "wins_adaptive": 0,
            "win_pct_adaptive": float("nan"),
            "wilcoxon_p_raw": 1.0,
            "cohen_d": 0.0,
        }
    diff = mm - rr
    lo, hi = _bootstrap_ci(diff, n_boot=1000, seed=42)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohen_d = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    if direction > 0:
        wins = int(np.sum(diff > 1e-12))
    elif direction < 0:
        wins = int(np.sum(diff < -1e-12))
    else:
        wins = int(np.sum(np.abs(mm) < np.abs(rr)))
    pval = (
        float(wilcoxon(diff, alternative="two-sided").pvalue)
        if n >= 5 and np.any(np.abs(diff) > 1e-12)
        else 1.0
    )
    return {
        "n": n,
        "adaptive_mean": float(mm.mean()),
        "ref_mean": float(rr.mean()),
        "delta_mean": float(diff.mean()),
        "delta_ci95": [lo, hi],
        "wins_adaptive": wins,
        "win_pct_adaptive": round(100.0 * wins / max(n, 1), 1),
        "wilcoxon_p_raw": pval,
        "cohen_d": cohen_d,
    }


def _selection_histogram(recs: list[dict], rkey: str) -> dict[str, int]:
    hist = {str(s): 0 for s in STEPS}
    for rec in recs:
        sel = float(rec["runs"][rkey]["methods"]["adaptive_step"]["selected_step"])
        match = [s for s in STEPS if abs(sel - s) <= 1e-9]
        if len(match) != 1:
            raise ValueError(f"Unexpected selected_step {sel} for {rec['file']} {rkey}")
        hist[str(match[0])] += 1
    return hist


def _locked_metric(
    p2_by: dict[str, dict],
    p3a_by: dict[str, dict],
    p3d_by: dict[str, dict],
    fn: str,
    rkey: str,
    ref: str,
    metric: str,
) -> float:
    if metric in SENSE_METRICS:
        return float("nan")
    if ref == "llr_gd_vamp":
        if metric in DOWNSTREAM_METRICS:
            rec = p3a_by.get(fn)
            source = "phase3a"
        else:
            rec = p2_by.get(fn)
            source = "phase2"
    elif ref == "promptmr_plus":
        rec = p3d_by.get(fn)
        source = "phase3d"
    else:
        raise ValueError(f"Unknown locked comparator: {ref}")
    if rec is None:
        raise KeyError(f"Missing locked record for {fn} ({source}, {ref}, {metric})")
    runs = rec.get("runs", {})
    if rkey not in runs:
        raise KeyError(f"Missing locked regime {rkey} for {fn} ({source}, {ref}, {metric})")
    methods = runs[rkey].get("methods", {})
    if ref not in methods:
        raise KeyError(f"Missing locked method {ref} for {fn} {rkey} ({source}, {metric})")
    if metric not in methods[ref]:
        raise KeyError(f"Missing locked metric {metric} for {fn} {rkey} {ref} ({source})")
    return float(methods[ref][metric])


def _summarize_cohort(
    records: list[dict],
    p2_by: dict[str, dict],
    p3a_by: dict[str, dict],
    p3d_by: dict[str, dict],
    exclude_files: set[str],
) -> dict:
    recs = [r for r in records if r["file"] not in exclude_files]
    out: dict[str, Any] = {
        "n": len(recs),
        "regimes": {},
        "step_selection_histogram_all_regimes": {str(s): 0 for s in STEPS},
    }
    for rkey in REGIMES:
        recs_r = [r for r in recs if rkey in r.get("runs", {})]
        if not recs_r:
            continue
        methods_stats: dict[str, Any] = {}
        for mname in METHODS:
            ms: dict[str, Any] = {}
            for metric in METRIC_DIRECTIONS:
                arr = np.array(
                    [
                        float(r["runs"][rkey]["methods"][mname][metric])
                        for r in recs_r
                    ],
                    dtype=np.float64,
                )
                ms[metric] = _stat_entry(arr)
            for mk in ("seconds", "selection_seconds", "recon_seconds"):
                arr = np.array(
                    [
                        float(r["runs"][rkey]["methods"][mname][mk])
                        for r in recs_r
                    ],
                    dtype=np.float64,
                )
                ms[mk] = _stat_entry(arr)
            if mname == "adaptive_step":
                arr = np.array(
                    [
                        float(r["runs"][rkey]["methods"]["adaptive_step"]["selected_step"])
                        for r in recs_r
                    ],
                    dtype=np.float64,
                )
                ms["selected_step"] = _stat_entry(arr)
                ms["step_selection_histogram"] = _selection_histogram(recs_r, rkey)
                vk_stats = {}
                for sk in [str(s) for s in STEPS]:
                    arr = np.array(
                        [
                            float(
                                r["runs"][rkey]["methods"]["adaptive_step"]["val_k_res"][sk]
                            )
                            for r in recs_r
                        ],
                        dtype=np.float64,
                    )
                    vk_stats[sk] = _stat_entry(arr)
                ms["val_k_res"] = vk_stats
            methods_stats[mname] = ms

        pairwise: dict[str, Any] = {}
        for metric, direction in METRIC_DIRECTIONS.items():
            model_arr = np.array(
                [
                    float(r["runs"][rkey]["methods"]["adaptive_step"][metric])
                    for r in recs_r
                ],
                dtype=np.float64,
            )
            pairwise[metric] = {}
            for ref in COMPARATORS:
                if ref in FIXED_STEPS:
                    ref_arr = np.array(
                        [
                            float(r["runs"][rkey]["methods"][ref][metric])
                            for r in recs_r
                        ],
                        dtype=np.float64,
                    )
                else:
                    ref_arr = np.array(
                        [
                            _locked_metric(p2_by, p3a_by, p3d_by, r["file"], rkey, ref, metric)
                            for r in recs_r
                        ],
                        dtype=np.float64,
                    )
                pairwise[metric][ref] = _paired_stats(model_arr, ref_arr, direction)

        hist = _selection_histogram(recs_r, rkey)
        for k, v in hist.items():
            out["step_selection_histogram_all_regimes"][k] += int(v)
        out["regimes"][rkey] = {
            "n": len(recs_r),
            "methods": methods_stats,
            "pairwise_adaptive_step": pairwise,
            "step_selection_histogram": hist,
        }
    return out


def _fmt_stat(entry: dict, fmt: str = ".2f") -> str:
    v = float(entry.get("mean", float("nan")))
    return format(v, fmt) if np.isfinite(v) else "n/a"


def _write_report(out_dir: str, summary: dict) -> str:
    md: list[str] = ["# Phase 3G: Isolated-k-Space Adaptive-Step Eulerian GD-FISTA Report", ""]
    prov = summary["provenance"]
    md.append(
        f"- Git SHA: `{prov['git_sha']}` | seed `{prov['seed']}` | device `{prov['device']}`"
    )
    md.append(
        f"- Steps: `{summary['steps']}` | `max_iter={summary['max_iter']}` | "
        f"`patch_size={summary['patch_size']}` | `rel_tol={summary['rel_tol']}` | "
        f"`val_frac={summary['val_frac']}` | `acs_half_width={summary['acs_half_width']}`"
    )
    md.append(
        "- Validation is strictly isolated before whitening, Walsh coil-map estimation, "
        "and warm-start; final reconstruction uses 100% of the acquired mask."
    )
    md.append("")
    for cname, cdata in summary.get("cohorts", {}).items():
        md.append(f"## Cohort `{cname}` (`n = {cdata.get('n', 0)}`)")
        md.append("")
        hist_all = cdata.get("step_selection_histogram_all_regimes", {})
        md.append(
            "Step-selection histogram (all regimes): "
            + ", ".join(f"`{k}`: {v}" for k, v in hist_all.items())
        )
        md.append("")
        for rkey, rdata in cdata.get("regimes", {}).items():
            md.append(f"### `{rkey}` (`n = {rdata.get('n', 0)}`)")
            md.append("")
            md.append(
                "| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | ED/ES Dice | "
                "LV/MYO HD95 | |FAC| Auto | Selected step | Time (s) |"
            )
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mname in METHODS:
                ms = rdata["methods"][mname]
                sel = (
                    _fmt_stat(ms["selected_step"], ".2f")
                    if mname == "adaptive_step"
                    else "n/a"
                )
                md.append(
                    f"| `{mname}` | {_fmt_stat(ms['psnr_roi'])} | "
                    f"{_fmt_stat(ms['sense_psnr_roi'])} | "
                    f"{_fmt_stat(ms['hfen_roi'], '.3f')} | "
                    f"{_fmt_stat(ms['mean_dice_edes'], '.4f')} | "
                    f"{_fmt_stat(ms['lv_myo_hd95_mm'])} | "
                    f"{_fmt_stat(ms['abs_lv_fac_err_auto_pp'])} | "
                    f"{sel} | {_fmt_stat(ms['seconds'])} |"
                )
            md.append("")
            hist = rdata.get("step_selection_histogram", {})
            md.append(
                "Step-selection histogram: "
                + ", ".join(f"`{k}`: {v}" for k, v in hist.items())
            )
            md.append("")
            md.append(
                "| Metric | Comparator | Adaptive mean | Ref mean | Δ [95% CI] | Wins | p (Wilcoxon) |"
            )
            md.append("|---|---|---:|---:|---:|---:|---:|")
            pw = rdata.get("pairwise_adaptive_step", {})
            for metric in (
                "psnr_roi",
                "sense_psnr_roi",
                "ssim_roi",
                "mean_dice_edes",
                "lv_myo_hd95_mm",
                "abs_lv_fac_err_auto_pp",
            ):
                for ref in COMPARATORS:
                    st = pw.get(metric, {}).get(ref)
                    if not st or st.get("n", 0) == 0:
                        continue
                    ci = st["delta_ci95"]
                    md.append(
                        f"| `{metric}` | `{ref}` | {st['adaptive_mean']:.4f} | "
                        f"{st['ref_mean']:.4f} | {st['delta_mean']:+.4f} "
                        f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                        f"{st['wins_adaptive']}/{st['n']} | {st['wilcoxon_p_raw']:.2e} |"
                    )
            md.append("")
    rep_path = os.path.join(out_dir, "PHASE3G_ADAPTIVE_STEP_REPORT.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return rep_path


def run(a: argparse.Namespace) -> dict:
    dev_str = (
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else ("cpu" if a.device == "auto" else a.device)
    )
    dev = torch.device(dev_str)
    os.makedirs(a.out_dir, exist_ok=True)

    raw_p2 = json.load(open(a.retro_raw_json, encoding="utf-8"))
    raw_p3a = json.load(open(a.downstream_raw_json, encoding="utf-8"))
    raw_p3d = json.load(open(a.phase3d_raw_json, encoding="utf-8"))
    p2_records = _load_records(raw_p2)
    p3a_records = _load_records(raw_p3a)
    p3d_records = _load_records(raw_p3d)
    if not p2_records:
        raise ValueError("Empty Phase 2 manifest")
    p2_by = {r["file"]: r for r in p2_records}
    p3a_by = {r["file"]: r for r in p3a_records}
    p3d_by = {r["file"]: r for r in p3d_records}
    items = p2_records[:1] if a.smoke else p2_records

    nnunet_ckpt = ensure_nnunet_acdc_2d_checkpoint(cache_dir=a.nnunet_cache, fold=0)
    a.nnunet_ckpt = nnunet_ckpt
    nnunet_model = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=dev)

    config = {
        "steps": [float(s) for s in STEPS],
        "max_iter": MAX_ITER,
        "patch_size": PATCH_SIZE,
        "val_frac": VAL_FRAC,
        "acs_half_width": ACS_HALF_WIDTH,
        "rel_tol": REL_TOL,
        "use_g_map": True,
        "methods": METHODS,
        "regimes": REGIMES,
        "dev": list(DEV_SCANS),
    }
    prov = provenance(a, dev, "phase3g", config, nnunet=True)
    prov["phase3d_sha256"] = file_sha256(a.phase3d_raw_json)

    ckpt_path = os.path.join(a.out_dir, "phase3g_raw.json")
    completed_by_file: dict[str, dict] = {}
    prev = resume(ckpt_path, prov)
    if prev:
        for r in prev.get("records", []):
            if all(
                rk in r.get("runs", {})
                and all(m in r["runs"][rk].get("methods", {}) for m in METHODS)
                for rk in REGIMES
            ):
                completed_by_file[r["file"]] = r
        if completed_by_file:
            print(f"[Phase3G] Resumed {len(completed_by_file)}/{len(items)} scans", flush=True)

    def _save():
        ordered = [completed_by_file[it["file"]] for it in items if it["file"] in completed_by_file]
        payload = {
            "provenance": prov,
            "regimes": REGIMES,
            "methods": METHODS,
            "steps": [float(s) for s in STEPS],
            "max_iter": MAX_ITER,
            "patch_size": PATCH_SIZE,
            "val_frac": VAL_FRAC,
            "acs_half_width": ACS_HALF_WIDTH,
            "rel_tol": REL_TOL,
            "n_completed": len(ordered),
            "n_total": len(items),
            "records": ordered,
        }
        _atomic_write_json(ckpt_path, seal(payload))

    t_all = time.time()
    for pos, item in enumerate(items, 1):
        fn = item["file"]
        if fn in completed_by_file:
            continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fpath = ensure_ocmr_file(fn, a.ocmr_cache)
        sl = load_ocmr_h5(fpath)
        sp_yx = tuple(float(v) for v in sl.meta["spacing_yx_mm"])
        C, H, W, T = sl.kspace.shape
        print(f"[Phase3G {pos}/{len(items)}] {fn} | {sl.meta['scanner']} ({sl.meta['field_T']:.2f}T)", flush=True)

        k_full_w, _, _ = prewhiten_multicoil_kspace(sl.kspace, noise_samples=sl.noise_samples)
        imgs_gt_full = ifft2c_torch(torch.as_tensor(k_full_w, device=dev), dims=(-3, -2)).cpu().numpy()
        gt_rss = np.sqrt(np.sum(np.abs(imgs_gt_full) ** 2, axis=0) + 1e-12).astype(np.float32)
        t_seg0 = time.time()
        gt_seg = predict_slice_2dt_nnunet(
            nnunet_model, gt_rss, spacing_yx_mm=sp_yx, device=dev
        )
        gt_pred, gt_probs = gt_seg["pred"], gt_seg["probs"]
        gt_ref = _extract_gt_reference(gt_pred, gt_probs, sp_yx)
        gt_seg_sec = time.time() - t_seg0

        rec: dict[str, Any] = {
            "file": fn,
            "scanner": item.get("scanner") or sl.meta["scanner"],
            "field_group": item.get("field_group") or (
                "0.55T" if sl.meta["field_T"] < 1.0
                else ("1.5T" if sl.meta["field_T"] < 2.2 else "3.0T")
            ),
            "field_T": float(sl.meta["field_T"]),
            "shape": list(sl.meta["shape"]),
            "spacing_yx_mm": [round(sp_yx[0], 5), round(sp_yx[1], 5)],
            "fov_y_mm": sl.meta["fov_y_mm"],
            "fov_x_mm": sl.meta["fov_x_mm"],
            "in_dist_scanner": bool(item.get("in_dist_scanner", False)),
            "gt_ref": gt_ref,
            "gt_seg_seconds": float(gt_seg_sec),
            "runs": {},
        }
        max_peak = 0.0
        for rkey in REGIMES:
            accel = 8.0 if rkey == "R8x_vista" else 12.0
            mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            mask_sha = hashlib.sha256(mask.tobytes()).hexdigest()
            k_under, smaps_est, x_gt, imgs_gt, roi_box, v_noise = prepare_case_whitened(
                sl.kspace, sl.noise_samples, mask, device=str(dev)
            )
            gt_rss_f64 = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0)).astype(np.float64)
            gt_rss_r = gt_rss_f64.astype(np.float32)
            gt_sense = np.abs(x_gt).astype(np.float64)
            run_methods: dict[str, Any] = {}

            for mname in METHODS:
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                if mname == "adaptive_step":
                    res = llr_gd_fista_adaptive_step_recon(
                        sl.kspace,
                        sl.noise_samples,
                        mask,
                        steps=STEPS,
                        val_frac=VAL_FRAC,
                        acs_half_width=ACS_HALF_WIDTH,
                        rel_tol=REL_TOL,
                        patch_size=PATCH_SIZE,
                        max_iter=MAX_ITER,
                        use_g_map=True,
                        device=dev,
                        seed=a.seed,
                    )
                else:
                    res = llr_gd_fista_step_recon(
                        k_under,
                        mask,
                        smaps_est,
                        noise_var=v_noise,
                        step_size=FIXED_STEPS[mname],
                        patch_size=PATCH_SIZE,
                        max_iter=MAX_ITER,
                        use_g_map=True,
                        device=dev,
                        seed=a.seed,
                    )
                x_hat = res["reconstructed"]
                rss_hat = _rss_from_xhat(x_hat, smaps_est).astype(np.float64)
                rss_mets = _compute_metrics_rss_from_rss(rss_hat, gt_rss_f64, roi_box)
                sense_mets = _sense_mets(x_hat, None, gt_sense, roi_box)
                ts0 = time.time()
                seg_out = predict_slice_2dt_nnunet(
                    nnunet_model,
                    rss_hat.astype(np.float32),
                    spacing_yx_mm=sp_yx,
                    device=dev,
                )
                seg_sec = time.time() - ts0
                dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps_est, dev)
                down = _evaluate_downstream_method(
                    pred=seg_out["pred"],
                    probs=seg_out["probs"],
                    gt_pred=gt_pred,
                    gt_ref=gt_ref,
                    rss_hat=rss_hat.astype(np.float32),
                    rss_gt=gt_rss_r,
                    spacing_yx_mm=sp_yx,
                    dc_residual=dc_res,
                    recon_seconds=float(res["seconds"]),
                    seg_seconds=float(seg_sec),
                )
                peak_method = _peak_vram_mb(dev)
                max_peak = max(max_peak, peak_method)
                selection_seconds = (
                    float(res["selection_seconds"]) if mname == "adaptive_step" else 0.0
                )
                recon_seconds = (
                    float(res["recon_seconds"]) if mname == "adaptive_step"
                    else float(res["seconds"])
                )
                metrics = {
                    **rss_mets,
                    **sense_mets,
                    **down,
                    "seconds": float(res["seconds"]),
                    "selection_seconds": selection_seconds,
                    "recon_seconds": recon_seconds,
                    "peak_vram_mb": float(peak_method),
                    "mask_sha256": mask_sha,
                }
                if mname == "adaptive_step":
                    metrics["selected_step"] = float(res["selected_step"])
                    metrics["val_k_res"] = {
                        str(k): float(v) for k, v in res["val_k_res"].items()
                    }
                run_methods[mname] = metrics
                print(
                    f"  {rkey} {mname}: RSS PSNR={metrics['psnr_roi']:.2f} | "
                    f"SENSE PSNR={metrics['sense_psnr_roi']:.2f} | "
                    f"Dice={metrics['mean_dice_edes']:.3f} | t={metrics['seconds']:.1f}s",
                    flush=True,
                )
                del res, x_hat, rss_hat, seg_out
                _empty_cache_if_cuda(dev)
            rec["runs"][rkey] = {
                "r_eff": float(r_eff),
                "mask_sha256": mask_sha,
                "methods": run_methods,
            }
            del k_under, smaps_est, imgs_gt, gt_rss_f64, gt_rss_r, x_gt
            _empty_cache_if_cuda(dev)
        rec["peak_vram_mb"] = float(max_peak)
        completed_by_file[fn] = rec
        _save()
        print(
            f"  checkpoint saved ({len(completed_by_file)}/{len(items)}) "
            f"elapsed={(time.time() - t_all) / 60:.1f}m",
            flush=True,
        )
        del sl, k_full_w, imgs_gt_full, gt_rss, gt_pred, gt_probs
        gc.collect()
        _empty_cache_if_cuda(dev)

    ordered = [completed_by_file[it["file"]] for it in items if it["file"] in completed_by_file]
    cohorts: dict[str, Any] = {
        "cohort_n36_all": _summarize_cohort(ordered, p2_by, p3a_by, p3d_by, set()),
        "cohort_n34_nondev": _summarize_cohort(
            ordered, p2_by, p3a_by, p3d_by, set(DEV_SCANS)
        ),
    }
    for field in ("0.55T", "1.5T", "3.0T"):
        field_recs = [
            r for r in ordered
            if r["field_group"] == field and r["file"] not in set(DEV_SCANS)
        ]
        cohorts[f"cohort_n34_nondev_{field}"] = _summarize_cohort(
            field_recs, p2_by, p3a_by, p3d_by, set(DEV_SCANS)
        )
    summary = {
        "provenance": prov,
        "n_completed": len(ordered),
        "DEV_SCANS": list(DEV_SCANS),
        "steps": [float(s) for s in STEPS],
        "max_iter": MAX_ITER,
        "patch_size": PATCH_SIZE,
        "val_frac": VAL_FRAC,
        "acs_half_width": ACS_HALF_WIDTH,
        "rel_tol": REL_TOL,
        "methods": METHODS,
        "comparators": COMPARATORS,
        "cohorts": cohorts,
    }
    _atomic_write_json(os.path.join(a.out_dir, "phase3g_summary.json"), summary)
    rep_path = _write_report(a.out_dir, summary)
    print(f"[Phase3G] Saved summary -> {os.path.join(a.out_dir, 'phase3g_summary.json')}", flush=True)
    print(f"[Phase3G] Saved report -> {rep_path}", flush=True)
    del nnunet_model
    gc.collect()
    _empty_cache_if_cuda(dev)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="results/phase3g_adaptive_step")
    p.add_argument("--ocmr-cache", default="data/ocmr")
    p.add_argument("--nnunet-cache", default="data/nnunet_acdc")
    p.add_argument(
        "--retro-raw-json",
        default="results/phase2_ocmr_multifield/phase2_ocmr_raw.json",
    )
    p.add_argument(
        "--downstream-raw-json",
        default="results/phase3a_ocmr_downstream/phase3a_ocmr_downstream_raw.json",
    )
    p.add_argument(
        "--phase3d-raw-json",
        default="results/phase3d_promptmr_prospective/phase3d_retro_raw.json",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a)


if __name__ == "__main__":
    main()
