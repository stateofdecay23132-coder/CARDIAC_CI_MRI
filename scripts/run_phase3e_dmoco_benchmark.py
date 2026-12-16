"""Phase 3E: Frozen DMoCo-Fwd-GD Benchmark (Main n=36/34, Held-out valK Ablations, Leave-50%-Phases-Out).

Resumable, atomic-checkpointed, deterministic runner covering:
  Part 1 (--run-main):      euler_zero_motion vs dmoco_frozen_no_corr on n=36 locked OCMR
                            (36/34 generalization excluding DEV_SCANS) at R8x/R12x VISTA.
  Part 2 (--run-ablation):  5 configs on PREREG_9_SCANS at R8x/R12x with strictly isolated
                            held-out 10% outer-ky valK.
  Part 3 (--run-leave50):   spatial R=8 VISTA, only even temporal frames kept before all
                            preprocessing; evaluates 5 methods on held-out odd frames.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.stats import wilcoxon

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if os.path.isdir(SRC_DIR) and SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from scripts.phase3_protocol import provenance, resume, seal
from inr4d.data.ocmr import load_ocmr_h5
from inr4d.models.nnunet2d import (
    ensure_nnunet_acdc_2d_checkpoint,
    load_nnunet_acdc_2d,
    predict_slice_2dt_nnunet,
)
from inr4d.models.promptmr_plus import (
    load_promptmr_plus_cmr24,
    reconstruct_2dt_promptmr_plus,
)
from inr4d.recon.dmoco_gd import (
    DMOCO_FROZEN_CFG,
    dmoco_fwd_gd_recon,
    posthoc_diffeo_flow_interpolate,
    synthesize_continuous_phases,
)
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh,
    ifft2c_torch,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import llr_gd_fista_recon
from scripts.run_phase2_ocmr_benchmark import (
    ensure_ocmr_file,
    prepare_case_whitened,
)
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

DEV_SCANS = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5", "fs_0038_3T.h5")
PREREG_9_SCANS = [
    # 0.55T (non-dev)
    "fs_0111_0_55T.h5", "fs_0157_0_55T.h5", "fs_0120_0_55T.h5",
    # 1.5T (non-dev)
    "fs_0089_1_5T.h5", "fs_0084_1_5T.h5", "fs_0079_1_5T.h5",
    # 3.0T (non-dev)
    "fs_0039_3T.h5", "fs_0020_3T.h5", "fs_0032_3T.h5",
]
assert set(PREREG_9_SCANS).isdisjoint(set(DEV_SCANS))

MAIN_REGIMES = ["R8x_vista", "R12x_vista"]
MAIN_METHODS = ["euler_zero_motion", "dmoco_frozen_no_corr"]
ABLATION_CONFIGS = [
    ("euler_zero_motion", "euler_zero_motion", "no_corr"),
    ("frozen_no_corr", "frozen", "no_corr"),
    ("frozen_scalar", "frozen", "scalar"),
    ("frozen_pseudo_rep", "frozen", "pseudo_replica"),
    ("joint_no_corr", "joint", "no_corr"),
]
LEAVE50_METHODS = [
    "gd_fista_linear",
    "gd_fista_cubic",
    "gd_fista_postflow",
    "promptmr_plus_postflow",
    "dmoco_frozen_continuous",
]
LEAVE50_FIG_FILES = ["fs_0111_0_55T.h5", "fs_0089_1_5T.h5", "fs_0039_3T.h5"]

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


def _empty_cache_if_cuda(device: str | torch.device) -> None:
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peak_vram_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
    return 0.0


def _timer(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def _paired_stats(model_vals: np.ndarray, ref_vals: np.ndarray, direction: float) -> dict:
    m = np.asarray(model_vals, dtype=np.float64)
    r = np.asarray(ref_vals, dtype=np.float64)
    ok = np.isfinite(m) & np.isfinite(r)
    mm, rr = m[ok], r[ok]
    n = int(len(mm))
    if n == 0:
        return {
            "n": 0,
            "model_mean": float("nan"),
            "ref_mean": float("nan"),
            "delta_mean": float("nan"),
            "delta_ci95": [float("nan"), float("nan")],
            "wins_model": 0,
            "win_pct_model": float("nan"),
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
        "model_mean": float(mm.mean()),
        "ref_mean": float(rr.mean()),
        "delta_mean": float(diff.mean()),
        "delta_ci95": [lo, hi],
        "wins_model": wins,
        "win_pct_model": round(100.0 * wins / max(n, 1), 1),
        "wilcoxon_p_raw": pval,
        "cohen_d": cohen_d,
    }


def _stat_entry(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(a)
    if not ok.any():
        return {
            "mean": float("nan"),
            "std": 0.0,
            "median": float("nan"),
            "p05": float("nan"),
            "n": 0,
        }
    lo, hi = _bootstrap_ci(a[ok], n_boot=1000, seed=42)
    return {
        "mean": float(np.nanmean(a)),
        "std": float(np.nanstd(a, ddof=1)) if ok.sum() > 1 else 0.0,
        "median": float(np.nanmedian(a)),
        "p05": float(np.nanpercentile(a, 5.0)),
        "ci95": [lo, hi],
        "n": int(ok.sum()),
    }


def _sense_mets(x_or_mag: np.ndarray, smaps: np.ndarray | None, gt_sense: np.ndarray, roi_box: tuple) -> dict:
    if smaps is None:
        sense_mag = np.abs(x_or_mag).astype(np.float64)
    else:
        sense_mag = np.abs(x_or_mag).astype(np.float64)
    m = _compute_metrics_rss_from_rss(sense_mag, gt_sense, roi_box)
    return {
        "sense_psnr_roi": float(m["psnr_roi"]),
        "sense_ssim_roi": float(m["ssim_roi"]),
        "sense_hfen_roi": float(m["hfen_roi"]),
    }


def _reference_sense(k_full_white, imgs_gt, dev):
    """Evaluation only. Fit reference Walsh maps to the fully sampled evaluation frames."""
    smaps = estimate_coil_maps_walsh(k_full_white, is_kspace=True, kernel_size=9, device=dev)
    return np.abs(
        np.sum(np.conj(smaps)[..., None] * imgs_gt, axis=0)
    ).astype(np.float64)


# ---------------------------------------------------------------------------
# Part 1: Main n=36/34 benchmark
# ---------------------------------------------------------------------------
def _summarize_main_cohort(
    records: list[dict],
    raw_p2: dict,
    raw_p3: dict,
    exclude_files: set[str],
) -> dict:
    p2_by = {r["file"]: r for r in _load_records(raw_p2)}
    p3_by = {r["file"]: r for r in _load_records(raw_p3)}
    recs = [r for r in records if r["file"] not in exclude_files]
    out: dict[str, Any] = {"n": len(recs), "regimes": {}}
    refs = ["euler_zero_motion", "llr_gd_fista", "llr_gd_vamp"]
    for rkey in MAIN_REGIMES:
        recs_r = [r for r in recs if rkey in r.get("runs", {})]
        if not recs_r:
            continue
        methods_stats: dict[str, Any] = {}
        for mname in MAIN_METHODS:
            m_stats: dict[str, Any] = {}
            for metric in METRIC_DIRECTIONS:
                arr = np.array(
                    [
                        float(r["runs"][rkey]["methods"][mname].get(metric, float("nan")))
                        for r in recs_r
                    ],
                    dtype=np.float64,
                )
                m_stats[metric] = _stat_entry(arr)
            mechan = {}
            for mk in ("L_v", "L_v_rel_diff", "train_k_res", "v_lag", "step_lag", "seconds"):
                arr = np.array(
                    [
                        float(r["runs"][rkey]["methods"][mname].get(mk, float("nan")))
                        for r in recs_r
                    ],
                    dtype=np.float64,
                )
                mechan[mk] = _stat_entry(arr)
            diagnostics = [r["runs"][rkey]["methods"][mname] for r in recs_r]
            for key in ("min_det_j", "fold_pct", "inv_cons_mean_px", "inv_cons_max_px",
                        "motion_halvings", "rejected_updates"):
                mechan[key] = _stat_entry([x["jac"][key] for x in diagnostics])
            mechan["lowest_det"] = min(x["jac"]["min_det_j"] for x in diagnostics)
            mechan["stopped_scans"] = sum(x["jac"]["rejected_updates"] > 0 for x in diagnostics)
            for control in ("eul", "lag", "ctrl_wrong_warp", "ctrl_shuffled_mean"):
                for rank in ("eff_rank", "dyn_eff_rank"):
                    mechan[f"{control}_{rank}"] = _stat_entry(
                        [x["ranks_t5"][control][rank] for x in diagnostics]
                    )
            m_stats["mechanistic"] = mechan
            methods_stats[mname] = m_stats

        pairwise: dict[str, Any] = {}
        model_arrs = {}
        ref_arrs: dict[str, dict[str, np.ndarray]] = {ref: {} for ref in refs}
        for metric in METRIC_DIRECTIONS:
            model_arrs[metric] = np.array(
                [
                    float(r["runs"][rkey]["methods"]["dmoco_frozen_no_corr"].get(metric, float("nan")))
                    for r in recs_r
                ],
                dtype=np.float64,
            )
            ref_arrs["euler_zero_motion"][metric] = np.array(
                [
                    float(r["runs"][rkey]["methods"]["euler_zero_motion"].get(metric, float("nan")))
                    for r in recs_r
                ],
                dtype=np.float64,
            )
            for locked in ("llr_gd_fista", "llr_gd_vamp"):
                vals = []
                for r in recs_r:
                    fn = r["file"]
                    if metric in (
                        "sense_psnr_roi", "sense_ssim_roi", "sense_hfen_roi"
                    ):
                        vals.append(float("nan"))
                    elif metric in (
                        "mean_dice_edes", "lv_dice_edes", "myo_dice_edes",
                        "lv_myo_hd95_mm", "abs_lv_fac_err_auto_pp",
                    ):
                        p3r = p3_by.get(fn)
                        if (
                            p3r is None
                            or rkey not in p3r.get("runs", {})
                            or locked not in p3r["runs"][rkey].get("methods", {})
                            or metric not in p3r["runs"][rkey]["methods"][locked]
                        ):
                            raise KeyError(
                                f"Missing locked downstream metric {metric} for {fn} {rkey} {locked}"
                            )
                        vals.append(float(p3r["runs"][rkey]["methods"][locked][metric]))
                    else:
                        p2r = p2_by.get(fn)
                        if (
                            p2r is None
                            or rkey not in p2r.get("runs", {})
                            or locked not in p2r["runs"][rkey].get("methods", {})
                            or metric not in p2r["runs"][rkey]["methods"][locked]
                        ):
                            raise KeyError(
                                f"Missing locked RSS metric {metric} for {fn} {rkey} {locked}"
                            )
                        vals.append(float(p2r["runs"][rkey]["methods"][locked][metric]))
                ref_arrs[locked][metric] = np.array(vals, dtype=np.float64)
        for metric, direction in METRIC_DIRECTIONS.items():
            pairwise[metric] = {}
            for ref in refs:
                pairwise[metric][ref] = _paired_stats(
                    model_arrs[metric], ref_arrs[ref][metric], direction
                )
        out["regimes"][rkey] = {
            "n": len(recs_r),
            "methods": methods_stats,
            "pairwise_dmoco_frozen_no_corr": pairwise,
        }
    return out


def run_main_part(a: argparse.Namespace, dev: torch.device, nnunet_model: torch.nn.Module) -> dict:
    raw_p2 = json.load(open(a.retro_raw_json, encoding="utf-8"))
    raw_p3 = json.load(open(a.downstream_raw_json, encoding="utf-8"))
    p2_records = _load_records(raw_p2)
    items = p2_records[:1] if a.smoke else p2_records
    ckpt_path = os.path.join(a.out_dir, "phase3e_main_raw.json")
    completed_by_file: dict[str, dict] = {}
    prov = provenance(a, dev, "main", {
        "dmoco": DMOCO_FROZEN_CFG, "methods": MAIN_METHODS, "regimes": MAIN_REGIMES, "dev": DEV_SCANS,
    }, nnunet=True)
    prev = resume(ckpt_path, prov)
    if prev:
        for r in prev.get("records", []):
            if all(
                rk in r.get("runs", {})
                and all(m in r["runs"][rk].get("methods", {}) for m in MAIN_METHODS)
                for rk in MAIN_REGIMES
            ):
                completed_by_file[r["file"]] = r
        if completed_by_file:
            print(f"[Main] Resumed {len(completed_by_file)}/{len(items)} scans", flush=True)

    def _save():
        ordered = [completed_by_file[it["file"]] for it in items if it["file"] in completed_by_file]
        payload = {
            "provenance": prov,
            "regimes": MAIN_REGIMES,
            "methods": MAIN_METHODS,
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
        print(f"[Main {pos}/{len(items)}] {fn} | {sl.meta['scanner']} ({sl.meta['field_T']:.2f}T)", flush=True)
        k_full_w, _, _ = prewhiten_multicoil_kspace(sl.kspace, noise_samples=sl.noise_samples)
        imgs_gt_full = ifft2c_torch(torch.as_tensor(k_full_w, device=dev), dims=(-3, -2)).cpu().numpy()
        gt_rss = np.sqrt(np.sum(np.abs(imgs_gt_full) ** 2, axis=0) + 1e-12).astype(np.float32)
        t_seg0 = time.time()
        gt_seg = predict_slice_2dt_nnunet(nnunet_model, gt_rss, spacing_yx_mm=sp_yx, device=dev)
        gt_pred, gt_probs = gt_seg["pred"], gt_seg["probs"]
        gt_ref = _extract_gt_reference(gt_pred, gt_probs, sp_yx)
        gt_seg_sec = time.time() - t_seg0
        rec: dict[str, Any] = {
            "file": fn,
            "scanner": item.get("scanner") or sl.meta["scanner"],
            "field_group": item.get("field_group") or (
                "0.55T" if sl.meta["field_T"] < 1.0 else ("1.5T" if sl.meta["field_T"] < 2.2 else "3.0T")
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
        for rkey in MAIN_REGIMES:
            accel = 8.0 if rkey == "R8x_vista" else 12.0
            mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            mask_sha = hashlib.sha256(mask.tobytes()).hexdigest()
            k_under, smaps, x_gt, imgs_gt, roi_box, v_noise = prepare_case_whitened(
                sl.kspace, sl.noise_samples, mask, device=str(dev)
            )
            gt_rss_f64 = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0)).astype(np.float64)
            gt_rss_r = gt_rss_f64.astype(np.float32)
            gt_sense = np.abs(x_gt).astype(np.float64)
            run_methods: dict[str, Any] = {}
            for mname in MAIN_METHODS:
                mode = "euler_zero_motion" if mname == "euler_zero_motion" else "frozen"
                res = dmoco_fwd_gd_recon(
                    k_under, mask, smaps,
                    noise_var=v_noise,
                    roi_box=roi_box,
                    mode=mode,
                    noise_mode="no_corr",
                    patch_size=int(DMOCO_FROZEN_CFG["patch_size"]),
                    init_iters=int(DMOCO_FROZEN_CFG["init_iters"]),
                    moco_iters=int(DMOCO_FROZEN_CFG["moco_iters"]),
                    rank_k=int(DMOCO_FROZEN_CFG["rank_k"]),
                    grid_ds=int(DMOCO_FROZEN_CFG["grid_ds"]),
                    vel_iters=int(DMOCO_FROZEN_CFG["vel_iters"]),
                    vel_lr=float(DMOCO_FROZEN_CFG["vel_lr"]),
                    v_max=float(DMOCO_FROZEN_CFG["v_max"]),
                    ss_steps=int(DMOCO_FROZEN_CFG["ss_steps"]),
                    lipschitz_iters=int(DMOCO_FROZEN_CFG["lipschitz_iters"]),
                    step_safety=float(DMOCO_FROZEN_CFG["step_safety"]),
                    device=dev,
                    seed=a.seed,
                )
                x_hat = res["reconstructed"]
                rss_hat = _rss_from_xhat(x_hat, smaps).astype(np.float64)
                rss_mets = _compute_metrics_rss_from_rss(rss_hat, gt_rss_f64, roi_box)
                sense_mets = _sense_mets(x_hat, None, gt_sense, roi_box)
                ts0 = time.time()
                seg_out = predict_slice_2dt_nnunet(
                    nnunet_model, rss_hat.astype(np.float32), spacing_yx_mm=sp_yx, device=dev
                )
                seg_sec = time.time() - ts0
                dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps, dev)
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
                metrics = {
                    **rss_mets,
                    **sense_mets,
                    **down,
                    "seconds": float(res["seconds"]),
                    "recon_seconds": float(res["seconds"]),
                    "seg_seconds": float(seg_sec),
                    "L_v": float(res["L_v"]),
                    "L_v_rel_diff": float(res["L_v_rel_diff"]),
                    "train_k_res": float(res["train_k_res"]),
                    "v_lag": float(res["v_lag"]),
                    "step_lag": float(res["step_lag"]),
                    "data_backtracks": res["data_backtracks"],
                    "jac": res["jac"],
                    "ranks_t5": res["ranks_t5"],
                    "mask_sha256": mask_sha,
                }
                run_methods[mname] = metrics
                print(
                    f"  {rkey} {mname}: RSS PSNR={metrics['psnr_roi']:.2f} | "
                    f"SENSE PSNR={metrics['sense_psnr_roi']:.2f} | Dice={metrics['mean_dice_edes']:.3f} | "
                    f"t={metrics['seconds']:.1f}s",
                    flush=True,
                )
                del res, x_hat, seg_out
                _empty_cache_if_cuda(dev)
            rec["runs"][rkey] = {
                "r_eff": float(r_eff),
                "mask_sha256": mask_sha,
                "methods": run_methods,
            }
            del k_under, smaps, imgs_gt, gt_rss_f64, gt_rss_r
            _empty_cache_if_cuda(dev)
        rec["peak_vram_mb"] = _peak_vram_mb(dev)
        completed_by_file[fn] = rec
        _save()
        print(
            f"  main checkpoint saved ({len(completed_by_file)}/{len(items)}) "
            f"elapsed={(time.time() - t_all) / 60:.1f}m",
            flush=True,
        )
        del sl, k_full_w, imgs_gt_full, gt_rss, gt_pred, gt_probs
        gc.collect()
        _empty_cache_if_cuda(dev)

    ordered = [completed_by_file[it["file"]] for it in items if it["file"] in completed_by_file]
    summary = {
        "provenance": prov,
        "n_completed": len(ordered),
        "DEV_SCANS": list(DEV_SCANS),
        "PREREG_9_SCANS": list(PREREG_9_SCANS),
        "cohorts": {
            "cohort_n36_all": _summarize_main_cohort(ordered, raw_p2, raw_p3, set()),
            "cohort_n34_generalization": _summarize_main_cohort(
                ordered, raw_p2, raw_p3, set(DEV_SCANS)
            ),
        },
    }
    _atomic_write_json(os.path.join(a.out_dir, "phase3e_main_summary.json"), summary)
    print(f"[Main] Saved summary -> {os.path.join(a.out_dir, 'phase3e_main_summary.json')}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Part 2: Held-out valK isolation ablation
# ---------------------------------------------------------------------------
def _build_val_mask(base_mask: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    H = base_mask.shape[0]
    cy = H // 2
    rng = np.random.default_rng(int(seed) + 123)
    ky_measured = np.any(base_mask[:, 0, :], axis=1)
    outer = np.where(
        ky_measured & (np.abs(np.arange(H) - cy) > 6)
    )[0]
    if outer.size == 0:
        raise ValueError("No measured outer ky lines with |ky - cy| > 6 for valK isolation")
    n_val = max(1, int(round(0.10 * outer.size)))
    chosen = rng.choice(outer, size=n_val, replace=False)
    ky_sel = np.zeros(H, dtype=bool)
    ky_sel[chosen] = True
    val_mask = base_mask & ky_sel[:, None, None]
    if not np.any(val_mask):
        raise ValueError("val_mask is empty")
    train_mask = base_mask & (~val_mask)
    return train_mask, val_mask


def _summarize_ablation(records: list[dict]) -> dict:
    out: dict[str, Any] = {"n_scans": len(records), "regimes": {}}
    config_names = [c[0] for c in ABLATION_CONFIGS]
    metric_keys = (
        "rss_psnr_roi", "sense_psnr_roi", "hfen_roi",
        "train_k_res", "val_k_res", "v_lag", "L_v", "seconds",
    )
    for rkey in MAIN_REGIMES:
        recs_r = [r for r in records if rkey in r.get("runs", {})]
        effective = [r["runs"][rkey]["r_eff_train"] for r in recs_r]
        reg_out: dict[str, Any] = {"n": len(recs_r), "configs": {},
                                   "r_eff_train": _stat_entry(effective)}
        for cname in config_names:
            c_out = {}
            for mk in metric_keys:
                arr = np.array(
                    [
                        float(r["runs"][rkey]["methods"][cname].get(mk, float("nan")))
                        for r in recs_r
                        if cname in r["runs"][rkey].get("methods", {})
                    ],
                    dtype=np.float64,
                )
                ok = np.isfinite(arr)
                c_out[mk] = {
                    "mean": float(np.nanmean(arr)) if ok.any() else float("nan"),
                    "std": float(np.nanstd(arr, ddof=1)) if ok.sum() > 1 else 0.0,
                    "median": float(np.nanmedian(arr)) if ok.any() else float("nan"),
                    "n": int(ok.sum()),
                }
            reg_out["configs"][cname] = c_out
        out["regimes"][rkey] = reg_out
    return out


def run_ablation_part(a: argparse.Namespace, dev: torch.device) -> dict:
    scans = PREREG_9_SCANS[:1] if a.smoke else list(PREREG_9_SCANS)
    ckpt_path = os.path.join(a.out_dir, "phase3e_ablation_raw.json")
    completed_by_file: dict[str, dict] = {}
    config_names = [c[0] for c in ABLATION_CONFIGS]
    prov = provenance(a, dev, "ablation", {
        "dmoco": DMOCO_FROZEN_CFG, "methods": ABLATION_CONFIGS, "regimes": MAIN_REGIMES, "scans": scans,
    })
    prev = resume(ckpt_path, prov)
    if prev:
        for r in prev.get("records", []):
            if all(
                rk in r.get("runs", {})
                and all(m in r["runs"][rk].get("methods", {}) for m in config_names)
                for rk in MAIN_REGIMES
            ):
                completed_by_file[r["file"]] = r
        if completed_by_file:
            print(f"[Ablation] Resumed {len(completed_by_file)}/{len(scans)} scans", flush=True)

    def _save():
        ordered = [completed_by_file[fn] for fn in scans if fn in completed_by_file]
        payload = {
            "provenance": prov,
            "regimes": MAIN_REGIMES,
            "configs": config_names,
            "n_completed": len(ordered),
            "n_total": len(scans),
            "records": ordered,
        }
        _atomic_write_json(ckpt_path, seal(payload))

    t_all = time.time()
    for pos, fn in enumerate(scans, 1):
        if fn in completed_by_file:
            continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fpath = ensure_ocmr_file(fn, a.ocmr_cache)
        sl = load_ocmr_h5(fpath)
        C, H, W, T = sl.kspace.shape
        print(f"[Ablation {pos}/{len(scans)}] {fn}", flush=True)
        rec: dict[str, Any] = {
            "file": fn,
            "scanner": sl.meta["scanner"],
            "field_T": float(sl.meta["field_T"]),
            "shape": list(sl.meta["shape"]),
            "runs": {},
        }
        for rkey in MAIN_REGIMES:
            accel = 8.0 if rkey == "R8x_vista" else 12.0
            base_mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            train_mask, val_mask = _build_val_mask(base_mask, a.seed)
            train_sha = hashlib.sha256(train_mask.tobytes()).hexdigest()
            k_train_raw = np.where(train_mask[None, :, :, :], sl.kspace, 0.0).astype(np.complex64)
            k_train, sm_train, _, imgs_gt_tr, roi_box, v_noise = prepare_case_whitened(
                k_train_raw, sl.noise_samples, train_mask, device=str(dev)
            )
            # Recompute the EXACT deterministic whitening transform from train-only k-space
            k_under_raw = np.where(train_mask[None, :, :, :], k_train_raw, 0.0).astype(np.complex64)
            _, W_mat, _ = prewhiten_multicoil_kspace(k_under_raw, noise_samples=sl.noise_samples)
            k_full_white = np.einsum("ij,jhwt->ihwt", W_mat, sl.kspace.astype(np.complex64)).astype(np.complex64)
            imgs_gt_eval = ifft2c_torch(
                torch.as_tensor(k_full_white, device=dev), dims=(-3, -2)
            ).cpu().numpy()
            gt_rss_eval = np.sqrt(np.sum(np.abs(imgs_gt_eval) ** 2, axis=0)).astype(np.float64)
            gt_sense_eval = _reference_sense(k_full_white, imgs_gt_eval, dev)
            k_val_gt = np.where(val_mask[None, :, :, :], k_full_white, 0.0).astype(np.complex64)
            run_methods: dict[str, Any] = {}
            for cname, mode, noise_mode in ABLATION_CONFIGS:
                res = dmoco_fwd_gd_recon(
                    k_train, train_mask, sm_train,
                    noise_var=v_noise,
                    roi_box=roi_box,
                    mode=mode,
                    noise_mode=noise_mode,
                    patch_size=int(DMOCO_FROZEN_CFG["patch_size"]),
                    init_iters=int(DMOCO_FROZEN_CFG["init_iters"]),
                    moco_iters=int(DMOCO_FROZEN_CFG["moco_iters"]),
                    rank_k=int(DMOCO_FROZEN_CFG["rank_k"]),
                    grid_ds=int(DMOCO_FROZEN_CFG["grid_ds"]),
                    vel_iters=int(DMOCO_FROZEN_CFG["vel_iters"]),
                    vel_lr=float(DMOCO_FROZEN_CFG["vel_lr"]),
                    v_max=float(DMOCO_FROZEN_CFG["v_max"]),
                    ss_steps=int(DMOCO_FROZEN_CFG["ss_steps"]),
                    lipschitz_iters=int(DMOCO_FROZEN_CFG["lipschitz_iters"]),
                    step_safety=float(DMOCO_FROZEN_CFG["step_safety"]),
                    device=dev,
                    seed=a.seed,
                    val_mask=val_mask,
                    k_val_gt=k_val_gt,
                )
                x_hat = res["reconstructed"]
                rss_hat = _rss_from_xhat(x_hat, sm_train).astype(np.float64)
                rss_mets = _compute_metrics_rss_from_rss(rss_hat, gt_rss_eval, roi_box)
                sense_mets = _sense_mets(x_hat, None, gt_sense_eval, roi_box)
                run_methods[cname] = {
                    "rss_psnr_roi": float(rss_mets["psnr_roi"]),
                    "sense_psnr_roi": float(sense_mets["sense_psnr_roi"]),
                    "hfen_roi": float(rss_mets["hfen_roi"]),
                    "train_k_res": float(res["train_k_res"]),
                    "val_k_res": float(res["val_k_res"]),
                    "v_lag": float(res["v_lag"]),
                    "L_v": float(res["L_v"]),
                    "seconds": float(res["seconds"]),
                    "jac": res["jac"],
                    "data_backtracks": res["data_backtracks"],
                    "val_mask_frac": float(val_mask.mean()),
                    "val_frac_of_acquired": float(val_mask.sum() / base_mask.sum()),
                    "n_val_entries": int(val_mask.sum()),
                    "mask_sha256": train_sha,
                }
                print(
                    f"  {rkey} {cname}: RSS={rss_mets['psnr_roi']:.2f} "
                    f"SENSE={sense_mets['sense_psnr_roi']:.2f} "
                    f"train_res={res['train_k_res']:.3f} val_res={res['val_k_res']:.3f}",
                    flush=True,
                )
                del res, x_hat
                _empty_cache_if_cuda(dev)
            rec["runs"][rkey] = {
                "r_eff": float(r_eff),
                "mask_sha256": train_sha,
                "val_mask_sha256": hashlib.sha256(val_mask.tobytes()).hexdigest(),
                "r_eff_train": float(1.0 / train_mask.mean()),
                "methods": run_methods,
            }
            del k_train, sm_train, imgs_gt_tr, k_train_raw, k_full_white, imgs_gt_eval
            _empty_cache_if_cuda(dev)
        rec["peak_vram_mb"] = _peak_vram_mb(dev)
        completed_by_file[fn] = rec
        _save()
        print(
            f"  ablation checkpoint saved ({len(completed_by_file)}/{len(scans)}) "
            f"elapsed={(time.time() - t_all) / 60:.1f}m",
            flush=True,
        )
        del sl
        gc.collect()
        _empty_cache_if_cuda(dev)

    ordered = [completed_by_file[fn] for fn in scans if fn in completed_by_file]
    summary = {
        "provenance": prov,
        "n_completed": len(ordered),
        "configs": config_names,
        "aggregate": _summarize_ablation(ordered),
    }
    _atomic_write_json(os.path.join(a.out_dir, "phase3e_ablation_summary.json"), summary)
    print(f"[Ablation] Saved summary -> {os.path.join(a.out_dir, 'phase3e_ablation_summary.json')}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Part 3: Leave-50%-Phases-Out continuous phase synthesis
# ---------------------------------------------------------------------------
def _extend_periodic(x: np.ndarray, y: np.ndarray, T_total: float) -> tuple[np.ndarray, np.ndarray]:
    x_ext = np.concatenate([x[-1:] - float(T_total), x, x[:1] + float(T_total)])
    y_ext = np.concatenate([y[..., -1:], y, y[..., :1]], axis=-1)
    return x_ext, y_ext


def _interp_temporal_complex(
    frames: np.ndarray,
    measured_times: np.ndarray,
    query_times: np.ndarray,
    T_total: float,
    kind: str,
    periodic: bool = True,
) -> np.ndarray:
    x = np.asarray(measured_times, dtype=np.float64)
    q = np.asarray(query_times, dtype=np.float64)
    y = np.asarray(frames, dtype=np.complex64)
    if kind == "linear":
        if periodic:
            x_use, y_use = _extend_periodic(x, y, T_total)
        else:
            x_use, y_use = x, y
        rr = np.empty(y.shape[:2] + (q.size,), dtype=np.float64)
        ii = np.empty_like(rr)
        for r in range(y.shape[0]):
            for c in range(y.shape[1]):
                rr[r, c] = np.interp(q, x_use, y_use[r, c].real.astype(np.float64))
                ii[r, c] = np.interp(q, x_use, y_use[r, c].imag.astype(np.float64))
        return (rr + 1j * ii).astype(np.complex64)
    if kind == "cubic":
        if periodic:
            period_end = float(x[0]) + float(T_total)
            if x[-1] < period_end - 1e-12:
                x_use = np.concatenate([x, np.array([period_end], dtype=np.float64)])
                y_use = np.concatenate([y, y[..., :1]], axis=-1)
            elif abs(float(x[-1]) - period_end) <= 1e-9 * max(abs(float(T_total)), 1.0):
                x_use, y_use = x, y.copy()
            else:
                raise ValueError("measured_times incompatible with T_total")
            bc = "periodic"
        else:
            x_use, y_use, bc = x, y, "natural"
        cs_r = CubicSpline(x_use, y_use.real.astype(np.float64), axis=-1, bc_type=bc)
        cs_i = CubicSpline(x_use, y_use.imag.astype(np.float64), axis=-1, bc_type=bc)
        return (cs_r(q) + 1j * cs_i(q)).astype(np.complex64)
    raise ValueError(f"Unsupported interpolation kind: {kind}")


def _eval_leave50_method(
    mag_rss: np.ndarray,
    gt_rss: np.ndarray,
    gt_sense: np.ndarray | None,
    complex_sense: np.ndarray | None,
    roi_box: tuple,
) -> dict:
    rss_m = _compute_metrics_rss_from_rss(mag_rss, gt_rss, roi_box)
    out = {
        "psnr_roi": float(rss_m["psnr_roi"]),
        "rss_psnr_roi": float(rss_m["psnr_roi"]),
        "psnr_full": float(rss_m["psnr_full"]),
        "ssim_roi": float(rss_m["ssim_roi"]),
        "xt_ssim": float(rss_m["xt_ssim"]),
        "nrmse_roi": float(rss_m["nrmse_roi"]),
        "hfen_roi": float(rss_m["hfen_roi"]),
    }
    if complex_sense is None:
        out["sense_psnr_roi"] = float("nan")
        out["sense_ssim_roi"] = float("nan")
        out["sense_hfen_roi"] = float("nan")
    else:
        sm = _sense_mets(complex_sense, None, gt_sense, roi_box)
        out.update(sm)
    return out


def _summarize_leave50(records: list[dict]) -> dict:
    out: dict[str, Any] = {"n_scans": len(records), "methods": {}}
    metric_keys = [
        "psnr_roi", "rss_psnr_roi", "psnr_full", "ssim_roi", "xt_ssim",
        "nrmse_roi", "hfen_roi", "sense_psnr_roi", "sense_ssim_roi",
        "sense_hfen_roi", "seconds",
    ]
    for mname in LEAVE50_METHODS:
        m_out = {}
        for mk in metric_keys:
            arr = np.array(
                [
                    float(r["runs"]["R8x_vista_leave50"]["methods"][mname].get(mk, float("nan")))
                    for r in records
                    if mname in r.get("runs", {}).get("R8x_vista_leave50", {}).get("methods", {})
                ],
                dtype=np.float64,
            )
            ok = np.isfinite(arr)
            m_out[mk] = {
                "mean": float(np.nanmean(arr)) if ok.any() else float("nan"),
                "std": float(np.nanstd(arr, ddof=1)) if ok.sum() > 1 else 0.0,
                "median": float(np.nanmedian(arr)) if ok.any() else float("nan"),
                "n": int(ok.sum()),
            }
        out["methods"][mname] = m_out
        query_stats = [r["runs"]["R8x_vista_leave50"]["methods"][mname]["query_jac"]
                       for r in records if "query_jac" in r["runs"]["R8x_vista_leave50"]["methods"][mname]]
        if query_stats:
            m_out["min_query_det"] = min(j["min_det_j"] for j in query_stats)
            m_out["limited_phases"] = sum(s < 1 for j in query_stats for s in j["velocity_scales"])
    return out


def _plot_leave50_figure(out_dir: str) -> None:
    rows = []
    for fn in LEAVE50_FIG_FILES:
        stem = os.path.splitext(fn)[0]
        vis_path = os.path.join(out_dir, f"leave50_vis_{stem}.npz")
        if not os.path.isfile(vis_path):
            continue
        z = np.load(vis_path, allow_pickle=False)
        rows.append({
            "file": fn,
            "gt": z["gt"],
            "linear": z["linear"],
            "postflow": z["postflow"],
            "promptmr_postflow": z["promptmr_postflow"],
            "dmoco": z["dmoco"],
            "field_T": float(z["field_T"].item()),
        })
    if not rows:
        return
    method_cols = [
        ("GT (held-out odd frame)", "gt"),
        ("GD-FISTA Linear", "linear"),
        ("GD-FISTA PostFlow", "postflow"),
        ("PromptMR+ + PostFlow", "promptmr_postflow"),
        ("Frozen DMoCo-Fwd-GD", "dmoco"),
    ]
    nrows = 2 * len(rows)
    ncols = len(method_cols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.55 * ncols, 4.9 * len(rows)), dpi=300)
    if nrows == 1:
        axes = axes[None, :]
    for r_i, row in enumerate(rows):
        base = 2 * r_i
        for c_i, (label, key) in enumerate(method_cols):
            ax_im = axes[base, c_i]
            ax_er = axes[base + 1, c_i]
            ax_im.imshow(row[key], cmap="gray", vmin=0.0, vmax=1.0)
            if key == "gt":
                ax_er.axis("off")
                ax_im.set_title(f"{label}\n{row['file']} ({row['field_T']:.2f}T)", fontsize=7.5, fontweight="bold")
            else:
                ax_im.set_title(label, fontsize=7.5, fontweight=("bold" if key == "dmoco" else "normal"))
                err = np.abs(row[key] - row["gt"]) * 5.0
                ax_er.imshow(err, cmap="inferno", vmin=0.0, vmax=0.5)
                ax_er.set_title("5x |Error|", fontsize=7.0)
        axes[base, 0].set_ylabel("Odd-frame magnitude", fontsize=7.0)
        axes[base + 1, 0].set_ylabel("5x |Error|", fontsize=7.0)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Phase 3E: Leave-50%-Phases-Out Continuous Synthesis (R=8x VISTA; even frames reconstructed, odd frames held out)",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_png = os.path.join(out_dir, "fig_phase3e_leave50_synthesis.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved leave-50% figure -> {out_png}", flush=True)


def run_leave50_part(
    a: argparse.Namespace,
    dev: torch.device,
    promptmr_model: torch.nn.Module,
) -> dict:
    scans = PREREG_9_SCANS[:1] if a.smoke else list(PREREG_9_SCANS)
    ckpt_path = os.path.join(a.out_dir, "phase3e_leave50_raw.json")
    completed_by_file: dict[str, dict] = {}
    prov = provenance(a, dev, "leave50", {
        "dmoco": DMOCO_FROZEN_CFG, "methods": LEAVE50_METHODS, "scans": scans,
    }, promptmr=True)
    prev = resume(ckpt_path, prov)
    if prev:
        for r in prev.get("records", []):
            if (
                "R8x_vista_leave50" in r.get("runs", {})
                and all(
                    m in r["runs"]["R8x_vista_leave50"].get("methods", {})
                    for m in LEAVE50_METHODS
                )
            ):
                completed_by_file[r["file"]] = r
        if completed_by_file:
            print(f"[Leave50] Resumed {len(completed_by_file)}/{len(scans)} scans", flush=True)

    def _save():
        ordered = [completed_by_file[fn] for fn in scans if fn in completed_by_file]
        payload = {
            "provenance": prov,
            "methods": LEAVE50_METHODS,
            "n_completed": len(ordered),
            "n_total": len(scans),
            "records": ordered,
        }
        _atomic_write_json(ckpt_path, seal(payload))

    t_all = time.time()
    for pos, fn in enumerate(scans, 1):
        if fn in completed_by_file:
            continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fpath = ensure_ocmr_file(fn, a.ocmr_cache)
        sl = load_ocmr_h5(fpath)
        sp_yx = tuple(float(v) for v in sl.meta["spacing_yx_mm"])
        C, H, W, T = sl.kspace.shape
        even_idx = np.arange(0, T, 2)
        odd_idx = np.arange(1, T, 2)
        if odd_idx.size == 0:
            raise ValueError(f"{fn}: no odd temporal frames for leave-50% evaluation")
        T_even = int(even_idx.size)
        print(
            f"[Leave50 {pos}/{len(scans)}] {fn} | T={T} even={even_idx.tolist()} odd={odd_idx.tolist()}",
            flush=True,
        )
        # Strictly isolate even frames BEFORE any whitening/coil/normalization/init/motion/recon
        k_even_raw = np.asarray(sl.kspace[:, :, :, even_idx], dtype=np.complex64)
        mask_even, r_eff_even = make_vista_kt_mask(H, W, T_even, accel=8.0, pe_axis=0)
        mask_sha = hashlib.sha256(mask_even.tobytes()).hexdigest()
        k_under_even, smaps_even, _, imgs_gt_even, roi_box, v_noise = prepare_case_whitened(
            k_even_raw, sl.noise_samples, mask_even, device=str(dev)
        )
        t_meas = even_idx.astype(np.float64)
        t_query = odd_idx.astype(np.float64)
        T_total = float(T)
        cfg = DMOCO_FROZEN_CFG
        run_methods: dict[str, Any] = {}

        t0 = _timer(dev)
        res_fista = llr_gd_fista_recon(
            k_under_even, mask_even, smaps_even,
            noise_var=v_noise,
            patch_size=int(cfg["patch_size"]),
            max_iter=30,
            use_g_map=False,
            device=dev,
            seed=a.seed,
        )
        x_fista = res_fista["reconstructed"]
        sec_fista = _timer(dev) - t0
        t0 = _timer(dev)
        x_lin = _interp_temporal_complex(x_fista, t_meas, t_query, T_total, "linear", periodic=True)
        sec_lin = sec_fista + _timer(dev) - t0
        t0 = _timer(dev)
        x_cub = _interp_temporal_complex(x_fista, t_meas, t_query, T_total, "cubic", periodic=True)
        sec_cub = sec_fista + _timer(dev) - t0
        post_jac, pmr_jac, dmoco_jac = {}, {}, {}
        t0 = _timer(dev)
        x_post = posthoc_diffeo_flow_interpolate(
            x_fista, t_meas, t_query, T_total,
            rank_k=int(cfg["rank_k"]),
            grid_ds=int(cfg["grid_ds"]),
            vel_iters=int(cfg["vel_iters"]),
            periodic=True,
            diagnostics=post_jac,
            device=dev,
        )
        sec_post = sec_fista + _timer(dev) - t0

        t_p0 = _timer(dev)
        res_pmr = reconstruct_2dt_promptmr_plus(
            promptmr_model, k_under_even, mask_even, device=dev, compute_sens_per_coil=True
        )
        rss_pmr_even = np.asarray(res_pmr["rss_reconstructed"], dtype=np.float32)
        rss_pmr_odd = posthoc_diffeo_flow_interpolate(
            rss_pmr_even, t_meas, t_query, T_total,
            rank_k=int(cfg["rank_k"]),
            grid_ds=int(cfg["grid_ds"]),
            vel_iters=int(cfg["vel_iters"]),
            periodic=True,
            diagnostics=pmr_jac,
            device=dev,
        )
        sec_pmr = _timer(dev) - t_p0
        t_d0 = _timer(dev)

        res_dmoco = dmoco_fwd_gd_recon(
            k_under_even, mask_even, smaps_even,
            noise_var=v_noise,
            roi_box=roi_box,
            mode="frozen",
            noise_mode="no_corr",
            patch_size=int(cfg["patch_size"]),
            init_iters=int(cfg["init_iters"]),
            moco_iters=int(cfg["moco_iters"]),
            rank_k=int(cfg["rank_k"]),
            grid_ds=int(cfg["grid_ds"]),
            vel_iters=int(cfg["vel_iters"]),
            vel_lr=float(cfg["vel_lr"]),
            v_max=float(cfg["v_max"]),
            ss_steps=int(cfg["ss_steps"]),
            lipschitz_iters=int(cfg["lipschitz_iters"]),
            step_safety=float(cfg["step_safety"]),
            device=dev,
            seed=a.seed,
        )
        x_dmoco_odd = synthesize_continuous_phases(
            res_dmoco,
            measured_times=t_meas,
            query_times=t_query,
            T_total=T_total,
            periodic=True,
            diagnostics=dmoco_jac,
            device=dev,
        )

        sec_dmoco = _timer(dev) - t_d0

        # Evaluation GT on held-out odd frames, whitened with the SAME even-derived W_mat
        k_even_masked_raw = np.where(
            mask_even[None, :, :, :], k_even_raw, 0.0
        ).astype(np.complex64)
        _, W_mat_even, _ = prewhiten_multicoil_kspace(
            k_even_masked_raw, noise_samples=sl.noise_samples
        )
        k_odd_raw = np.asarray(sl.kspace[:, :, :, odd_idx], dtype=np.complex64)
        k_odd_white = np.einsum("ij,jhwt->ihwt", W_mat_even, k_odd_raw).astype(np.complex64)
        imgs_gt_odd = ifft2c_torch(
            torch.as_tensor(k_odd_white, device=dev), dims=(-3, -2)
        ).cpu().numpy()
        gt_rss_odd = np.sqrt(np.sum(np.abs(imgs_gt_odd) ** 2, axis=0)).astype(np.float64)
        gt_sense_odd = _reference_sense(k_odd_white, imgs_gt_odd, dev)

        def _rss_complex(x_c: np.ndarray) -> np.ndarray:
            return _rss_from_xhat(x_c, smaps_even).astype(np.float64)

        run_methods["gd_fista_linear"] = {
            **_eval_leave50_method(_rss_complex(x_lin), gt_rss_odd, gt_sense_odd, x_lin, roi_box),
            "seconds": sec_lin,
        }
        run_methods["gd_fista_cubic"] = {
            **_eval_leave50_method(_rss_complex(x_cub), gt_rss_odd, gt_sense_odd, x_cub, roi_box),
            "seconds": sec_cub,
        }
        run_methods["gd_fista_postflow"] = {
            **_eval_leave50_method(_rss_complex(x_post), gt_rss_odd, gt_sense_odd, x_post, roi_box),
            "seconds": sec_post,
            "query_jac": post_jac,
        }
        run_methods["promptmr_plus_postflow"] = {
            **_eval_leave50_method(
                rss_pmr_odd.astype(np.float64), gt_rss_odd, gt_sense_odd, None, roi_box
            ),
            "seconds": sec_pmr,
            "query_jac": pmr_jac,
            "acs_ky_by_frame": res_pmr["acs_ky_by_frame"],
            "acs_ky": int(res_pmr["acs_ky"]),
        }
        run_methods["dmoco_frozen_continuous"] = {
            **_eval_leave50_method(
                _rss_complex(x_dmoco_odd), gt_rss_odd, gt_sense_odd, x_dmoco_odd, roi_box
            ),
            "seconds": sec_dmoco,
            "query_jac": dmoco_jac,
            "data_backtracks": res_dmoco["data_backtracks"],
            "L_v": float(res_dmoco["L_v"]),
            "jac": res_dmoco["jac"],
            "train_k_res": float(res_dmoco["train_k_res"]),
        }
        print(
            f"  {fn}: RSS PSNR Linear={run_methods['gd_fista_linear']['psnr_roi']:.2f} "
            f"Cubic={run_methods['gd_fista_cubic']['psnr_roi']:.2f} "
            f"PostFlow={run_methods['gd_fista_postflow']['psnr_roi']:.2f} "
            f"PMR+Post={run_methods['promptmr_plus_postflow']['psnr_roi']:.2f} "
            f"DMoCo={run_methods['dmoco_frozen_continuous']['psnr_roi']:.2f}",
            flush=True,
        )

        if fn in LEAVE50_FIG_FILES:
            rep_q = int(len(odd_idx) // 2)
            r0, r1, c0, c1, _, _ = roi_box
            peak = max(float(np.percentile(gt_rss_odd, 99.5)), 1e-8)
            def _crop_norm(arr: np.ndarray) -> np.ndarray:
                return np.clip(arr.astype(np.float64) / peak, 0.0, 1.0)[r0:r1, c0:c1]
            vis_path = os.path.join(
                a.out_dir, f"leave50_vis_{os.path.splitext(fn)[0]}.npz"
            )
            tmp_vis = vis_path + ".tmp.npz"
            np.savez(
                tmp_vis,
                gt=_crop_norm(gt_rss_odd[:, :, rep_q]).astype(np.float32),
                linear=_crop_norm(_rss_complex(x_lin)[:, :, rep_q]).astype(np.float32),
                postflow=_crop_norm(_rss_complex(x_post)[:, :, rep_q]).astype(np.float32),
                promptmr_postflow=_crop_norm(rss_pmr_odd[:, :, rep_q]).astype(np.float32),
                dmoco=_crop_norm(_rss_complex(x_dmoco_odd)[:, :, rep_q]).astype(np.float32),
                field_T=np.float32(sl.meta["field_T"]),
            )
            os.replace(tmp_vis, vis_path)

        rec: dict[str, Any] = {
            "file": fn,
            "scanner": sl.meta["scanner"],
            "field_T": float(sl.meta["field_T"]),
            "shape": list(sl.meta["shape"]),
            "t_even_indices": even_idx.tolist(),
            "t_odd_indices": odd_idx.tolist(),
            "runs": {
                "R8x_vista_leave50": {
                    "r_eff": float(r_eff_even),
                    "r_combined": float(r_eff_even * T / T_even),
                    "mask_sha256": mask_sha,
                    "methods": run_methods,
                }
            },
            "peak_vram_mb": _peak_vram_mb(dev),
        }
        completed_by_file[fn] = rec
        _save()
        print(
            f"  leave50 checkpoint saved ({len(completed_by_file)}/{len(scans)}) "
            f"elapsed={(time.time() - t_all) / 60:.1f}m",
            flush=True,
        )
        del sl, k_even_raw, k_under_even, smaps_even, imgs_gt_even, k_odd_raw, k_odd_white, imgs_gt_odd
        del res_fista, res_pmr, res_dmoco, x_fista, x_lin, x_cub, x_post, rss_pmr_odd, x_dmoco_odd
        gc.collect()
        _empty_cache_if_cuda(dev)

    ordered = [completed_by_file[fn] for fn in scans if fn in completed_by_file]
    combined = [r["runs"]["R8x_vista_leave50"]["r_combined"] for r in ordered]
    summary = {
        "provenance": prov,
        "n_completed": len(ordered),
        "r_combined_range": [round(min(combined), 3), round(max(combined), 3)] if combined else [],
        "methods": LEAVE50_METHODS,
        "aggregate": _summarize_leave50(ordered),
    }
    _atomic_write_json(os.path.join(a.out_dir, "phase3e_leave50_summary.json"), summary)
    print(f"[Leave50] Saved summary -> {os.path.join(a.out_dir, 'phase3e_leave50_summary.json')}", flush=True)
    _plot_leave50_figure(a.out_dir)
    return summary


def _fmt_stat(entry: dict, fmt: str = ".2f") -> str:
    v = float(entry.get("mean", float("nan")))
    return format(v, fmt) if np.isfinite(v) else "n/a"


def _write_phase3e_report(
    out_dir: str,
    main_summary: dict | None,
    abl_summary: dict | None,
    leave_summary: dict | None,
) -> str:
    md: list[str] = ["# Phase 3E: Frozen DMoCo-Fwd-GD Benchmark Report", ""]
    md.append(
        f"- Frozen config: `{DMOCO_FROZEN_CFG}`; pre-registered held-out ablation scans: "
        f"`{list(PREREG_9_SCANS)}`; dev scans excluded from generalization cohort: `{list(DEV_SCANS)}`."
    )
    md.append("")
    md.append("SENSE magnitude references use Walsh maps from fully sampled evaluation frames only. "
              "Jacobian quantiles use the lower of both maps’ minimum corner determinants per cell. "
              "Leave50 times include reconstruction and synthesis.")
    md.append("")
    md.append("## Part 1: Main n=36/34 Frozen DMoCo-Fwd-GD vs Euler Zero-Motion + Locked LLR-GD")
    md.append("")
    if main_summary is not None:
        for cname, cdata in main_summary.get("cohorts", {}).items():
            md.append(f"### Cohort `{cname}` (`n = {cdata.get('n', 0)}`)")
            md.append("")
            for rkey, rdata in cdata.get("regimes", {}).items():
                md.append(f"#### `{rkey}` (`n = {rdata.get('n', 0)}`)")
                md.append("")
                md.append("| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | ED/ES Dice | LV/MYO HD95 | |ΔFAC| Auto | Time (s) |")
                md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
                for mname in MAIN_METHODS:
                    ms = rdata.get("methods", {}).get(mname, {})
                    if not ms:
                        continue
                    md.append(
                        f"| `{mname}` | {_fmt_stat(ms.get('psnr_roi', {}))} | "
                        f"{_fmt_stat(ms.get('sense_psnr_roi', {}))} | "
                        f"{_fmt_stat(ms.get('hfen_roi', {}), '.3f')} | "
                        f"{_fmt_stat(ms.get('mean_dice_edes', {}), '.4f')} | "
                        f"{_fmt_stat(ms.get('lv_myo_hd95_mm', {}))} | "
                        f"{_fmt_stat(ms.get('abs_lv_fac_err_auto_pp', {}))} | "
                        f"{_fmt_stat(ms.get('seconds', {}))} |"
                    )
                md.append("")
                qc = rdata["methods"]["dmoco_frozen_no_corr"]["mechanistic"]
                md.append(f"Minimum cell determinant {qc['lowest_det']:.6f}. "
                          f"Motion stopped at the last feasible iterate on {qc['stopped_scans']}/{rdata['n']} scans. "
                          f"Mean inverse consistency error {qc['inv_cons_mean_px']['mean']:.4f} px.")
                md.append("")
                md.append("| T5 control | Effective rank | Centered effective rank |")
                md.append("|---|---:|---:|")
                for control in ("eul", "lag", "ctrl_wrong_warp", "ctrl_shuffled_mean"):
                    md.append(f"| {control} | {qc[control + '_eff_rank']['mean']:.4f} | "
                              f"{qc[control + '_dyn_eff_rank']['mean']:.4f} |")
                md.append("")
                md.append("| Metric | Comparator | DMoCo-Frozen | Ref | Δ [95% CI] | Wins | p (Wilcoxon) |")
                md.append("|---|---|---:|---:|---:|---:|---:|")
                pw = rdata.get("pairwise_dmoco_frozen_no_corr", {})
                for metric in ("psnr_roi", "sense_psnr_roi", "mean_dice_edes", "lv_myo_hd95_mm", "abs_lv_fac_err_auto_pp"):
                    for ref in ("euler_zero_motion", "llr_gd_fista", "llr_gd_vamp"):
                        st = pw.get(metric, {}).get(ref)
                        if not st or st.get("n", 0) == 0:
                            continue
                        ci = st["delta_ci95"]
                        md.append(
                            f"| `{metric}` | `{ref}` | {st['model_mean']:.4f} | {st['ref_mean']:.4f} | "
                            f"{st['delta_mean']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                            f"{st['wins_model']}/{st['n']} | {st['wilcoxon_p_raw']:.2e} |"
                        )
                md.append("")
    else:
        md.append("_Part 1 not run in this invocation._")
        md.append("")

    md.append("## Part 2: Held-out valK Isolation Ablations (PREREG_9)")
    md.append("")
    if abl_summary is not None:
        agg = abl_summary.get("aggregate", {})
        for rkey, rdata in agg.get("regimes", {}).items():
            md.append(f"### `{rkey}` (`n = {rdata.get('n', 0)}`)")
            md.append("")
            md.append(f"Mean acceleration after validation holdout {_fmt_stat(rdata['r_eff_train'])}×.")
            md.append("")
            md.append("| Config | RSS PSNR | SENSE PSNR | HFEN | train_k_res | val_k_res | v_lag | L_v | Time (s) |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cname, cstats in rdata.get("configs", {}).items():
                md.append(
                    f"| `{cname}` | {_fmt_stat(cstats.get('rss_psnr_roi', {}))} | "
                    f"{_fmt_stat(cstats.get('sense_psnr_roi', {}))} | "
                    f"{_fmt_stat(cstats.get('hfen_roi', {}), '.3f')} | "
                    f"{_fmt_stat(cstats.get('train_k_res', {}), '.3f')} | "
                    f"{_fmt_stat(cstats.get('val_k_res', {}), '.3f')} | "
                    f"{_fmt_stat(cstats.get('v_lag', {}), '.3f')} | "
                    f"{_fmt_stat(cstats.get('L_v', {}), '.3f')} | "
                    f"{_fmt_stat(cstats.get('seconds', {}))} |"
                )
            md.append("")
    else:
        md.append("_Part 2 not run in this invocation._")
        md.append("")

    md.append("## Part 3: Leave-50%-Phases-Out Continuous Synthesis (R=8x VISTA)")
    md.append("")
    if leave_summary is not None:
        md.append(f"Combined acceleration range {leave_summary['r_combined_range']} (including omitted phases).")
        md.append("")
        md.append("| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | SSIM ROI | Time (s) |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for mname, ms in leave_summary.get("aggregate", {}).get("methods", {}).items():
            md.append(
                f"| `{mname}` | {_fmt_stat(ms.get('psnr_roi', {}))} | "
                f"{_fmt_stat(ms.get('sense_psnr_roi', {}))} | "
                f"{_fmt_stat(ms.get('hfen_roi', {}), '.3f')} | "
                f"{_fmt_stat(ms.get('ssim_roi', {}), '.4f')} | "
                f"{_fmt_stat(ms.get('seconds', {}))} |"
            )
        md.append("")
        for name, stats in leave_summary["aggregate"]["methods"].items():
            if "limited_phases" in stats:
                md.append(f"- {name} had {stats['limited_phases']} velocity-limited query phases "
                          f"and a minimum query determinant of {stats['min_query_det']:.6f}.")
        md.append("")
        md.append(
            "Figure: `fig_phase3e_leave50_synthesis.png` (300 DPI, `fs_0111_0_55T`, "
            "`fs_0089_1_5T`, `fs_0039_3T`, held-out odd frame GT, GD-FISTA Linear, "
            "GD-FISTA PostFlow, PromptMR+ + PostFlow, Frozen DMoCo-Fwd-GD + 5x error)."
        )
        md.append("")
    else:
        md.append("_Part 3 not run in this invocation._")
        md.append("")

    rep_path = os.path.join(out_dir, "PHASE3E_DMOCO_REPORT.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return rep_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="results/phase3e_dmoco")
    p.add_argument("--ocmr-cache", default="data/ocmr")
    p.add_argument("--promptmr-cache", default="data/promptmr_cache")
    p.add_argument("--nnunet-cache", default="data/nnunet_acdc")
    p.add_argument("--retro-raw-json", default="results/phase2_ocmr_multifield/phase2_ocmr_raw.json")
    p.add_argument(
        "--downstream-raw-json",
        default="results/phase3a_ocmr_downstream/phase3a_ocmr_downstream_raw.json",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-main", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-ablation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-leave50", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    dev_str = (
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else ("cpu" if a.device == "auto" else a.device)
    )
    dev = torch.device(dev_str)
    print(f"=== Phase 3E Frozen DMoCo-Fwd-GD Benchmark | device={dev} ===", flush=True)

    main_summary = None
    abl_summary = None
    leave_summary = None
    if a.run_main:
        nnunet_ckpt = ensure_nnunet_acdc_2d_checkpoint(cache_dir=a.nnunet_cache, fold=0)
        a.nnunet_ckpt = nnunet_ckpt
        nnunet_model = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=dev)
        main_summary = run_main_part(a, dev, nnunet_model)
        del nnunet_model
        gc.collect()
        _empty_cache_if_cuda(dev)


    if a.run_ablation:
        abl_summary = run_ablation_part(a, dev)


    if a.run_leave50:
        promptmr_model = load_promptmr_plus_cmr24(a.promptmr_cache, device=dev)
        leave_summary = run_leave50_part(a, dev, promptmr_model)
        del promptmr_model
        gc.collect()
        _empty_cache_if_cuda(dev)


    rep = _write_phase3e_report(a.out_dir, main_summary, abl_summary, leave_summary)
    print(f"Saved report -> {rep}", flush=True)
    print(f"=== Phase 3E Complete | out={a.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
