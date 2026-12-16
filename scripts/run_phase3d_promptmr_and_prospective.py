"""Phase 3D: Official PromptMR+ (CMRxRecon 2024 #1) Zero-Shot Showdown + Real Prospective OCMR.

Part A: Zero-shot PromptMR+ on the locked n = 36 `fov=noa` SAX OCMR cohort (bit-for-bit
        mask/pre-whitening/nnU-Net parity with Phase 2 & Phase 3A), with paired statistics
        vs locked `LLR-GD-VAMP` and `LLR-GD-FISTA` overall / low-field / high-field.
Part B: Real prospectively undersampled OCMR (`us_*` SAX `noa`, n = 12 stratified across
        15avan / 15sola / 30pris) with scanner-acquired masks and 5 reconstructors.

Resumable atomic JSON checkpoints for both parts; GPU memory freed after every scan.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from scipy.stats import wilcoxon
from skimage.metrics import structural_similarity as ssim_fn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if os.path.isdir(SRC_DIR) and SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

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
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh,
    ifft2c_torch,
    make_vd_kt_mask,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import (
    llr_gd_fista_recon,
    llr_gd_vamp_recon,
    sure_llr_fista_recon,
    zf_multicoil_recon,
)
from scripts.build_phase2_publication_tables import holm_bonferroni
from scripts.run_phase2_ocmr_benchmark import (
    OCMR_CSV_URL,
    ensure_ocmr_file,
    find_dynamic_heart_roi,
    prepare_case_whitened,
)
from scripts.run_phase3a_ocmr_downstream import (
    _compute_dc_residual,
    _evaluate_downstream_method,
    _extract_gt_reference,
    _foreground_entropy,
    _periodic_roughness,
    _rss_from_xhat,
)


OCMR_S3_BASE = "https://ocmr.s3.amazonaws.com/data/"
REGIMES = ["R4x_vista", "R8x_vista", "R12x_vista", "R4x_vd"]
VISTA_REGIMES = ["R4x_vista", "R8x_vista", "R12x_vista"]
REGIME_SPECS = {
    "R4x_vista": (4.0, "vista"),
    "R8x_vista": (8.0, "vista"),
    "R12x_vista": (12.0, "vista"),
    "R4x_vd": (4.0, "vd"),
}
MEDIAN_PLOT_FILES = ["fs_0161_0_55T.h5", "fs_0091_1_5T.h5", "fs_0040_3T.h5"]
PROSPECTIVE_SCANNERS = ["15avan", "15sola", "30pris"]
PROSPECTIVE_METHODS = [
    "zero_filled",
    "sure_llr_fista",
    "promptmr_plus",
    "llr_gd_fista",
    "llr_gd_vamp",
]

PE_METHOD_LABELS = {
    "zero_filled": "Zero-Filled (DC)",
    "sure_llr_fista": "SURE-LLR (Fair)",
    "promptmr_plus": "PromptMR+ (CMRxRecon24 #1)",
    "llr_gd_fista": "LLR-GD-FISTA (Ours)",
    "llr_gd_vamp": "LLR-GD-VAMP (Ours)",
}

RSS_METRIC_DIRECTIONS = {
    "psnr_roi": 1.0,
    "psnr_full": 1.0,
    "ssim_roi": 1.0,
    "xt_ssim": 1.0,
    "nrmse_roi": -1.0,
    "hfen_roi": -1.0,
}
DOWNSTREAM_METRIC_DIRECTIONS = {
    "mean_dice_edes": 1.0,
    "lv_dice_edes": 1.0,
    "myo_dice_edes": 1.0,
    "rv_dice_edes": 1.0,
    "lv_myo_hd95_mm": -1.0,
    "abs_lv_fac_err_auto_pp": -1.0,
    "abs_lv_fac_err_oracle_pp": -1.0,
    "anat_myo_psnr_db": 1.0,
    "anat_heart_psnr_db": 1.0,
}


def _atomic_write_json(path: str, payload: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _empty_cache_if_cuda(device: str | torch.device) -> None:
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _collect_provenance(
    promptmr_cache: str, seed: int, dev: str | torch.device
) -> dict:
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    ckpt_path = os.path.join(promptmr_cache, "promptmr-plus-cmr24.ckpt")
    h = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {
        "git_sha": git_sha,
        "seed": int(seed),
        "device": str(dev),
        "promptmr_ckpt_sha256": h.hexdigest(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 2:
        m = float(arr.mean()) if len(arr) else float("nan")
        return m, m
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _compute_metrics_rss_from_rss(
    rss_hat: np.ndarray,
    gt_rss: np.ndarray,
    roi_box: tuple[int, int, int, int, int, int],
) -> dict:
    """Exact Phase 2 RSS metrics computed directly from a reconstructed RSS volume."""
    gt = np.asarray(gt_rss, dtype=np.float64)
    rc = np.asarray(rss_hat, dtype=np.float64)
    peak = max(float(np.percentile(gt, 99.5)), 1e-8)
    gt_n = gt / peak
    rc_n = rc / peak

    r0, r1, c0, c1, cy, _ = roi_box
    gt_roi = gt_n[r0:r1, c0:c1, :]
    rc_roi = rc_n[r0:r1, c0:c1, :]
    T = gt_n.shape[2]

    mse_full = float(np.mean((rc_n - gt_n) ** 2))
    mse_roi = float(np.mean((rc_roi - gt_roi) ** 2))
    psnr_full = 10.0 * np.log10(1.0 / max(mse_full, 1e-12))
    psnr_roi = 10.0 * np.log10(1.0 / max(mse_roi, 1e-12))
    nrmse_roi = float(np.linalg.norm(rc_roi - gt_roi) / max(np.linalg.norm(gt_roi), 1e-12))

    dr = max(float(gt_roi.max()), 1.0)
    ssims = [float(ssim_fn(gt_roi[:, :, t], rc_roi[:, :, t], data_range=dr)) for t in range(T)]

    gt_xt = gt_n[cy, c0:c1, :]
    rc_xt = rc_n[cy, c0:c1, :]
    win_xt = min(7, gt_xt.shape[0], gt_xt.shape[1])
    if win_xt % 2 == 0:
        win_xt -= 1
    xt_ssim = (
        float(ssim_fn(gt_xt, rc_xt, data_range=dr, win_size=max(win_xt, 3)))
        if win_xt >= 3
        else float("nan")
    )

    hfen_num, hfen_den = 0.0, 0.0
    for t in range(T):
        lg_gt = ndimage.gaussian_laplace(gt_roi[:, :, t], sigma=1.5)
        lg_rc = ndimage.gaussian_laplace(rc_roi[:, :, t], sigma=1.5)
        hfen_num += float(np.sum((lg_rc - lg_gt) ** 2))
        hfen_den += float(np.sum(lg_gt ** 2))
    hfen = float(np.sqrt(hfen_num / max(hfen_den, 1e-12)))

    p50 = float(np.percentile(gt, 50))
    fg_gt = gt > p50
    if np.any(fg_gt):
        den = float(np.median(gt[fg_gt]))
        scale_ratio = float(np.median(rc[fg_gt]) / den) if abs(den) > 1e-12 else float("nan")
    else:
        scale_ratio = float("nan")

    return {
        "psnr_roi": float(psnr_roi),
        "psnr_full": float(psnr_full),
        "ssim_roi": float(np.mean(ssims)),
        "xt_ssim": float(xt_ssim),
        "nrmse_roi": float(nrmse_roi),
        "hfen_roi": float(hfen),
        "scale_ratio": float(scale_ratio),
    }


def _tenengrad_heart(rss: np.ndarray, roi_mask_3d: np.ndarray) -> float:
    arr = np.asarray(rss, dtype=np.float64)
    roi = np.asarray(roi_mask_3d, dtype=bool)
    if not np.any(roi):
        return float("nan")
    g2_sum = 0.0
    n_pix = 0
    for t in range(arr.shape[2]):
        frame = arr[:, :, t]
        gx = ndimage.sobel(frame, axis=0, mode="reflect")
        gy = ndimage.sobel(frame, axis=1, mode="reflect")
        p99 = float(np.percentile(frame, 99.0))
        if p99 <= 1e-12:
            p99 = max(float(frame.max()), 1.0)
        g2 = (gx * gx + gy * gy) / (p99 ** 2)
        m = roi[:, :, t]
        if np.any(m):
            g2_sum += float(np.sum(g2[m]))
            n_pix += int(m.sum())
    return float(g2_sum / max(n_pix, 1)) if n_pix > 0 else float("nan")


def _prospective_label_free_metrics(
    pred: np.ndarray,
    probs: np.ndarray,
    spacing_yx_mm: tuple[float, float],
) -> dict:
    dy, dx = float(spacing_yx_mm[0]), float(spacing_yx_mm[1])
    px_cm2 = (dy * dx) / 100.0
    lv_a = (pred == 3).sum(axis=(0, 1)) * px_cm2
    myo_a = (pred == 2).sum(axis=(0, 1)) * px_cm2
    ed_auto = int(np.argmax(lv_a))
    es_auto = int(np.argmin(lv_a))
    lv_eda = float(lv_a[ed_auto])
    lv_esa = float(lv_a[es_auto])
    lv_fac_auto = float(100.0 * (lv_eda - lv_esa) / max(lv_eda, 1e-6)) if lv_eda > 0.1 else 0.0
    myo_mean = float(np.mean(myo_a))
    r_myo = _periodic_roughness(myo_a, myo_mean) if myo_mean > 0.1 else 1.0
    r_lv = _periodic_roughness(lv_a, lv_eda) if lv_eda > 0.1 else 1.0
    empty_lv_frac = float(np.mean(lv_a <= 0.0))
    lv_area_min_cm2 = float(lv_a.min())
    lv_area_max_cm2 = float(lv_a.max())
    return {
        "fg_entropy": float(_foreground_entropy(probs, pred)),
        "r_myo": float(r_myo),
        "r_lv": float(r_lv),
        "lv_fac_auto_pct": float(lv_fac_auto),
        "myo_area_cm2": float(myo_mean),
        "empty_lv_frac": float(empty_lv_frac),
        "lv_area_min_cm2": float(lv_area_min_cm2),
        "lv_area_max_cm2": float(lv_area_max_cm2),
    }


def _load_records(raw: dict, primary_key: str = "records") -> list[dict]:
    if primary_key in raw and isinstance(raw[primary_key], list):
        return raw[primary_key]
    if "test_records" in raw and isinstance(raw["test_records"], list):
        return raw["test_records"]
    return raw.get("records", [])


def _paired_stats(
    pmr_vals: np.ndarray,
    ref_vals: np.ndarray,
    direction: float,
) -> dict:
    ok = np.isfinite(pmr_vals) & np.isfinite(ref_vals)
    p = pmr_vals[ok].astype(np.float64)
    r = ref_vals[ok].astype(np.float64)
    n = int(len(p))
    if n == 0:
        return {
            "n": 0,
            "promptmr_mean": float("nan"),
            "ref_mean": float("nan"),
            "delta_mean": float("nan"),
            "delta_ci95": [float("nan"), float("nan")],
            "wins_promptmr": 0,
            "win_pct_promptmr": float("nan"),
            "wilcoxon_p_raw": 1.0,
            "cohen_d": 0.0,
        }
    diff = p - r
    lo, hi = _bootstrap_ci(diff, n_boot=1000, seed=42)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohen_d = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    if direction > 0:
        wins = int(np.sum(diff > 1e-12))
    elif direction < 0:
        wins = int(np.sum(diff < -1e-12))
    else:
        wins = int(np.sum(np.abs(p) < np.abs(r)))
    try:
        pval = (
            float(wilcoxon(diff, alternative="two-sided").pvalue)
            if n >= 5 and np.any(np.abs(diff) > 1e-12)
            else 1.0
        )
    except Exception:
        pval = 1.0
    return {
        "n": n,
        "promptmr_mean": float(p.mean()),
        "ref_mean": float(r.mean()),
        "delta_mean": float(diff.mean()),
        "delta_ci95": [lo, hi],
        "wins_promptmr": wins,
        "win_pct_promptmr": round(100.0 * wins / max(n, 1), 1),
        "wilcoxon_p_raw": pval,
        "cohen_d": cohen_d,
    }


def _build_retro_summary(
    retro_records: list[dict],
    p2_raw: dict,
    p3_raw: dict,
) -> dict:
    p2_records = _load_records(p2_raw)
    p3_records = _load_records(p3_raw)
    p2_by_file = {r["file"]: r for r in p2_records}
    p3_by_file = {r["file"]: r for r in p3_records}
    retro_by_file = {r["file"]: r for r in retro_records}

    ordered_files = [r["file"] for r in p2_records if r["file"] in retro_by_file]
    ordered_files += [r["file"] for r in retro_records if r["file"] not in p2_by_file]

    cohorts_files = {
        "overall": ordered_files,
        "low_field_0p55T": [
            fn for fn in ordered_files
            if (
                (fn in p2_by_file and p2_by_file[fn].get("field_group") == "0.55T")
                or (fn in retro_by_file and retro_by_file[fn].get("field_group") == "0.55T")
            )
        ],
        "high_field_1p5T_3T": [
            fn for fn in ordered_files
            if (
                (fn in p2_by_file and p2_by_file[fn].get("field_group") in ("1.5T", "3.0T"))
                or (fn in retro_by_file and retro_by_file[fn].get("field_group") in ("1.5T", "3.0T"))
            )
        ],
    }

    def _locked_rss(p2rec: dict | None, rkey: str, method: str, metric: str) -> float:
        if p2rec is None:
            return float("nan")
        try:
            return float(p2rec["runs"][rkey]["methods"][method][metric])
        except Exception:
            return float("nan")

    def _locked_down(p3rec: dict | None, rkey: str, method: str, metric: str) -> float:
        if p3rec is None:
            return float("nan")
        try:
            return float(p3rec["runs"][rkey]["methods"][method][metric])
        except Exception:
            return float("nan")

    summary: dict[str, Any] = {
        "n_completed_retro": len(ordered_files),
        "n_expected": len(p2_records),
        "cohorts": {},
        "regimes": REGIMES,
    }
    refs = ["llr_gd_vamp", "llr_gd_fista"]

    for cname, files in cohorts_files.items():
        if not files:
            continue
        summary["cohorts"][cname] = {"n": len(files), "regimes": {}}
        for rkey in REGIMES:
            recs = [
                retro_by_file[fn] for fn in files
                if fn in retro_by_file and rkey in retro_by_file[fn].get("runs", {})
            ]
            if not recs:
                continue
            p2_sub = [p2_by_file.get(fn) for fn in files]
            p3_sub = [p3_by_file.get(fn) for fn in files]
            n = len(recs)

            rss_methods = {}
            for mname in ("promptmr_plus", "llr_gd_fista", "llr_gd_vamp"):
                vals = {}
                for metric in (
                    "psnr_roi", "psnr_full", "ssim_roi", "xt_ssim",
                    "nrmse_roi", "hfen_roi", "scale_ratio", "seconds",
                ):
                    if mname == "promptmr_plus":
                        arr = np.array(
                            [
                                float(r["runs"][rkey]["methods"]["promptmr_plus"].get(metric, float("nan")))
                                for r in recs
                            ],
                            dtype=np.float64,
                        )
                    elif metric in ("seconds",):
                        arr = np.array(
                            [_locked_rss(p2, rkey, mname, metric) for p2 in p2_sub],
                            dtype=np.float64,
                        )
                    elif metric == "scale_ratio":
                        arr = np.array([float("nan")] * len(files), dtype=np.float64)
                    else:
                        arr = np.array(
                            [_locked_rss(p2, rkey, mname, metric) for p2 in p2_sub],
                            dtype=np.float64,
                        )
                    ok = np.isfinite(arr)
                    vals[metric] = {
                        "mean": float(np.nanmean(arr)) if ok.any() else float("nan"),
                        "std": float(np.nanstd(arr, ddof=1)) if ok.sum() > 1 else 0.0,
                        "median": float(np.nanmedian(arr)) if ok.any() else float("nan"),
                        "p05": float(np.nanpercentile(arr, 5.0)) if ok.any() else float("nan"),
                    }
                if mname == "promptmr_plus":
                    ps = np.array(
                        [float(r["runs"][rkey]["methods"]["promptmr_plus"]["psnr_roi"]) for r in recs],
                        dtype=np.float64,
                    )
                    lo, hi = _bootstrap_ci(ps, n_boot=1000, seed=42)
                    vals["psnr_ci95"] = [lo, hi]
                rss_methods[mname] = vals

            down_methods = {}
            if rkey in VISTA_REGIMES:
                for mname in ("promptmr_plus", "llr_gd_fista", "llr_gd_vamp"):
                    vals = {}
                    for metric in (
                        "mean_dice_edes", "lv_dice_edes", "myo_dice_edes", "rv_dice_edes",
                        "lv_myo_hd95_mm", "abs_lv_fac_err_auto_pp", "abs_lv_fac_err_oracle_pp",
                        "anat_myo_psnr_db", "anat_heart_psnr_db",
                    ):
                        if mname == "promptmr_plus":
                            arr = np.array(
                                [
                                    float(
                                        r["runs"][rkey]["methods"]["promptmr_plus"].get(
                                            metric, float("nan")
                                        )
                                    )
                                    for r in recs
                                ],
                                dtype=np.float64,
                            )
                        else:
                            arr = np.array(
                                [_locked_down(p3, rkey, mname, metric) for p3 in p3_sub],
                                dtype=np.float64,
                            )
                        ok = np.isfinite(arr)
                        vals[metric] = {
                            "mean": float(np.nanmean(arr)) if ok.any() else float("nan"),
                            "std": float(np.nanstd(arr, ddof=1)) if ok.sum() > 1 else 0.0,
                            "median": float(np.nanmedian(arr)) if ok.any() else float("nan"),
                            "p05": float(np.nanpercentile(arr, 5.0)) if ok.any() else float("nan"),
                        }
                        if rkey == "R12x_vista" and metric == "mean_dice_edes":
                            names_for_arr = (
                                [r["file"] for r in recs] if mname == "promptmr_plus" else files
                            )
                            keep = np.array(
                                [fn_i != "fs_0016_3T.h5" for fn_i in names_for_arr],
                                dtype=bool,
                            )
                            if len(keep) != len(arr):
                                raise ValueError(
                                    f"leave_one_out length mismatch for {mname}: {len(keep)} vs {len(arr)}"
                                )
                            arr_ex = arr[keep]
                            ok_ex = np.isfinite(arr_ex)
                            vals[metric]["leave_one_out_no_fs0016"] = (
                                float(np.nanmean(arr_ex)) if ok_ex.any() else float("nan")
                            )
                    down_methods[mname] = vals

            pairwise = {}
            metric_sets: list[tuple[dict[str, float], bool]] = [(RSS_METRIC_DIRECTIONS, False)]
            if rkey in VISTA_REGIMES:
                metric_sets.append((DOWNSTREAM_METRIC_DIRECTIONS, True))
            for metric_map, is_down in metric_sets:
                for metric, direction in metric_map.items():
                    pmr_arr = np.array(
                        [
                            float(r["runs"][rkey]["methods"]["promptmr_plus"].get(metric, float("nan")))
                            for r in recs
                        ],
                        dtype=np.float64,
                    )
                    if is_down:
                        raw_p = []
                        stats_list = []
                        for ref in refs:
                            ref_arr = np.array(
                                [_locked_down(p3, rkey, ref, metric) for p3 in p3_sub],
                                dtype=np.float64,
                            )
                            st = _paired_stats(pmr_arr, ref_arr, direction)
                            raw_p.append(st["wilcoxon_p_raw"])
                            stats_list.append((ref, st))
                        adj = holm_bonferroni(raw_p)
                        pairwise.setdefault(metric, {})
                        for (ref, st), p_adj in zip(stats_list, adj):
                            st["wilcoxon_p_holm"] = float(p_adj)
                            pairwise[metric][ref] = st
                    else:
                        raw_p = []
                        stats_list = []
                        for ref in refs:
                            ref_arr = np.array(
                                [_locked_rss(p2, rkey, ref, metric) for p2 in p2_sub],
                                dtype=np.float64,
                            )
                            st = _paired_stats(pmr_arr, ref_arr, direction)
                            raw_p.append(st["wilcoxon_p_raw"])
                            stats_list.append((ref, st))
                        adj = holm_bonferroni(raw_p)
                        pairwise.setdefault(metric, {})
                        for (ref, st), p_adj in zip(stats_list, adj):
                            st["wilcoxon_p_holm"] = float(p_adj)
                            pairwise[metric][ref] = st

            summary["cohorts"][cname]["regimes"][rkey] = {
                "n": n,
                "rss_methods": rss_methods,
                "downstream_methods": down_methods,
                "pairwise": pairwise,
            }
    return summary


def _write_phase3d_report(
    out_dir: str,
    retro_summary: dict | None,
    prospective_summary: dict | None,
) -> str:
    md: list[str] = ["# Phase 3D: Official PromptMR+ Zero-Shot Showdown + Real Prospective OCMR", ""]
    if retro_summary is not None:
        md.extend([
            "## Part A: Zero-Shot PromptMR+ (`hellopipu/PromptMR-plus`, CMRxRecon24 #1) vs Locked Phase 2 / 3A",
            "",
            f"- Completed scans: `{retro_summary.get('n_completed_retro', 0)}/{retro_summary.get('n_expected', 36)}` on the exact locked `fov=noa` SAX OCMR cohort.",
            "- Exact Phase 2 mask / pre-whitening / metrics and Phase 3A frozen `nnU-Net 2D` downstream evaluator.",
            "- Paired statistics: two-sided Wilcoxon + Holm–Bonferroni across the two comparators, 1,000× bootstrap 95% CIs, win counts, Cohen's d.",
            "",
        ])
        for cname, cdata in retro_summary.get("cohorts", {}).items():
            md.append(f"### Cohort `{cname}` (`n = {cdata.get('n', 0)}`)")
            md.append("")
            for rkey, rdata in cdata.get("regimes", {}).items():
                md.append(f"#### Regime `{rkey}` (`n = {rdata.get('n', 0)}`)")
                md.append("")
                md.append("| Method | Heart ROI PSNR (dB) | Full PSNR | SSIM | x-t SSIM | NRMSE | HFEN | Scale ratio | Time (s) |")
                md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
                for mname, mv in rdata.get("rss_methods", {}).items():
                    ps = mv.get("psnr_roi", {})
                    ps_s = f"{ps.get('mean', float('nan')):.2f}"
                    if "psnr_ci95" in mv:
                        ci = mv["psnr_ci95"]
                        ps_s += f" [{ci[0]:.2f}, {ci[1]:.2f}]"
                    md.append(
                        f"| `{mname}` | {ps_s} | {mv['psnr_full']['mean']:.2f} | {mv['ssim_roi']['mean']:.3f} | "
                        f"{mv['xt_ssim']['mean']:.3f} | {mv['nrmse_roi']['mean']:.4f} | "
                        f"{mv['hfen_roi']['mean']:.3f} | {mv['scale_ratio']['mean']:.3f} | {mv['seconds']['mean']:.2f} |"
                    )
                md.append("")
                md.append("Paired RSS comparison (`delta = PromptMR+ - Ref`):")
                md.append("")
                md.append("| Metric | Comparator | PromptMR+ | Ref | Δ [95% CI] | Wins PromptMR+ | p raw | p Holm | Cohen d |")
                md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
                for metric, ref_map in rdata.get("pairwise", {}).items():
                    if metric not in RSS_METRIC_DIRECTIONS:
                        continue
                    for ref, st in ref_map.items():
                        ci = st["delta_ci95"]
                        md.append(
                            f"| `{metric}` | `{ref}` | {st['promptmr_mean']:.3f} | {st['ref_mean']:.3f} | "
                            f"{st['delta_mean']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                            f"{st['wins_promptmr']}/{st['n']} | {st['wilcoxon_p_raw']:.2e} | "
                            f"{st['wilcoxon_p_holm']:.2e} | {st['cohen_d']:+.2f} |"
                        )
                md.append("")
                if rdata.get("downstream_methods"):
                    md.append("Downstream frozen `nnU-Net 2D` clinical bridge (relative to `nnU-Net(Fully-Sampled)`):")
                    md.append("")
                    md.append("| Method | ED/ES Dice | LV/MYO Dice | HD95 LV+MYO (mm) | |ΔLV FAC| Auto (pp) | |ΔLV FAC| Oracle (pp) | Anat MYO PSNR (dB) |")
                    md.append("|---|---:|---:|---:|---:|---:|---:|")
                    for mname, mv in rdata["downstream_methods"].items():
                        d_all = mv["mean_dice_edes"]["mean"]
                        md.append(
                            f"| `{mname}` | {d_all:.4f} | {mv['lv_dice_edes']['mean']:.3f}/{mv['myo_dice_edes']['mean']:.3f} | "
                            f"{mv['lv_myo_hd95_mm']['mean']:.2f} | {mv['abs_lv_fac_err_auto_pp']['mean']:.2f} | "
                            f"{mv['abs_lv_fac_err_oracle_pp']['mean']:.2f} | {mv['anat_myo_psnr_db']['mean']:.2f} |"
                        )
                    md.append("")
                    md.append("Paired downstream comparison (`delta = PromptMR+ - Ref`):")
                    md.append("")
                    md.append("| Metric | Comparator | PromptMR+ | Ref | Δ [95% CI] | Wins PromptMR+ | p raw | p Holm | Cohen d |")
                    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
                    for metric in DOWNSTREAM_METRIC_DIRECTIONS:
                        ref_map = rdata.get("pairwise", {}).get(metric, {})
                        for ref, st in ref_map.items():
                            ci = st["delta_ci95"]
                            md.append(
                                f"| `{metric}` | `{ref}` | {st['promptmr_mean']:.3f} | {st['ref_mean']:.3f} | "
                                f"{st['delta_mean']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                                f"{st['wins_promptmr']}/{st['n']} | {st['wilcoxon_p_raw']:.2e} | "
                                f"{st['wilcoxon_p_holm']:.2e} | {st['cohen_d']:+.2f} |"
                            )
                    md.append("")
            md.append("")
        md.append(
            "Figure: `fig_phase3d_promptmr_vs_ours_R8x.png` (300 DPI, locked median 0.55T/1.5T/3.0T scans at R=8x VISTA: "
            "GT, PromptMR+ (CMRxRecon24 #1), LLR-GD-FISTA, LLR-GD-VAMP; Heart ROI magnitude, 5× |Error|, x-t profile)."
        )
        md.append("")

    if prospective_summary is not None:
        md.extend([
            "## Part B: Real Prospectively Undersampled OCMR (`us_*` SAX `noa`)",
            "",
            f"- Processed prospective scans: `n = {prospective_summary.get('n_scans', 0)}`; skipped: `{len(prospective_summary.get('skipped', []))}`.",
            "- Scanner-acquired mask extracted directly from whitened k-space; only `r_eff >= 1.5` and `T >= 10` included.",
            "- Five reconstructors with frozen `nnU-Net 2D` label-free metrics (`dc_residual = NaN` for data-driven PromptMR+).",
            "",
            "| Method | fg_entropy ↓ | R_MYO ↓ | R_LV ↓ | LV FAC Auto (%) | MYO area (cm²) | Empty LV frac ↓ | Tenengrad Heart | DC residual | Recon time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mname, mv in prospective_summary.get("aggregate", {}).items():
            def _m(k: str) -> float:
                return float(mv.get(k, {}).get("mean", float("nan")))
            md.append(
                f"| `{mname}` | {_m('fg_entropy'):.3f} | {_m('r_myo'):.3f} | {_m('r_lv'):.3f} | "
                f"{_m('lv_fac_auto_pct'):.1f} | {_m('myo_area_cm2'):.2f} | "
                f"{_m('empty_lv_frac'):.3f} | "
                f"{_m('tenengrad_heart'):.4f} | {_m('dc_residual'):.3f} | {_m('recon_seconds'):.2f} |"
            )
        md.append("")
        md.append(
            "Figure: `fig_phase3d_prospective_us_ocmr.png` (300 DPI, representative 15avan/15sola/30pris scans: "
            "ED frame + `nnU-Net` contours and x-t M-mode profiles across the 5 methods)."
        )
        md.append("")

    report_path = os.path.join(out_dir, "PHASE3D_PROMPTMR_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return report_path


def _generate_retro_figure(
    out_dir: str,
    ocmr_cache: str,
    device: str | torch.device,
    promptmr_model: torch.nn.Module,
    seed: int,
    patch_size: int,
) -> None:
    dev = torch.device(device)
    fig_rows = []
    for fn in MEDIAN_PLOT_FILES:
        fpath = ensure_ocmr_file(fn, ocmr_cache)
        sl = load_ocmr_h5(fpath)
        sp_yx = tuple(float(v) for v in sl.meta["spacing_yx_mm"])
        C, H, W, T = sl.kspace.shape
        mask, r_eff = make_vista_kt_mask(H, W, T, accel=8.0, pe_axis=0)
        k_under, smaps, _, imgs_gt, roi_box, v_noise = prepare_case_whitened(
            sl.kspace, sl.noise_samples, mask, device=str(dev)
        )
        gt_rss = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0)).astype(np.float64)

        res_pmr = reconstruct_2dt_promptmr_plus(
            promptmr_model, k_under, mask, device=dev, compute_sens_per_coil=True
        )
        rss_pmr = res_pmr["rss_reconstructed"].astype(np.float64)
        met_pmr = _compute_metrics_rss_from_rss(rss_pmr, gt_rss, roi_box)

        res_fista = llr_gd_fista_recon(
            k_under, mask, smaps,
            noise_var=v_noise, patch_size=patch_size, max_iter=30, use_g_map=False,
            device=dev, seed=seed,
        )
        rss_fista = np.sqrt(
            np.sum(np.abs(smaps[..., None] * res_fista["reconstructed"][None, ...]) ** 2, axis=0)
        ).astype(np.float64)
        met_fista = _compute_metrics_rss_from_rss(rss_fista, gt_rss, roi_box)

        res_vamp = llr_gd_vamp_recon(
            k_under, mask, smaps,
            noise_var=v_noise, patch_size=patch_size, max_iter=16,
            cg_iters=6, n_hutch_probes=2, use_g_map=True, device=dev, seed=seed,
        )
        rss_vamp = np.sqrt(
            np.sum(np.abs(smaps[..., None] * res_vamp["reconstructed"][None, ...]) ** 2, axis=0)
        ).astype(np.float64)
        met_vamp = _compute_metrics_rss_from_rss(rss_vamp, gt_rss, roi_box)

        fig_rows.append({
            "file": fn,
            "field_T": float(sl.meta["field_T"]),
            "scanner": sl.meta["scanner"],
            "r_eff": float(r_eff),
            "spacing_yx_mm": sp_yx,
            "gt_rss": gt_rss,
            "roi_box": roi_box,
            "methods": {
                "promptmr_plus": (rss_pmr, met_pmr),
                "llr_gd_fista": (rss_fista, met_fista),
                "llr_gd_vamp": (rss_vamp, met_vamp),
            },
        })
        del sl, k_under, smaps, imgs_gt, res_pmr, res_fista, res_vamp
        gc.collect()
        _empty_cache_if_cuda(dev)

    fig_rows.sort(key=lambda r: r["field_T"])
    method_order = ["promptmr_plus", "llr_gd_fista", "llr_gd_vamp"]
    nrows = len(fig_rows)
    ncols = 1 + len(method_order)
    fig, axes = plt.subplots(3 * nrows, ncols, figsize=(2.7 * ncols, 7.4 * nrows), dpi=300)
    if nrows == 1:
        axes = axes.reshape(3, ncols)

    pretty = {
        "promptmr_plus": "PromptMR+ (CMRxRecon24 #1)",
        "llr_gd_fista": "LLR-GD-FISTA",
        "llr_gd_vamp": "LLR-GD-VAMP",
    }
    for r_i, row in enumerate(fig_rows):
        r0, r1, c0, c1, cy, _ = row["roi_box"]
        gt_rss = row["gt_rss"]
        T = gt_rss.shape[2]
        t_mid = T // 2
        peak = max(float(np.percentile(gt_rss, 99.5)), 1e-8)
        gt_n = np.clip(gt_rss / peak, 0.0, 1.0)
        base = 3 * r_i
        ax_mag = axes[base, 0]
        ax_err = axes[base + 1, 0]
        ax_xt = axes[base + 2, 0]
        ax_mag.imshow(gt_n[r0:r1, c0:c1, t_mid], cmap="gray", vmin=0, vmax=1)
        ax_mag.axhline(cy - r0, color="cyan", ls="--", lw=0.7, alpha=0.8)
        ax_mag.set_title(
            f"Fully-Sampled GT (RSS)\n{row['file']} ({row['field_T']:.2f}T)",
            fontsize=8.0, fontweight="bold",
        )
        ax_err.axis("off")
        ax_xt.imshow(gt_n[cy, c0:c1, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax_xt.set_title("GT x-t Profile", fontsize=7.5)
        for j, mname in enumerate(method_order, 1):
            rss, met = row["methods"][mname]
            rc_n = np.clip(rss / peak, 0.0, 1.0)
            err = np.abs(rc_n[:, :, t_mid] - gt_n[:, :, t_mid]) * 5.0
            ax_m = axes[base, j]
            ax_e = axes[base + 1, j]
            ax_x = axes[base + 2, j]
            ax_m.imshow(rc_n[r0:r1, c0:c1, t_mid], cmap="gray", vmin=0, vmax=1)
            ax_m.set_title(
                f"{pretty[mname]}\n{met['psnr_roi']:.2f} dB | SSIM {met['ssim_roi']:.3f}",
                fontsize=7.8, fontweight=("bold" if mname != "promptmr_plus" else "normal"),
            )
            ax_e.imshow(err[r0:r1, c0:c1], cmap="inferno", vmin=0, vmax=0.5)
            ax_e.set_title(f"5x |Error| (HFEN {met['hfen_roi']:.3f})", fontsize=7.2)
            ax_x.imshow(rc_n[cy, c0:c1, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax_x.set_title(f"x-t SSIM {met['xt_ssim']:.3f}", fontsize=7.2)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Phase 3D: Zero-Shot PromptMR+ (CMRxRecon 2024 #1) vs LLR-GD-FISTA / LLR-GD-VAMP — R=8x VISTA, Locked Median Scans",
        fontsize=11, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_png = os.path.join(out_dir, "fig_phase3d_promptmr_vs_ours_R8x.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_png}", flush=True)


def _generate_failure_fs0016_figure(
    out_dir: str,
    ocmr_cache: str,
    device: str | torch.device,
    promptmr_model: torch.nn.Module,
    nnunet_model: torch.nn.Module,
    seed: int,
    patch_size: int,
) -> None:
    dev = torch.device(device)
    fn = "fs_0016_3T.h5"
    fpath = ensure_ocmr_file(fn, ocmr_cache)
    sl = load_ocmr_h5(fpath)
    sp_yx = tuple(float(v) for v in sl.meta["spacing_yx_mm"])
    C, H, W, T = sl.kspace.shape
    mask, r_eff = make_vista_kt_mask(H, W, T, accel=12.0, pe_axis=0)
    k_under, smaps, _, imgs_gt, roi_box, v_noise = prepare_case_whitened(
        sl.kspace, sl.noise_samples, mask, device=str(dev)
    )
    gt_rss_f64 = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0)).astype(np.float64)
    gt_rss = gt_rss_f64.astype(np.float32)
    gt_seg = predict_slice_2dt_nnunet(nnunet_model, gt_rss, spacing_yx_mm=sp_yx, device=dev)
    gt_pred = gt_seg["pred"]
    gt_probs = gt_seg["probs"]
    gt_ref = _extract_gt_reference(gt_pred, gt_probs, sp_yx)
    ed = int(gt_ref["ed_frame"])

    methods: dict[str, tuple[np.ndarray, dict, np.ndarray]] = {}
    res_pmr = reconstruct_2dt_promptmr_plus(
        promptmr_model, k_under, mask, device=dev, compute_sens_per_coil=True
    )
    rss_pmr = np.asarray(res_pmr["rss_reconstructed"], dtype=np.float64)
    met_pmr = _compute_metrics_rss_from_rss(rss_pmr, gt_rss_f64, roi_box)
    seg_pmr = predict_slice_2dt_nnunet(nnunet_model, rss_pmr.astype(np.float32), spacing_yx_mm=sp_yx, device=dev)
    methods["promptmr_plus"] = (rss_pmr, met_pmr, seg_pmr["pred"])

    res_fista = llr_gd_fista_recon(
        k_under, mask, smaps,
        noise_var=v_noise, patch_size=patch_size, max_iter=30, use_g_map=False,
        device=dev, seed=seed,
    )
    rss_fista = np.sqrt(
        np.sum(np.abs(smaps[..., None] * res_fista["reconstructed"][None, ...]) ** 2, axis=0)
    ).astype(np.float64)
    met_fista = _compute_metrics_rss_from_rss(rss_fista, gt_rss_f64, roi_box)
    seg_fista = predict_slice_2dt_nnunet(nnunet_model, rss_fista.astype(np.float32), spacing_yx_mm=sp_yx, device=dev)
    methods["llr_gd_fista"] = (rss_fista, met_fista, seg_fista["pred"])

    res_vamp = llr_gd_vamp_recon(
        k_under, mask, smaps,
        noise_var=v_noise, patch_size=patch_size, max_iter=16,
        cg_iters=6, n_hutch_probes=2, use_g_map=True, device=dev, seed=seed,
    )
    rss_vamp = np.sqrt(
        np.sum(np.abs(smaps[..., None] * res_vamp["reconstructed"][None, ...]) ** 2, axis=0)
    ).astype(np.float64)
    met_vamp = _compute_metrics_rss_from_rss(rss_vamp, gt_rss_f64, roi_box)
    seg_vamp = predict_slice_2dt_nnunet(nnunet_model, rss_vamp.astype(np.float32), spacing_yx_mm=sp_yx, device=dev)
    methods["llr_gd_vamp"] = (rss_vamp, met_vamp, seg_vamp["pred"])

    r0, r1, c0, c1, cy, _ = roi_box
    peak = max(float(np.percentile(gt_rss_f64, 99.5)), 1e-8)
    gt_n = np.clip(gt_rss_f64 / peak, 0.0, 1.0)
    pretty = {
        "promptmr_plus": "PromptMR+ v2",
        "llr_gd_fista": "LLR-GD-FISTA",
        "llr_gd_vamp": "LLR-GD-VAMP",
    }
    order = ["promptmr_plus", "llr_gd_fista", "llr_gd_vamp"]
    fig, axes = plt.subplots(3, 4, figsize=(11.2, 8.0), dpi=300)
    axes[0, 0].imshow(gt_n[r0:r1, c0:c1, ed], cmap="gray", vmin=0, vmax=1)
    for cls_id, color in [(1, "#00BFFF"), (2, "#00FF7F"), (3, "#FF4500")]:
        m_crop = (gt_pred[r0:r1, c0:c1, ed] == cls_id).astype(float)
        if m_crop.any():
            axes[0, 0].contour(m_crop, levels=[0.5], colors=[color], linewidths=1.0)
    axes[0, 0].set_title(f"Fully-Sampled GT (RSS)\n{fn} 3.0T R12x", fontsize=8, fontweight="bold")
    axes[1, 0].axis("off")
    axes[2, 0].imshow(gt_n[cy, c0:c1, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
    axes[2, 0].set_title("GT x-t Profile", fontsize=7.5)
    for j, mname in enumerate(order, 1):
        rss, met, pred_m = methods[mname]
        rc_n = np.clip(rss / peak, 0.0, 1.0)
        err = np.abs(rc_n[:, :, ed] - gt_n[:, :, ed]) * 5.0
        axes[0, j].imshow(rc_n[r0:r1, c0:c1, ed], cmap="gray", vmin=0, vmax=1)
        for cls_id, color in [(1, "#00BFFF"), (2, "#00FF7F"), (3, "#FF4500")]:
            m_crop = (pred_m[r0:r1, c0:c1, ed] == cls_id).astype(float)
            if m_crop.any():
                axes[0, j].contour(m_crop, levels=[0.5], colors=[color], linewidths=1.0)
        axes[0, j].set_title(
            f"{pretty[mname]}\n{met['psnr_roi']:.2f} dB | SSIM {met['ssim_roi']:.3f}",
            fontsize=8,
            fontweight="bold" if mname == "llr_gd_vamp" else "normal",
        )
        axes[1, j].imshow(err[r0:r1, c0:c1], cmap="inferno", vmin=0, vmax=0.5)
        axes[1, j].set_title(f"5x |Error| (HFEN {met['hfen_roi']:.3f})", fontsize=7.5)
        axes[2, j].imshow(rc_n[cy, c0:c1, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
        axes[2, j].set_title(f"x-t SSIM {met['xt_ssim']:.3f}", fontsize=7.5)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Phase 3D Failure Diagnostic: {fn} at R=12x VISTA (ED frame + nnU-Net contours, 5x |Error|, x-t)",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_png = os.path.join(out_dir, "fig_phase3d_failure_fs0016_R12x.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved failure diagnostic figure -> {out_png}", flush=True)
    del sl, k_under, smaps, imgs_gt, res_pmr, res_fista, res_vamp, gt_seg, seg_pmr, seg_fista, seg_vamp
    gc.collect()
    _empty_cache_if_cuda(dev)


def run_retro_part(
    a: argparse.Namespace,
    dev: torch.device,
    promptmr_model: torch.nn.Module,
    nnunet_model: torch.nn.Module,
) -> list[dict]:
    raw_p2 = json.load(open(a.retro_raw_json, encoding="utf-8"))
    raw_p3 = json.load(open(a.downstream_raw_json, encoding="utf-8"))
    p2_records = _load_records(raw_p2)
    p3_by_file = {r["file"]: r for r in _load_records(raw_p3)}

    all_items = []
    for idx, r in enumerate(p2_records, 1):
        p3r = p3_by_file.get(r["file"], {})
        all_items.append({
            "index": idx,
            "file": r["file"],
            "scanner": r.get("scanner", ""),
            "field_group": r.get("field_group", ""),
            "field_T": r.get("field_T", float("nan")),
            "in_dist_scanner": r.get("in_dist_scanner", False),
            "spacing_yx_mm": p3r.get("spacing_yx_mm"),
        })
    if a.smoke:
        all_items = all_items[:1]

    ckpt_path = os.path.join(a.out_dir, "phase3d_retro_raw.json")
    completed_by_file: dict[str, dict] = {}
    if os.path.isfile(ckpt_path):
        try:
            prev = json.load(open(ckpt_path, encoding="utf-8"))
            if prev.get("promptmr_model_version") != "promptmr_v2":
                print(
                    "[Retro] Ignoring checkpoint without promptmr_model_version=promptmr_v2; starting fresh.",
                    flush=True,
                )
            else:
                for r in prev.get("records", []):
                    if all(
                        rk in r.get("runs", {}) and "promptmr_plus" in r["runs"][rk].get("methods", {})
                        for rk in REGIMES
                    ):
                        completed_by_file[r["file"]] = r
                if completed_by_file:
                    print(f"[Retro] Resumed {len(completed_by_file)}/{len(all_items)} completed scans", flush=True)
        except Exception as exc:
            print(f"[Retro] Warning: could not resume checkpoint ({exc}); starting fresh.", flush=True)

    provenance = _collect_provenance(a.promptmr_cache, a.seed, dev)

    def _save_retro():
        ordered = [completed_by_file[it["file"]] for it in all_items if it["file"] in completed_by_file]
        payload = {
            "cohort_source": a.retro_raw_json,
            "regimes": REGIMES,
            "methods": ["promptmr_plus"],
            "promptmr_model_version": "promptmr_v2",
            "provenance": provenance,
            "n_completed": len(ordered),
            "n_total": len(all_items),
            "records": ordered,
        }
        _atomic_write_json(ckpt_path, payload)

    t_all = time.time()
    for pos, item in enumerate(all_items, 1):
        fn = item["file"]
        if fn in completed_by_file:
            continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fpath = ensure_ocmr_file(fn, a.ocmr_cache)
        sl = load_ocmr_h5(fpath)
        sp_yx = tuple(float(v) for v in sl.meta["spacing_yx_mm"])
        C, H, W, T = sl.kspace.shape
        print(
            f"[Retro {pos}/{len(all_items)}] {fn} | {sl.meta['scanner']} ({sl.meta['field_T']:.2f}T) "
            f"| shape={sl.meta['shape']} | R8?",
            flush=True,
        )

        k_full_w, _, _ = prewhiten_multicoil_kspace(sl.kspace, noise_samples=sl.noise_samples)
        imgs_gt_full = ifft2c_torch(torch.as_tensor(k_full_w, device=dev), dims=(-3, -2)).cpu().numpy()
        gt_rss = np.sqrt(np.sum(np.abs(imgs_gt_full) ** 2, axis=0) + 1e-12).astype(np.float32)

        t_seg0 = time.time()
        gt_seg = predict_slice_2dt_nnunet(nnunet_model, gt_rss, spacing_yx_mm=sp_yx, device=dev)
        gt_pred = gt_seg["pred"]
        gt_probs = gt_seg["probs"]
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

        for rkey in REGIMES:
            accel, mtype = REGIME_SPECS[rkey]
            if mtype == "vista":
                mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            else:
                mask, r_eff = make_vd_kt_mask(
                    H, W, T, accel=accel, seed=a.seed + int(item["index"]), pe_axis=0
                )
            k_under, smaps_est, _, imgs_gt, roi_box, _ = prepare_case_whitened(
                sl.kspace, sl.noise_samples, mask, device=str(dev)
            )
            gt_rss_r = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0) + 1e-12).astype(np.float32)
            gt_rss_f64 = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0)).astype(np.float64)

            res_pmr = reconstruct_2dt_promptmr_plus(
                promptmr_model, k_under, mask, device=dev, compute_sens_per_coil=True
            )
            rss_hat = res_pmr["rss_reconstructed"]
            metrics = _compute_metrics_rss_from_rss(rss_hat, gt_rss_f64, roi_box)
            metrics["seconds"] = float(res_pmr["seconds"])
            metrics["acs_ky"] = int(res_pmr["acs_ky"])

            if rkey in VISTA_REGIMES:
                ts0 = time.time()
                seg_out = predict_slice_2dt_nnunet(
                    nnunet_model, rss_hat, spacing_yx_mm=sp_yx, device=dev
                )
                seg_sec = time.time() - ts0
                down = _evaluate_downstream_method(
                    pred=seg_out["pred"],
                    probs=seg_out["probs"],
                    gt_pred=gt_pred,
                    gt_ref=gt_ref,
                    rss_hat=rss_hat,
                    rss_gt=gt_rss_r,
                    spacing_yx_mm=sp_yx,
                    dc_residual=float("nan"),
                    recon_seconds=float(res_pmr["seconds"]),
                    seg_seconds=float(seg_sec),
                )
                metrics.update(down)
                del seg_out

            rec["runs"][rkey] = {
                "r_eff": float(r_eff),
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()[:16],
                "methods": {"promptmr_plus": metrics},
            }
            print(
                f"  {rkey:10s} (R_eff={r_eff:4.2f}x): PMR+ PSNR={metrics['psnr_roi']:5.2f} dB | "
                f"SSIM={metrics['ssim_roi']:.3f} | HFEN={metrics['hfen_roi']:.3f} | "
                f"t={metrics['seconds']:.1f}s" + (
                    f" | Dice={metrics['mean_dice_edes']:.3f}"
                    if "mean_dice_edes" in metrics else ""
                ),
                flush=True,
            )
            del k_under, smaps_est, imgs_gt, gt_rss_r, gt_rss_f64, res_pmr, rss_hat
            _empty_cache_if_cuda(dev)

        rec["peak_vram_mb"] = (
            float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
            if dev.type == "cuda"
            else 0.0
        )
        completed_by_file[fn] = rec
        _save_retro()
        print(f"  checkpoint saved ({len(completed_by_file)}/{len(all_items)}) elapsed={(time.time()-t_all)/60:.1f}m", flush=True)
        del sl, k_full_w, imgs_gt_full, gt_rss, gt_pred, gt_probs
        gc.collect()
        _empty_cache_if_cuda(dev)

    ordered_records = [completed_by_file[it["file"]] for it in all_items if it["file"] in completed_by_file]
    summary = _build_retro_summary(ordered_records, raw_p2, raw_p3)
    _atomic_write_json(os.path.join(a.out_dir, "phase3d_retro_summary.json"), summary)
    print(f"[Retro] Saved summary -> {os.path.join(a.out_dir, 'phase3d_retro_summary.json')}", flush=True)

    if not a.smoke and len(ordered_records) > 0:
        _generate_retro_figure(
            a.out_dir, a.ocmr_cache, dev, promptmr_model, seed=a.seed, patch_size=a.patch_size
        )
        if any(r["file"] == "fs_0016_3T.h5" for r in p2_records):
            _generate_failure_fs0016_figure(
                a.out_dir,
                a.ocmr_cache,
                dev,
                promptmr_model,
                nnunet_model,
                seed=a.seed,
                patch_size=a.patch_size,
            )
    return ordered_records


def fetch_prospective_us_manifest(max_mb: float = 150.0) -> tuple[list[dict], list[dict]]:
    csv_txt = urllib.request.urlopen(OCMR_CSV_URL, timeout=20).read().decode("utf-8", errors="replace")
    rows = {
        r["file name"]: r
        for r in csv.DictReader(io.StringIO(csv_txt))
        if r.get("viw") == "sax"
        and r.get("fov") == "noa"
        and r.get("file name", "").startswith("us_")
    }
    sizes: dict[str, float] = {}
    token = None
    while True:
        url = "https://ocmr.s3.amazonaws.com/?list-type=2&prefix=data/us_&max-keys=500"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token)
        root = ET.fromstring(urllib.request.urlopen(url, timeout=20).read())
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for el in root.findall("s3:Contents", ns):
            k = el.find("s3:Key", ns).text.split("/")[-1]
            if k in rows:
                sizes[k] = int(el.find("s3:Size", ns).text) / 1e6
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break

    manifest = []
    for fn, r in sorted(rows.items()):
        mb = sizes.get(fn, 9999.0)
        if mb <= max_mb:
            manifest.append({
                "file": fn,
                "scanner": r.get("scn", "unknown"),
                "smp": r.get("smp", ""),
                "view": "sax",
                "fov": "noa",
                "size_mb": round(mb, 1),
            })
    selected = []
    for scn in PROSPECTIVE_SCANNERS:
        pool = [m for m in manifest if m["scanner"] == scn]
        pool.sort(key=lambda x: (x["size_mb"], x["file"]))
        selected.extend(pool[:4])
    return selected, manifest


def _build_prospective_summary(
    records: list[dict],
    skipped: list[dict],
    cohort: list[dict],
    cohort_manifest_n: int,
) -> dict:
    agg: dict[str, dict] = {}
    for mname in PROSPECTIVE_METHODS:
        agg[mname] = {}
        for metric in (
            "fg_entropy", "r_myo", "r_lv", "lv_fac_auto_pct",
            "myo_area_cm2", "empty_lv_frac", "tenengrad_heart", "dc_residual", "recon_seconds",
        ):
            arr = np.array(
                [
                    float(r["methods"][mname].get(metric, float("nan")))
                    for r in records
                    if mname in r.get("methods", {})
                ],
                dtype=np.float64,
            )
            ok = np.isfinite(arr)
            agg[mname][metric] = {
                "mean": float(np.nanmean(arr)) if ok.any() else float("nan"),
                "std": float(np.nanstd(arr, ddof=1)) if ok.sum() > 1 else 0.0,
                "median": float(np.nanmedian(arr)) if ok.any() else float("nan"),
                "n": int(ok.sum()),
            }
    return {
        "n_scans": len(records),
        "cohort": cohort,
        "manifest_pool_n": int(cohort_manifest_n),
        "skipped": skipped,
        "methods": PROSPECTIVE_METHODS,
        "aggregate": agg,
        "records": records,
    }


def _plot_prospective_figure(bundles: list[dict], out_path: str) -> None:
    bundles = sorted(
        bundles,
        key=lambda b: (
            PROSPECTIVE_SCANNERS.index(b["scanner"])
            if b["scanner"] in PROSPECTIVE_SCANNERS else 99
        ),
    )
    if not bundles:
        return
    n_scans = len(bundles)
    methods = [m for m in PROSPECTIVE_METHODS if all(m in b["methods"] for b in bundles)]
    if not methods:
        return
    ncols = len(methods)
    fig, axes = plt.subplots(2 * n_scans, ncols, figsize=(2.55 * ncols, 5.2 * n_scans), dpi=300)
    if n_scans == 1:
        axes = axes.reshape(2, ncols)
    for s_i, b in enumerate(bundles):
        sp = b["spacing_yx_mm"]
        aspect = float(sp[0]) / max(float(sp[1]), 1e-8)
        for c_i, mname in enumerate(methods):
            md = b["methods"][mname]
            ax_ed = axes[2 * s_i, c_i]
            ax_xt = axes[2 * s_i + 1, c_i]
            ax_ed.imshow(md["rss_ed"], cmap="gray", vmin=0, vmax=1, aspect=aspect)
            pred_crop = md["pred_ed"]
            for cls_id, color in [(1, "#00BFFF"), (2, "#00FF7F"), (3, "#FF4500")]:
                m_crop = (pred_crop == cls_id).astype(float)
                if m_crop.any():
                    ax_ed.contour(m_crop, levels=[0.5], colors=[color], linewidths=1.0)
            if s_i == 0:
                ax_ed.set_title(
                    PE_METHOD_LABELS.get(mname, mname),
                    fontsize=9.5,
                    fontweight=("bold" if mname != "promptmr_plus" else "normal"),
                )
            ax_ed.set_xticks([])
            ax_ed.set_yticks([])
            ax_xt.imshow(md["xt"], cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax_xt.set_title(
                f"x-t | FAC {md['metrics'].get('lv_fac_auto_pct', float('nan')):.1f}% "
                f"| Ten {md['metrics'].get('tenengrad_heart', float('nan')):.3f}",
                fontsize=6.8,
            )
            ax_xt.set_xticks([])
            ax_xt.set_yticks([])
        axes[2 * s_i, 0].set_ylabel(
            f"{b['file']}\n{b['scanner']} | R={b['r_eff']:.1f}x\nED + contours",
            fontsize=7.0,
        )
        axes[2 * s_i + 1, 0].set_ylabel(f"{b['file']} | x-t M-mode", fontsize=7.0)
    fig.suptitle(
        "Phase 3D: Real Prospectively Undersampled OCMR (`us_*` SAX `noa`) — ED Frame + nnU-Net Contours & x-t M-Mode Across 5 Methods",
        fontsize=10.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved prospective figure -> {out_path}", flush=True)


def run_prospective_part(
    a: argparse.Namespace,
    dev: torch.device,
    promptmr_model: torch.nn.Module,
    nnunet_model: torch.nn.Module,
) -> dict:
    selected, full_manifest = fetch_prospective_us_manifest(max_mb=150.0)
    if a.smoke:
        one_per = []
        for scn in PROSPECTIVE_SCANNERS:
            pool = [m for m in selected if m["scanner"] == scn]
            if pool:
                one_per.append(pool[0])
        selected = one_per
    print(
        f"[Prospective] Deterministic cohort: {len(selected)} scans selected from "
        f"{len(full_manifest)} candidates <= 150 MB",
        flush=True,
    )
    for m in selected:
        print(f"  {m['file']:18s} {m['scanner']:8s} {m['size_mb']:6.1f} MB", flush=True)

    ckpt_path = os.path.join(a.out_dir, "phase3d_prospective_raw.json")
    completed_by_file: dict[str, dict] = {}
    skipped_by_file: dict[str, dict] = {}
    if os.path.isfile(ckpt_path):
        try:
            prev = json.load(open(ckpt_path, encoding="utf-8"))
            if prev.get("promptmr_model_version") != "promptmr_v2":
                print(
                    "[Prospective] Ignoring checkpoint without promptmr_model_version=promptmr_v2; starting fresh.",
                    flush=True,
                )
            else:
                for r in prev.get("records", []):
                    if all(m in r.get("methods", {}) for m in PROSPECTIVE_METHODS):
                        completed_by_file[r["file"]] = r
                for r in prev.get("skipped", []):
                    skipped_by_file[r["file"]] = r
                if completed_by_file or skipped_by_file:
                    print(
                        f"[Prospective] Resumed {len(completed_by_file)} completed + "
                        f"{len(skipped_by_file)} skipped scans",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[Prospective] Warning: could not resume checkpoint ({exc}); starting fresh.", flush=True)

    provenance = _collect_provenance(a.promptmr_cache, a.seed, dev)

    def _save_prospective():
        ordered = [completed_by_file[it["file"]] for it in selected if it["file"] in completed_by_file]
        skipped = [skipped_by_file[it["file"]] for it in selected if it["file"] in skipped_by_file]
        payload = {
            "cohort_source": OCMR_CSV_URL,
            "s3_prefix": "data/us_",
            "methods": PROSPECTIVE_METHODS,
            "promptmr_model_version": "promptmr_v2",
            "provenance": provenance,
            "n_completed": len(ordered),
            "n_total": len(selected),
            "records": ordered,
            "skipped": skipped,
        }
        _atomic_write_json(ckpt_path, payload)

    visual_bundles: dict[str, dict] = {}
    t_all = time.time()
    for pos, item in enumerate(selected, 1):
        fn = item["file"]
        if fn in completed_by_file or fn in skipped_by_file:
            continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fpath = ensure_ocmr_file(fn, a.ocmr_cache)
        sl = load_ocmr_h5(fpath)
        C, Ky, Kx, T = sl.kspace.shape
        k_white, _, sigma_w = prewhiten_multicoil_kspace(
            sl.kspace, noise_samples=sl.noise_samples
        )
        mask = np.sum(np.abs(k_white) ** 2, axis=0) > 1e-24
        r_eff = 1.0 / max(float(mask.mean()), 1e-6)
        if r_eff < 1.5 or T < 10:
            skipped_by_file[fn] = {
                "file": fn,
                "scanner": item["scanner"],
                "r_eff": float(r_eff),
                "T": int(T),
                "reason": "r_eff<1.5 or T<10",
            }
            print(
                f"[Prospective {pos}/{len(selected)}] SKIP {fn} ({item['scanner']}) "
                f"r_eff={r_eff:.2f} T={T}",
                flush=True,
            )
            _save_prospective()
            del sl, k_white
            gc.collect()
            _empty_cache_if_cuda(dev)
            continue

        sp_yx = tuple(float(v) for v in sl.meta["spacing_yx_mm"])
        smaps = estimate_coil_maps_walsh(k_white, is_kspace=True, kernel_size=9, device=dev)
        k_under = np.where(mask[None, :, :, :], k_white, 0.0).astype(np.complex64)
        noise_var = float(sigma_w ** 2) if float(sigma_w) > 0 else 1.0
        want_visual = item["scanner"] in PROSPECTIVE_SCANNERS and item["scanner"] not in visual_bundles
        plot_rss: dict[str, np.ndarray] = {}
        plot_pred: dict[str, np.ndarray] = {}

        print(
            f"[Prospective {pos}/{len(selected)}] {fn} | {item['scanner']} | "
            f"shape={sl.meta['shape']} | T={T} | R_eff={r_eff:.2f}x",
            flush=True,
        )
        methods_out: dict[str, dict] = {}
        scan_rss: dict[str, np.ndarray] = {}
        scan_pred: dict[str, np.ndarray] = {}
        for mname in PROSPECTIVE_METHODS:
            res = None
            if mname == "zero_filled":
                t0 = time.time()
                x_hat = zf_multicoil_recon(
                    k_under, mask, smaps, density_comp=True, device=dev
                )
                rss = _rss_from_xhat(x_hat, smaps)
                sec = time.time() - t0
                dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps, dev)
            elif mname == "sure_llr_fista":
                res = sure_llr_fista_recon(
                    k_under, mask, smaps,
                    noise_var=noise_var, patch_size=a.patch_size, max_iter=30,
                    use_g_map=False, device=dev, seed=a.seed,
                )
                x_hat = res["reconstructed"]
                rss = _rss_from_xhat(x_hat, smaps)
                sec = float(res["seconds"])
                dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps, dev)
            elif mname == "promptmr_plus":
                res = reconstruct_2dt_promptmr_plus(
                    promptmr_model, k_under, mask, device=dev, compute_sens_per_coil=True,
                    periodic=False,
                )
                x_hat = None
                rss = res["rss_reconstructed"]
                sec = float(res["seconds"])
                dc_res = float("nan")
            elif mname == "llr_gd_fista":
                res = llr_gd_fista_recon(
                    k_under, mask, smaps,
                    noise_var=noise_var, patch_size=a.patch_size, max_iter=30,
                    use_g_map=True, device=dev, seed=a.seed,
                )
                x_hat = res["reconstructed"]
                rss = _rss_from_xhat(x_hat, smaps)
                sec = float(res["seconds"])
                dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps, dev)
            else:
                res = llr_gd_vamp_recon(
                    k_under, mask, smaps,
                    noise_var=noise_var, patch_size=a.patch_size, max_iter=16,
                    use_g_map=True, device=dev, seed=a.seed,
                )
                x_hat = res["reconstructed"]
                rss = _rss_from_xhat(x_hat, smaps)
                sec = float(res["seconds"])
                dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps, dev)

            seg_out = predict_slice_2dt_nnunet(
                nnunet_model, rss, spacing_yx_mm=sp_yx, device=dev
            )
            mets = _prospective_label_free_metrics(seg_out["pred"], seg_out["probs"], sp_yx)
            mets["dc_residual"] = float(dc_res)
            mets["recon_seconds"] = float(sec)
            if mname == "promptmr_plus":
                mets["acs_ky"] = int(res["acs_ky"])
            methods_out[mname] = mets
            scan_rss[mname] = np.asarray(rss, dtype=np.float32).copy()
            scan_pred[mname] = np.asarray(seg_out["pred"], dtype=np.uint8).copy()
            if want_visual:
                plot_rss[mname] = np.asarray(rss, dtype=np.float32).copy()
                plot_pred[mname] = np.asarray(seg_out["pred"], dtype=np.uint8).copy()
            del res, x_hat, seg_out, rss
            _empty_cache_if_cuda(dev)

        struct = np.ones((5, 5), dtype=bool)
        union_heart_roi = None
        for pm in ("llr_gd_fista", "llr_gd_vamp", "sure_llr_fista"):
            if pm not in scan_pred:
                continue
            fg = scan_pred[pm] > 0
            if not np.any(fg):
                continue
            dil = np.stack(
                [ndimage.binary_dilation(fg[:, :, t], structure=struct) for t in range(fg.shape[2])],
                axis=-1,
            )
            union_heart_roi = dil if union_heart_roi is None else (union_heart_roi | dil)
        if union_heart_roi is None or not np.any(union_heart_roi):
            first_rss = next(iter(scan_rss.values()))
            union_heart_roi = np.ones(first_rss.shape, dtype=bool)
        for mname in PROSPECTIVE_METHODS:
            if mname not in methods_out:
                continue
            mets = methods_out[mname]
            mets["tenengrad_heart"] = float(_tenengrad_heart(scan_rss[mname], union_heart_roi))
            print(
                f"  {mname:15s}: Ent={mets['fg_entropy']:.3f} | Ten={mets['tenengrad_heart']:.3f} | "
                f"FAC={mets['lv_fac_auto_pct']:.1f}% | DC={mets['dc_residual']:.3f} | t={mets['recon_seconds']:.1f}s",
                flush=True,
            )
        del scan_rss, scan_pred, union_heart_roi

        rec = {
            "file": fn,
            "scanner": item["scanner"],
            "size_mb": item["size_mb"],
            "field_T": float(sl.meta["field_T"]),
            "shape": list(sl.meta["shape"]),
            "spacing_yx_mm": [round(sp_yx[0], 5), round(sp_yx[1], 5)],
            "T": int(T),
            "C": int(C),
            "r_eff": float(r_eff),
            "mask_mean": float(mask.mean()),
            "has_noise_prescan": bool(sl.meta["has_noise_prescan"]),
            "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()[:16],
            "peak_vram_mb": (
                float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
                if dev.type == "cuda"
                else 0.0
            ),
            "methods": methods_out,
        }
        completed_by_file[fn] = rec

        if want_visual and plot_rss:
            ref_method = "llr_gd_fista" if "llr_gd_fista" in plot_rss else "zero_filled"
            ref_pred = plot_pred[ref_method]
            lv_a = (ref_pred == 3).sum(axis=(0, 1))
            if float(lv_a.max()) > 0:
                ed = int(np.argmax(lv_a))
            else:
                ed = int(np.argmax(np.mean(plot_rss[ref_method], axis=(0, 1))))
            roi_box = find_dynamic_heart_roi(np.asarray(plot_rss[ref_method], dtype=np.float32))
            r0, r1, c0, c1, cy, _ = roi_box
            vb_methods = {}
            for mname in PROSPECTIVE_METHODS:
                if mname not in plot_rss:
                    continue
                arr = np.asarray(plot_rss[mname], dtype=np.float32)
                p99 = max(float(np.percentile(arr, 99.5)), 1e-8)
                arr_n = np.clip(arr / p99, 0.0, 1.0)
                vb_methods[mname] = {
                    "rss_ed": arr_n[r0:r1, c0:c1, ed].copy(),
                    "pred_ed": plot_pred[mname][r0:r1, c0:c1, ed].copy(),
                    "xt": arr_n[cy, c0:c1, :].copy(),
                    "metrics": methods_out[mname],
                }
            visual_bundles[item["scanner"]] = {
                "file": fn,
                "scanner": item["scanner"],
                "field_T": float(sl.meta["field_T"]),
                "spacing_yx_mm": sp_yx,
                "r_eff": float(r_eff),
                "ed_frame": int(ed),
                "methods": vb_methods,
            }
            del plot_rss, plot_pred

        _save_prospective()
        print(
            f"  checkpoint saved ({len(completed_by_file)}/{len(selected)}) "
            f"elapsed={(time.time() - t_all) / 60:.1f}m",
            flush=True,
        )
        del sl, k_white, k_under, smaps
        gc.collect()
        _empty_cache_if_cuda(dev)

    ordered_records = [completed_by_file[it["file"]] for it in selected if it["file"] in completed_by_file]
    skipped = [skipped_by_file[it["file"]] for it in selected if it["file"] in skipped_by_file]
    summary = _build_prospective_summary(ordered_records, skipped, selected, len(full_manifest))
    _atomic_write_json(os.path.join(a.out_dir, "phase3d_prospective_summary.json"), summary)
    print(
        f"[Prospective] Saved summary -> {os.path.join(a.out_dir, 'phase3d_prospective_summary.json')}",
        flush=True,
    )

    # Rebuild missing visual bundles only when needed? Normally collected during first pass.
    if visual_bundles:
        _plot_prospective_figure(
            list(visual_bundles.values()),
            os.path.join(a.out_dir, "fig_phase3d_prospective_us_ocmr.png"),
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="results/phase3d_promptmr_prospective")
    p.add_argument("--ocmr-cache", default="data/ocmr")
    p.add_argument("--promptmr-cache", default="data/promptmr_cache")
    p.add_argument("--nnunet-cache", default="data/nnunet_acdc")
    p.add_argument(
        "--retro-raw-json",
        default="results/phase2_ocmr_multifield/phase2_ocmr_raw.json",
    )
    p.add_argument(
        "--downstream-raw-json",
        default="results/phase3a_ocmr_downstream/phase3a_ocmr_downstream_raw.json",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patch-size", type=int, default=12)
    p.add_argument("--run-retro", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-prospective", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    dev_str = (
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else ("cpu" if a.device == "auto" else a.device)
    )
    dev = torch.device(dev_str)
    print(f"=== Phase 3D PromptMR+ Showdown + Prospective OCMR | device={dev} ===", flush=True)

    nnunet_ckpt = ensure_nnunet_acdc_2d_checkpoint(cache_dir=a.nnunet_cache, fold=0)
    print(f"Official nnU-Net 2D checkpoint ready: {nnunet_ckpt}", flush=True)
    promptmr_model = load_promptmr_plus_cmr24(a.promptmr_cache, device=dev)
    nnunet_model = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=dev)

    retro_summary = None
    prospective_summary = None
    retro_summary_path = os.path.join(a.out_dir, "phase3d_retro_summary.json")
    prospective_summary_path = os.path.join(a.out_dir, "phase3d_prospective_summary.json")

    if a.run_retro:
        run_retro_part(a, dev, promptmr_model, nnunet_model)
        if os.path.isfile(retro_summary_path):
            retro_summary = json.load(open(retro_summary_path, encoding="utf-8"))
    elif os.path.isfile(retro_summary_path):
        try:
            retro_summary = json.load(open(retro_summary_path, encoding="utf-8"))
        except Exception:
            retro_summary = None

    if a.run_prospective:
        prospective_summary = run_prospective_part(a, dev, promptmr_model, nnunet_model)
    elif os.path.isfile(prospective_summary_path):
        try:
            prospective_summary = json.load(open(prospective_summary_path, encoding="utf-8"))
        except Exception:
            prospective_summary = None

    rep = _write_phase3d_report(a.out_dir, retro_summary, prospective_summary)
    print(f"Saved report -> {rep}", flush=True)
    print(f"=== Phase 3D Complete | out={a.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
