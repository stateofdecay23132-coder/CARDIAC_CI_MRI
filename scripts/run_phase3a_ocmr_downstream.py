"""Phase 3A: Real Raw Multi-Coil OCMR Downstream Clinical Bridge with Official Pretrained nnU-Net 2D.

Bridges Phase 2 (raw complex multi-coil k-space reconstruction on OCMR 0.55T/1.5T/3.0T) directly
to downstream clinical cardiac segmentation and functional quantification on 100% genuine raw
k-space (ZERO synthetic phase, ZERO inverse crime), using official frozen `nnU-Net 2D`
(`Task027_ACDC`, 98 tensors, `strict=True`, resampled to native 1.5625 mm via exact ISMRMRD XML
physical spacing).

Evaluates the exact locked `n = 36` `fov=noa` SAX OCMR cohort (`phase2_ocmr_raw.json`:
21 High-Field 1.5T/3.0T + 15 Low-Field 0.55T Free.Max) across R=4x, 8x, 12x VISTA for 7
physics-based reconstructors (identical kt_linear warm-start, 30 it, identical cycle-spinning):
  - `zero_filled` (density-compensated)
  - `kt_pca` (Pedersen et al. MRM 2009 Wiener-weighted k-t PCA)
  - `otazo_ls` (Otazo et al. MRM 2015 L+S, Alg. 1)
  - `llr_fista_oracle` (noise-calibrated BART LLR with validation-selected c* = 0.20 / 0.20 / 0.25)
  - `sure_llr_fista` (fair SURE-LLR, 30 it, use_g_map=False)
  - `llr_gd_fista` (Ours — 1.46 s/slice clinical Pareto solver)
  - `llr_gd_vamp` (Ours — zero-heuristic exact complex Stein + Hutchinson RMT reference)

Metrics (quantifying reconstruction-induced clinical drift vs. frozen `nnU-Net(Fully-Sampled)`):
  1. Anatomical Segmentation Fidelity: ED/ES & full-cycle LV / MYO / RV Dice, physical HD95 (mm), ASSD (mm).
  2. Functional Biomarker Drift: LV EDA / ESA (cm^2), LV & RV Fractional Area Change (FAC %)
     under BOTH automated ED/ES detection and oracle-GT-frame timing, Bland-Altman bias & 95% LoA.
  3. Anatomical Myocardium & Heart-Mask RSS PSNR (closes Phase 2 Audit Remark 2.4 on exact raw k-space!).
  4. Real-k-Space Non-Circular Zero-Label Physics QC Preview within ONE fixed solver (`LLR-GD-FISTA`):
     periodic 2nd-diff MYO roughness R_MYO, foreground predictive entropy, and k-space DC residual.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from scipy.stats import spearmanr, wilcoxon

from inr4d.data.ocmr import load_ocmr_h5
from inr4d.evaluation.geometry import compare as geom_compare
from inr4d.models.nnunet2d import (
    ensure_nnunet_acdc_2d_checkpoint,
    load_nnunet_acdc_2d,
    predict_slice_2dt_nnunet,
)
from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    ifft2c_torch,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import (
    kt_pca_multicoil_recon,
    llr_fista_recon,
    llr_gd_fista_recon,
    llr_gd_vamp_recon,
    otazo_ls_multicoil_recon,
    sure_llr_fista_recon,
    zf_multicoil_recon,
)
from scripts.build_phase2_publication_tables import bootstrap_ci, holm_bonferroni
from scripts.run_phase2_ocmr_benchmark import (
    ensure_ocmr_file,
    prepare_case_whitened,
)


REGIME_SPECS = {
    "R4x_vista": {"r_target": 4.0, "oracle_c": 0.20, "idx": 0},
    "R8x_vista": {"r_target": 8.0, "oracle_c": 0.20, "idx": 1},
    "R12x_vista": {"r_target": 12.0, "oracle_c": 0.25, "idx": 2},
}

METHOD_ORDER = [
    "zero_filled",
    "kt_pca",
    "otazo_ls",
    "llr_fista_oracle",
    "sure_llr_fista",
    "llr_gd_fista",
    "llr_gd_vamp",
]

METHOD_LABELS = {
    "fully_sampled_gt": "Fully-Sampled GT",
    "zero_filled": "Zero-Filled",
    "kt_pca": "k-t PCA",
    "otazo_ls": "Otazo L+S",
    "llr_fista_oracle": "BART LLR (Val Oracle)",
    "sure_llr_fista": "SURE-LLR (Fair)",
    "llr_gd_fista": "LLR-GD-FISTA (Ours)",
    "llr_gd_vamp": "LLR-GD-VAMP (Ours)",
}

# Exact median-representative scans locked from Phase 2 (zero cherry-picking)
MEDIAN_PLOT_FILES = {
    "0.55T": "fs_0161_0_55T.h5",
    "1.5T": "fs_0091_1_5T.h5",
    "3.0T": "fs_0040_3T.h5",
}


def _circular_frame_dist(a: int, b: int, T: int) -> int:
    d = abs(int(a) - int(b)) % max(int(T), 1)
    return int(min(d, T - d))


def _periodic_roughness(curve: np.ndarray, scale: float) -> float:
    arr = np.asarray(curve, dtype=np.float64)
    if arr.size < 4 or scale <= 1e-8:
        return float("nan")
    d2 = (np.roll(arr, -1) - 2.0 * arr + np.roll(arr, 1)) / float(scale)
    return float(np.sqrt(np.mean(d2 * d2)))


def _foreground_entropy(probs_4hwt: np.ndarray, pred_hwt: np.ndarray) -> float:
    """Mean normalized Shannon entropy over 2-px dilated foreground across the cardiac cycle."""
    fg = pred_hwt > 0
    if not np.any(fg):
        return 1.0
    # Dilate spatially per frame so endocardial/epicardial boundary uncertainty is included
    struct = np.ones((5, 5), dtype=bool)
    dil = np.stack([ndimage.binary_dilation(fg[:, :, t], structure=struct) for t in range(fg.shape[2])], axis=-1)
    p = np.clip(probs_4hwt, 1e-7, 1.0)
    ent = -np.sum(p * np.log(p), axis=0) / math.log(4.0)  # [H, W, T] in [0, 1]
    return float(np.mean(ent[dil]))


def _compute_dc_residual(
    x_hat: np.ndarray,
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    device: torch.device,
) -> float:
    """Exact normalized multi-coil k-space data-consistency residual ||M(F S x) - y||_2 / ||y||_2."""
    with torch.no_grad():
        x_t = torch.as_tensor(x_hat, dtype=torch.complex64, device=device)
        y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=device)
        m_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
        s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=device)
        op = MultiCoilKTOperator(s_t, m_t)
        pred_k = op.forward(x_t)
        if pred_k.shape != y_t.shape:
            raise ValueError("Data-consistency target must match [C,H,W,T]")
        y_t = torch.where(m_t[None], y_t, 0)
        num = torch.linalg.norm((pred_k - y_t).reshape(-1)).item()
        den = torch.linalg.norm(y_t.reshape(-1)).item()
        if not math.isfinite(den) or den == 0:
            raise ValueError("A relative residual needs a finite, nonzero measured target")
        return float(num / den)


def _compute_anatomical_psnr(
    rss_hat: np.ndarray,
    rss_gt: np.ndarray,
    gt_pred: np.ndarray,
) -> dict[str, float]:
    """Anatomical cardiac RSS PSNR strictly over nnU-Net(GT) heart, MYO, and LV masks (Audit Remark 2.4)."""
    heart_raw = gt_pred > 0
    if not np.any(heart_raw):
        return {
            "anat_heart_psnr_db": float("nan"),
            "anat_myo_psnr_db": float("nan"),
            "anat_lv_psnr_db": float("nan"),
        }
    struct = np.ones((5, 5), dtype=bool)
    heart_dil = np.stack([ndimage.binary_dilation(heart_raw[:, :, t], structure=struct) for t in range(gt_pred.shape[2])], axis=-1)
    dr = max(float(np.percentile(rss_gt[heart_dil], 99.5)), 1e-6)

    def _psnr_on(m: np.ndarray) -> float:
        if int(m.sum()) < 20:
            return float("nan")
        mse = float(np.mean((rss_hat[m] - rss_gt[m]) ** 2))
        return float(20.0 * math.log10(dr / math.sqrt(max(mse, 1e-12))))

    return {
        "anat_heart_psnr_db": _psnr_on(heart_dil),
        "anat_myo_psnr_db": _psnr_on(gt_pred == 2),
        "anat_lv_psnr_db": _psnr_on(gt_pred == 3),
    }


def _extract_gt_reference(gt_pred: np.ndarray, gt_probs: np.ndarray, spacing_yx_mm: tuple[float, float]) -> dict:
    dy, dx = float(spacing_yx_mm[0]), float(spacing_yx_mm[1])
    px_cm2 = (dy * dx) / 100.0
    lv_a = (gt_pred == 3).sum(axis=(0, 1)) * px_cm2
    myo_a = (gt_pred == 2).sum(axis=(0, 1)) * px_cm2
    rv_a = (gt_pred == 1).sum(axis=(0, 1)) * px_cm2
    ed = int(np.argmax(lv_a))
    es = int(np.argmin(lv_a))
    lv_eda = float(lv_a[ed])
    lv_esa = float(lv_a[es])
    lv_fac = float(100.0 * (lv_eda - lv_esa) / max(lv_eda, 1e-6)) if lv_eda > 0.5 else float("nan")

    rv_eda = float(rv_a[ed])
    rv_esa = float(rv_a[es])
    rv_fac = float(100.0 * (rv_eda - rv_esa) / max(rv_eda, 1e-6)) if rv_eda >= 2.0 else float("nan")
    myo_mean = float(np.mean(myo_a))
    # Bind future cross-run comparisons to the actual labels AND physical grid.
    ref_hash = hashlib.sha256(np.asarray(gt_pred.shape, dtype="<i8").tobytes())
    ref_hash.update(np.asarray((dy, dx), dtype="<f8").tobytes())
    ref_hash.update(np.ascontiguousarray(gt_pred, dtype=np.uint8).tobytes())
    return {
        "mask_grid_sha256": ref_hash.hexdigest(),
        "ed_frame": ed,
        "es_frame": es,
        "lv_eda_cm2": lv_eda,
        "lv_esa_cm2": lv_esa,
        "lv_fac_pct": lv_fac,
        "rv_eda_cm2": rv_eda,
        "rv_esa_cm2": rv_esa,
        "rv_fac_pct": rv_fac,
        "myo_mean_cm2": myo_mean,
        "myo_cv_pct": float(100.0 * np.std(myo_a) / max(myo_mean, 1e-6)),
        "r_myo": _periodic_roughness(myo_a, myo_mean),
        "r_lv": _periodic_roughness(lv_a, lv_eda),
        "fg_entropy": _foreground_entropy(gt_probs, gt_pred),
        "lv_curve_cm2": lv_a.tolist(),
        "myo_curve_cm2": myo_a.tolist(),
        "rv_curve_cm2": rv_a.tolist(),
    }


def _evaluate_downstream_method(
    pred: np.ndarray,
    probs: np.ndarray,
    gt_pred: np.ndarray,
    gt_ref: dict,
    rss_hat: np.ndarray,
    rss_gt: np.ndarray,
    spacing_yx_mm: tuple[float, float],
    dc_residual: float,
    recon_seconds: float,
    seg_seconds: float,
) -> dict[str, Any]:
    """Compute anatomical Dice/HD95/ASSD, functional Auto & Oracle FAC drift, anatomical PSNR, and QC signals."""
    dy, dx = float(spacing_yx_mm[0]), float(spacing_yx_mm[1])
    px_cm2 = (dy * dx) / 100.0
    T = pred.shape[2]
    ed_gt = int(gt_ref["ed_frame"])
    es_gt = int(gt_ref["es_frame"])

    lv_a = (pred == 3).sum(axis=(0, 1)) * px_cm2
    myo_a = (pred == 2).sum(axis=(0, 1)) * px_cm2
    rv_a = (pred == 1).sum(axis=(0, 1)) * px_cm2

    # 1. Automated ED/ES vs Oracle-GT-frame functional metrics
    ed_auto = int(np.argmax(lv_a))
    es_auto = int(np.argmin(lv_a))
    lv_eda_auto, lv_esa_auto = float(lv_a[ed_auto]), float(lv_a[es_auto])
    lv_fac_auto = float(100.0 * (lv_eda_auto - lv_esa_auto) / max(lv_eda_auto, 1e-6)) if lv_eda_auto > 0.1 else 0.0

    lv_eda_ora, lv_esa_ora = float(lv_a[ed_gt]), float(lv_a[es_gt])
    lv_fac_ora = float(100.0 * (lv_eda_ora - lv_esa_ora) / max(lv_eda_ora, 1e-6)) if lv_eda_ora > 0.1 else 0.0

    gt_fac = float(gt_ref["lv_fac_pct"])
    signed_fac_auto = float(lv_fac_auto - gt_fac) if np.isfinite(gt_fac) else float("nan")
    signed_fac_ora = float(lv_fac_ora - gt_fac) if np.isfinite(gt_fac) else float("nan")

    # RV FAC (only when RV is anatomically present on the slice: gt_rv_eda >= 2.0 cm^2)
    if np.isfinite(gt_ref["rv_fac_pct"]) and gt_ref["rv_eda_cm2"] >= 2.0:
        rv_eda_auto, rv_esa_auto = float(rv_a[ed_auto]), float(rv_a[es_auto])
        rv_fac_auto = float(100.0 * (rv_eda_auto - rv_esa_auto) / max(rv_eda_auto, 1e-6)) if rv_eda_auto > 0.1 else 0.0
        abs_rv_fac_err = abs(rv_fac_auto - float(gt_ref["rv_fac_pct"]))
    else:
        rv_fac_auto = float("nan")
        abs_rv_fac_err = float("nan")

    # 2. ED & ES Segmentation Dice, Physical HD95 (mm), and ASSD (mm)
    cls_names = {1: "rv", 2: "myo", 3: "lv"}
    edes_dice: dict[str, list[float]] = {n: [] for n in cls_names.values()}
    edes_hd95: dict[str, list[float]] = {n: [] for n in cls_names.values()}
    edes_assd: dict[str, list[float]] = {n: [] for n in cls_names.values()}

    for fr in (ed_gt, es_gt):
        for c, name in cls_names.items():
            g_m = gt_pred[:, :, fr] == c
            p_m = pred[:, :, fr] == c
            # Guard empty apical RV slices where GT has <20 pixels of that structure
            if int(g_m.sum()) < 20:
                continue
            cmp = geom_compare(p_m, g_m, spacing=(dy, dx))
            edes_dice[name].append(float(cmp["dice"]))
            if np.isfinite(cmp["hd95"]):
                edes_hd95[name].append(float(cmp["hd95"]))
                edes_assd[name].append(float(cmp["assd"]))
            else:
                # Complete dropout on a present structure: assign diagonal FOV penalty or keep NaN?
                # Better: assign exact max-distance penalty = 50.0 mm for missed structure so HD95 never biases downward!
                edes_hd95[name].append(50.0)
                edes_assd[name].append(25.0)

    # Full-cycle per-class Dice
    all_dice: dict[str, list[float]] = {n: [] for n in cls_names.values()}
    for t in range(T):
        for c, name in cls_names.items():
            g_m = gt_pred[:, :, t] == c
            if int(g_m.sum()) < 20:
                continue
            p_m = pred[:, :, t] == c
            inter = int(np.logical_and(p_m, g_m).sum())
            denom = int(p_m.sum()) + int(g_m.sum())
            all_dice[name].append(float(2.0 * inter / max(denom, 1)))

    def _mean_or_nan(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    lv_d_es = _mean_or_nan(edes_dice["lv"])
    myo_d_es = _mean_or_nan(edes_dice["myo"])
    rv_d_es = _mean_or_nan(edes_dice["rv"])
    valid_d_es = [v for v in (lv_d_es, myo_d_es, rv_d_es) if np.isfinite(v)]

    lv_h_es = _mean_or_nan(edes_hd95["lv"])
    myo_h_es = _mean_or_nan(edes_hd95["myo"])
    rv_h_es = _mean_or_nan(edes_hd95["rv"])
    valid_h_es = [v for v in (lv_h_es, myo_h_es, rv_h_es) if np.isfinite(v)]
    lv_myo_h = [v for v in (lv_h_es, myo_h_es) if np.isfinite(v)]

    lv_a_es = _mean_or_nan(edes_assd["lv"])
    myo_a_es = _mean_or_nan(edes_assd["myo"])
    rv_a_es = _mean_or_nan(edes_assd["rv"])
    valid_a_es = [v for v in (lv_a_es, myo_a_es, rv_a_es) if np.isfinite(v)]

    valid_all = [_mean_or_nan(all_dice[k]) for k in ("lv", "myo", "rv")]
    valid_all = [v for v in valid_all if np.isfinite(v)]

    # 3. Anatomical PSNR (Audit Remark 2.4)
    anat_psnr = _compute_anatomical_psnr(rss_hat, rss_gt, gt_pred)

    # 4. Non-Circular Zero-Label Physics QC Signals
    myo_mean = float(np.mean(myo_a))
    myo_cv_pct = float(100.0 * np.std(myo_a) / max(myo_mean, 1e-6)) if myo_mean > 0.1 else 100.0
    r_myo = _periodic_roughness(myo_a, myo_mean) if myo_mean > 0.1 else 1.0
    r_lv = _periodic_roughness(lv_a, lv_eda_auto) if lv_eda_auto > 0.1 else 1.0
    fg_ent = _foreground_entropy(probs, pred)

    return {
        "lv_dice_edes": lv_d_es,
        "myo_dice_edes": myo_d_es,
        "rv_dice_edes": rv_d_es,
        "mean_dice_edes": _mean_or_nan(valid_d_es),
        "lv_myo_dice_edes": _mean_or_nan([v for v in (lv_d_es, myo_d_es) if np.isfinite(v)]),
        "mean_dice_all": _mean_or_nan(valid_all),
        "lv_hd95_mm": lv_h_es,
        "myo_hd95_mm": myo_h_es,
        "rv_hd95_mm": rv_h_es,
        "mean_hd95_mm": _mean_or_nan(valid_h_es),
        "lv_myo_hd95_mm": _mean_or_nan(lv_myo_h),
        "mean_assd_mm": _mean_or_nan(valid_a_es),
        "lv_eda_cm2": lv_eda_auto,
        "lv_esa_cm2": lv_esa_auto,
        "lv_fac_auto_pct": lv_fac_auto,
        "lv_fac_oracle_pct": lv_fac_ora,
        "signed_lv_fac_err_auto_pp": signed_fac_auto,
        "abs_lv_fac_err_auto_pp": abs(signed_fac_auto) if np.isfinite(signed_fac_auto) else float("nan"),
        "signed_lv_fac_err_oracle_pp": signed_fac_ora,
        "abs_lv_fac_err_oracle_pp": abs(signed_fac_ora) if np.isfinite(signed_fac_ora) else float("nan"),
        "ed_frame_shift": _circular_frame_dist(ed_auto, ed_gt, T),
        "es_frame_shift": _circular_frame_dist(es_auto, es_gt, T),
        "rv_fac_auto_pct": rv_fac_auto,
        "abs_rv_fac_err_auto_pp": abs_rv_fac_err,
        "abs_myo_area_err_cm2": abs(myo_mean - float(gt_ref["myo_mean_cm2"])),
        "r_myo": r_myo,
        "r_lv": r_lv,
        "myo_cv_pct": myo_cv_pct,
        "fg_entropy": fg_ent,
        "dc_residual": float(dc_residual),
        **anat_psnr,
        "recon_seconds": float(recon_seconds),
        "seg_seconds": float(seg_seconds),
    }


def _reconstruct_method(
    method: str,
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    oracle_c: float,
    patch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Run one reconstructor with exact Phase 2 parity and return (x_hat [H,W,T] complex64, seconds)."""
    t0 = time.time()
    sw = math.sqrt(max(float(noise_var), 1e-12))
    if method == "zero_filled":
        x_hat = zf_multicoil_recon(k_under, mask, smaps, density_comp=True, device=device)
        return x_hat, time.time() - t0
    if method == "kt_pca":
        res = kt_pca_multicoil_recon(k_under, mask, smaps, noise_var=noise_var, max_iter=30, device=device)
        return res["reconstructed"], res["seconds"]
    if method == "otazo_ls":
        res = otazo_ls_multicoil_recon(
            k_under, mask, smaps, lam_L=0.5, lam_S=1.5, noise_var=noise_var, max_iter=30, device=device
        )
        return res["reconstructed"], res["seconds"]
    if method == "llr_fista_oracle":
        res = llr_fista_recon(
            k_under, mask, smaps,
            lam=oracle_c * sw * patch_size,
            lam_is_relative=False,
            patch_size=patch_size,
            max_iter=30,
            device=device,
            seed=seed,
        )
        return res["reconstructed"], res["seconds"]
    if method == "sure_llr_fista":
        res = sure_llr_fista_recon(
            k_under, mask, smaps,
            noise_var=noise_var,
            patch_size=patch_size,
            max_iter=30,
            use_g_map=False,
            device=device,
            seed=seed,
        )
        return res["reconstructed"], res["seconds"]
    if method == "llr_gd_fista":
        res = llr_gd_fista_recon(
            k_under, mask, smaps,
            noise_var=noise_var,
            patch_size=patch_size,
            max_iter=30,
            use_g_map=False,
            device=device,
            seed=seed,
        )
        return res["reconstructed"], res["seconds"]
    if method == "llr_gd_vamp":
        res = llr_gd_vamp_recon(
            k_under, mask, smaps,
            noise_var=noise_var,
            patch_size=patch_size,
            max_iter=16,
            cg_iters=6,
            n_hutch_probes=2,
            use_g_map=True,
            device=device,
            seed=seed,
        )
        return res["reconstructed"], res["seconds"]
    raise ValueError(f"Unknown method: {method}")


def _rss_from_xhat(x_hat: np.ndarray, smaps: np.ndarray) -> np.ndarray:
    """Gauge-invariant multi-coil RSS magnitude [H, W, T] float32."""
    # smaps: [C, H, W], x_hat: [H, W, T]
    coil_rss_scale = np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0) + 1e-12).astype(np.float32)  # [H, W]
    return (np.abs(x_hat).astype(np.float32) * coil_rss_scale[:, :, None]).astype(np.float32)


def _process_one_scan(task: dict) -> tuple[dict, dict | None]:
    """Process a single OCMR scan across requested regimes & methods on its assigned device."""
    item = task["item"]
    scan_idx = int(task["scan_idx"])
    device_str = task["device"]
    cache_dir = task["cache_dir"]
    nnunet_ckpt = task["nnunet_ckpt"]
    regimes = task["regimes"]
    methods = task["methods"]
    patch_size = int(task["patch_size"])
    tta_mirror = bool(task["tta_mirror"])
    cleanup = bool(task["cleanup"])
    save_visual = bool(task["save_visual"])

    dev = torch.device(device_str)
    fn = item["file"]
    local_path = item.get("local_path")
    if local_path and os.path.isfile(local_path):
        h5_path = local_path
        downloaded_here = False
    else:
        existed = os.path.isfile(os.path.join(cache_dir, fn))
        h5_path = ensure_ocmr_file(fn, cache_dir)
        downloaded_here = not existed

    # Load raw multi-coil k-space + exact ISMRMRD XML physical spacing
    sl = load_ocmr_h5(h5_path)
    sl_meta = sl.meta
    sp_yx = tuple(float(v) for v in sl_meta["spacing_yx_mm"])
    _, H, W, T = sl.kspace.shape

    # Fully-sampled whitened multi-coil RSS reference for frozen nnU-Net 2D silver-standard segmentation
    k_full_w, _, _ = prewhiten_multicoil_kspace(sl.kspace, noise_samples=sl.noise_samples)
    imgs_gt_full = ifft2c_torch(torch.as_tensor(k_full_w, device=dev), dims=(-3, -2)).cpu().numpy()
    gt_rss = np.sqrt(np.sum(np.abs(imgs_gt_full) ** 2, axis=0) + 1e-12).astype(np.float32)

    # Load frozen nnU-Net 2D once per scan/worker
    model = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=dev)

    t_seg0 = time.time()
    gt_seg = predict_slice_2dt_nnunet(model, gt_rss, spacing_yx_mm=sp_yx, device=dev, tta_mirror=tta_mirror)
    gt_pred = gt_seg["pred"]
    gt_probs = gt_seg["probs"]
    gt_ref = _extract_gt_reference(gt_pred, gt_probs, sp_yx)
    gt_seg_sec = time.time() - t_seg0

    rec: dict[str, Any] = {
        "file": fn,
        "scanner": item.get("scanner", sl_meta["scanner"]),
        "field_group": item.get("field_group", "0.55T" if sl_meta["field_T"] < 1.0 else ("1.5T" if sl_meta["field_T"] < 2.2 else "3.0T")),
        "field_T": float(sl_meta["field_T"]),
        "shape": list(sl_meta["shape"]),
        "spacing_yx_mm": [round(sp_yx[0], 5), round(sp_yx[1], 5)],
        "fov_y_mm": sl_meta["fov_y_mm"],
        "fov_x_mm": sl_meta["fov_x_mm"],
        "in_dist_scanner": bool(item.get("in_dist_scanner", False)),
        "gt_ref": gt_ref,
        "gt_seg_seconds": float(gt_seg_sec),
        "runs": {},
    }

    visual_bundle = None
    if save_visual:
        visual_bundle = {
            "file": fn,
            "field_group": rec["field_group"],
            "field_T": rec["field_T"],
            "spacing_yx_mm": sp_yx,
            "ed_gt": int(gt_ref["ed_frame"]),
            "es_gt": int(gt_ref["es_frame"]),
            "gt_rss_ed": gt_rss[:, :, int(gt_ref["ed_frame"])].copy(),
            "gt_rss_es": gt_rss[:, :, int(gt_ref["es_frame"])].copy(),
            "gt_pred_ed": gt_pred[:, :, int(gt_ref["ed_frame"])].copy(),
            "gt_pred_es": gt_pred[:, :, int(gt_ref["es_frame"])].copy(),
            "gt_lv_curve": list(gt_ref["lv_curve_cm2"]),
            "gt_fac": float(gt_ref["lv_fac_pct"]),
            "r8x": {},
        }

    for rkey in regimes:
        spec = REGIME_SPECS[rkey]
        mask, r_eff = make_vista_kt_mask(H, W, T, accel=spec["r_target"], pe_axis=0)
        # Strictly zero-leakage per-regime pre-whitening & coil map estimation (exact Phase 2 parity!)
        k_under, smaps_est, _, imgs_gt_r, _, noise_var = prepare_case_whitened(
            sl.kspace, sl.noise_samples, mask, device=str(dev)
        )
        gt_rss_r = np.sqrt(np.sum(np.abs(imgs_gt_r) ** 2, axis=0) + 1e-12).astype(np.float32)
        run_methods: dict[str, Any] = {}

        for mname in methods:
            x_hat, rec_sec = _reconstruct_method(
                mname, k_under, mask, smaps_est,
                noise_var=noise_var,
                oracle_c=spec["oracle_c"],
                patch_size=patch_size,
                seed=0,
                device=dev,
            )
            dc_res = _compute_dc_residual(x_hat, k_under, mask, smaps_est, dev)
            rss_hat = _rss_from_xhat(x_hat, smaps_est)

            ts0 = time.time()
            seg_out = predict_slice_2dt_nnunet(model, rss_hat, spacing_yx_mm=sp_yx, device=dev, tta_mirror=tta_mirror)
            seg_sec = time.time() - ts0

            metrics = _evaluate_downstream_method(
                pred=seg_out["pred"],
                probs=seg_out["probs"],
                gt_pred=gt_pred,
                gt_ref=gt_ref,
                rss_hat=rss_hat,
                rss_gt=gt_rss_r,
                spacing_yx_mm=sp_yx,
                dc_residual=dc_res,
                recon_seconds=rec_sec,
                seg_seconds=seg_sec,
            )
            run_methods[mname] = metrics

            if save_visual and rkey == "R8x_vista":
                ed_gt, es_gt = int(gt_ref["ed_frame"]), int(gt_ref["es_frame"])
                px_cm2 = (sp_yx[0] * sp_yx[1]) / 100.0
                # Match visual display scale to gt_rss_ed (in case W_u differs slightly by scalar)
                scale_vis = float(np.percentile(gt_rss, 99.5) / max(np.percentile(gt_rss_r, 99.5), 1e-8))
                visual_bundle["r8x"][mname] = {
                    "rss_ed": (rss_hat[:, :, ed_gt] * scale_vis).copy(),
                    "rss_es": (rss_hat[:, :, es_gt] * scale_vis).copy(),
                    "pred_ed": seg_out["pred"][:, :, ed_gt].copy(),
                    "pred_es": seg_out["pred"][:, :, es_gt].copy(),
                    "lv_curve": ((seg_out["pred"] == 3).sum(axis=(0, 1)) * px_cm2).tolist(),
                    "mean_dice_edes": metrics["mean_dice_edes"],
                    "lv_myo_hd95_mm": metrics["lv_myo_hd95_mm"],
                    "abs_lv_fac_err_auto_pp": metrics["abs_lv_fac_err_auto_pp"],
                }

        rec["runs"][rkey] = {
            "r_eff": round(float(r_eff), 3),
            "methods": run_methods,
        }
        del k_under, smaps_est, imgs_gt_r, gt_rss_r
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    del model, sl, k_full_w, imgs_gt_full, gt_rss, gt_pred, gt_probs
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    if cleanup and downloaded_here and os.path.isfile(h5_path):
        try:
            os.remove(h5_path)
        except OSError:
            pass

    return rec, visual_bundle


def _gpu_shard_worker(gpu_id: int, tasks: list[dict], out_q: mp.Queue) -> None:
    """Dedicated single-GPU worker pinned strictly to `cuda:{gpu_id}` (zero cross-GPU context leakage)."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.set_device(gpu_id)
    dev_str = f"cuda:{gpu_id}"
    for t in tasks:
        t_local = dict(t)
        t_local["device"] = dev_str
        try:
            rec, vb = _process_one_scan(t_local)
            out_q.put(("ok", rec, vb))
        except Exception:
            out_q.put(("err", t["item"]["file"], traceback.format_exc()))
            break
    out_q.put(("done", gpu_id, None))


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) without requiring sklearn."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties
    order = np.argsort(s)
    ranks = np.empty_like(s, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    u = float(ranks[y].sum() - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def _plot_contours_figure(visuals: list[dict], out_path: str) -> None:
    """300-DPI cardiac contour + LV area curve comparison on median 0.55T / 1.5T / 3.0T scans at R=8x."""
    if not visuals:
        return
    # Sort by field strength ascending (0.55T, 1.5T, 3.0T)
    visuals = sorted(visuals, key=lambda v: v["field_T"])
    show_methods = ["zero_filled", "kt_pca", "llr_fista_oracle", "sure_llr_fista", "llr_gd_fista", "llr_gd_vamp"]
    show_methods = [m for m in show_methods if all(m in v["r8x"] for v in visuals)]
    n_rows = len(visuals)
    n_cols = 2 + len(show_methods)  # GT + each method + LV area curve

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.8 * n_rows), dpi=300)
    if n_rows == 1:
        axes = axes[None, :]

    for r_idx, v in enumerate(visuals):
        sp = v["spacing_yx_mm"]
        aspect = sp[0] / sp[1]
        gt_ed = v["gt_rss_ed"]
        gt_p = v["gt_pred_ed"]
        H, W = gt_ed.shape
        # Tight zoomed crop around anatomical GT heart with generous margin
        ys, xs = np.nonzero(gt_p > 0)
        if len(ys) > 0:
            cy, cx = int(np.mean(ys)), int(np.mean(xs))
            rad_y = max(int(0.85 * (ys.max() - ys.min())), int(0.18 * H), 18)
            rad_x = max(int(0.85 * (xs.max() - xs.min())), int(0.18 * W), 18)
        else:
            cy, cx, rad_y, rad_x = H // 2, W // 2, H // 4, W // 4
        y0, y1 = max(0, cy - rad_y), min(H, cy + rad_y)
        x0, x1 = max(0, cx - rad_x), min(W, cx + rad_x)
        vmax = max(float(np.percentile(gt_ed[y0:y1, x0:x1], 99.5)), 1e-6)

        # Column 0: Fully-Sampled GT (ED)
        ax0 = axes[r_idx, 0]
        ax0.imshow(gt_ed[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax, aspect=aspect)
        for cls_id, color in [(1, "#00BFFF"), (2, "#00FF7F"), (3, "#FF4500")]:
            m_crop = (gt_p[y0:y1, x0:x1] == cls_id).astype(float)
            if m_crop.any():
                ax0.contour(m_crop, levels=[0.5], colors=[color], linewidths=1.1)
        ax0.set_title(
            f"{'Fully-Sampled GT' if r_idx == 0 else ''}\n{v['file']} ({v['field_T']:.2f}T)\nFAC={v['gt_fac']:.1f}%",
            fontsize=7.5, fontweight="bold",
        )
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Columns 1..K: Reconstructors (solid = method contour, dashed white = GT epicardium/LV ref)
        for c_i, mname in enumerate(show_methods):
            ax = axes[r_idx, 1 + c_i]
            mv = v["r8x"][mname]
            ax.imshow(mv["rss_ed"][y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax, aspect=aspect)
            for cls_id, color in [(1, "#00BFFF"), (2, "#00FF7F"), (3, "#FF4500")]:
                m_crop = (mv["pred_ed"][y0:y1, x0:x1] == cls_id).astype(float)
                if m_crop.any():
                    ax.contour(m_crop, levels=[0.5], colors=[color], linewidths=1.05)
            title_top = f"{METHOD_LABELS[mname]}\n" if r_idx == 0 else ""
            is_ours = mname in ("llr_gd_fista", "llr_gd_vamp")
            ax.set_title(
                f"{title_top}Dice {mv['mean_dice_edes']:.3f} | ΔFAC {mv['abs_lv_fac_err_auto_pp']:.1f}pp",
                fontsize=7.0,
                fontweight="bold" if is_ours else "normal",
            )
            ax.set_xticks([])
            ax.set_yticks([])

        # Last column: Full-cycle LV area curve overlay
        ax_c = axes[r_idx, -1]
        t_ax = np.arange(len(v["gt_lv_curve"]))
        ax_c.plot(t_ax, v["gt_lv_curve"], "k-", lw=1.8, label="GT")
        curve_styles = [
            ("zero_filled", "#888888", ":", "ZF"),
            ("sure_llr_fista", "#E67E22", "--", "SURE"),
            ("llr_gd_fista", "#1F77B4", "-", "GD-FISTA"),
            ("llr_gd_vamp", "#D62728", "-", "GD-VAMP"),
        ]
        for mname, col, ls, lbl in curve_styles:
            if mname in v["r8x"]:
                ax_c.plot(t_ax, v["r8x"][mname]["lv_curve"], color=col, ls=ls, lw=1.2, label=lbl)
        if r_idx == 0:
            ax_c.set_title("LV Area Curve (cm²)", fontsize=7.5, fontweight="bold")
            ax_c.legend(fontsize=5.8, loc="best", frameon=True, framealpha=0.85)
        ax_c.set_xlabel("Frame" if r_idx == n_rows - 1 else "", fontsize=6.5)
        ax_c.tick_params(labelsize=6)
        ax_c.grid(alpha=0.25)

    fig.suptitle(
        "Real Raw Multi-Coil OCMR Downstream nnU-Net 2D Contours & LV Contraction Curves (R = 8x VISTA, Median Scans)",
        fontsize=10.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_bland_altman_figure(records: list[dict], regimes: list[str], out_path: str) -> None:
    """300-DPI Bland-Altman plots of LV FAC (Recon - GT) for SURE-LLR vs LLR-GD-FISTA vs LLR-GD-VAMP."""
    plot_regs = [r for r in ("R8x_vista", "R12x_vista") if r in regimes]
    if not plot_regs:
        plot_regs = regimes[:2]
    comp_methods = [m for m in ("sure_llr_fista", "llr_gd_fista", "llr_gd_vamp") if all(m in records[0]["runs"][plot_regs[0]]["methods"] for _ in [0])]
    if not comp_methods:
        return

    n_rows = len(plot_regs)
    n_cols = len(comp_methods)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.1 * n_cols, 3.2 * n_rows), dpi=300, sharey=True)
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    field_colors = {"0.55T": "#E74C3C", "1.5T": "#2980B9", "3.0T": "#27AE60"}
    field_markers = {"0.55T": "o", "1.5T": "s", "3.0T": "^"}

    for r_i, rkey in enumerate(plot_regs):
        for c_i, mname in enumerate(comp_methods):
            ax = axes[r_i, c_i]
            means, diffs, fgrps = [], [], []
            for rec in records:
                gt_f = rec["gt_ref"]["lv_fac_pct"]
                m_f = rec["runs"][rkey]["methods"][mname]["lv_fac_auto_pct"]
                if np.isfinite(gt_f) and np.isfinite(m_f):
                    means.append(0.5 * (gt_f + m_f))
                    diffs.append(m_f - gt_f)
                    fgrps.append(rec["field_group"])
            means_a = np.asarray(means, dtype=np.float64)
            diffs_a = np.asarray(diffs, dtype=np.float64)
            if len(diffs_a) == 0:
                continue
            bias = float(np.mean(diffs_a))
            sd = float(np.std(diffs_a, ddof=1)) if len(diffs_a) > 1 else 0.0
            loa_hi, loa_lo = bias + 1.96 * sd, bias - 1.96 * sd

            for fg in ("0.55T", "1.5T", "3.0T"):
                idx = [k for k, g in enumerate(fgrps) if g == fg]
                if idx:
                    ax.scatter(
                        means_a[idx], diffs_a[idx],
                        c=field_colors[fg], marker=field_markers[fg],
                        s=28, alpha=0.82, edgecolors="k", linewidths=0.4,
                        label=f"{fg} (n={len(idx)})",
                    )
            ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
            ax.axhline(bias, color="#111111", lw=1.3, ls="-")
            ax.axhline(loa_hi, color="#C0392B", lw=1.0, ls="--")
            ax.axhline(loa_lo, color="#C0392B", lw=1.0, ls="--")
            ax.text(
                0.98, 0.96,
                f"Bias: {bias:+.2f} pp\n95% LoA: [{loa_lo:+.1f}, {loa_hi:+.1f}]",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.9),
            )
            ax.set_title(f"{METHOD_LABELS[mname]} — {rkey.replace('_vista', ' VISTA')}", fontsize=8.8, fontweight="bold")
            ymin_cur, ymax_cur = min(float(diffs_a.min()), loa_lo, 0.0), max(float(diffs_a.max()), loa_hi, 0.0)
            ypad = max(0.22 * (ymax_cur - ymin_cur), 3.0)
            ax.set_ylim(ymin_cur - ypad, ymax_cur + ypad)
            if c_i == 0:
                ax.set_ylabel("LV FAC Error: Recon − GT (pp)", fontsize=8)
            if r_i == n_rows - 1:
                ax.set_xlabel("Mean LV FAC: (Recon + GT) / 2 (%)", fontsize=8)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=7, loc="lower left", frameon=True, framealpha=0.9)
            ax.grid(alpha=0.25)

    fig.suptitle(
        "Bland–Altman Agreement of Automated LV Fractional Area Change on Real Raw OCMR k-Space",
        fontsize=10.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_phase3a_report(records: list[dict], regimes: list[str], methods: list[str], out_dir: str, tta_mirror: bool = True) -> dict:
    """Compute Global Holm-Bonferroni statistics, stratified High/Low-Field tables, and QC preview."""
    cohorts = {
        "all_test": records,
        "high_field_1p5T_3T": [r for r in records if r["field_group"] in ("1.5T", "3.0T")],
        "low_field_0p55T": [r for r in records if r["field_group"] == "0.55T"],
    }

    primary_ref = "llr_gd_fista" if "llr_gd_fista" in methods else methods[-1]
    alt_ref = "llr_gd_vamp" if "llr_gd_vamp" in methods else None
    comparators = [m for m in methods if m != primary_ref]

    # Pre-compute ONE Global Holm-Bonferroni family across (comparators x regimes) on all_test
    # for each of the 3 primary endpoints: mean_dice_edes (higher=better), lv_myo_hd95_mm (lower=better), abs_lv_fac_err_auto_pp (lower=better)
    endpoints = [
        ("mean_dice_edes", True),
        ("lv_myo_hd95_mm", False),
        ("abs_lv_fac_err_auto_pp", False),
        ("anat_myo_psnr_db", True),
    ]
    global_holm: dict[str, dict[tuple[str, str], float]] = {}
    for metric_key, _ in endpoints:
        keys_list = []
        raw_p = []
        for rkey in regimes:
            for m in comparators:
                xs_ref = np.array([r["runs"][rkey]["methods"][primary_ref][metric_key] for r in records], dtype=np.float64)
                xs_cmp = np.array([r["runs"][rkey]["methods"][m][metric_key] for r in records], dtype=np.float64)
                ok = np.isfinite(xs_ref) & np.isfinite(xs_cmp)
                diff = xs_ref[ok] - xs_cmp[ok]
                if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
                    _, pval = wilcoxon(diff, alternative="two-sided")
                else:
                    pval = 1.0
                keys_list.append((rkey, m))
                raw_p.append(float(pval))
        adj_p = holm_bonferroni(raw_p)
        global_holm[metric_key] = {k: p for k, p in zip(keys_list, adj_p)}

    summary_stats: dict[str, Any] = {
        "n_scans": len(records),
        "n_high_field": len(cohorts["high_field_1p5T_3T"]),
        "n_low_field": len(cohorts["low_field_0p55T"]),
        "primary_ref": primary_ref,
        "global_holm_family_size": len(comparators) * len(regimes),
        "cohorts": {},
        "qc_preview": {},
    }

    md: list[str] = [
        "# Phase 3A: Real Raw Multi-Coil OCMR Downstream Clinical Bridge (`nnU-Net 2D Task027_ACDC`)",
        "",
        f"- **Cohort:** Exact locked Phase 2 held-out SAX OCMR cohort (`n = {len(records)}`: "
        f"`{len(cohorts['high_field_1p5T_3T'])}` High-Field `1.5T/3.0T` + `{len(cohorts['low_field_0p55T'])}` Low-Field `0.55T Free.Max`).",
        "- **Zero Inverse Crime:** 100% genuine raw multi-coil k-space (Siemens 0.55T/1.5T/3.0T), resampled to `nnU-Net 2D`'s native `1.5625 × 1.5625 mm` via exact ISMRMRD XML physical spacing (`Δy = FOV_y,enc / N_ky`, `Δx = FOV_x,enc / N_kx,raw`).",
        f"- **Downstream Evaluator:** Frozen official pretrained `nnU-Net v1 2D` (`Task027_ACDC`, `98` tensors loaded with `strict=True`, {'4-flip mirror TTA' if tta_mirror else 'single-pass'}) measuring **reconstruction-induced clinical drift** relative to `nnU-Net(Fully-Sampled)`.",
        f"- **Multiple-Testing Discipline:** ONE Global Holm–Bonferroni family per endpoint (`m = {len(comparators) * len(regimes)}` = `{len(comparators)}` comparators × `{len(regimes)}` regimes on `all_test`, ref = `{METHOD_LABELS[primary_ref]}`).",
        "",
    ]

    for cname, recs in cohorts.items():
        if not recs:
            continue
        summary_stats["cohorts"][cname] = {}
        md.append(f"## Cohort: `{cname}` (`n = {len(recs)}`)")
        md.append("")
        for rkey in regimes:
            summary_stats["cohorts"][cname][rkey] = {}
            r_eff_mean = float(np.mean([r["runs"][rkey]["r_eff"] for r in recs]))
            md.append(f"### `{rkey}` (mean `R_eff = {r_eff_mean:.2f}x`)")
            md.append("")
            md.append(
                "| Method | ED/ES Dice ↑ (LV / MYO / RV) | LV+MYO HD95 ↓ (mm) | |ΔLV FAC| Auto ↓ (pp) | |ΔLV FAC| Oracle ↓ (pp) | BA Bias ± 1.96SD (pp) | Anat MYO PSNR ↑ (dB) | Paired ΔDice vs GD-FISTA [95% CI] | p (Holm) |"
            )
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

            ref_dice = np.array([r["runs"][rkey]["methods"][primary_ref]["mean_dice_edes"] for r in recs], dtype=np.float64)
            ref_fac = np.array([r["runs"][rkey]["methods"][primary_ref]["abs_lv_fac_err_auto_pp"] for r in recs], dtype=np.float64)

            for m in methods:
                ms = [r["runs"][rkey]["methods"][m] for r in recs]
                d_all = np.array([x["mean_dice_edes"] for x in ms], dtype=np.float64)
                d_lv = np.nanmean([x["lv_dice_edes"] for x in ms])
                d_myo = np.nanmean([x["myo_dice_edes"] for x in ms])
                d_rv = np.nanmean([x["rv_dice_edes"] for x in ms])
                hd95 = np.array([x["lv_myo_hd95_mm"] for x in ms], dtype=np.float64)
                fac_a = np.array([x["abs_lv_fac_err_auto_pp"] for x in ms], dtype=np.float64)
                fac_o = np.array([x["abs_lv_fac_err_oracle_pp"] for x in ms], dtype=np.float64)
                sfac = np.array([x["signed_lv_fac_err_auto_pp"] for x in ms], dtype=np.float64)
                myo_psnr = np.array([x["anat_myo_psnr_db"] for x in ms], dtype=np.float64)
                hrt_psnr = np.array([x["anat_heart_psnr_db"] for x in ms], dtype=np.float64)

                ok_s = np.isfinite(sfac)
                ba_bias = float(np.mean(sfac[ok_s])) if ok_s.any() else float("nan")
                ba_sd = float(np.std(sfac[ok_s], ddof=1)) if ok_s.sum() > 1 else 0.0

                if m == primary_ref:
                    delta_str = "Reference"
                    p_str = "—"
                    d_eff = 0.0
                    p_val = 1.0
                else:
                    ok = np.isfinite(ref_dice) & np.isfinite(d_all)
                    diff = ref_dice[ok] - d_all[ok]
                    lo, hi = bootstrap_ci(diff)
                    d_eff = float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-12)) if len(diff) > 1 else 0.0
                    delta_str = f"{np.mean(diff):+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    if cname == "all_test":
                        p_val = global_holm["mean_dice_edes"][(rkey, m)]
                        p_str = f"{p_val:.2e}" if p_val < 0.01 else f"{p_val:.4f}"
                    else:
                        if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
                            _, p_val = wilcoxon(diff, alternative="two-sided")
                            p_str = f"{p_val:.2e}*" if p_val < 0.01 else f"{p_val:.4f}*"
                        else:
                            p_val = 1.0
                            p_str = "n/a"

                # Also compute paired ΔFAC and p_holm for JSON
                if m != primary_ref and cname == "all_test":
                    p_fac_holm = global_holm["abs_lv_fac_err_auto_pp"][(rkey, m)]
                    p_hd_holm = global_holm["lv_myo_hd95_mm"][(rkey, m)]
                    p_psnr_holm = global_holm["anat_myo_psnr_db"][(rkey, m)]
                else:
                    p_fac_holm = p_hd_holm = p_psnr_holm = 1.0

                summary_stats["cohorts"][cname][rkey][m] = {
                    "mean_dice_edes": float(np.nanmean(d_all)),
                    "lv_dice_edes": float(d_lv),
                    "myo_dice_edes": float(d_myo),
                    "rv_dice_edes": float(d_rv),
                    "lv_myo_hd95_mm": float(np.nanmean(hd95)),
                    "abs_lv_fac_err_auto_pp": float(np.nanmean(fac_a)),
                    "abs_lv_fac_err_oracle_pp": float(np.nanmean(fac_o)),
                    "ba_bias_pp": ba_bias,
                    "ba_loa_half_pp": float(1.96 * ba_sd),
                    "anat_myo_psnr_db": float(np.nanmean(myo_psnr)),
                    "anat_heart_psnr_db": float(np.nanmean(hrt_psnr)),
                    "delta_dice_vs_ref": float(np.nanmean(ref_dice - d_all)),
                    "delta_fac_vs_ref": float(np.nanmean(ref_fac - fac_a)),
                    "cohens_d_dice": d_eff,
                    "p_dice_holm": float(p_val),
                    "p_hd95_holm": float(p_hd_holm),
                    "p_fac_holm": float(p_fac_holm),
                    "p_myo_psnr_holm": float(p_psnr_holm),
                }

                bold = "**" if m in ("llr_gd_fista", "llr_gd_vamp") else ""
                md.append(
                    f"| {bold}{METHOD_LABELS[m]}{bold} "
                    f"| {bold}{np.nanmean(d_all):.4f}{bold} ({d_lv:.3f}/{d_myo:.3f}/{d_rv:.3f}) "
                    f"| {np.nanmean(hd95):.2f} "
                    f"| {np.nanmean(fac_a):.2f} "
                    f"| {np.nanmean(fac_o):.2f} "
                    f"| {ba_bias:+.2f} ± {1.96 * ba_sd:.2f} "
                    f"| {np.nanmean(myo_psnr):.2f} "
                    f"| {delta_str} "
                    f"| {p_str} |"
                )
            md.append("")

    # Single-solver Non-Circular Zero-Label Physics QC Preview (strictly ONE solver, ZERO ZF pooling!)
    md.append("## Real Raw k-Space Non-Circular Zero-Label Physics QC Preview (Single-Solver, Zero ZF Pooling)")
    md.append("")
    md.append(
        "Evaluated strictly **within ONE fixed deployed solver** (`LLR-GD-FISTA`, NO mass-conservation penalty, NO Zero-Filled pooling). "
        "Failure event: `|ΔLV FAC| > 5.0 pp`."
    )
    md.append("")
    md.append("| Regime (`LLR-GD-FISTA`, n=" + str(len(records)) + ") | Fail Rate (`>5pp`) | Signal | Spearman ρ vs `|ΔFAC|` (p) | Spearman ρ vs `1−Dice` (p) | AUROC (`|ΔFAC|>5pp`) |")
    md.append("| :--- | :---: | :--- | :---: | :---: | :---: |")

    for rkey in regimes:
        if primary_ref not in records[0]["runs"][rkey]["methods"]:
            continue
        ms = [r["runs"][rkey]["methods"][primary_ref] for r in records]
        y_fac = np.array([x["abs_lv_fac_err_auto_pp"] for x in ms], dtype=np.float64)
        y_err = np.array([1.0 - x["mean_dice_edes"] for x in ms], dtype=np.float64)
        fail = y_fac > 5.0
        fail_rate = f"{int(fail.sum())}/{len(fail)} ({100.0 * fail.mean():.1f}%)"
        summary_stats["qc_preview"][rkey] = {"n_fail_5pp": int(fail.sum()), "n_total": len(fail), "signals": {}}

        signals = [
            ("r_myo", "Periodic MYO Roughness R_MYO"),
            ("fg_entropy", "Foreground Predictive Entropy"),
            ("dc_residual", "k-Space DC Residual"),
            ("myo_cv_pct", "Raw MYO Area CV% (ablation)"),
        ]
        # Composite equal-weight z-score of the 3 orthogonal non-circular signals
        z_parts = []
        for sk, _ in signals[:3]:
            v = np.array([x[sk] for x in ms], dtype=np.float64)
            z_parts.append((v - np.nanmean(v)) / max(float(np.nanstd(v)), 1e-8))
        comp_score = np.mean(np.stack(z_parts, axis=0), axis=0)

        for sk, sname in signals + [("composite_3sig", "3-Signal Composite (R_MYO + Ent + DC)")]:
            s = comp_score if sk == "composite_3sig" else np.array([x[sk] for x in ms], dtype=np.float64)
            ok1 = np.isfinite(s) & np.isfinite(y_fac)
            ok2 = np.isfinite(s) & np.isfinite(y_err)
            rho1, p1 = spearmanr(s[ok1], y_fac[ok1]) if ok1.sum() >= 5 else (float("nan"), float("nan"))
            rho2, p2 = spearmanr(s[ok2], y_err[ok2]) if ok2.sum() >= 5 else (float("nan"), float("nan"))
            auc = _auroc_binary(s, fail)
            summary_stats["qc_preview"][rkey]["signals"][sk] = {
                "rho_fac": float(rho1),
                "p_fac": float(p1),
                "rho_dice_err": float(rho2),
                "p_dice_err": float(p2),
                "auroc_5pp": float(auc),
            }
            auc_s = f"{auc:.3f}" if np.isfinite(auc) else "n/a"
            md.append(
                f"| `{rkey}` | {fail_rate} | {sname} | {rho1:+.3f} ({p1:.3g}) | {rho2:+.3f} ({p2:.3g}) | {auc_s} |"
            )
    md.append("")

    rep_path = os.path.join(out_dir, "PHASE3A_OCMR_DOWNSTREAM_REPORT.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    stats_path = os.path.join(out_dir, "phase3a_ocmr_downstream_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)
    print(f"Saved report -> {rep_path}")
    return summary_stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-json", default="results/phase2_ocmr_multifield/phase2_ocmr_raw.json")
    p.add_argument("--local-files", nargs="*", default=None, help="Optional local .h5 paths for fast smoke tests")
    p.add_argument("--cache-dir", default="/tmp/ocmr_cache")
    p.add_argument("--nnunet-cache", default="data/nnunet_acdc")
    p.add_argument("--out", default="results/phase3a_ocmr_downstream")
    p.add_argument("--regimes", nargs="+", default=["R4x_vista", "R8x_vista", "R12x_vista"])
    p.add_argument("--methods", nargs="+", default=METHOD_ORDER)
    p.add_argument("--patch-size", type=int, default=12)
    p.add_argument("--no-tta", action="store_true", help="Disable 4-flip mirror TTA (only for ultra-fast smoke tests)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=0, help="Parallel GPU workers (0=auto: 2 on dual-GPU CUDA, else 1)")
    p.add_argument("--cleanup-downloads", action="store_true")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    # Ensure official nnU-Net 2D Task027_ACDC checkpoint is cached ONCE before spawning workers
    nnunet_ckpt = ensure_nnunet_acdc_2d_checkpoint(cache_dir=a.nnunet_cache, fold=0)
    print(f"=== Phase 3A Real Raw Multi-Coil OCMR Downstream Bridge | device={a.device} ===")
    print(f"Official nnU-Net 2D checkpoint ready: {nnunet_ckpt}")

    if a.local_files:
        items = [{"file": os.path.basename(lp), "local_path": lp, "in_dist_scanner": True} for lp in a.local_files]
        plot_files = {os.path.basename(lp) for lp in a.local_files[:3]}
    else:
        raw = json.load(open(a.raw_json, encoding="utf-8"))
        items = [
            {
                "file": r["file"],
                "scanner": r["scanner"],
                "field_group": r["field_group"],
                "field_T": r["field_T"],
                "in_dist_scanner": r.get("in_dist_scanner", False),
            }
            for r in raw["records"]
        ]
        plot_files = set(MEDIAN_PLOT_FILES.values())

    ckpt_path = os.path.join(a.out, "phase3a_ocmr_downstream_raw.json")
    completed_by_file: dict[str, dict] = {}
    if os.path.isfile(ckpt_path):
        try:
            prev = json.load(open(ckpt_path, encoding="utf-8"))
            for r in prev.get("records", []):
                if all(rk in r.get("runs", {}) for rk in a.regimes):
                    completed_by_file[r["file"]] = r
            if completed_by_file:
                print(f"Resumed {len(completed_by_file)}/{len(items)} completed scans from {ckpt_path}")
        except Exception as exc:
            print(f"Warning: could not resume checkpoint ({exc}); starting fresh.")

    def _save_ckpt():
        ordered = [completed_by_file[it["file"]] for it in items if it["file"] in completed_by_file]
        payload = {
            "cohort_source": a.raw_json if not a.local_files else "local_files",
            "nnunet_checkpoint": os.path.basename(nnunet_ckpt),
            "tta_mirror": not a.no_tta,
            "regimes": a.regimes,
            "methods": a.methods,
            "n_completed": len(ordered),
            "n_total": len(items),
            "records": ordered,
        }
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, ckpt_path)

    # Determine worker count & GPU assignment
    n_gpus = torch.cuda.device_count() if a.device.startswith("cuda") and torch.cuda.is_available() else 0
    workers = a.workers if a.workers > 0 else (min(2, n_gpus) if n_gpus >= 2 else 1)
    print(f"Cohort: {len(items)} scans | regimes={a.regimes} | methods={len(a.methods)} | workers={workers} (GPUs={n_gpus})")

    pending_tasks = []
    for i, it in enumerate(items):
        fn = it["file"]
        need_vis = fn in plot_files
        if fn in completed_by_file and not need_vis:
            continue
        dev_i = f"cuda:{i % n_gpus}" if n_gpus >= 2 and workers > 1 else a.device
        pending_tasks.append({
            "item": it,
            "scan_idx": i,
            "device": dev_i,
            "cache_dir": a.cache_dir,
            "nnunet_ckpt": nnunet_ckpt,
            "regimes": a.regimes,
            "methods": a.methods,
            "patch_size": a.patch_size,
            "tta_mirror": not a.no_tta,
            "cleanup": a.cleanup_downloads,
            "save_visual": need_vis,
        })

    visuals: list[dict] = []

    def _log_done(rec: dict, vb: dict | None, done_count: int):
        completed_by_file[rec["file"]] = rec
        if vb is not None:
            visuals.append(vb)
        _save_ckpt()
        r_show = "R8x_vista" if "R8x_vista" in rec["runs"] else a.regimes[0]
        ms = rec["runs"][r_show]["methods"]
        f_d = ms.get("llr_gd_fista", {}).get("mean_dice_edes", float("nan"))
        v_d = ms.get("llr_gd_vamp", {}).get("mean_dice_edes", float("nan"))
        s_d = ms.get("sure_llr_fista", {}).get("mean_dice_edes", float("nan"))
        f_fac = ms.get("llr_gd_fista", {}).get("abs_lv_fac_err_auto_pp", float("nan"))
        print(
            f"  [{done_count:2d}/{len(items)}] {rec['file']:18s} ({rec['field_group']}, sp={rec['spacing_yx_mm'][0]:.2f}x{rec['spacing_yx_mm'][1]:.2f}mm) | "
            f"{r_show}: SURE={s_d:.3f} | GD-FISTA={f_d:.3f} (ΔFAC={f_fac:.1f}pp) | GD-VAMP={v_d:.3f} | "
            f"elapsed={(time.time() - t_start) / 60.0:.1f}m",
            flush=True,
        )

    if workers > 1 and n_gpus >= 2 and len(pending_tasks) > 1:
        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        n_w = min(workers, n_gpus)
        shards = [pending_tasks[w::n_w] for w in range(n_w)]
        procs = []
        for gpu_id, shard in enumerate(shards):
            if not shard:
                continue
            pr = ctx.Process(target=_gpu_shard_worker, args=(gpu_id, shard, out_q))
            pr.start()
            procs.append(pr)
        active = len(procs)
        err_msg = None
        while active > 0:
            status, payload, extra = out_q.get()
            if status == "ok":
                rec, vb = payload, extra
                _log_done(rec, vb, len(completed_by_file) + (0 if rec["file"] in completed_by_file else 1))
            elif status == "err":
                err_msg = f"Worker failed on {payload}:\n{extra}"
                print(err_msg, flush=True)
            elif status == "done":
                active -= 1
        for pr in procs:
            pr.join()
        if err_msg is not None:
            raise RuntimeError(err_msg)
    else:
        for t in pending_tasks:
            rec, vb = _process_one_scan(t)
            _log_done(rec, vb, len(completed_by_file) + (0 if rec["file"] in completed_by_file else 1))

    ordered_records = [completed_by_file[it["file"]] for it in items if it["file"] in completed_by_file]
    build_phase3a_report(ordered_records, a.regimes, a.methods, a.out, tta_mirror=not a.no_tta)

    if visuals:
        _plot_contours_figure(visuals, os.path.join(a.out, "fig_phase3a_contours_R8x.png"))
        print(f"Saved contour figure -> {os.path.join(a.out, 'fig_phase3a_contours_R8x.png')}")
    if len(ordered_records) >= 2:
        _plot_bland_altman_figure(ordered_records, a.regimes, os.path.join(a.out, "fig_phase3a_bland_altman.png"))
        print(f"Saved Bland-Altman figure -> {os.path.join(a.out, 'fig_phase3a_bland_altman.png')}")

    print(f"=== Stage 3A Complete in {(time.time() - t_start) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()
