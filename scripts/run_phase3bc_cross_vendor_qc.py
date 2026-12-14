"""Phase 3B + 3C: Zero-Shot Cross-Vendor Clinical Validation (M&Ms-1/2 + ACDC) & Non-Circular DeLong Physics QC Audit.

Stage 3B — Cross-Vendor Clinical Fidelity vs. Radiologist Ground Truth (Zero Inverse Crime):
  - Evaluates strictly zero-shot multi-vendor cohorts (M&Ms-1 + M&Ms-2 across Siemens, Philips,
    GE, Canon; plus optional ACDC strictly excluding `patient051`) under physically realistic
    Anti-Shimron multi-coil k-space simulation:
      * Spatiotemporally varying multi-harmonic pulsatile blood-flow phase phi(x,y,t)
        (defeating the Unitary-Phase Fallacy; matching real 1.5T/3.0T OCMR 1.2x-1.5x SV lift)
      * 8-coil Biot-Savart circular array with non-diagonal neighbor-coupled coil noise
        covariance Psi (rho = 0.30, SNR = 20 dB) so multi-coil pre-whitening is exercised
      * Explicit per-vendor k-space zero-padding support audit (Shimron et al., PNAS 2022)
      * Strictly zero-leakage per-slice pre-whitening & Walsh VBC coil estimation from `k_under`
  - Frozen official pretrained `nnU-Net 2D` (`Task027_ACDC`, 98 tensors, `strict=True`, FP16 AMP,
    4-flip TTA) evaluates 3D ED/ES RV/MYO/LV Dice, physical 3D HD95 (mm), Automated & Oracle-Frame
    LV/RV EF, MYO Mass, Bland-Altman Bias +/- 1.96 SD, and 3-class Heart-Failure EF Cohen's kappa
    against expert radiologist manual labels across `full_1x`, `R4x_snr20`, and `R8x_snr20`.

Stage 3C — Lean Non-Circular Zero-Label Physics QC Audit (Exact DeLong Tests & Nested CV):
  - Strictly within ONE fixed deployed reconstructor (`LLR-GD-FISTA` at `R4x` and `R8x` separately;
    ZERO Zero-Filled pooling, ZERO mass-conservation optimization) on unmodified 4D predictions.
  - 3 orthogonal zero-label signals (`r_myo`, `fg_entropy`, `dc_residual`) evaluated via leakage-free
    Nested Stratified 5-Fold CV against radiologist-GT clinical failure (`|Delta LV EF| > 5 pp`,
    `> 10 pp`, and `Mean ED/ES Dice < 0.80`) with exact DeLong AUROC + 95% CI, paired DeLong tests
    vs Entropy-only and raw `MYO CV%`, AUPRC, Sens@95%Spec, PPV/NPV, and ECE calibration.
  - Targeted M&Ms-2 Congenital Shunt/Regurgitation Ablation (`TOF, TR, CIA/ASD` vs non-shunt)
    demonstrating why universal `|SV_LV - SV_RV|` false-flags genuine congenital heart disease.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import queue
import time
import traceback
from collections import Counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wilcoxon

from inr4d.clinical.biomarkers import compute_cycle_volumes
from inr4d.clinical.qc_audit import (
    delong_paired_test,
    delong_roc_ci,
    evaluate_single_signal_qc,
    nested_cv_qc_audit,
)
from inr4d.data import acdc as A
from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.mnms import MnMsCase, find_mnms_cases, load_mnms_case
from inr4d.evaluation.geometry import compare as geom_compare
from inr4d.models.nnunet2d import (
    ensure_nnunet_acdc_2d_checkpoint,
    load_nnunet_acdc_2d,
    predict_volume_4d_nnunet,
)
from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    audit_kspace_support,
    estimate_coil_maps_walsh,
    ifft2c_torch,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
    simulate_realistic_multicoil,
)
from inr4d.recon.vamp import (
    kt_linear_multicoil_recon,
    kt_pca_multicoil_recon,
    llr_fista_recon,
    llr_gd_fista_recon,
    llr_gd_vamp_recon,
    sure_llr_fista_recon,
    zf_multicoil_recon,
)
from scripts.build_phase2_publication_tables import bootstrap_ci, holm_bonferroni


FORBIDDEN_TEST_IDS = {"patient051"}  # Hard stop rule: never include tuning patient051 in held-out test splits!

CONGENITAL_SHUNT_CODES = {"TOF", "TR", "TRI", "CIA", "ASD", "FALL", "FALLOT"}

REGIME_SPECS = {
    "full_1x_snr20": {"r_target": 1.0, "snr_db": 20.0, "oracle_c": 0.20},
    "R4x_snr20": {"r_target": 4.0, "snr_db": 20.0, "oracle_c": 0.20},
    "R8x_snr20": {"r_target": 8.0, "snr_db": 20.0, "oracle_c": 0.20},
    "R4x_snr15": {"r_target": 4.0, "snr_db": 15.0, "oracle_c": 0.20},
}

DEFAULT_METHODS = [
    "zero_filled",
    "kt_pca",
    "llr_fista_oracle",
    "sure_llr_fista",
    "llr_gd_fista",
]

METHOD_LABELS = {
    "full_1x": "Fully-Sampled (1x, 20 dB)",
    "zero_filled": "Zero-Filled",
    "kt_pca": "k-t PCA",
    "llr_fista_oracle": "BART LLR (Val Oracle)",
    "sure_llr_fista": "SURE-LLR (Fair)",
    "llr_gd_fista": "LLR-GD-FISTA (Ours)",
    "llr_gd_vamp": "LLR-GD-VAMP (Ours)",
}


def norm_vendor(v: str) -> str:
    vl = (v or "Unknown").strip().lower()
    if "siemens" in vl or vl == "a":
        return "Siemens"
    if "philips" in vl or vl == "b":
        return "Philips"
    if "ge" in vl or "general electric" in vl or vl == "c":
        return "GE"
    if "canon" in vl or "toshiba" in vl or vl == "d":
        return "Canon"
    return v or "Unknown"


def _is_congenital_shunt(pathology: str) -> bool:
    up = (pathology or "").strip().upper()
    tokens = set(up.replace("/", " ").replace("-", " ").replace(",", " ").split())
    if tokens & {"TOF", "TR", "TRI", "CIA", "ASD", "FALL", "FALLOT"}:
        return True
    return any(phrase in up for phrase in ("FALLOT", "TRICUSPID", "INTER-ATRIAL", "SHUNT"))


def _ef_class(ef: float) -> int:
    """Clinical ESC/AHA 3-class EF category: 0=HFrEF (<40%), 1=HFmrEF (40-50%), 2=HFpEF (>=50%)."""
    if ef < 40.0:
        return 0
    if ef < 50.0:
        return 1
    return 2


def _cohens_kappa_3class(y_true: list[int], y_pred: list[int]) -> float:
    n = len(y_true)
    if n < 2:
        return float("nan")
    cm = np.zeros((3, 3), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1.0
    po = float(np.trace(cm) / n)
    pe = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / (n * n))
    if 1.0 - pe <= 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def _circular_frame_dist(a: int, b: int, T: int) -> int:
    d = abs(int(a) - int(b)) % max(int(T), 1)
    return int(min(d, T - d))


def _periodic_roughness(curve: np.ndarray, scale: float) -> float:
    arr = np.asarray(curve, dtype=np.float64)
    if arr.size < 4 or scale <= 1e-8:
        return float("nan")
    d2 = (np.roll(arr, -1) - 2.0 * arr + np.roll(arr, 1)) / float(scale)
    return float(np.sqrt(np.mean(d2 * d2)))


def _discover_cases(
    mnms_root: str | None,
    acdc_root: str | None,
    per_vendor: int,
    max_cases: int,
    seed: int,
) -> list[dict]:
    """Build deterministic stratified multi-vendor cohort (strictly zero-shot on M&Ms-1/2; excludes patient051)."""
    rng = np.random.default_rng(seed)
    pool: list[dict] = []

    if mnms_root and os.path.isdir(mnms_root):
        raw_mnms = find_mnms_cases(mnms_root, require_gt=True)
        # Stratify by (dataset, vendor) so both M&Ms-1 (4 vendors incl. Canon) and M&Ms-2 (RV pathologies) are rich
        buckets: dict[tuple[str, str], list[MnMsCase]] = {}
        for c in raw_mnms:
            v = norm_vendor(c.vendor)
            buckets.setdefault((c.dataset, v), []).append(c)

        # Allocate evenly across vendors; keep all cases from rarer vendors (e.g. Canon/GE) first
        by_vendor: dict[str, list[MnMsCase]] = {}
        for c in raw_mnms:
            by_vendor.setdefault(norm_vendor(c.vendor), []).append(c)

        selected_mnms: list[MnMsCase] = []
        for v in sorted(by_vendor):
            # Split vendor quota roughly 50/50 between mnms1 and mnms2 when both exist
            v_m1 = [c for c in by_vendor[v] if c.dataset == "mnms1"]
            v_m2 = [c for c in by_vendor[v] if c.dataset == "mnms2"]
            v_m1.sort(key=lambda x: x.case_id)
            v_m2.sort(key=lambda x: x.case_id)
            if v_m1 and v_m2:
                q2 = min(len(v_m2), per_vendor // 2)
                q1 = min(len(v_m1), per_vendor - q2)
                # Backfill if one dataset had fewer cases than half
                if q1 + q2 < per_vendor:
                    q2 = min(len(v_m2), per_vendor - q1)
                idx1 = sorted(rng.choice(len(v_m1), size=q1, replace=False).tolist()) if q1 > 0 else []
                idx2 = sorted(rng.choice(len(v_m2), size=q2, replace=False).tolist()) if q2 > 0 else []
                selected_mnms.extend([v_m1[i] for i in idx1] + [v_m2[i] for i in idx2])
            else:
                v_all = v_m1 + v_m2
                q = min(len(v_all), per_vendor)
                idx = sorted(rng.choice(len(v_all), size=q, replace=False).tolist()) if q > 0 else []
                selected_mnms.extend([v_all[i] for i in idx])

        for c in selected_mnms:
            pool.append({
                "case_id": f"{c.dataset}_{c.case_id}",
                "raw_id": c.case_id,
                "dataset": c.dataset,
                "vendor": norm_vendor(c.vendor),
                "centre": c.centre,
                "pathology": c.pathology,
                "is_congenital_shunt": _is_congenital_shunt(c.pathology),
                "mnms_case": c.__dict__,
            })

    if acdc_root:
        raise ValueError(
            "Phase 3B/3C requires strictly external zero-shot M&Ms-1/2 only "
            "(ACDC overlaps with pretrained nnU-Net Task027_ACDC fold_0 training set)."
        )

    # Always interleave vendors round-robin (Canon, GE, Philips, Siemens, ...) so no single
    # vendor (e.g. 512x512 Canon) front-loads the queue and partial checkpoints stay balanced!
    by_v: dict[str, list[dict]] = {}
    for item in pool:
        by_v.setdefault(item["vendor"], []).append(item)
    limit = max_cases if (max_cases > 0 and len(pool) > max_cases) else len(pool)
    interleaved: list[dict] = []
    idx_v = {v: 0 for v in sorted(by_v)}
    while len(interleaved) < limit:
        progressed = False
        for v in sorted(by_v):
            if idx_v[v] < len(by_v[v]) and len(interleaved) < limit:
                interleaved.append(by_v[v][idx_v[v]])
                idx_v[v] += 1
                progressed = True
        if not progressed:
            break
    pool = interleaved

    # Hard assertion: patient051 NEVER allowed!
    for item in pool:
        assert item["raw_id"] not in FORBIDDEN_TEST_IDS, f"Forbidden leakage case detected: {item['raw_id']}"

    return pool


def _load_case_yxzt(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, tuple[float, float, float]]:
    """Load 4D cine + 3D ED/ES radiologist GT oriented to `[H=Y, W=X, D=Z, T]` with spacing `(sy, sx, sz)`."""
    if item["dataset"] in ("mnms1", "mnms2"):
        mc = MnMsCase(**item["mnms_case"])
        vol, gt_ed, gt_es, ed_idx, es_idx = load_mnms_case(mc, remap_to_acdc=True)
        data, sp = vol.data, vol.spacing
    elif item["dataset"] == "acdc":
        pd = item["acdc_dir"]
        vol = A.load_acdc_patient(pd)
        labs = S.load_labels(pd)
        info = S.read_info(pd)
        # Resolve ED/ES indices from Info.cfg (1-based) or LV count fallback
        ed_cfg = int(info["ED"]) - 1 if "ED" in info else None
        es_cfg = int(info["ES"]) - 1 if "ES" in info else None
        if ed_cfg in labs and es_cfg in labs:
            ed_idx, es_idx = ed_cfg, es_cfg
        else:
            lvs = sorted([(int((lab == 3).sum()), fr) for fr, lab in labs.items()], reverse=True)
            ed_idx, es_idx = lvs[0][1], lvs[-1][1]
        gt_ed = labs[ed_idx]
        gt_es = labs[es_idx]
        data, sp = vol.data, vol.spacing
    else:
        raise ValueError(f"Unknown dataset: {item['dataset']}")

    # Match nnU-Net v1 SimpleITK (Y, X, Z) axis convention (verified 0.9891 Dice on ACDC!)
    vol_yxzt = np.transpose(data, (1, 0, 2, 3)).astype(np.float32, copy=False)
    gt_ed_yxz = np.transpose(gt_ed, (1, 0, 2)).astype(np.uint8, copy=False)
    gt_es_yxz = np.transpose(gt_es, (1, 0, 2)).astype(np.uint8, copy=False)
    spacing_yxz = (float(sp[1]), float(sp[0]), float(sp[2]))
    return vol_yxzt, gt_ed_yxz, gt_es_yxz, int(ed_idx), int(es_idx), spacing_yxz


def _compute_dc_residual(
    x_hat: np.ndarray,
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    device: torch.device,
) -> float:
    with torch.no_grad():
        x_t = torch.as_tensor(x_hat, dtype=torch.complex64, device=device)
        y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=device)
        m_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
        s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=device)
        op = MultiCoilKTOperator(s_t, m_t)
        pred_k = op.forward(x_t)
        num = torch.linalg.norm((pred_k - y_t).reshape(-1)).item()
        den = max(torch.linalg.norm(y_t.reshape(-1)).item(), 1e-12)
        return float(num / den)


def _rss_from_xhat(x_hat: np.ndarray, smaps: np.ndarray) -> np.ndarray:
    coil_rss_scale = np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0) + 1e-12).astype(np.float32)
    return (np.abs(x_hat).astype(np.float32) * coil_rss_scale[:, :, None]).astype(np.float32)


def _whitening_inv_gain(W_mat: np.ndarray) -> float:
    """Scalar inverse gain restoring consistent physical inter-slice intensity units after pre-whitening."""
    W = np.asarray(W_mat, dtype=np.complex128)
    C = max(W.shape[0], 1)
    mean_pow = float(np.real(np.trace(W.conj().T @ W))) / float(C)
    return 1.0 / math.sqrt(mean_pow) if mean_pow > 1e-24 else 1.0


def _reconstruct_slice(
    method: str,
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    oracle_c: float,
    patch_size: int,
    seed: int,
    device: torch.device,
    warm_start: torch.Tensor | None = None,
) -> tuple[np.ndarray, float]:
    t0 = time.time()
    sw = math.sqrt(max(float(noise_var), 1e-12))
    if method == "zero_filled":
        return zf_multicoil_recon(k_under, mask, smaps, density_comp=True, device=device), time.time() - t0
    if method == "kt_pca":
        res = kt_pca_multicoil_recon(
            k_under, mask, smaps, noise_var=noise_var, max_iter=30, device=device, warm_start=warm_start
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
            warm_start=warm_start,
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
            warm_start=warm_start,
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
            warm_start=warm_start,
        )
        return res["reconstructed"], res["seconds"]
    if method == "llr_gd_vamp":
        res = llr_gd_vamp_recon(
            k_under, mask, smaps,
            noise_var=noise_var,
            patch_size=patch_size,
            max_iter=14,
            cg_iters=6,
            n_hutch_probes=2,
            use_g_map=True,
            device=device,
            seed=seed,
            warm_start=warm_start,
        )
        return res["reconstructed"], res["seconds"]
    raise ValueError(f"Unknown method: {method}")


def _evaluate_4d_vs_radiologist_gt(
    pred_4d: np.ndarray,
    gt_ed: np.ndarray,
    gt_es: np.ndarray,
    ed_gt: int,
    es_gt: int,
    spacing_yxz: tuple[float, float, float],
    gt_bm: dict,
    fg_entropy: float,
    dc_residual: float,
    recon_seconds: float,
    seg_seconds: float,
) -> dict[str, Any]:
    """Evaluate 4D predicted segmentation against expert radiologist 3D ED/ES labels."""
    T = pred_4d.shape[3]
    # 1. Automated ED/ES clinical volumetry & Oracle-GT-frame volumetry
    bm_auto = compute_cycle_volumes(pred_4d, spacing_yxz)
    bm_ora = compute_cycle_volumes(pred_4d, spacing_yxz, ed_idx=ed_gt, es_idx=es_gt)

    gt_lv_ef = float(gt_bm["lv_ef_pct"])
    gt_rv_ef = float(gt_bm["rv_ef_pct"])
    gt_myo_g = float(gt_bm["myo_mass_ed_g"])

    lv_ef_auto = float(bm_auto["lv_ef_pct"])
    lv_ef_ora = float(bm_ora["lv_ef_pct"])
    rv_ef_auto = float(bm_auto["rv_ef_pct"])
    signed_lv_ef_auto = lv_ef_auto - gt_lv_ef
    signed_lv_ef_ora = lv_ef_ora - gt_lv_ef
    signed_rv_ef_auto = rv_ef_auto - gt_rv_ef

    # 2. Exact 3D anatomical overlap (Dice) & physical 3D surface error (HD95 mm) at ED & ES
    dices = {}
    hd95s = {}
    n_undefined_hd95 = 0
    for cname, code in (("rv", 1), ("myo", 2), ("lv", 3)):
        ds, hs = [], []
        for fr, gt3 in ((ed_gt, gt_ed), (es_gt, gt_es)):
            g_m = gt3 == code
            if int(g_m.sum()) < 20:
                continue
            p_m = pred_4d[..., fr] == code
            cmp = geom_compare(p_m, g_m, spacing=spacing_yxz)
            ds.append(float(cmp["dice"]))
            if np.isfinite(cmp["hd95"]):
                hs.append(float(cmp["hd95"]))
            else:
                n_undefined_hd95 += 1
        dices[cname] = float(np.mean(ds)) if ds else float("nan")
        hd95s[cname] = float(np.mean(hs)) if hs else float("nan")

    valid_d = [v for v in dices.values() if np.isfinite(v)]
    valid_h = [v for v in hd95s.values() if np.isfinite(v)]

    # 3. Non-Circular Zero-Label Physics QC Signals on unmodified 4D predictions
    myo_curve = np.asarray(bm_auto["curves"]["myo_g"], dtype=np.float64)
    lv_curve = np.asarray(bm_auto["curves"]["lv_ml"], dtype=np.float64)
    myo_mean = float(np.mean(myo_curve))
    r_myo = _periodic_roughness(myo_curve, myo_mean) if myo_mean > 0.5 else 1.0
    r_lv = _periodic_roughness(lv_curve, max(float(bm_auto["lv_edv_ml"]), 1.0)) if bm_auto["lv_edv_ml"] > 1.0 else 1.0

    # Targeted M&Ms-2 congenital shunt ablation feature (explicitly NOT in universal QC score!)
    lv_sv = float(bm_auto["lv_sv_ml"])
    rv_sv = float(bm_auto["rv_sv_ml"])
    lv_rv_sv_mismatch = abs(lv_sv - rv_sv) / max(abs(lv_sv), abs(rv_sv), 1.0)

    return {
        "rv_dice_edes": dices["rv"],
        "myo_dice_edes": dices["myo"],
        "lv_dice_edes": dices["lv"],
        "mean_dice_edes": float(np.mean(valid_d)) if valid_d else float("nan"),
        "n_undefined_hd95": int(n_undefined_hd95),
        "rv_hd95_mm": hd95s["rv"],
        "myo_hd95_mm": hd95s["myo"],
        "lv_hd95_mm": hd95s["lv"],
        "mean_hd95_mm": float(np.mean(valid_h)) if valid_h else float("nan"),
        "lv_edv_ml": float(bm_auto["lv_edv_ml"]),
        "lv_esv_ml": float(bm_auto["lv_esv_ml"]),
        "lv_ef_auto_pct": lv_ef_auto,
        "lv_ef_oracle_pct": lv_ef_ora,
        "signed_lv_ef_err_auto_pp": float(signed_lv_ef_auto),
        "abs_lv_ef_err_auto_pp": float(abs(signed_lv_ef_auto)),
        "signed_lv_ef_err_oracle_pp": float(signed_lv_ef_ora),
        "abs_lv_ef_err_oracle_pp": float(abs(signed_lv_ef_ora)),
        "rv_ef_auto_pct": rv_ef_auto,
        "signed_rv_ef_err_auto_pp": float(signed_rv_ef_auto),
        "abs_rv_ef_err_auto_pp": float(abs(signed_rv_ef_auto)),
        "abs_lv_edv_err_ml": float(abs(bm_auto["lv_edv_ml"] - gt_bm["lv_edv_ml"])),
        "abs_lv_esv_err_ml": float(abs(bm_auto["lv_esv_ml"] - gt_bm["lv_esv_ml"])),
        "abs_myo_mass_err_g": float(abs(bm_auto["myo_mass_ed_g"] - gt_myo_g)),
        "ef_class_pred": _ef_class(lv_ef_auto),
        "ef_class_gt": _ef_class(gt_lv_ef),
        "ed_frame_shift": _circular_frame_dist(bm_auto["ed_frame"], ed_gt, T),
        "es_frame_shift": _circular_frame_dist(bm_auto["es_frame"], es_gt, T),
        # Non-circular 3-signal QC features
        "r_myo": float(r_myo),
        "r_lv": float(r_lv),
        "fg_entropy": float(fg_entropy),
        "dc_residual": float(dc_residual),
        # Ablation-only features
        "myo_cv_pct": float(bm_auto["myo_mass_cv_pct"]),
        "lv_rv_sv_mismatch": float(lv_rv_sv_mismatch),
        "recon_seconds": float(recon_seconds),
        "seg_seconds": float(seg_seconds),
    }


def _process_one_patient(task: dict) -> dict:
    """Process one 4D multi-vendor patient across all requested regimes & solvers on its pinned GPU."""
    item = task["item"]
    case_idx = int(task["case_idx"])
    dev = torch.device(task["device"])
    nnunet_ckpt = task["nnunet_ckpt"]
    regimes = task["regimes"]
    methods = task["methods"]
    run_vamp = bool(task["run_vamp"])
    n_coils = int(task["n_coils"])
    coil_corr = float(task["coil_corr"])
    flow_phase_rad = float(task["flow_phase_rad"])
    patch_size = int(task["patch_size"])
    tta_mirror = bool(task["tta_mirror"])
    use_amp = bool(task["use_amp"])

    vol_yxzt, gt_ed, gt_es, ed_gt, es_gt, sp_yxz = _load_case_yxzt(item)
    H, W, D, T = vol_yxzt.shape

    # Radiologist ground-truth 3D clinical biomarkers
    gt_stack2 = np.stack([gt_ed, gt_es], axis=-1)
    gt_bm = compute_cycle_volumes(gt_stack2, sp_yxz, ed_idx=0, es_idx=1)
    gt_lv_sv = float(gt_bm["lv_sv_ml"])
    gt_rv_sv = float(gt_bm["rv_sv_ml"])

    # Shimron k-space support audit on mid-ventricular slice
    k_audit = audit_kspace_support(vol_yxzt[:, :, D // 2, :])

    # Load frozen official nnU-Net 2D (or reuse cached model inside worker)
    model = task.get("_cached_model")
    if model is None:
        model = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=dev)

    rec: dict[str, Any] = {
        "case_id": item["case_id"],
        "raw_id": item["raw_id"],
        "dataset": item["dataset"],
        "vendor": item["vendor"],
        "centre": item["centre"],
        "pathology": item["pathology"],
        "is_congenital_shunt": bool(item["is_congenital_shunt"]),
        "shape_yxzt": [int(H), int(W), int(D), int(T)],
        "spacing_yxz_mm": [round(x, 4) for x in sp_yxz],
        "ed_gt": int(ed_gt),
        "es_gt": int(es_gt),
        "kspace_audit": k_audit,
        "gt_biomarkers": {
            "lv_edv_ml": float(gt_bm["lv_edv_ml"]),
            "lv_esv_ml": float(gt_bm["lv_esv_ml"]),
            "lv_sv_ml": gt_lv_sv,
            "lv_ef_pct": float(gt_bm["lv_ef_pct"]),
            "rv_edv_ml": float(gt_bm["rv_edv_ml"]),
            "rv_esv_ml": float(gt_bm["rv_esv_ml"]),
            "rv_sv_ml": gt_rv_sv,
            "rv_ef_pct": float(gt_bm["rv_ef_pct"]),
            "myo_mass_ed_g": float(gt_bm["myo_mass_ed_g"]),
            "gt_lv_rv_sv_mismatch": float(abs(gt_lv_sv - gt_rv_sv) / max(abs(gt_lv_sv), abs(gt_rv_sv), 1.0)),
        },
        "runs": {},
    }

    # Volume-level foreground RMS ensures every slice z shares the exact same hardware thermal noise std
    fg_vol = vol_yxzt > np.percentile(vol_yxzt, 70)
    vol_sig_rms = (
        float(np.sqrt(np.mean(vol_yxzt[fg_vol] ** 2)))
        if np.any(fg_vol)
        else float(np.sqrt(np.mean(vol_yxzt ** 2)))
    )

    # Stream slice-by-slice with deterministic `sl_seed` so full_1x / R4x / R8x share bit-identical
    # noisy k-space without ever holding D x [C, H, W, T] multi-coil k-space in Host RAM (~12x lower RAM!).
    for rkey in regimes:
        spec = REGIME_SPECS[rkey]
        r_target = float(spec["r_target"])
        snr_db = float(spec["snr_db"])

        if r_target <= 1.01:
            # Fully-sampled 1x noisy multi-coil Roemer/SENSE optimal coil combination (apples-to-apples
            # 1-DOF noise floor vs SENSE solvers; avoids sqrt(C) uncombined RSS background bias!)
            t_r0 = time.time()
            rss_full = np.empty((H, W, D, T), dtype=np.float32)
            for z in range(D):
                sl_seed = 5000 + case_idx * 97 + z * 13 + int(round(snr_db))
                k_noisy, _, _, _ = simulate_realistic_multicoil(
                    vol_yxzt[:, :, z, :],
                    n_coils=n_coils,
                    snr_db=snr_db,
                    seed=sl_seed,
                    coil_corr=coil_corr,
                    flow_phase_rad=flow_phase_rad,
                    ref_sig_rms=vol_sig_rms,
                    device=dev,
                )
                kw, W_full, _ = prewhiten_multicoil_kspace(k_noisy)
                del k_noisy
                sm_full = estimate_coil_maps_walsh(kw, is_kspace=True, kernel_size=9, device=str(dev))
                imgs = ifft2c_torch(torch.as_tensor(kw, device=dev), dims=(-3, -2)).cpu().numpy()
                x_full = np.sum(np.conj(sm_full)[:, :, :, None] * imgs, axis=0)
                rss_full[:, :, z, :] = (_rss_from_xhat(x_full, sm_full) * _whitening_inv_gain(W_full)).astype(np.float32)
                del kw, sm_full, imgs, x_full
            rec_sec = time.time() - t_r0
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            t_s0 = time.time()
            seg = predict_volume_4d_nnunet(
                model, rss_full, spacing_yx_mm=sp_yxz[:2], device=dev, tta_mirror=tta_mirror, use_amp=use_amp
            )
            seg_sec = time.time() - t_s0
            met = _evaluate_4d_vs_radiologist_gt(
                seg["pred"], gt_ed, gt_es, ed_gt, es_gt, sp_yxz, gt_bm,
                fg_entropy=seg["fg_entropy"], dc_residual=0.0,
                recon_seconds=rec_sec, seg_seconds=seg_sec,
            )
            rec["runs"][rkey] = {"r_eff": 1.0, "methods": {"full_1x": met}}
            del rss_full, seg
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue

        # Accelerated regime (R=4x or R=8x VISTA) — slice-by-slice to keep Host RAM < 1.5 GB & VRAM < 2 GB
        mask, r_eff = make_vista_kt_mask(H, W, T, accel=r_target, pe_axis=0)
        active_methods = list(methods)
        if run_vamp and "llr_gd_vamp" not in active_methods:
            active_methods.append("llr_gd_vamp")

        rss_by_method = {m: np.empty((H, W, D, T), dtype=np.float32) for m in active_methods}
        dc_by_method: dict[str, list[float]] = {m: [] for m in active_methods}
        rec_sec_by_method: dict[str, float] = {m: 0.0 for m in active_methods}

        for z in range(D):
            sl_seed = 5000 + case_idx * 97 + z * 13 + int(round(snr_db))
            k_noisy, _, _, _ = simulate_realistic_multicoil(
                vol_yxzt[:, :, z, :],
                n_coils=n_coils,
                snr_db=snr_db,
                seed=sl_seed,
                coil_corr=coil_corr,
                flow_phase_rad=flow_phase_rad,
                ref_sig_rms=vol_sig_rms,
            )
            k_under_raw = np.where(mask[None, :, :, :], k_noisy, 0.0).astype(np.complex64)
            del k_noisy
            k_u, W_u, sigma_w = prewhiten_multicoil_kspace(k_under_raw)
            del k_under_raw
            sm_u = estimate_coil_maps_walsh(k_u, is_kspace=True, kernel_size=9, device=str(dev))
            v_noise = float(sigma_w ** 2)
            inv_gain = _whitening_inv_gain(W_u)

            # Compute k-t linear warm-start ONCE per slice instead of 5-6x (identical input, zero mutation)
            t_w0 = time.time()
            warm_t = torch.as_tensor(
                kt_linear_multicoil_recon(k_u, mask, sm_u, device=dev), dtype=torch.complex64, device=dev
            )
            warm_sec = time.time() - t_w0

            for mname in active_methods:
                x_hat, rs = _reconstruct_slice(
                    mname, k_u, mask, sm_u,
                    noise_var=v_noise,
                    oracle_c=spec["oracle_c"],
                    patch_size=patch_size,
                    seed=z,
                    device=dev,
                    warm_start=warm_t,
                )
                rec_sec_by_method[mname] += rs + (warm_sec if mname != "zero_filled" else 0.0)
                dc_by_method[mname].append(_compute_dc_residual(x_hat, k_u, mask, sm_u, dev))
                rss_by_method[mname][:, :, z, :] = (_rss_from_xhat(x_hat, sm_u) * inv_gain).astype(np.float32)
                del x_hat

            del k_u, sm_u, warm_t

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        run_methods: dict[str, Any] = {}
        for mname in active_methods:
            rss_4d = rss_by_method.pop(mname)
            t_s0 = time.time()
            seg = predict_volume_4d_nnunet(
                model, rss_4d, spacing_yx_mm=sp_yxz[:2], device=dev, tta_mirror=tta_mirror, use_amp=use_amp
            )
            seg_sec = time.time() - t_s0

            run_methods[mname] = _evaluate_4d_vs_radiologist_gt(
                seg["pred"], gt_ed, gt_es, ed_gt, es_gt, sp_yxz, gt_bm,
                fg_entropy=seg["fg_entropy"],
                dc_residual=float(np.mean(dc_by_method[mname])),
                recon_seconds=rec_sec_by_method[mname],
                seg_seconds=seg_sec,
            )
            del rss_4d, seg
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        rec["runs"][rkey] = {"r_eff": round(float(r_eff), 3), "methods": run_methods}

    del vol_yxzt
    if task.get("_cached_model") is None:
        del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return rec


def _gpu_shard_worker(gpu_id: int, task_q: mp.Queue, out_q: mp.Queue, nnunet_ckpt: str, deadline_ts: float = 0.0) -> None:
    """Dedicated single-GPU worker pinned strictly to `cuda:{gpu_id}` pulling dynamically from shared queue."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.set_device(gpu_id)
    dev_str = f"cuda:{gpu_id}"
    model = None
    try:
        model = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=dev_str)
        while True:
            if deadline_ts > 0.0 and time.time() >= deadline_ts:
                out_q.put(("timeout", gpu_id, None))
                break
            try:
                t = task_q.get_nowait()
            except queue.Empty:
                break
            t_local = dict(t)
            t_local["device"] = dev_str
            t_local["_cached_model"] = model
            try:
                rec = _process_one_patient(t_local)
                out_q.put(("ok", rec, None))
            except ValueError as exc:
                # Skip single corrupt/mismatched clinical NIfTI without aborting the cohort
                out_q.put(("skip", t["item"]["case_id"], str(exc)))
    except Exception:
        out_q.put(("err", f"gpu:{gpu_id}", traceback.format_exc()))
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out_q.put(("done", gpu_id, None))


def _plot_phase3b_figure(records: list[dict], regimes: list[str], out_path: str) -> None:
    """300-DPI Cross-Vendor Clinical Fidelity Figure (Per-Vendor MYO Dice & |Delta LV EF| + Bland-Altman)."""
    acc_regs = [r for r in ("R4x_snr20", "R8x_snr20") if r in regimes]
    if not acc_regs:
        return
    vendors = sorted({r["vendor"] for r in records})
    comp_methods = [m for m in ("kt_pca", "llr_fista_oracle", "sure_llr_fista", "llr_gd_fista")
                    if all(m in r["runs"][acc_regs[0]]["methods"] for r in records)]
    if not comp_methods:
        return

    fig, axes = plt.subplots(len(acc_regs), 3, figsize=(13.5, 3.6 * len(acc_regs)), dpi=300)
    if len(acc_regs) == 1:
        axes = axes[None, :]

    m_colors = {
        "kt_pca": "#7F8C8D",
        "llr_fista_oracle": "#8E44AD",
        "sure_llr_fista": "#E67E22",
        "llr_gd_fista": "#1F77B4",
    }
    v_colors = {"Siemens": "#2980B9", "Philips": "#E74C3C", "GE": "#27AE60", "Canon": "#8E44AD", "Siemens_ACDC": "#2980B9"}

    for r_i, rkey in enumerate(acc_regs):
        x = np.arange(len(vendors))
        w = 0.78 / len(comp_methods)

        # Panel 1: Per-Vendor MYO ED/ES Dice
        ax0 = axes[r_i, 0]
        for j, m in enumerate(comp_methods):
            vals = [
                float(np.nanmean([r["runs"][rkey]["methods"][m]["myo_dice_edes"] for r in records if r["vendor"] == v]))
                for v in vendors
            ]
            ax0.bar(x + (j - (len(comp_methods) - 1) / 2.0) * w, vals, width=w, color=m_colors.get(m, "#333"),
                    label=METHOD_LABELS[m], edgecolor="k", linewidth=0.4, alpha=0.9)
        ax0.set_xticks(x)
        ax0.set_xticklabels([f"{v}\n(n={sum(1 for r in records if r['vendor']==v)})" for v in vendors], fontsize=7.5)
        ax0.set_ylabel("MYO ED/ES Dice ↑", fontsize=8.5)
        ax0.set_ylim(0.50, 1.02)
        ax0.set_title(f"{rkey.replace('_snr20', ' (20 dB)')} — Per-Vendor MYO Dice", fontsize=9, fontweight="bold")
        ax0.grid(axis="y", alpha=0.25)

        # Panel 2: Per-Vendor |Delta LV EF| (pp)
        ax1 = axes[r_i, 1]
        for j, m in enumerate(comp_methods):
            vals = [
                float(np.nanmean([r["runs"][rkey]["methods"][m]["abs_lv_ef_err_auto_pp"] for r in records if r["vendor"] == v]))
                for v in vendors
            ]
            ax1.bar(x + (j - (len(comp_methods) - 1) / 2.0) * w, vals, width=w, color=m_colors.get(m, "#333"),
                    edgecolor="k", linewidth=0.4, alpha=0.9)
        ax1.axhline(5.0, color="#C0392B", ls="--", lw=0.9, alpha=0.7, label="5 pp clinical threshold")
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{v}\n(n={sum(1 for r in records if r['vendor']==v)})" for v in vendors], fontsize=7.5)
        ax1.set_ylabel("|ΔLV EF| vs Radiologist GT ↓ (pp)", fontsize=8.5)
        ax1.set_title(f"{rkey.replace('_snr20', ' (20 dB)')} — Per-Vendor LV EF Error", fontsize=9, fontweight="bold")
        ax1.grid(axis="y", alpha=0.25)

        # Panel 3: Multi-Vendor Bland-Altman for LLR-GD-FISTA
        ax2 = axes[r_i, 2]
        m_ref = "llr_gd_fista" if "llr_gd_fista" in comp_methods else comp_methods[-1]
        means, diffs, vtags = [], [], []
        for r in records:
            g_ef = r["gt_biomarkers"]["lv_ef_pct"]
            p_ef = r["runs"][rkey]["methods"][m_ref]["lv_ef_auto_pct"]
            if np.isfinite(g_ef) and np.isfinite(p_ef):
                means.append(0.5 * (g_ef + p_ef))
                diffs.append(p_ef - g_ef)
                vtags.append(r["vendor"])
        ma, da = np.asarray(means), np.asarray(diffs)
        bias = float(np.mean(da)) if len(da) else 0.0
        sd = float(np.std(da, ddof=1)) if len(da) > 1 else 0.0
        lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
        for v in vendors:
            idx = [k for k, vt in enumerate(vtags) if vt == v]
            if idx:
                ax2.scatter(ma[idx], da[idx], s=22, alpha=0.8, c=v_colors.get(v, "#555"),
                            edgecolors="k", linewidths=0.3, label=v)
        ax2.axhline(0.0, color="#666", ls=":", lw=0.8)
        ax2.axhline(bias, color="#111", ls="-", lw=1.2)
        ax2.axhline(lo, color="#C0392B", ls="--", lw=1.0)
        ax2.axhline(hi, color="#C0392B", ls="--", lw=1.0)
        if len(da) == 0:
            continue
        ymin, ymax = min(float(da.min()), lo, -5.0), max(float(da.max()), hi, 5.0)
        ypad = max(0.20 * (ymax - ymin), 3.0)
        ax2.set_ylim(ymin - ypad, ymax + ypad)
        ax2.text(
            0.98, 0.96, f"Bias: {bias:+.2f} pp\n95% LoA: [{lo:+.1f}, {hi:+.1f}]",
            transform=ax2.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCC", alpha=0.9),
        )
        ax2.set_title(f"{METHOD_LABELS[m_ref]} Bland–Altman ({rkey.replace('_snr20', '')})", fontsize=9, fontweight="bold")
        ax2.set_ylabel("LV EF: Recon − GT (pp)", fontsize=8)
        if r_i == len(acc_regs) - 1:
            ax2.set_xlabel("Mean LV EF (%)", fontsize=8)
        if r_i == 0:
            ax2.legend(fontsize=6.8, loc="lower left", frameon=True, framealpha=0.9)
        ax2.grid(alpha=0.25)

    handles, labels_leg = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_leg, loc="upper center", ncol=len(comp_methods),
                   bbox_to_anchor=(0.35, 0.965), fontsize=8.0, frameon=True, framealpha=0.95)
    fig.suptitle(
        f"Stage 3B: Zero-Shot Cross-Vendor Clinical Validation vs. Radiologist GT (n = {len(records)}, Anti-Shimron Spatiotemporal Multi-Coil)",
        fontsize=10.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    tpr = np.concatenate([[0.0], tp / float(y.sum())])
    fpr = np.concatenate([[0.0], fp / float((~y).sum())])
    return fpr, tpr


def _plot_phase3c_qc_figure(qc_stats: dict, records: list[dict], primary_regime: str, out_path: str) -> None:
    """300-DPI 3-panel Stage 3C QC figure: ROC (DeLong CI), Calibration Reliability, Congenital Shunt Ablation."""
    reg_block = qc_stats.get("regimes", {}).get(primary_regime, {})
    events = reg_block.get("events", {})
    ev_key = "dice_lt_0p80" if "dice_lt_0p80" in events else "ef_gt_5pp"
    ev = events.get(ev_key, {})
    if ev_key == "dice_lt_0p80" and "nested_3sig" not in ev:
        ev_key = "ef_gt_5pp"
        ev = events.get(ev_key, {})
    ev_lbl = "Dice < 0.80" if ev_key == "dice_lt_0p80" else "|ΔEF|>5pp"
    if not ev or "nested_3sig" not in ev:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=300)

    # Panel A: ROC curves
    ax0 = axes[0]
    y_fail = np.asarray(ev["y_fail"], dtype=bool)
    curves = [
        ("3-Signal Physics+Entropy (Nested CV)", np.asarray(ev["nested_3sig"]["oof_probs"]), ev["nested_3sig"]["delong"], "#D62728", "-", 2.0),
        ("Foreground Entropy Only", np.asarray(ev["raw_scores"]["fg_entropy"]), ev["signals"]["fg_entropy"]["delong"], "#1F77B4", "--", 1.5),
        ("Periodic MYO Roughness R_MYO", np.asarray(ev["raw_scores"]["r_myo"]), ev["signals"]["r_myo"]["delong"], "#2CA02C", "-.", 1.5),
        ("k-Space DC Residual", np.asarray(ev["raw_scores"]["dc_residual"]), ev["signals"]["dc_residual"]["delong"], "#9467BD", ":", 1.4),
        ("Raw MYO Mass CV% (ablation)", np.asarray(ev["raw_scores"]["myo_cv_pct"]), ev["signals"]["myo_cv_pct"]["delong"], "#7F8C8D", ":", 1.2),
    ]
    for lbl, sc, dl, col, ls, lw in curves:
        fpr, tpr = _roc_points(sc, y_fail)
        auc = dl.get("auroc", float("nan"))
        lo, hi = dl.get("ci_lo", float("nan")), dl.get("ci_hi", float("nan"))
        tag = f"{lbl}\n  AUC={auc:.3f} [{lo:.2f},{hi:.2f}]" if np.isfinite(auc) else f"{lbl} (n/a)"
        ax0.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=tag)
    ax0.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax0.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=8.5)
    ax0.set_ylabel("True Positive Rate (Sensitivity)", fontsize=8.5)
    ax0.set_title(f"(a) Single-Solver QC ROC ({primary_regime.replace('_snr20', '')}, {ev_lbl})", fontsize=8.8, fontweight="bold")
    ax0.legend(fontsize=6.2, loc="lower right", frameon=True, framealpha=0.92)
    ax0.grid(alpha=0.25)

    # Panel B: Reliability Calibration Curve
    ax1 = axes[1]
    bins = ev["nested_3sig"].get("calibration_bins", [])
    ece = ev["nested_3sig"].get("ece", float("nan"))
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
    if bins:
        xs = [b["mean_pred"] for b in bins]
        ys = [b["emp_rate"] for b in bins]
        ns = [b["count"] for b in bins]
        ax1.plot(xs, ys, "-o", color="#D62728", lw=1.8, ms=6, label=f"Nested-CV 3-Signal (ECE={ece:.3f})")
        for idx_b, (xb, yb, nb) in enumerate(zip(xs, ys, ns)):
            dy_off = -13 if yb > 0.82 else 8
            if idx_b > 0 and abs(xb - xs[idx_b - 1]) < 0.14 and abs(yb - ys[idx_b - 1]) < 0.14:
                dy_off = (-22 if yb > 0.82 else 17)
            ax1.annotate(f"n={nb}", (xb, yb), textcoords="offset points", xytext=(0, dy_off),
                         ha="center", fontsize=6.5)
    ax1.set_xlim(-0.04, 1.04)
    ax1.set_ylim(-0.06, 1.10)
    ax1.set_xlabel("Predicted Failure Probability", fontsize=8.5)
    ax1.set_ylabel(f"Observed Failure Rate ({ev_lbl})", fontsize=8.5)
    ax1.set_title("(b) Out-of-Fold Probability Calibration", fontsize=8.8, fontweight="bold")
    ax1.legend(fontsize=7.2, loc="lower right", frameon=True)
    ax1.grid(alpha=0.25)

    # Panel C: Congenital Shunt Ablation (LV-RV SV Mismatch Trap)
    ax2 = axes[2]
    shunt_ab = qc_stats.get("congenital_shunt_ablation", {}).get(primary_regime, {})
    sh_vals = shunt_ab.get("shunt_sv_mismatch_vals", [])
    ns_vals = shunt_ab.get("nonshunt_sv_mismatch_vals", [])
    if sh_vals and ns_vals:
        bp = ax2.boxplot([ns_vals, sh_vals], patch_artist=True, widths=0.5)
        ax2.set_xticks([1, 2])
        ax2.set_xticklabels([f"Non-Shunt\n(n={len(ns_vals)})", f"Congenital Shunt\nTOF/TR/CIA (n={len(sh_vals)})"], fontsize=7.8)
        bp["boxes"][0].set_facecolor("#AED6F1")
        bp["boxes"][1].set_facecolor("#F5B7B1")
        ax2.axhline(0.25, color="#C0392B", ls="--", lw=1.0, label="25% SV mismatch alarm")
        fp_ns = shunt_ab.get("nonshunt_false_flag_pct", float("nan"))
        fp_sh = shunt_ab.get("shunt_false_flag_pct", float("nan"))
        ymax_b = max(max(sh_vals), max(ns_vals), 0.30)
        ax2.set_ylim(-0.12, ymax_b * 1.35)
        ax2.text(
            0.5, 0.96,
            f"False-flag rate (true |ΔEF|≤5pp):\nNon-Shunt: {fp_ns:.1f}% vs Shunt: {fp_sh:.1f}%",
            transform=ax2.transAxes, ha="center", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCC", alpha=0.95),
        )
        ax2.legend(fontsize=6.8, loc="lower center", frameon=True, framealpha=0.95)
    else:
        ax2.text(0.5, 0.5, "No congenital shunt cases\nin this subset", ha="center", va="center", fontsize=8.5)
    ax2.set_ylabel("|SV_LV − SV_RV| / max(SV_LV, SV_RV)", fontsize=8.2)
    ax2.set_title("(c) M&Ms-2 Congenital Shunt Ablation (Why Excluded)", fontsize=8.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Stage 3C: Non-Circular Zero-Label Physics QC Audit Within Deployed LLR-GD-FISTA (Zero ZF Pooling)",
        fontsize=10.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _json_safe(obj: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) to JSON null (RFC 8259 compliant)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def build_phase3bc_reports(
    records: list[dict],
    regimes: list[str],
    methods: list[str],
    out_dir: str,
    n_expected: int | None = None,
) -> tuple[dict, dict]:
    """Build Stage 3B Cross-Vendor Clinical Report + Stage 3C Non-Circular DeLong Physics QC Report."""
    os.makedirs(out_dir, exist_ok=True)
    primary_ref = "llr_gd_fista" if "llr_gd_fista" in methods else methods[-1]
    acc_regs = [r for r in regimes if r != "full_1x_snr20"]
    comparators = [m for m in methods if m != primary_ref]
    is_complete = (n_expected is None) or (len(records) >= int(n_expected))

    # ---------- STAGE 3B: CROSS-VENDOR CLINICAL FIDELITY ----------
    # ONE unified Global Holm-Bonferroni family across BOTH pre-registered primary endpoints
    # (`abs_lv_ef_err_auto_pp`, `myo_dice_edes`) x comparators x accelerated regimes (m = 16 for 4x2x2)
    primary_endpoints = ("abs_lv_ef_err_auto_pp", "myo_dice_edes")
    pk_list, pr_pvals = [], []
    for mkey in primary_endpoints:
        for rkey in acc_regs:
            for m in comparators:
                xr = np.array([r["runs"][rkey]["methods"][primary_ref][mkey] for r in records], dtype=np.float64)
                xc = np.array([r["runs"][rkey]["methods"][m][mkey] for r in records], dtype=np.float64)
                ok = np.isfinite(xr) & np.isfinite(xc)
                diff = xr[ok] - xc[ok]
                if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
                    _, pval = wilcoxon(diff, alternative="two-sided")
                else:
                    pval = 1.0
                pk_list.append((mkey, rkey, m))
                pr_pvals.append(float(pval))
    pr_adj = holm_bonferroni(pr_pvals)
    global_holm: dict[str, dict[tuple[str, str], float]] = {mk: {} for mk in primary_endpoints}
    for (mk, rk, m), padj in zip(pk_list, pr_adj):
        global_holm[mk][(rk, m)] = float(padj)

    vendors = sorted({r["vendor"] for r in records})
    datasets = sorted({r["dataset"] for r in records})
    status_tag = "" if is_complete else f" [PARTIAL {len(records)}/{n_expected} — DO NOT PUBLISH]"

    stats_3b: dict[str, Any] = {
        "complete": bool(is_complete),
        "n_patients": len(records),
        "n_expected": int(n_expected) if n_expected is not None else len(records),
        "vendors": dict(Counter(r["vendor"] for r in records)),
        "datasets": dict(Counter(r["dataset"] for r in records)),
        "primary_ref": primary_ref,
        "global_holm_family_size": len(pk_list),
        "kspace_zero_padding_audit": {},
        "overall": {},
        "by_vendor": {},
        "by_dataset": {},
    }

    md3b: list[str] = [
        f"# Phase 3B: Zero-Shot Cross-Vendor Clinical Validation vs. Radiologist Ground Truth{status_tag}",
        "",
        f"- **Cohort (`n = {len(records)}`):** Vendors = `{dict(Counter(r['vendor'] for r in records))}` | Datasets = `{dict(Counter(r['dataset'] for r in records))}` (`patient051` strictly excluded).",
        "- **Anti-Shimron Multi-Coil Forward Model:** Spatiotemporal multi-harmonic pulsatile flow phase $\\phi(x,y,t)$ (matching real OCMR 1.2–1.5× patch SV elevation), 8 Biot–Savart coils, non-diagonal complex coil noise covariance $\\Psi$ ($\\rho = 0.30$, `SNR = 20 dB`), zero-leakage per-slice pre-whitening & Walsh VBC coil estimation.",
        "- **Downstream Evaluator:** Frozen official pretrained `nnU-Net 2D` (`Task027_ACDC`, `98` tensors, `strict=True`, 4-flip TTA) evaluated strictly against **manual radiologist ED/ES labels**.",
        f"- **Pre-Registered Primary Endpoints:** Cross-vendor `|ΔLV EF| Auto (pp)` and `MYO ED/ES Dice` with ONE Global Holm–Bonferroni family (`m = {len(pk_list)}`).",
        "",
        "## Shimron k-Space Support Audit by Vendor",
        "",
        "| Vendor | n | Zero-Padded Cases (`dead > 5%`) | Mean Outer-10% Row Energy | Mean Outer-10% Col Energy |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for v in vendors:
        vr = [r for r in records if r["vendor"] == v]
        nzp = sum(1 for r in vr if r["kspace_audit"]["is_zero_padded"])
        er = float(np.mean([r["kspace_audit"]["outer10_row_energy"] for r in vr]))
        ec = float(np.mean([r["kspace_audit"]["outer10_col_energy"] for r in vr]))
        stats_3b["kspace_zero_padding_audit"][v] = {
            "n": len(vr), "n_zero_padded": nzp, "outer10_row_energy": er, "outer10_col_energy": ec,
        }
        md3b.append(f"| {v} | {len(vr)} | {nzp}/{len(vr)} ({100.0*nzp/len(vr):.1f}%) | {er:.2e} | {ec:.2e} |")
    md3b.append("")

    def _emit_table(recs: list[dict], rkey: str, is_global: bool, store_dict: dict) -> None:
        m_list = ["full_1x"] if rkey == "full_1x_snr20" else [
            m for m in (list(methods) + ["llr_gd_vamp"])
            if all(m in r["runs"][rkey]["methods"] for r in recs)
        ]
        # Also detect partial vamp subset
        vamp_recs = [r for r in recs if "llr_gd_vamp" in r["runs"][rkey]["methods"]]
        md3b.append(
            "| Method | ED/ES Dice ↑ (LV / MYO / RV) | 3D HD95 ↓ (mm) | |ΔLV EF| Auto ↓ (pp) | |ΔLV EF| Oracle ↓ (pp) | BA Bias ± 1.96SD | ≤5pp (%) | EF κ ↑ | Paired Δ|EF| vs GD-FISTA [95% CI] | p (Holm) |"
        )
        md3b.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        ref_ef = np.array([r["runs"][rkey]["methods"][primary_ref]["abs_lv_ef_err_auto_pp"] for r in recs], dtype=np.float64) if primary_ref in m_list else None
        store_dict[rkey] = {}

        for m in m_list:
            ms = [r["runs"][rkey]["methods"][m] for r in recs]
            d_all = np.array([x["mean_dice_edes"] for x in ms], dtype=np.float64)
            d_lv = float(np.nanmean([x["lv_dice_edes"] for x in ms]))
            d_myo = float(np.nanmean([x["myo_dice_edes"] for x in ms]))
            d_rv = float(np.nanmean([x["rv_dice_edes"] for x in ms]))
            hd = np.array([x["mean_hd95_mm"] for x in ms], dtype=np.float64)
            ef_a = np.array([x["abs_lv_ef_err_auto_pp"] for x in ms], dtype=np.float64)
            ef_o = np.array([x["abs_lv_ef_err_oracle_pp"] for x in ms], dtype=np.float64)
            sef = np.array([x["signed_lv_ef_err_auto_pp"] for x in ms], dtype=np.float64)
            ok_s = np.isfinite(sef)
            bias = float(np.mean(sef[ok_s])) if ok_s.any() else float("nan")
            sd = float(np.std(sef[ok_s], ddof=1)) if ok_s.sum() > 1 else 0.0
            within5 = float(100.0 * np.nanmean(ef_a <= 5.0))
            kappa = _cohens_kappa_3class([x["ef_class_gt"] for x in ms], [x["ef_class_pred"] for x in ms])

            if ref_ef is None or m == primary_ref:
                d_str = "Reference" if m == primary_ref else "1x Ref"
                p_str = "—"
                p_ef = 1.0
                d_cohen = 0.0
            else:
                ok = np.isfinite(ref_ef) & np.isfinite(ef_a)
                # Positive improvement = comparator error MINUS GD-FISTA error (so negative = GD-FISTA has LOWER error!)
                diff = ref_ef[ok] - ef_a[ok]
                lo, hi = bootstrap_ci(diff)
                d_cohen = float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-12)) if len(diff) > 1 else 0.0
                d_str = f"{np.mean(diff):+.2f} [{lo:+.2f}, {hi:+.2f}]"
                if is_global and (rkey, m) in global_holm["abs_lv_ef_err_auto_pp"]:
                    p_ef = global_holm["abs_lv_ef_err_auto_pp"][(rkey, m)]
                    p_str = f"{p_ef:.2e}" if p_ef < 0.01 else f"{p_ef:.4f}"
                else:
                    if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
                        _, p_ef = wilcoxon(diff, alternative="two-sided")
                        p_str = f"{p_ef:.2e}*" if p_ef < 0.01 else f"{p_ef:.4f}*"
                    else:
                        p_ef = 1.0
                        p_str = "n/a"

            store_dict[rkey][m] = {
                "mean_dice_edes": float(np.nanmean(d_all)),
                "lv_dice_edes": d_lv,
                "myo_dice_edes": d_myo,
                "rv_dice_edes": d_rv,
                "mean_hd95_mm": float(np.nanmean(hd)),
                "abs_lv_ef_err_auto_pp": float(np.nanmean(ef_a)),
                "abs_lv_ef_err_oracle_pp": float(np.nanmean(ef_o)),
                "ba_bias_pp": bias,
                "ba_loa_half_pp": float(1.96 * sd),
                "within_5pp_pct": within5,
                "ef_kappa_3class": kappa,
                "cohens_d_ef": d_cohen,
                "p_ef": float(p_ef),
                "p_myo_dice_holm": float(global_holm["myo_dice_edes"].get((rkey, m), 1.0)) if is_global else float("nan"),
            }
            b = "**" if m in ("llr_gd_fista", "llr_gd_vamp") else ""
            md3b.append(
                f"| {b}{METHOD_LABELS.get(m, m)}{b} "
                f"| {b}{np.nanmean(d_all):.4f}{b} ({d_lv:.3f}/{d_myo:.3f}/{d_rv:.3f}) "
                f"| {np.nanmean(hd):.2f} "
                f"| {b}{np.nanmean(ef_a):.2f}{b} "
                f"| {np.nanmean(ef_o):.2f} "
                f"| {bias:+.2f} ± {1.96 * sd:.2f} "
                f"| {within5:.1f}% "
                f"| {kappa:.3f} "
                f"| {d_str} "
                f"| {p_str} |"
            )

        # If VAMP ran on a stratified subset (not all recs), add clean paired subset line right below
        if vamp_recs and len(vamp_recs) < len(recs) and primary_ref in m_list:
            v_ef = float(np.nanmean([r["runs"][rkey]["methods"]["llr_gd_vamp"]["abs_lv_ef_err_auto_pp"] for r in vamp_recs]))
            f_ef = float(np.nanmean([r["runs"][rkey]["methods"][primary_ref]["abs_lv_ef_err_auto_pp"] for r in vamp_recs]))
            v_dc = float(np.nanmean([r["runs"][rkey]["methods"]["llr_gd_vamp"]["mean_dice_edes"] for r in vamp_recs]))
            f_dc = float(np.nanmean([r["runs"][rkey]["methods"][primary_ref]["mean_dice_edes"] for r in vamp_recs]))
            md3b.append("")
            md3b.append(
                f"> *Stratified VAMP Parity Subset (`n = {len(vamp_recs)}` paired patients):* "
                f"`LLR-GD-VAMP` Dice `{v_dc:.4f}` / `|ΔEF| {v_ef:.2f} pp` vs `LLR-GD-FISTA` Dice `{f_dc:.4f}` / `|ΔEF| {f_ef:.2f} pp`."
            )
            store_dict[rkey]["vamp_paired_subset"] = {
                "n": len(vamp_recs), "vamp_dice": v_dc, "fista_dice": f_dc, "vamp_ef_err": v_ef, "fista_ef_err": f_ef,
            }
        md3b.append("")

    md3b.append(f"## Overall Cross-Vendor Cohort (`n = {len(records)}`)")
    md3b.append("")
    for rkey in regimes:
        md3b.append(f"### `{rkey}`")
        md3b.append("")
        _emit_table(records, rkey, is_global=(rkey in acc_regs), store_dict=stats_3b["overall"])

    md3b.append("## Per-Vendor Stratified Breakdown (Zero-Shot Generalization)")
    md3b.append("")
    for v in vendors:
        vrecs = [r for r in records if r["vendor"] == v]
        stats_3b["by_vendor"][v] = {}
        md3b.append(f"### Vendor: `{v}` (`n = {len(vrecs)}`)")
        md3b.append("")
        for rkey in acc_regs:
            md3b.append(f"#### `{rkey}`")
            md3b.append("")
            _emit_table(vrecs, rkey, is_global=False, store_dict=stats_3b["by_vendor"][v])

    if len(datasets) > 1:
        md3b.append("## Per-Dataset Breakdown (`M&Ms-1` vs `M&Ms-2`)")
        md3b.append("")
        for ds in datasets:
            drecs = [r for r in records if r["dataset"] == ds]
            stats_3b["by_dataset"][ds] = {}
            md3b.append(f"### Dataset: `{ds}` (`n = {len(drecs)}`)")
            md3b.append("")
            for rkey in acc_regs:
                md3b.append(f"#### `{rkey}`")
                md3b.append("")
                _emit_table(drecs, rkey, is_global=False, store_dict=stats_3b["by_dataset"][ds])

    # ---------- STAGE 3C: NON-CIRCULAR SINGLE-SOLVER DELONG PHYSICS QC AUDIT ----------
    qc_stats: dict[str, Any] = {
        "n_patients": len(records),
        "deployed_solver": primary_ref,
        "regimes": {},
        "congenital_shunt_ablation": {},
    }

    md3c: list[str] = [
        "# Phase 3C: Lean Non-Circular Zero-Label Physics QC Audit (Single-Solver, Exact DeLong Tests)",
        "",
        f"- **Strictly Single-Solver Protocol:** Evaluated exclusively within ONE deployed reconstructor (`{METHOD_LABELS[primary_ref]}`), separately at each acceleration factor (**ZERO Zero-Filled pooling**, **ZERO mass-conservation optimization**).",
        "- **3 Orthogonal Zero-Label Signals:** Periodic 2nd-diff MYO roughness (`r_myo`), dilated foreground predictive entropy (`fg_entropy`), and multi-coil k-space DC residual (`dc_residual`).",
        "- **Leakage-Free Validation:** Nested Stratified 5-Fold CV (standardization & L2 regularization strictly inside training folds) + Exact DeLong AUROC [95% CI], paired DeLong z-tests, AUPRC, Sens@95%/90%Spec, PPV/NPV, and ECE calibration.",
        "",
    ]

    qc_feats = ["r_myo", "fg_entropy", "dc_residual"]
    all_sig_specs = [
        ("r_myo", "Periodic MYO Roughness R_MYO"),
        ("fg_entropy", "Foreground Predictive Entropy"),
        ("dc_residual", "k-Space DC Residual"),
        ("myo_cv_pct", "Raw MYO Mass CV% (ablation)"),
    ]

    for rkey in acc_regs:
        ms = [r["runs"][rkey]["methods"][primary_ref] for r in records]
        ef_err = np.array([x["abs_lv_ef_err_auto_pp"] for x in ms], dtype=np.float64)
        dice_err = np.array([1.0 - x["mean_dice_edes"] for x in ms], dtype=np.float64)
        X_3 = np.column_stack([[x[f] for x in ms] for f in qc_feats])

        events = {
            "ef_gt_5pp": ("|ΔLV EF| > 5.0 pp (Primary)", ef_err > 5.0, ef_err),
            "ef_gt_10pp": ("|ΔLV EF| > 10.0 pp (Severe)", ef_err > 10.0, ef_err),
            "dice_lt_0p80": ("Mean ED/ES Dice < 0.80 (Anatomical)", (1.0 - dice_err) < 0.80, dice_err),
        }
        qc_stats["regimes"][rkey] = {"events": {}}
        md3c.append(f"## Regime: `{rkey}` (`{METHOD_LABELS[primary_ref]}`, `n = {len(records)}`)")
        md3c.append("")

        for ev_key, (ev_title, y_fail, cont_err) in events.items():
            n_f = int(y_fail.sum())
            md3c.append(f"### Failure Event: {ev_title} — `{n_f}/{len(y_fail)} ({100.0*n_f/max(len(y_fail),1):.1f}%)`")
            md3c.append("")
            md3c.append("| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |")
            md3c.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

            nested = nested_cv_qc_audit(X_3, y_fail, qc_feats, n_outer=5, seed=42)
            oof_p = np.asarray(nested["oof_probs"], dtype=np.float64)
            sig_results = {}
            raw_scores = {}
            delong_vs_3sig = {}

            for sk, sname in all_sig_specs:
                sc = np.array([x[sk] for x in ms], dtype=np.float64)
                raw_scores[sk] = sc.tolist()
                sr = evaluate_single_signal_qc(sc, y_fail, cont_err)
                sig_results[sk] = sr
                dp = delong_paired_test(oof_p, sc, y_fail) if np.isfinite(oof_p).all() else {"p_value": float("nan")}
                delong_vs_3sig[sk] = dp

                dl = sr["delong"]
                op95 = sr["op_spec95"]
                op90 = sr["op_spec90"]
                auc_s = f"{dl['auroc']:.3f} [{dl['ci_lo']:.3f}, {dl['ci_hi']:.3f}]" if np.isfinite(dl["auroc"]) else "n/a"
                ap_s = f"{sr['auprc']:.3f}" if np.isfinite(sr["auprc"]) else "n/a"
                s95 = f"{op95['sens']:.2f} ({op95['ppv']:.2f}/{op95['npv']:.2f})" if np.isfinite(op95["sens"]) else "n/a"
                s90 = f"{op90['sens']:.2f}" if np.isfinite(op90["sens"]) else "n/a"
                sp_s = f"{sr['spearman_rho']:+.3f} ({sr['spearman_p']:.2e})" if np.isfinite(sr["spearman_rho"]) else "n/a"
                dp_s = f"{dp['p_value']:.4f}" if np.isfinite(dp.get("p_value", float("nan"))) else "n/a"
                md3c.append(f"| {sname} | {auc_s} | {ap_s} | {s95} | {s90} | {sp_s} | {dp_s} |")

            # Emit Zero-Tuning Equal-Weight OOF Z-Score row + Nested-CV Logistic row
            oof_eq = np.asarray(nested["oof_zscore_equal"], dtype=np.float64)
            eq_eval = evaluate_single_signal_qc(oof_eq, y_fail, cont_err)
            dl_eq = eq_eval["delong"]
            op95_eq = eq_eval["op_spec95"]
            op90_eq = eq_eval["op_spec90"]
            dp_eq = delong_paired_test(oof_eq, np.asarray(raw_scores["fg_entropy"]), y_fail) if np.isfinite(oof_eq).all() else {"p_value": float("nan")}
            auc_eq = f"**{dl_eq['auroc']:.3f}** [{dl_eq['ci_lo']:.3f}, {dl_eq['ci_hi']:.3f}]" if np.isfinite(dl_eq["auroc"]) else "n/a"
            ap_eq = f"**{eq_eval['auprc']:.3f}**" if np.isfinite(eq_eval["auprc"]) else "n/a"
            s95_eq = f"{op95_eq['sens']:.2f} ({op95_eq['ppv']:.2f}/{op95_eq['npv']:.2f})" if np.isfinite(op95_eq["sens"]) else "n/a"
            s90_eq = f"{op90_eq['sens']:.2f}" if np.isfinite(op90_eq["sens"]) else "n/a"
            sp_eq = f"{eq_eval['spearman_rho']:+.3f} ({eq_eval['spearman_p']:.2e})" if np.isfinite(eq_eval["spearman_rho"]) else "n/a"
            dp_eq_s = f"vs Ent: {dp_eq['p_value']:.4f}" if np.isfinite(dp_eq.get("p_value", float("nan"))) else "n/a"
            md3c.append(f"| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | {auc_eq} | {ap_eq} | {s95_eq} | {s90_eq} | {sp_eq} | {dp_eq_s} |")

            dl3 = nested["delong"]
            op95_3 = nested["op_spec95"]
            op90_3 = nested["op_spec90"]
            auc3 = f"**{dl3['auroc']:.3f}** [{dl3['ci_lo']:.3f}, {dl3['ci_hi']:.3f}]" if np.isfinite(dl3["auroc"]) else "n/a"
            ap3 = f"**{nested['auprc']:.3f}**" if np.isfinite(nested["auprc"]) else "n/a"
            s95_3 = f"{op95_3['sens']:.2f} ({op95_3['ppv']:.2f}/{op95_3['npv']:.2f})" if np.isfinite(op95_3["sens"]) else "n/a"
            s90_3 = f"{op90_3['sens']:.2f}" if np.isfinite(op90_3["sens"]) else "n/a"
            md3c.append(f"| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | {auc3} | {ap3} | {s95_3} | {s90_3} | ECE={nested['ece']:.3f} | Reference |")
            md3c.append("")
            if nested.get("mean_weights"):
                md3c.append(f"> Mean standardized logistic weights across 5 folds: `{nested['mean_weights']}` | Equal-weight z-score AUROC: `{nested['delong_equal_zscore']['auroc']:.3f}`.")
                md3c.append("")

            qc_stats["regimes"][rkey]["events"][ev_key] = {
                "n_fail": n_f,
                "n_total": len(y_fail),
                "y_fail": y_fail.tolist(),
                "nested_3sig": nested,
                "signals": sig_results,
                "delong_vs_3sig": delong_vs_3sig,
                "raw_scores": raw_scores,
            }

        # Targeted M&Ms-2 Congenital Shunt/Regurgitation Ablation
        shunt_recs = [r for r in records if r["is_congenital_shunt"]]
        nonshunt_recs = [r for r in records if not r["is_congenital_shunt"]]
        sh_vals = [r["runs"][rkey]["methods"][primary_ref]["lv_rv_sv_mismatch"] for r in shunt_recs]
        ns_vals = [r["runs"][rkey]["methods"][primary_ref]["lv_rv_sv_mismatch"] for r in nonshunt_recs]
        # False-positive alarm rate among ACCURATE reconstructions (true |ΔEF| <= 5 pp) using threshold > 0.25
        sh_ok = [r["runs"][rkey]["methods"][primary_ref]["lv_rv_sv_mismatch"] for r in shunt_recs
                 if r["runs"][rkey]["methods"][primary_ref]["abs_lv_ef_err_auto_pp"] <= 5.0]
        ns_ok = [r["runs"][rkey]["methods"][primary_ref]["lv_rv_sv_mismatch"] for r in nonshunt_recs
                 if r["runs"][rkey]["methods"][primary_ref]["abs_lv_ef_err_auto_pp"] <= 5.0]
        sh_fp = float(100.0 * np.mean(np.array(sh_ok) > 0.25)) if sh_ok else float("nan")
        ns_fp = float(100.0 * np.mean(np.array(ns_ok) > 0.25)) if ns_ok else float("nan")
        qc_stats["congenital_shunt_ablation"][rkey] = {
            "n_shunt": len(shunt_recs),
            "n_nonshunt": len(nonshunt_recs),
            "shunt_mean_mismatch": float(np.mean(sh_vals)) if sh_vals else float("nan"),
            "nonshunt_mean_mismatch": float(np.mean(ns_vals)) if ns_vals else float("nan"),
            "shunt_false_flag_pct": sh_fp,
            "nonshunt_false_flag_pct": ns_fp,
            "shunt_sv_mismatch_vals": sh_vals,
            "nonshunt_sv_mismatch_vals": ns_vals,
        }

    md3c.append("## Targeted M&Ms-2 Congenital Shunt/Regurgitation Ablation (`|SV_LV - SV_RV|` Exclusion Proof)")
    md3c.append("")
    md3c.append("| Regime | Congenital Shunts (TOF/TR/CIA) n | Non-Shunt n | Mean SV Mismatch (Shunt vs Non-Shunt) | False-Flag Rate at >25% on Accurate Cases (`|ΔEF|≤5pp`) |")
    md3c.append("| :--- | :---: | :---: | :---: | :---: |")
    for rkey in acc_regs:
        ab = qc_stats["congenital_shunt_ablation"][rkey]
        md3c.append(
            f"| `{rkey}` | {ab['n_shunt']} | {ab['n_nonshunt']} "
            f"| {ab['shunt_mean_mismatch']:.3f} vs {ab['nonshunt_mean_mismatch']:.3f} "
            f"| **{ab['shunt_false_flag_pct']:.1f}%** (shunt) vs {ab['nonshunt_false_flag_pct']:.1f}% (non-shunt) |"
        )
    md3c.append("")

    with open(os.path.join(out_dir, "PHASE3B_CROSS_VENDOR_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md3b))
    with open(os.path.join(out_dir, "phase3b_cross_vendor_stats.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe(stats_3b), f, indent=2, allow_nan=False)
    with open(os.path.join(out_dir, "PHASE3C_PHYSICS_QC_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md3c))
    with open(os.path.join(out_dir, "phase3c_qc_stats.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe(qc_stats), f, indent=2, allow_nan=False)

    # 300-DPI Publication Figures
    _plot_phase3b_figure(records, regimes, os.path.join(out_dir, "fig_phase3b_cross_vendor_ef.png"))
    primary_qc_reg = "R8x_snr20" if "R8x_snr20" in acc_regs else acc_regs[0]
    _plot_phase3c_qc_figure(qc_stats, records, primary_qc_reg, os.path.join(out_dir, "fig_phase3c_qc_roc_calibration.png"))
    print(f"Saved Stage 3B/3C reports & 300-DPI figures -> {out_dir}")
    return stats_3b, qc_stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mnms-root", default=None, help="Root directory containing M&Ms-1 and/or M&Ms-2 datasets")
    p.add_argument("--acdc-root", default=None, help="Optional ACDC root (patient051 is strictly excluded)")
    p.add_argument("--nnunet-cache", default="data/nnunet_acdc")
    p.add_argument("--out", default="results/phase3bc_cross_vendor_qc")
    p.add_argument("--per-vendor", type=int, default=45, help="Max cases per scanner vendor")
    p.add_argument("--max-cases", type=int, default=160, help="Cap total cohort size (stratified across vendors)")
    p.add_argument("--regimes", nargs="+", default=["full_1x_snr20", "R4x_snr20", "R8x_snr20"])
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--vamp-subset", type=int, default=24, help="Stratified subset size for LLR-GD-VAMP parity check (0=skip)")
    p.add_argument("--n-coils", type=int, default=8)
    p.add_argument("--coil-corr", type=float, default=0.30)
    p.add_argument("--flow-phase-rad", type=float, default=1.10)
    p.add_argument("--patch-size", type=int, default=12)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=0, help="Parallel GPU workers (0=auto: 2 on dual-GPU CUDA, else 1)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-minutes", type=float, default=0.0, help="Graceful time budget in minutes (0=unlimited; stops cleanly and builds reports)")
    p.add_argument("--reanalyze-only", action="store_true", help="Rebuild tables/QC/figures from existing raw JSON in 2s")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    ckpt_path = os.path.join(a.out, "phase3bc_cross_vendor_raw.json")

    if a.reanalyze_only:
        raw = json.load(open(ckpt_path, encoding="utf-8"))
        build_phase3bc_reports(raw["records"], raw["regimes"], raw["methods"], a.out)
        return

    t_start = time.time()
    nnunet_ckpt = ensure_nnunet_acdc_2d_checkpoint(cache_dir=a.nnunet_cache, fold=0)
    items = _discover_cases(a.mnms_root, a.acdc_root, per_vendor=a.per_vendor, max_cases=a.max_cases, seed=a.seed)
    if not items:
        raise SystemExit("No valid M&Ms or ACDC cases discovered! Check --mnms-root / --acdc-root.")

    print(f"=== Phase 3B + 3C Cross-Vendor Clinical & Physics QC Benchmark | device={a.device} ===")
    print(f"Discovered cohort: n={len(items)} | vendors={dict(Counter(x['vendor'] for x in items))} | datasets={dict(Counter(x['dataset'] for x in items))}")
    print(f"Congenital shunt cases (TOF/TR/CIA): {sum(1 for x in items if x['is_congenital_shunt'])}")

    # Select stratified subset indices for optional LLR-GD-VAMP parity check (balanced across vendor AND dataset)
    vamp_ids: set[str] = set()
    if a.vamp_subset > 0:
        by_vd: dict[tuple[str, str], list[dict]] = {}
        for it in items:
            by_vd.setdefault((it["vendor"], it["dataset"]), []).append(it)
        keys_vd = sorted(by_vd)
        ptr = {k: 0 for k in keys_vd}
        while len(vamp_ids) < a.vamp_subset:
            progressed = False
            for k in keys_vd:
                if ptr[k] < len(by_vd[k]) and len(vamp_ids) < a.vamp_subset:
                    vamp_ids.add(by_vd[k][ptr[k]]["case_id"])
                    ptr[k] += 1
                    progressed = True
            if not progressed:
                break

    completed_by_id: dict[str, dict] = {}
    if os.path.isfile(ckpt_path):
        try:
            prev = json.load(open(ckpt_path, encoding="utf-8"))
            compat = (
                prev.get("n_coils") == a.n_coils
                and abs(float(prev.get("coil_corr", -1.0)) - float(a.coil_corr)) < 1e-9
                and abs(float(prev.get("flow_phase_rad", -1.0)) - float(a.flow_phase_rad)) < 1e-9
                and bool(prev.get("tta_mirror", True)) == (not a.no_tta)
                and list(prev.get("regimes", [])) == list(a.regimes)
                and list(prev.get("methods", [])) == list(a.methods)
            )
            if not compat:
                print(f"Warning: checkpoint {ckpt_path} has incompatible protocol parameters; ignoring and starting fresh.")
            else:
                for r in prev.get("records", []):
                    if all(rk in r.get("runs", {}) for rk in a.regimes):
                        completed_by_id[r["case_id"]] = r
                if completed_by_id:
                    print(f"Resumed {len(completed_by_id)}/{len(items)} completed patients from {ckpt_path}")
        except Exception as exc:
            print(f"Warning: could not resume checkpoint ({exc}); starting fresh.")

    def _save_ckpt():
        ordered = [completed_by_id[it["case_id"]] for it in items if it["case_id"] in completed_by_id]
        payload = {
            "complete": len(ordered) == len(items),
            "nnunet_checkpoint": os.path.basename(nnunet_ckpt),
            "n_coils": a.n_coils,
            "coil_corr": a.coil_corr,
            "flow_phase_rad": a.flow_phase_rad,
            "patch_size": a.patch_size,
            "tta_mirror": not a.no_tta,
            "regimes": a.regimes,
            "methods": a.methods,
            "n_completed": len(ordered),
            "n_total": len(items),
            "records": ordered,
        }
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
        os.replace(tmp, ckpt_path)

    n_gpus = torch.cuda.device_count() if a.device.startswith("cuda") and torch.cuda.is_available() else 0
    workers = a.workers if a.workers > 0 else (min(2, n_gpus) if n_gpus >= 2 else 1)
    print(f"Regimes={a.regimes} | methods={a.methods} | vamp_subset={len(vamp_ids)} | workers={workers} (GPUs={n_gpus})", flush=True)

    pending_tasks = []
    for i, it in enumerate(items):
        if it["case_id"] in completed_by_id:
            continue
        pending_tasks.append({
            "item": it,
            "case_idx": i,
            "device": a.device,
            "nnunet_ckpt": nnunet_ckpt,
            "regimes": a.regimes,
            "methods": a.methods,
            "run_vamp": it["case_id"] in vamp_ids,
            "n_coils": a.n_coils,
            "coil_corr": a.coil_corr,
            "flow_phase_rad": a.flow_phase_rad,
            "patch_size": a.patch_size,
            "tta_mirror": not a.no_tta,
            "use_amp": not a.no_amp,
        })

    def _log_done(rec: dict):
        completed_by_id[rec["case_id"]] = rec
        _save_ckpt()
        done_n = len(completed_by_id)
        r_show = "R4x_snr20" if "R4x_snr20" in rec["runs"] else a.regimes[-1]
        ms = rec["runs"][r_show]["methods"]
        f_m = ms.get("llr_gd_fista", {})
        s_m = ms.get("sure_llr_fista", {})
        f_d = f_m.get("mean_dice_edes", float("nan"))
        s_d = s_m.get("mean_dice_edes", float("nan"))
        f_ef = f_m.get("abs_lv_ef_err_auto_pp", float("nan"))
        print(
            f"  [{done_n:3d}/{len(items)}] {rec['case_id']:18s} ({rec['vendor']:7s}, {rec['pathology']:4s}, D={rec['shape_yxzt'][2]:2d}) | "
            f"{r_show}: SURE={s_d:.3f} | GD-FISTA={f_d:.3f} (|ΔEF|={f_ef:.1f}pp) | elapsed={(time.time()-t_start)/60.0:.1f}m",
            flush=True,
        )

    deadline_ts = (t_start + float(a.max_minutes) * 60.0) if a.max_minutes > 0.0 else 0.0
    if workers > 1 and n_gpus >= 2 and len(pending_tasks) > 1:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        out_q = ctx.Queue()
        for t in pending_tasks:
            task_q.put(t)
        n_w = min(workers, n_gpus)
        procs = []
        for gpu_id in range(n_w):
            pr = ctx.Process(target=_gpu_shard_worker, args=(gpu_id, task_q, out_q, nnunet_ckpt, deadline_ts))
            pr.start()
            procs.append(pr)
        active = len(procs)
        err_msg = None
        while active > 0:
            status, payload, extra = out_q.get()
            if status == "ok":
                _log_done(payload)
            elif status == "skip":
                print(f"  !! skipped corrupt case {payload}: {extra}", flush=True)
            elif status == "timeout":
                print(f"  -- GPU {payload} reached --max-minutes={a.max_minutes:.1f}; stopping gracefully and building reports.", flush=True)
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
        cached_m = load_nnunet_acdc_2d(checkpoint_path=nnunet_ckpt, device=a.device) if pending_tasks else None
        for t in pending_tasks:
            if deadline_ts > 0.0 and time.time() >= deadline_ts:
                print(f"  -- Reached --max-minutes={a.max_minutes:.1f}; stopping gracefully and building reports.", flush=True)
                break
            t["_cached_model"] = cached_m
            try:
                rec = _process_one_patient(t)
                _log_done(rec)
            except ValueError as exc:
                print(f"  !! skipped corrupt case {t['item']['case_id']}: {exc}", flush=True)

    ordered = [completed_by_id[it["case_id"]] for it in items if it["case_id"] in completed_by_id]
    build_phase3bc_reports(ordered, a.regimes, a.methods, a.out, n_expected=len(items))
    print(f"=== Stage 3B + 3C Complete ({len(ordered)}/{len(items)}) in {(time.time() - t_start) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()
