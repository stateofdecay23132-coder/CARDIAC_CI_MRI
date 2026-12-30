"""Phase 4C (R18). Benchmark phase-resolved C^2 cubic diffeomorphic spline vs baselines & 4D-INR.

See docs/research/PHASE4C_SPLINE_PROTOCOL_RU.md.
Evaluates:
  * Tier 1: Analytical 4D beating-ellipsoid phantom (exact known EDV/ESV/EF)
  * Tier 2: Stratified 10-patient real ACDC 4D cohort (3 DCM, 4 HCM, 3 MINF; zero nnU-Net overlap)

Run from repo root:
    PYTHONPATH=src:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
        python -u -m scripts.run_phase4c_spline4d \
        --acdc-dir data/acdc \
        --out-phantom docs/research/phase4c_phantom.json \
        --out-acdc docs/research/phase4c_acdc10.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy
import torch
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim_fn

from inr4d.data.acdc import load_acdc_patient
from inr4d.recon import spline_diffeo4d as sd
from inr4d.recon.metamorphosis4d import (
    synthesize_cubic_bspline_z,
    synthesize_linear_z,
)
from inr4d.recon.phase4a_temporal import synthesize_cubic_periodic

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/research/PHASE4C_SPLINE_PROTOCOL_RU.md"
PROTOCOL_SHA = "d0cac42c2d00e98fb6c65050d1bfb54628864990558137c3d8bba3aadf87b38b"

ACDC_COHORT = (
    "patient015",
    "patient016",
    "patient017",
    "patient021",
    "patient023",
    "patient024",
    "patient025",
    "patient042",
    "patient043",
    "patient044",
)
FORBIDDEN_PATIENT = "patient051"

ALL_METHODS = (
    "linear_z_mag",
    "cubic_bspline_z_mag",
    "siren_4d",
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "svf_harmonic_cubic",
)
GEOM_METHODS = (
    "linear_z_mag",
    "cubic_bspline_z_mag",
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "svf_harmonic_cubic",
)


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def verify_protocol() -> None:
    raw = PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
    got = hashlib.sha256(raw).hexdigest()
    require(got == PROTOCOL_SHA, f"Protocol SHA mismatch: {got} != {PROTOCOL_SHA}")


# ---------------------------------------------------------------------------
# Metrics (strictly post-synthesis, zero solver visibility)
# ---------------------------------------------------------------------------
def _psnr(pred: np.ndarray, gt: np.ndarray, data_range: float) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    if mse <= 1e-18:
        return 100.0
    return float(10.0 * math.log10((data_range ** 2) / mse))


def _hfen(pred: np.ndarray, gt: np.ndarray) -> float:
    # 2D LoG per (z, t) slice
    num = 0.0
    den = 0.0
    for z in range(gt.shape[2]):
        for t in range(gt.shape[3]):
            lp = gaussian_laplace(pred[:, :, z, t].astype(np.float64), sigma=1.5)
            lg = gaussian_laplace(gt[:, :, z, t].astype(np.float64), sigma=1.5)
            num += float(np.sum((lp - lg) ** 2))
            den += float(np.sum(lg ** 2))
    return float(math.sqrt(num / max(den, 1e-18)))


def _ssim_mean(pred: np.ndarray, gt: np.ndarray, data_range: float) -> float:
    vals = []
    for z in range(gt.shape[2]):
        for t in range(gt.shape[3]):
            p2 = pred[:, :, z, t].astype(np.float64)
            g2 = gt[:, :, z, t].astype(np.float64)
            win = min(7, p2.shape[0], p2.shape[1])
            if win % 2 == 0:
                win -= 1
            win = max(win, 3)
            vals.append(float(ssim_fn(g2, p2, data_range=data_range, win_size=win)))
    return float(np.mean(vals))


def evaluate_image_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    z_hid: list[int],
    t_hid: list[int],
    roi: tuple[int, int, int, int],
) -> dict[str, float]:
    y0, y1, x0, x1 = roi
    p_sub = pred[:, :, z_hid, :][:, :, :, t_hid]
    g_sub = gt[:, :, z_hid, :][:, :, :, t_hid]
    dr_full = max(float(gt.max() - gt.min()), 1e-6)
    p_roi = p_sub[y0:y1, x0:x1, :, :]
    g_roi = g_sub[y0:y1, x0:x1, :, :]
    dr_roi = max(float(gt[y0:y1, x0:x1, :, :].max() - gt[y0:y1, x0:x1, :, :].min()), 1e-6)
    return {
        "psnr_full": _psnr(p_sub, g_sub, dr_full),
        "psnr_roi": _psnr(p_roi, g_roi, dr_roi),
        "ssim_roi": _ssim_mean(p_roi, g_roi, dr_roi),
        "hfen_roi": _hfen(p_roi, g_roi),
    }


def _dice_3d(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    inter = float(np.sum(pred_bin & gt_bin))
    denom = float(np.sum(pred_bin) + np.sum(gt_bin))
    return 1.0 if denom == 0.0 else float(2.0 * inter / denom)


def _vol_ml(mask_3d: np.ndarray, spacing: tuple[float, float, float]) -> float:
    voxel_ml = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
    return float(np.sum(mask_3d)) * voxel_ml


def _evaluate_label_volumetry(
    pred_ed: np.ndarray,
    pred_es: np.ndarray,
    gt_ed: np.ndarray,
    gt_es: np.ndarray,
    z_hid: list[int],
    spacing: tuple[float, float, float],
) -> dict[str, float]:
    """Compute exact 3D hidden Dice and full-stack LV EDV/ESV/EF errors from integer label masks."""
    # ACDC classes: 1=RV, 2=MYO, 3=LV
    dices = {}
    for cls_id, name in ((1, "rv"), (2, "myo"), (3, "lv")):
        d_ed = _dice_3d(pred_ed[:, :, z_hid] == cls_id, gt_ed[:, :, z_hid] == cls_id)
        d_es = _dice_3d(pred_es[:, :, z_hid] == cls_id, gt_es[:, :, z_hid] == cls_id)
        dices[name] = 0.5 * (d_ed + d_es)

    edv_gt = _vol_ml(gt_ed == 3, spacing)
    esv_gt = _vol_ml(gt_es == 3, spacing)
    ef_gt = 100.0 * (edv_gt - esv_gt) / max(edv_gt, 1e-6)

    edv_pr = _vol_ml(pred_ed == 3, spacing)
    esv_pr = _vol_ml(pred_es == 3, spacing)
    ef_pr = 100.0 * (edv_pr - esv_pr) / max(edv_pr, 1e-6)

    return {
        "hidden_rv_dice_3d": dices["rv"],
        "hidden_myo_dice_3d": dices["myo"],
        "hidden_lv_dice_3d": dices["lv"],
        "hidden_mean_dice_3d": float((dices["rv"] + dices["myo"] + dices["lv"]) / 3.0),
        "gt_lv_edv_ml": edv_gt,
        "gt_lv_esv_ml": esv_gt,
        "gt_lv_ef_pct": ef_gt,
        "signed_lv_edv_err_ml": float(edv_pr - edv_gt),
        "abs_lv_edv_err_ml": float(abs(edv_pr - edv_gt)),
        "signed_lv_esv_err_ml": float(esv_pr - esv_gt),
        "abs_lv_esv_err_ml": float(abs(esv_pr - esv_gt)),
        "signed_lv_ef_err_pp": float(ef_pr - ef_gt),
        "abs_lv_ef_err_pp": float(abs(ef_pr - ef_gt)),
    }


def _onehot(mask_3d: np.ndarray, n_classes: int = 4) -> np.ndarray:
    H, W, D = mask_3d.shape
    out = np.zeros((n_classes, H, W, D), dtype=np.float32)
    for c in range(n_classes):
        out[c] = (mask_3d == c).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Shared 7-method runner on one 4D volume
# ---------------------------------------------------------------------------
def run_all_methods_on_volume(
    vol_gt: np.ndarray,
    spacing: tuple[float, float, float],
    z_obs: list[int],
    z_hid: list[int],
    t_obs: list[int],
    t_hid: list[int],
    *,
    siren_steps: int = 300,
    svf_steps: tuple[int, ...] = (30, 30),
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, dict]]:
    """Run all 7 zero-training 4D methods strictly from masked observed (z_obs, t_obs) voxels."""
    H, W, D, T = vol_gt.shape
    spacing_xy = (float(spacing[0]), float(spacing[1]))
    z_all_mm = np.arange(D, dtype=np.float64) * float(spacing[2])
    z_obs_mm = z_all_mm[z_obs]
    tau_all = np.arange(T, dtype=np.float64) / float(T)
    tau_obs = tau_all[t_obs]

    # Hard zero-leakage isolation: corrupt unseen entries with NaN before slicing observed data
    vol_masked = np.full_like(vol_gt, np.nan, dtype=np.float32)
    for zi in z_obs:
        for ti in t_obs:
            vol_masked[:, :, zi, ti] = vol_gt[:, :, zi, ti]
    vol_obs_sparse = vol_masked[:, :, z_obs, :][:, :, :, t_obs].copy()
    require(np.isfinite(vol_obs_sparse).all(), "Observed slice/phase data contains nonfinite values")

    # Shared periodic cubic temporal interpolation on observed slices (t_obs -> all T)
    t_temp0 = time.perf_counter()
    vol_obs_dense_t = np.empty((H, W, len(z_obs), T), dtype=np.float32)
    for k in range(len(z_obs)):
        vol_obs_dense_t[:, :, k, :] = synthesize_cubic_periodic(
            vol_obs_sparse[:, :, k, :], tau_obs, tau_all
        ).astype(np.float32)
    temp_sec = float(time.perf_counter() - t_temp0)

    preds: dict[str, np.ndarray] = {}
    diags: dict[str, dict] = {}
    models: dict[str, dict] = {}

    # 1. linear_z_mag
    t0 = time.perf_counter()
    preds["linear_z_mag"] = synthesize_linear_z(vol_obs_dense_t, z_obs_mm, z_all_mm)
    diags["linear_z_mag"] = {
        "total_seconds": float(temp_sec + time.perf_counter() - t0),
        "synth_min_det_j": 1.0,
        "synth_folding_frac": 0.0,
    }

    # 2. cubic_bspline_z_mag
    t0 = time.perf_counter()
    preds["cubic_bspline_z_mag"] = synthesize_cubic_bspline_z(vol_obs_dense_t, z_obs_mm, z_all_mm)
    diags["cubic_bspline_z_mag"] = {
        "total_seconds": float(temp_sec + time.perf_counter() - t0),
        "synth_min_det_j": 1.0,
        "synth_folding_frac": 0.0,
    }

    # 3. siren_4d (periodic 4D-INR directly on sparse observed (z_obs, t_obs))
    preds["siren_4d"], diags["siren_4d"] = sd.synthesize_siren_4d(
        vol_obs_sparse,
        z_obs_mm,
        tau_obs,
        z_all_mm,
        tau_all,
        spacing_xy,
        hidden_features=128,
        hidden_layers=3,
        omega_0=15.0,
        steps=siren_steps,
        batch_size=16384,
        lr=1e-3,
        seed=0,
        device="cpu",
    )

    # 4 & 6. Static SVF (K_h=0) shared between svf_static (chord) and svf_cubic_static (C^2 spline)
    m_stat_chord = sd.fit_stack_spline_4d(
        vol_obs_sparse,
        z_obs_mm,
        spacing_xy,
        tau_obs=tau_obs,
        n_harmonics=0,
        use_cubic_z=False,
        scales=(2, 1),
        steps=svf_steps,
        device="cpu",
    )
    preds["svf_static"], diags["svf_static"] = sd.synthesize_stack_spline_4d(
        m_stat_chord, vol_obs_dense_t, z_all_mm, tau_query=tau_all
    )
    diags["svf_static"]["total_seconds"] += temp_sec
    models["svf_static"] = m_stat_chord

    m_stat_cubic = dict(m_stat_chord)
    m_stat_cubic["tangents"] = sd.solve_natural_cubic_tangents(m_stat_chord["v_stack"], z_obs_mm)
    m_stat_cubic["use_cubic_z"] = True
    preds["svf_cubic_static"], diags["svf_cubic_static"] = sd.synthesize_stack_spline_4d(
        m_stat_cubic, vol_obs_dense_t, z_all_mm, tau_query=tau_all
    )
    diags["svf_cubic_static"]["total_seconds"] += temp_sec
    models["svf_cubic_static"] = m_stat_cubic

    # 5 & 7. Phase-resolved harmonic SVF (K_h=2) shared between svf_harmonic and svf_harmonic_cubic
    m_harm_chord = sd.fit_stack_spline_4d(
        vol_obs_sparse,
        z_obs_mm,
        spacing_xy,
        tau_obs=tau_obs,
        n_harmonics=2,
        use_cubic_z=False,
        scales=(2, 1),
        steps=svf_steps,
        device="cpu",
    )
    preds["svf_harmonic"], diags["svf_harmonic"] = sd.synthesize_stack_spline_4d(
        m_harm_chord, vol_obs_dense_t, z_all_mm, tau_query=tau_all
    )
    diags["svf_harmonic"]["total_seconds"] += temp_sec
    models["svf_harmonic"] = m_harm_chord

    m_harm_cubic = dict(m_harm_chord)
    m_harm_cubic["tangents"] = sd.solve_natural_cubic_tangents(m_harm_chord["v_stack"], z_obs_mm)
    m_harm_cubic["use_cubic_z"] = True
    preds["svf_harmonic_cubic"], diags["svf_harmonic_cubic"] = sd.synthesize_stack_spline_4d(
        m_harm_cubic, vol_obs_dense_t, z_all_mm, tau_query=tau_all
    )
    diags["svf_harmonic_cubic"]["total_seconds"] += temp_sec
    models["svf_harmonic_cubic"] = m_harm_cubic

    return preds, diags, models


# ---------------------------------------------------------------------------
# Tier 1: Analytical 4D beating-ellipsoid heart phantom
# ---------------------------------------------------------------------------
def build_beating_ellipsoid_phantom() -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build exact analytical 4D prolate-spheroid LV+MYO phantom [96, 96, 11, 16]."""
    H, W, D, T = 96, 96, 11, 16
    spacing = (1.5, 1.5, 10.0)
    yy, xx = np.meshgrid(
        (np.arange(H) - H / 2.0) * spacing[1],
        (np.arange(W) - W / 2.0) * spacing[0],
        indexing="ij",
    )
    z_mm = np.arange(D, dtype=np.float64) * spacing[2]
    tau = np.arange(T, dtype=np.float64) / float(T)

    # Slight realistic oblique LV axis shift along z + cardiac wall thickening
    z_c = 25.0
    L = 78.0
    vol = np.empty((H, W, D, T), dtype=np.float32)
    lv_gt = np.zeros((H, W, D, T), dtype=bool)

    for zi, zv in enumerate(z_mm):
        # Smooth oblique center drift along z
        cy = 0.08 * (zv - z_c)
        cx = -0.06 * (zv - z_c)
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        dome = math.sqrt(max(1.0 - ((zv - z_c) / L) ** 2, 0.04))
        for ti, tv in enumerate(tau):
            # ED at ti=0 (R_base=26mm, wall=8mm), ES at ti=8 (R_base=15mm, wall=12mm)
            r_endo = (20.5 + 5.5 * math.cos(2.0 * math.pi * tv)) * dome
            wall = (10.0 - 2.0 * math.cos(2.0 * math.pi * tv)) * (0.75 + 0.25 * dome)
            r_epi = r_endo + wall

            # Smooth anti-aliased edges (width 0.8 mm)
            p_endo = 1.0 / (1.0 + np.exp((rr - r_endo) / 0.8))
            p_epi = 1.0 / (1.0 + np.exp((rr - r_epi) / 0.8))
            # Background chest wall + myocardium (0.35) + bright blood pool (1.0)
            chest = 0.12 * np.exp(-0.5 * ((yy / 58.0) ** 2 + (xx / 52.0) ** 2))
            img = chest + 0.35 * (p_epi - p_endo) + 1.0 * p_endo
            vol[:, :, zi, ti] = img.astype(np.float32)
            lv_gt[:, :, zi, ti] = rr < r_endo

    return vol, lv_gt, spacing


def run_tier1_phantom() -> dict:
    vol, lv_gt, spacing = build_beating_ellipsoid_phantom()
    H, W, D, T = vol.shape
    z_obs = list(range(0, D, 2))  # [0, 2, 4, 6, 8, 10]
    z_hid = [i for i in range(D) if i not in z_obs]
    t_obs = list(range(0, T, 2))
    t_hid = [i for i in range(T) if i not in t_obs]
    roi = (16, 80, 16, 80)

    preds, diags, _ = run_all_methods_on_volume(
        vol, spacing, z_obs, z_hid, t_obs, t_hid, siren_steps=300, svf_steps=(30, 30)
    )

    ed_idx, es_idx = 0, T // 2
    edv_gt = _vol_ml(lv_gt[:, :, :, ed_idx], spacing)
    esv_gt = _vol_ml(lv_gt[:, :, :, es_idx], spacing)
    ef_gt = 100.0 * (edv_gt - esv_gt) / edv_gt

    # Exact midpoint threshold between myocardium (0.35) and blood pool (1.0)
    thr = 0.675
    methods_out = {}
    for name in ALL_METHODS:
        pr = preds[name]
        img_m = evaluate_image_metrics(pr, vol, z_hid, t_hid, roi)
        pr_ed = pr[:, :, :, ed_idx] > thr
        pr_es = pr[:, :, :, es_idx] > thr
        d_ed = _dice_3d(pr_ed[:, :, z_hid], lv_gt[:, :, z_hid, ed_idx])
        d_es = _dice_3d(pr_es[:, :, z_hid], lv_gt[:, :, z_hid, es_idx])
        edv_pr = _vol_ml(pr_ed, spacing)
        esv_pr = _vol_ml(pr_es, spacing)
        ef_pr = 100.0 * (edv_pr - esv_pr) / max(edv_pr, 1e-6)
        methods_out[name] = {
            **img_m,
            "hidden_lv_dice_3d": 0.5 * (d_ed + d_es),
            "signed_lv_edv_err_ml": float(edv_pr - edv_gt),
            "abs_lv_edv_err_ml": float(abs(edv_pr - edv_gt)),
            "signed_lv_esv_err_ml": float(esv_pr - esv_gt),
            "abs_lv_esv_err_ml": float(abs(esv_pr - esv_gt)),
            "signed_lv_ef_err_pp": float(ef_pr - ef_gt),
            "abs_lv_ef_err_pp": float(abs(ef_pr - ef_gt)),
            "diagnostics": diags[name],
        }

    hc = methods_out["svf_harmonic_cubic"]
    st = methods_out["svf_static"]
    edv_reduction = 1.0 - hc["abs_lv_edv_err_ml"] / max(st["abs_lv_edv_err_ml"], 1e-9)
    ef_reduction = 1.0 - hc["abs_lv_ef_err_pp"] / max(st["abs_lv_ef_err_pp"], 1e-9)
    passes_tier1 = bool(
        edv_reduction >= 0.50
        and ef_reduction >= 0.50
        and hc["diagnostics"]["synth_folding_frac"] == 0.0
        and all(
            hc["psnr_full"] > methods_out[b]["psnr_full"]
            and hc["hidden_lv_dice_3d"] > methods_out[b]["hidden_lv_dice_3d"]
            for b in ("linear_z_mag", "cubic_bspline_z_mag", "siren_4d", "svf_static")
        )
    )
    return {
        "protocol_sha256": PROTOCOL_SHA,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gt_lv_edv_ml": edv_gt,
        "gt_lv_esv_ml": esv_gt,
        "gt_lv_ef_pct": ef_gt,
        "methods": methods_out,
        "edv_err_reduction_vs_static": float(edv_reduction),
        "ef_err_reduction_vs_static": float(ef_reduction),
        "passes_tier1": passes_tier1,
    }


# ---------------------------------------------------------------------------
# Tier 2: Stratified 10-patient real ACDC 4D benchmark
# ---------------------------------------------------------------------------
def _load_acdc_gt_ed_es(pdir: Path, pid: str) -> tuple[int, int, np.ndarray, np.ndarray, str]:
    info = {}
    for line in (pdir / "Info.cfg").read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    ed_idx = int(info["ED"]) - 1
    es_idx = int(info["ES"]) - 1
    group = info.get("Group", "UNK")

    def _find_gt(frame_1idx: int) -> np.ndarray:
        for ext in (".nii", ".nii.gz"):
            p = pdir / f"{pid}_frame{frame_1idx:02d}_gt{ext}"
            if p.exists():
                return np.rint(nib.load(str(p)).get_fdata()).astype(np.int32)
        raise FileNotFoundError(f"Missing GT mask for {pid} frame {frame_1idx}")

    return ed_idx, es_idx, _find_gt(ed_idx + 1), _find_gt(es_idx + 1), group


def _heart_roi_from_gt(gt_ed: np.ndarray, gt_es: np.ndarray, H: int, W: int) -> tuple[int, int, int, int]:
    fg = (gt_ed > 0).any(axis=2) | (gt_es > 0).any(axis=2)
    ys, xs = np.where(fg)
    if ys.size == 0:
        return (0, H, 0, W)
    pad = 12
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(H, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(W, int(xs.max()) + pad + 1)
    return (y0, y1, x0, x1)


def _paired_bootstrap(deltas: np.ndarray, seed: int = 0, n_boot: int = 2000) -> dict:
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "ci95": [float(lo), float(hi)],
        "wins_pos": int(np.sum(arr > 0)),
        "wins_neg": int(np.sum(arr < 0)),
    }


def run_tier2_acdc(acdc_dir: Path) -> dict:
    for p in ACDC_COHORT:
        require(FORBIDDEN_PATIENT not in p.lower(), f"Forbidden patient {p}")

    records = []
    for pid in ACDC_COHORT:
        pdir = acdc_dir / pid
        vol4d = load_acdc_patient(str(pdir))
        ed_idx, es_idx, gt_ed, gt_es, group = _load_acdc_gt_ed_es(pdir, pid)
        vol = vol4d.data.astype(np.float32)
        spacing = tuple(float(s) for s in vol4d.spacing)
        H, W, D, T = vol.shape
        require(D >= 8, f"{pid} has too few slices: {D}")

        z_obs = sorted(set(range(0, D, 2)) | {D - 1})
        z_hid = [i for i in range(D) if i not in z_obs]
        t_obs = list(range(0, T, 2))
        t_hid = [i for i in range(T) if i not in t_obs]
        z_all_mm = np.arange(D, dtype=np.float64) * spacing[2]
        z_obs_mm = z_all_mm[z_obs]
        tau_ed = float(ed_idx) / float(T)
        tau_es = float(es_idx) / float(T)
        roi = _heart_roi_from_gt(gt_ed, gt_es, H, W)

        preds, diags, models = run_all_methods_on_volume(
            vol, spacing, z_obs, z_hid, t_obs, t_hid, siren_steps=300, svf_steps=(30, 30)
        )

        # Leak-free geometric mask transport from observed slices ONLY (no nnU-Net!)
        oh_ed_obs = _onehot(gt_ed[:, :, z_obs])
        oh_es_obs = _onehot(gt_es[:, :, z_obs])

        rec_methods = {}
        for name in ALL_METHODS:
            img_m = evaluate_image_metrics(preds[name], vol, z_hid, t_hid, roi)
            geom_m = None
            if name in GEOM_METHODS:
                if name == "linear_z_mag":
                    p_ed = sd.interpolate_onehot_masks_baseline(oh_ed_obs, z_obs_mm, z_all_mm, "linear")
                    p_es = sd.interpolate_onehot_masks_baseline(oh_es_obs, z_obs_mm, z_all_mm, "linear")
                elif name == "cubic_bspline_z_mag":
                    p_ed = sd.interpolate_onehot_masks_baseline(oh_ed_obs, z_obs_mm, z_all_mm, "cubic")
                    p_es = sd.interpolate_onehot_masks_baseline(oh_es_obs, z_obs_mm, z_all_mm, "cubic")
                else:
                    p_ed = sd.transport_onehot_masks_3d(models[name], oh_ed_obs, z_all_mm, tau_ed)
                    p_es = sd.transport_onehot_masks_3d(models[name], oh_es_obs, z_all_mm, tau_es)
                m_ed = np.argmax(p_ed, axis=0).astype(np.int32)
                m_es = np.argmax(p_es, axis=0).astype(np.int32)
                geom_m = _evaluate_label_volumetry(m_ed, m_es, gt_ed, gt_es, z_hid, spacing)
            rec_methods[name] = {
                "image": img_m,
                "geom": geom_m,
                "diagnostics": diags[name],
            }

        print(
            f"[ACDC {pid} | {group} | {H}x{W}x{D}x{T}] "
            f"PSNR full: lin={rec_methods['linear_z_mag']['image']['psnr_full']:.2f} "
            f"siren={rec_methods['siren_4d']['image']['psnr_full']:.2f} "
            f"svf0={rec_methods['svf_static']['image']['psnr_full']:.2f} "
            f"harm={rec_methods['svf_harmonic']['image']['psnr_full']:.2f} "
            f"cub0={rec_methods['svf_cubic_static']['image']['psnr_full']:.2f} "
            f"hc={rec_methods['svf_harmonic_cubic']['image']['psnr_full']:.2f} | "
            f"EDV err(mL): svf0={rec_methods['svf_static']['geom']['signed_lv_edv_err_ml']:+.1f} "
            f"hc={rec_methods['svf_harmonic_cubic']['geom']['signed_lv_edv_err_ml']:+.1f}"
        )
        records.append(
            {
                "patient": pid,
                "group": group,
                "shape": [H, W, D, T],
                "spacing_mm": list(spacing),
                "z_obs": z_obs,
                "z_hid": z_hid,
                "t_obs": t_obs,
                "t_hid": t_hid,
                "ed_idx": ed_idx,
                "es_idx": es_idx,
                "roi": list(roi),
                "methods": rec_methods,
            }
        )

    # Aggregate summary & paired bootstrap comparisons
    summary = {}
    for name in ALL_METHODS:
        img_keys = ("psnr_full", "psnr_roi", "ssim_roi", "hfen_roi")
        agg_img = {k: float(np.mean([r["methods"][name]["image"][k] for r in records])) for k in img_keys}
        agg_geom = None
        if name in GEOM_METHODS:
            g_keys = (
                "hidden_mean_dice_3d",
                "hidden_myo_dice_3d",
                "hidden_lv_dice_3d",
                "signed_lv_edv_err_ml",
                "abs_lv_edv_err_ml",
                "abs_lv_esv_err_ml",
                "signed_lv_ef_err_pp",
                "abs_lv_ef_err_pp",
            )
            agg_geom = {k: float(np.mean([r["methods"][name]["geom"][k] for r in records])) for k in g_keys}
        agg_time = float(np.mean([r["methods"][name]["diagnostics"]["total_seconds"] for r in records]))
        max_fold = float(
            max(r["methods"][name]["diagnostics"].get("synth_folding_frac", 0.0) for r in records)
        )
        summary[name] = {
            "image": agg_img,
            "geom": agg_geom,
            "mean_total_seconds": agg_time,
            "max_folding_frac": max_fold,
        }

    paired = {}
    for comp in ("svf_static", "svf_harmonic", "svf_cubic_static", "linear_z_mag", "cubic_bspline_z_mag", "siren_4d"):
        p_entry = {}
        for k in ("psnr_full", "psnr_roi", "ssim_roi", "hfen_roi"):
            deltas = np.array(
                [r["methods"]["svf_harmonic_cubic"]["image"][k] - r["methods"][comp]["image"][k] for r in records]
            )
            p_entry[k] = _paired_bootstrap(deltas)
        if comp in GEOM_METHODS:
            for k in ("hidden_mean_dice_3d", "hidden_myo_dice_3d", "abs_lv_edv_err_ml", "abs_lv_ef_err_pp"):
                deltas = np.array(
                    [r["methods"]["svf_harmonic_cubic"]["geom"][k] - r["methods"][comp]["geom"][k] for r in records]
                )
                p_entry[k] = _paired_bootstrap(deltas)
        paired[f"svf_harmonic_cubic_minus_{comp}"] = p_entry

    p_vs_st = paired["svf_harmonic_cubic_minus_svf_static"]
    hc_s = summary["svf_harmonic_cubic"]
    st_s = summary["svf_static"]
    passes_tier2 = bool(
        p_vs_st["psnr_full"]["mean"] >= 0.20
        and p_vs_st["psnr_full"]["wins_pos"] >= 8
        and abs(hc_s["geom"]["signed_lv_edv_err_ml"]) < abs(st_s["geom"]["signed_lv_edv_err_ml"])
        and hc_s["geom"]["abs_lv_ef_err_pp"] < st_s["geom"]["abs_lv_ef_err_pp"]
        and hc_s["image"]["psnr_roi"] > summary["siren_4d"]["image"]["psnr_roi"]
        and hc_s["image"]["ssim_roi"] > summary["siren_4d"]["image"]["ssim_roi"]
        and hc_s["image"]["psnr_roi"] > summary["linear_z_mag"]["image"]["psnr_roi"]
        and hc_s["image"]["ssim_roi"] > summary["linear_z_mag"]["image"]["ssim_roi"]
        and hc_s["max_folding_frac"] == 0.0
    )

    return {
        "protocol_sha256": PROTOCOL_SHA,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cohort": list(ACDC_COHORT),
        "records": records,
        "summary": summary,
        "paired": paired,
        "passes_tier2": passes_tier2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acdc-dir", type=Path, default=ROOT / "data/acdc")
    parser.add_argument("--out-phantom", type=Path, required=True)
    parser.add_argument("--out-acdc", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    verify_protocol()

    print("=== Tier 1: Analytical 4D Beating-Ellipsoid Phantom ===")
    t1 = run_tier1_phantom()
    args.out_phantom.write_text(json.dumps(t1, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Tier 1 done | passes_tier1={t1['passes_tier1']} | "
        f"EDV red={t1['edv_err_reduction_vs_static']*100:.1f}% | "
        f"EF red={t1['ef_err_reduction_vs_static']*100:.1f}%"
    )

    print("=== Tier 2: Stratified 10-Patient Real ACDC Cohort ===")
    t2 = run_tier2_acdc(args.acdc_dir)
    args.out_acdc.write_text(json.dumps(t2, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Tier 2 done | passes_tier2={t2['passes_tier2']}")


if __name__ == "__main__":
    main()
