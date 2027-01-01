"""AI-assisted: Stage A3 held-out OCMR anatomical and mechanistic validation of Phase 3H.

See docs/research/A3_OCMR_HELD_OUT_PROTOCOL_RU.md and docs/research/a3_ocmr_cohort.json.
Zero tuning, zero mask leakage, fixed instrumentation, per-record atomic checkpoint resume.
Frozen Phase 3H (src/inr4d/recon/harmonic_sense.py) is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import binary_erosion
from scipy.stats import spearmanr
import torch

from inr4d.data.ocmr import OCMRSlice, load_ocmr_h5
from inr4d.recon import harmonic_sense as h
from inr4d.recon.multicoil import make_vista_kt_mask
from scripts import audit_harmonic_dcac_budget as a2c
from scripts import audit_harmonic_mechanism as mech
from scripts import run_phase3h as bench
from scripts.run_phase2_ocmr_benchmark import ensure_ocmr_file
from scripts.run_phase3a_ocmr_downstream import _compute_dc_residual, _rss_from_xhat
from scripts.run_phase3d_promptmr_and_prospective import (
    _atomic_write_json,
    _compute_metrics_rss_from_rss as rss_scores,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/research/A3_OCMR_HELD_OUT_PROTOCOL_RU.md"
COHORT_JSON = ROOT / "docs/research/a3_ocmr_cohort.json"
PROTOCOL_SHA = "5883344d1ea46f2612922d1db7253590817a1e7f06e8afb4e5666cff3aed8965"

CORE_ARMS = ("F36", "F72", "QT", "D", "H")
SYNERGY_ARMS = ("H_space_only", "H_time_only")


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest_binary_file(path: Path) -> str:
    h_sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h_sha.update(chunk)
    return h_sha.hexdigest()


def git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 1. Factorial synergy precision builders (matched n_terms=3 to Phase 3H)
# ---------------------------------------------------------------------------
def build_h_factorial_precisions(
    pilot_t: torch.Tensor,
    smaps_t: torch.Tensor,
    variance: float,
) -> dict[str, tuple[torch.Tensor, list[torch.Tensor]]]:
    """Decompose Phase 3H precision into H_space_only and H_time_only with matched coefficients."""
    diag_h, links_h = h._precision(pilot_t, smaps_t, float(variance))
    # Build pure spatial diag from links_h: sum_e (w_e + roll(w_e, +1))
    # Wait: links_h[axis] = w_e * U_e where |U_e| = 1 on active edges, 0 on inactive -> |links_h| == w_e!
    diag_space = torch.zeros_like(diag_h)
    for axis in (0, 1):
        w_e = links_h[axis].abs()
        diag_space = diag_space + w_e + torch.roll(w_e, 1, dims=axis)
    diag_time = (diag_h - diag_space).clamp_min(0.0)
    zero_links = [torch.zeros_like(links_h[0]), torch.zeros_like(links_h[1])]
    return {
        "H_space_only": (diag_space, links_h),
        "H_time_only": (diag_time, zero_links),
        "H": (diag_h, links_h),
    }


@torch.no_grad()
def run_a3_physics_arms(
    k: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    variance: float,
    device: torch.device,
    include_synergy: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Run F36, F72, QT, D, H (and optional H_space_only, H_time_only) with clean instrumentation."""
    fista_imgs, fista_costs = a2c.run_fista_trajectory(
        k, mask, smaps, variance, checkpoints=(36, 72), device=device
    )
    pilot = fista_imgs["F36"]

    y, m, s_t, x0 = h._inputs(k, mask, smaps, pilot, device)
    op = a2c.CountedMultiCoilOperator(s_t, m)

    t_setup0 = time.perf_counter()
    normal_fn = h._cartesian_normal(op)
    uses_gram = normal_fn != op.normal
    rhs = h._tfft(op.adjoint(y))
    z0 = h._tfft(x0)
    data_diag = s_t.abs().square().sum(0)[..., None] * m.float().mean()
    shared_setup_sec = time.perf_counter() - t_setup0
    shared_ah_calls = int(op.ah_calls)

    prior_specs: dict[str, tuple[tuple[torch.Tensor, list[torch.Tensor]], float]] = {}

    t_qt = time.perf_counter()
    comp_qt = a2c.build_temporal_only_components(pilot, variance)
    prec_qt = a2c.components_to_spectral_precision(comp_qt, "QT")
    prior_specs["QT"] = ((prec_qt[0].to(device), [lk.to(device) for lk in prec_qt[1]]), time.perf_counter() - t_qt)

    t_d = time.perf_counter()
    comp_d = a2c.build_image_space_components(pilot, smaps, variance, use_transport=True)
    prec_d = a2c.components_to_spectral_precision(comp_d, "D")
    prior_specs["D"] = ((prec_d[0].to(device), [lk.to(device) for lk in prec_d[1]]), time.perf_counter() - t_d)

    t_h = time.perf_counter()
    if include_synergy:
        fact = build_h_factorial_precisions(x0, s_t, float(variance))
        dt_h = time.perf_counter() - t_h
        prior_specs["H"] = (fact["H"], dt_h)
        prior_specs["H_space_only"] = (fact["H_space_only"], dt_h)
        prior_specs["H_time_only"] = (fact["H_time_only"], dt_h)
    else:
        prec_h = h._precision(x0, s_t, float(variance))
        prior_specs["H"] = (prec_h, time.perf_counter() - t_h)

    arms_to_run = ["QT", "D", "H"] + (list(SYNERGY_ARMS) if include_synergy else [])
    imgs: dict[str, np.ndarray] = {"F36": fista_imgs["F36"], "F72": fista_imgs["F72"]}
    costs: dict[str, dict] = {"F36": fista_costs["F36"], "F72": fista_costs["F72"]}

    for arm in arms_to_run:
        (diag, links), prior_sec = prior_specs[arm]
        normal_counter = {"count": 0}

        def counted_normal(z_img: torch.Tensor) -> torch.Tensor:
            normal_counter["count"] += 1
            return normal_fn(z_img)

        def lhs(z_freq: torch.Tensor) -> torch.Tensor:
            return h._tfft(counted_normal(h._tifft(z_freq))) + h._graph(z_freq, diag, links)

        pre = (data_diag + diag).clamp_min(1e-10).reciprocal()
        t_pcg0 = time.perf_counter()
        z_sol, steps, rel_res = h._pcg(lhs, rhs, z0, pre)
        img = h._tifft(z_sol).cpu().numpy().astype(np.complex64)
        pcg_sec = time.perf_counter() - t_pcg0
        main_normal_calls = int(normal_counter["count"])

        mech.require(np.isfinite(img).all(), f"Nonfinite output in {arm}")
        imgs[arm] = img
        f36_c = fista_costs["F36"]
        stage2_sec = float(shared_setup_sec + prior_sec + pcg_sec)
        costs[arm] = {
            "steps": int(steps),
            "residual": float(rel_res),
            "stage1_sec": float(f36_c["stage1_sec"]),
            "stage2_sec": stage2_sec,
            "total_sec": float(f36_c["stage1_sec"] + stage2_sec),
            "a_calls_total": int(f36_c["a_calls_total"] + (0 if uses_gram else main_normal_calls)),
            "ah_calls_total": int(
                f36_c["ah_calls_total"] + shared_ah_calls + (0 if uses_gram else main_normal_calls)
            ),
            "fft_normal_calls": int(f36_c["fft_normal_calls"] + (0 if uses_gram else main_normal_calls)),
            "gram_normal_calls": int(main_normal_calls if uses_gram else 0),
            "svd_calls": int(f36_c["svd_calls"]),
        }

    return imgs, costs


# ---------------------------------------------------------------------------
# 2. Anatomical myocardium metrics and 6 mechanistic diagnostics (Section 5.4)
# ---------------------------------------------------------------------------
def compute_ky_support_frac(kspace: np.ndarray) -> float:
    """Fraction of ky phase-encoding lines with nonzero signal in raw kspace [C, H, W, T]."""
    k = np.asarray(kspace)
    if k.ndim != 4 or k.shape[1] == 0:
        raise ValueError(f"Expected 4D kspace [C, H, W, T], got {k.shape}")
    ky_active = np.any(np.abs(k) > 0, axis=(0, 2, 3))
    return float(np.mean(ky_active))


def extract_myo_boundary_mask(myo_mask: np.ndarray) -> np.ndarray:
    """1-pixel endocardial + epicardial boundary ring for each frame [H, W, T]."""
    m = np.asarray(myo_mask, dtype=bool)
    boundary = np.zeros_like(m, dtype=bool)
    for t_idx in range(m.shape[-1]):
        sl = m[..., t_idx]
        if sl.any():
            boundary[..., t_idx] = sl & (~binary_erosion(sl))
    return boundary


def compute_myo_anatomical_metrics(
    x_complex: np.ndarray,
    sense_ref: np.ndarray,
    proj_ref: np.ndarray,
    gt_rss: np.ndarray,
    roi: tuple[int, int, int, int],
    myo_mask: np.ndarray | None,
) -> dict:
    """Compute myocardium-focused anatomical metrics (full-image HFEN before masking)."""
    mag = np.abs(x_complex).astype(np.float64)
    base_sig = bench.signal_scores(x_complex, sense_ref, proj_ref, roi)
    rss_roi = rss_scores(mag, gt_rss, roi)
    out = {
        "sense_psnr_roi": float(base_sig["sense_psnr_roi"]),
        "sense_hfen_roi": float(base_sig["sense_hfen_roi"]),
        "sense_xt_ssim": float(base_sig["sense_xt_ssim"]),
        "complex_psnr_roi": float(base_sig["complex_psnr"]),
        "dynamic_complex_psnr_roi": float(base_sig["dynamic_complex_psnr"]),
        "heart_roi_rss_psnr": float(rss_roi["psnr_roi"]),
    }
    if myo_mask is None or int(np.sum(myo_mask)) < 20:
        return out

    myo = np.asarray(myo_mask, dtype=bool)
    peak_sense = float(np.percentile(sense_ref, 99.5))
    peak_proj = float(np.percentile(np.abs(proj_ref), 99.5))

    # 1. Myocardium SENSE PSNR
    mse_sense = float(np.mean((mag[myo] - sense_ref[myo]) ** 2))
    out["myo_sense_psnr"] = float(10.0 * math.log10((peak_sense ** 2) / max(mse_sense, 1e-20)))

    # 2. Myocardium HFEN (spatial LoG computed on FULL image BEFORE restricting to myo_mask!)
    out["myo_hfen"] = bench.myo_hfen(mag, sense_ref, myo)

    # 3. Myocardium Complex & Dynamic Complex PSNR
    err_c = (x_complex - proj_ref).astype(np.complex128)
    err_ac = err_c - np.mean(err_c, axis=-1, keepdims=True)
    mse_c = float(np.mean(np.abs(err_c[myo]) ** 2))
    mse_ac = float(np.mean(np.abs(err_ac[myo]) ** 2))
    out["myo_complex_psnr"] = float(10.0 * math.log10((peak_proj ** 2) / max(mse_c, 1e-20)))
    out["myo_dynamic_complex_psnr"] = float(10.0 * math.log10((peak_proj ** 2) / max(mse_ac, 1e-20)))

    # 4. Myocardium temporal intensity curve NRMSE (per-frame mean intensity inside myo)
    t_dim = myo.shape[-1]
    curve_ref = np.array(
        [float(np.mean(sense_ref[..., ti][myo[..., ti]])) if myo[..., ti].any() else 0.0 for ti in range(t_dim)]
    )
    curve_hat = np.array(
        [float(np.mean(mag[..., ti][myo[..., ti]])) if myo[..., ti].any() else 0.0 for ti in range(t_dim)]
    )
    denom = float(np.linalg.norm(curve_ref))
    out["myo_curve_nrmse"] = float(np.linalg.norm(curve_hat - curve_ref) / max(denom, 1e-12))

    # 5. Endocardial/epicardial 1-px boundary ring RMSE
    bnd = extract_myo_boundary_mask(myo)
    if bnd.any():
        out["myo_boundary_mag_rmse"] = float(np.sqrt(np.mean((mag[bnd] - sense_ref[bnd]) ** 2)))
        out["myo_boundary_complex_rmse"] = float(np.sqrt(np.mean(np.abs(err_c[bnd]) ** 2)))
    else:
        out["myo_boundary_mag_rmse"] = None
        out["myo_boundary_complex_rmse"] = None

    # 6. Myocardium x-t SSIM on tight bounding box of myo_2d
    myo_2d = np.any(myo, axis=-1)
    ys, xs = np.nonzero(myo_2d)
    if ys.size >= 4 and (int(ys.max()) - int(ys.min()) >= 2) and (int(xs.max()) - int(xs.min()) >= 2):
        myo_bbox = (
            int(ys.min()),
            int(ys.max()) + 1,
            int(xs.min()),
            int(xs.max()) + 1,
            int(round(float(np.mean(ys)))),
            int(round(float(np.mean(xs)))),
        )
        out["myo_xt_ssim"] = float(rss_scores(mag, sense_ref, myo_bbox)["xt_ssim"])
    else:
        out["myo_xt_ssim"] = None

    return out


def compute_rss_only_metrics(
    rss_hat: np.ndarray,
    gt_rss: np.ndarray,
    roi: tuple[int, ...],
    myo_mask: np.ndarray | None,
) -> dict:
    """Common RSS-only metrics for PromptMR+ and physics-arm RSS parity (no complex/valK)."""
    img = np.asarray(rss_hat, dtype=np.float64)
    ref = np.asarray(gt_rss, dtype=np.float64)
    r_sc = rss_scores(img, ref, roi)
    out: dict = {
        "output_type": "rss_magnitude_only",
        "heart_roi_rss_psnr": float(r_sc["psnr_roi"]),
        "heart_roi_rss_ssim": float(r_sc["ssim_roi"]),
        "heart_roi_rss_hfen": float(r_sc["hfen_roi"]),
        "heart_roi_rss_xt_ssim": float(r_sc["xt_ssim"]),
    }
    if myo_mask is not None and int(np.sum(myo_mask)) >= 20:
        myo = np.asarray(myo_mask, dtype=bool)
        peak = float(np.percentile(ref, 99.5))
        mse = float(np.mean((img[myo] - ref[myo]) ** 2))
        out["myo_rss_psnr"] = float(10.0 * math.log10((peak ** 2) / max(mse, 1e-20)))
        out["myo_rss_hfen"] = bench.myo_hfen(img, ref, myo)
    return out


def compute_mechanistic_diagnostics(
    x_h: np.ndarray,
    x_d: np.ndarray,
    pilot: np.ndarray,
    smaps: np.ndarray,
    variance: float,
    proj_ref: np.ndarray,
    myo_mask: np.ndarray,
) -> dict:
    """Compute all 6 mechanistic diagnostics from Section 5.4 inside myocardium."""
    myo = np.asarray(myo_mask, dtype=bool)
    # Use temporal union of myocardium so temporal FFT operates on fixed spatial support (exact Parseval!)
    myo_2d = np.any(myo, axis=-1)  # [H, W]
    T = proj_ref.shape[-1]
    if not myo_2d.any():
        raise ValueError("Empty myocardium mask in mechanistic diagnostics")

    # 1. GT myocardial harmonic energy distribution (unitary FFT along T)
    z_gt = np.fft.fft(proj_ref.astype(np.complex128), axis=-1, norm="ortho")  # [H, W, T]
    z_h = np.fft.fft(x_h.astype(np.complex128), axis=-1, norm="ortho")
    z_d = np.fft.fft(x_d.astype(np.complex128), axis=-1, norm="ortho")

    gt_k_energy = np.array([float(np.mean(np.abs(z_gt[myo_2d, k]) ** 2)) for k in range(T)])
    ac_total = float(np.sum(gt_k_energy[1:]))
    # Fold conjugate pairs (k, T-k) into non-negative harmonic indices 1..T//2
    n_harm = T // 2
    gt_harm_frac = {}
    low_k_energy = 0.0
    for m in range(1, n_harm + 1):
        e_m = gt_k_energy[m] + (gt_k_energy[T - m] if (T - m) != m else 0.0)
        gt_harm_frac[str(m)] = float(e_m / max(ac_total, 1e-20))
        if m <= 3:
            low_k_energy += e_m
    gt_low_k_frac = float(min(1.0, low_k_energy / max(ac_total, 1e-20)))

    # 2. Per-harmonic complex MSE inside myo_2d (exact Parseval: sum_k mse_k == total_mse)
    err_h_k = np.array([float(np.mean(np.abs(z_h[myo_2d, k] - z_gt[myo_2d, k]) ** 2)) for k in range(T)])
    err_d_k = np.array([float(np.mean(np.abs(z_d[myo_2d, k] - z_gt[myo_2d, k]) ** 2)) for k in range(T)])
    total_mse_h = float(np.mean(np.abs(x_h[myo_2d] - proj_ref[myo_2d]) ** 2) * T)
    total_mse_d = float(np.mean(np.abs(x_d[myo_2d] - proj_ref[myo_2d]) ** 2) * T)
    parseval_rel_err = max(
        abs(float(np.sum(err_h_k)) - total_mse_h) / max(total_mse_h, 1e-20),
        abs(float(np.sum(err_d_k)) - total_mse_d) / max(total_mse_d, 1e-20),
    )

    # Fold per-harmonic MSE into k=0 (DC), k=1..3 (low motion), k>=4 (high/noise)
    def _band_mse(arr_k: np.ndarray) -> dict[str, float]:
        dc = float(arr_k[0])
        low = 0.0
        high = 0.0
        for m in range(1, n_harm + 1):
            val = float(arr_k[m] + (arr_k[T - m] if (T - m) != m else 0.0))
            if m <= 3:
                low += val
            else:
                high += val
        return {"dc": dc, "low_k1_3": low, "high_k4plus": high, "total": float(np.sum(arr_k))}

    # 3. Phase 3H spatial weight profile by harmonic & D/H penalty energy ratio inside myo_2d
    p_t = torch.as_tensor(pilot, dtype=torch.complex64)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64)
    _, links_h = h._precision(p_t, s_t, float(variance))
    comp_d = a2c.build_image_space_components(pilot, smaps, variance, use_transport=True)
    z_p = np.fft.fft(pilot.astype(np.complex128), axis=-1, norm="ortho")

    w_h_mean_by_k = np.zeros(T, dtype=np.float64)
    e_h_myo = 0.0
    e_d_myo = 0.0
    for axis in (0, 1):
        w_h_ax = links_h[axis].abs().cpu().numpy().astype(np.float64)  # [H, W, T]
        w_h_mean_by_k += 0.5 * np.mean(w_h_ax[myo_2d, :], axis=0)
        u_ax = comp_d["u"][axis]
        diff_z = z_p - u_ax[..., None] * np.roll(z_p, -1, axis=axis)
        d_ek = np.abs(diff_z) ** 2  # [H, W, T]
        # Edges touching myo_2d
        edge_myo = myo_2d | np.roll(myo_2d, -1, axis=axis)
        e_h_myo += float(np.sum(w_h_ax[edge_myo, 1:] * d_ek[edge_myo, 1:]))
        w_d_ac = comp_d["w_ac"][axis]  # [H, W]
        e_d_myo += float(np.sum(w_d_ac[edge_myo, None] * d_ek[edge_myo, 1:]))

    return {
        "myo_2d_pixels": int(np.sum(myo_2d)),
        "gt_myo_harmonic_energy_frac": gt_harm_frac,
        "gt_myo_low_k_frac": gt_low_k_frac,
        "h_myo_weight_profile_by_k": [float(v) for v in w_h_mean_by_k],
        "myo_energy_ratio_d_over_h": float(e_d_myo / max(e_h_myo, 1e-20)),
        "per_harmonic_myo_mse_H": _band_mse(err_h_k),
        "per_harmonic_myo_mse_D": _band_mse(err_d_k),
        "parseval_rel_err": float(parseval_rel_err),
    }


def _bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 2026) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "ci95": [float(lo), float(hi)],
        "wins_pos": int(np.sum(arr > 0.0)),
        "wins_neg": int(np.sum(arr < 0.0)),
    }


def _fallback_dynamic_ring_mask(gt_rss: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Smoke-test-only fallback myocardium proxy when nnU-Net weights are not installed."""
    H, W, T = gt_rss.shape
    r0, r1, c0, c1 = roi[:4]
    cy, cx = 0.5 * (r0 + r1), 0.5 * (c0 + c1)
    rad = 0.28 * min(r1 - r0, c1 - c0)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ring = (rr >= 0.55 * rad) & (rr <= rad)
    return np.repeat(ring[..., None], T, axis=-1)


def load_a3_models(
    nnunet_cache: Path,
    promptmr_cache: Path,
    *,
    need_nnunet: bool,
    need_promptmr: bool,
    device: torch.device,
):
    """Fail-loud loader for SHA-256-locked nnU-Net Task027_ACDC and PromptMR+ weights."""
    nn_model = None
    pm_model = None
    if need_nnunet:
        from inr4d.models.nnunet2d import ensure_nnunet_acdc_2d_checkpoint, load_nnunet_acdc_2d

        nnunet_cache.mkdir(parents=True, exist_ok=True)
        path = ensure_nnunet_acdc_2d_checkpoint(str(nnunet_cache), fold=0)
        bench._check_weights(path, bench.NN_SHA)
        nn_model = load_nnunet_acdc_2d(checkpoint_path=path, device=device)

    if need_promptmr:
        from inr4d.models.promptmr_plus import (
            PROMPTMR_PLUS_REPO_URL,
            ensure_promptmr_plus_assets,
            load_promptmr_plus_cmr24,
        )

        promptmr_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "PromptMR-plus"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            subprocess.run(
                ["git", "fetch", "-q", "--depth=1", PROMPTMR_PLUS_REPO_URL, bench.PM_REV],
                cwd=checkout,
                check=True,
            )
            subprocess.run(["git", "checkout", "-q", "--detach", bench.PM_REV], cwd=checkout, check=True)
            cached = promptmr_cache / "promptmr-plus-cmr24.ckpt"
            if cached.exists():
                shutil.copyfile(cached, Path(tmp) / cached.name)
            _, local = ensure_promptmr_plus_assets(tmp)
            bench._check_weights(local, bench.PM_SHA)
            if not cached.exists():
                shutil.copyfile(local, cached.with_suffix(".part"))
                cached.with_suffix(".part").replace(cached)
            pm_model = load_promptmr_plus_cmr24(tmp, device=device)

    return nn_model, pm_model


def mid_slice_index(n_slices: int) -> int:
    """Protocol Section 2: single mid-ventricular slice D // 2 for stacks, 0 for single-slice."""
    return int(n_slices) // 2 if int(n_slices) > 1 else 0


def evaluate_record(
    h5_path: Path,
    accel: int,
    device: torch.device,
    *,
    slice_idx: int = 0,
    nn_model=None,
    pm_model=None,
    include_synergy: bool = False,
    include_clinical: bool = False,
    allow_fallback_mask: bool = False,
) -> dict:
    if nn_model is None and not allow_fallback_mask:
        raise ValueError(
            "nnU-Net model is required for A3 pseudo-label myocardium masks "
            "(pass --allow-fallback-mask ONLY for offline smoke tests)."
        )

    sl = load_ocmr_h5(str(h5_path), slice_idx=int(slice_idx))
    return evaluate_loaded_slice(
        sl, h5_path.name, digest_binary_file(h5_path), accel, device,
        slice_idx=slice_idx, nn_model=nn_model, pm_model=pm_model,
        include_synergy=include_synergy, include_clinical=include_clinical,
        allow_fallback_mask=allow_fallback_mask,
    )


def evaluate_loaded_slice(
    sl: OCMRSlice,
    filename: str,
    h5_sha256: str,
    accel: int,
    device: torch.device,
    *,
    slice_idx: int,
    nn_model,
    pm_model,
    include_synergy: bool,
    include_clinical: bool,
    allow_fallback_mask: bool = False,
) -> dict:
    """AI-assisted: share the original R23 evaluator with the verified CPU slice cache."""
    if nn_model is None and not allow_fallback_mask:
        raise ValueError("A3 requires an nnU-Net reference mask")
    has_noise_prescan = bool(sl.noise_samples is not None and sl.noise_samples.size > 0)
    ky_support_frac = compute_ky_support_frac(sl.kspace)

    mask, r_eff = make_vista_kt_mask(*sl.kspace.shape[1:], accel=accel, pe_axis=0)
    try:
        k_obs, w_obs, smaps_obs, var_obs = bench.measure(sl.kspace, sl.noise_samples, mask, device)
    except ValueError as exc:
        return {
            "file": filename,
            "excluded": True,
            "has_noise_prescan": has_noise_prescan,
            "ky_support_frac": ky_support_frac,
            "reason": str(exc),
        }
    imgs_obs, costs_obs = run_a3_physics_arms(
        k_obs, mask, smaps_obs, var_obs, device, include_synergy=include_synergy
    )

    pm_rss = None
    pm_sec = None
    if pm_model is not None:
        from inr4d.models.promptmr_plus import reconstruct_2dt_promptmr_plus

        t_pm0 = time.perf_counter()
        pm_rss = reconstruct_2dt_promptmr_plus(
            pm_model, k_obs, mask, device=device, periodic=True, compute_sens_per_coil=True
        )["rss_reconstructed"]
        pm_sec = float(time.perf_counter() - t_pm0)

    # Strict valK split: hold out 10% outer ky BEFORE whitening, Walsh, F36, weights
    train_mask, val_mask = bench.val_split(mask)
    k_tr, w_tr, smaps_tr, var_tr = bench.measure(sl.kspace, sl.noise_samples, train_mask, device)
    imgs_tr, _ = run_a3_physics_arms(
        k_tr, train_mask, smaps_tr, var_tr, device, include_synergy=include_synergy
    )
    target_val = bench.whiten_with(w_tr, np.where(val_mask[None], sl.kspace, 0))
    valk = {
        arm: float(_compute_dc_residual(x_tr, target_val, val_mask, smaps_tr, device))
        for arm, x_tr in imgs_tr.items()
    }

    # Open reference ONLY after all reconstructions are finalized
    full_w = bench.whiten_with(w_obs, sl.kspace)
    gt_rss, proj_ref, sense_ref, roi = bench.reference(full_w, smaps_obs, device)

    # Fixed reference myocardium mask (frozen nnU-Net pseudo-label, or smoke fallback)
    myo_mask = None
    pred_lbl = None
    gt_ref = None
    mask_source = "none"
    myo_exclusion_reason = None

    if nn_model is not None:
        pred_lbl, gt_ref = bench.reference_mask(sl, nn_model, device)
        n_myo = int(np.sum(pred_lbl == 2))
        lv_eda = float(gt_ref.get("lv_eda_cm2", 0.0))
        lv_esa = float(gt_ref.get("lv_esa_cm2", 0.0))
        if n_myo >= 20 and lv_eda > 0.0 and lv_esa > 0.0:
            myo_mask = (pred_lbl == 2)
            mask_source = "nnunet_pseudo_label"
        else:
            myo_exclusion_reason = f"invalid_nnunet_ref(myo_vox={n_myo},lv_eda={lv_eda:.2f},lv_esa={lv_esa:.2f})"
    elif allow_fallback_mask:
        myo_mask = _fallback_dynamic_ring_mask(gt_rss, roi)
        mask_source = "fallback_smoke_only"

    spacing = tuple(sl.meta["spacing_yx_mm"]) if "spacing_yx_mm" in sl.meta else None
    scores: dict[str, dict] = {}
    for arm, x_hat in imgs_obs.items():
        m_dict = compute_myo_anatomical_metrics(x_hat, sense_ref, proj_ref, gt_rss, roi, myo_mask)
        m_dict["valK"] = valk[arm]
        img_rss = _rss_from_xhat(x_hat, smaps_obs)
        rss_m = compute_rss_only_metrics(img_rss, gt_rss, roi, myo_mask)
        m_dict["myo_rss_psnr"] = rss_m.get("myo_rss_psnr")
        m_dict["myo_rss_hfen"] = rss_m.get("myo_rss_hfen")
        if include_clinical and nn_model is not None and pred_lbl is not None and myo_mask is not None and spacing is not None:
            m_dict["clinical"] = bench.clinical_scores(nn_model, img_rss, gt_rss, pred_lbl, gt_ref, spacing, device)
        scores[arm] = m_dict

    if pm_rss is not None:
        pm_dict = compute_rss_only_metrics(pm_rss, gt_rss, roi, myo_mask)
        pm_dict["total_sec"] = pm_sec
        if include_clinical and nn_model is not None and pred_lbl is not None and myo_mask is not None and spacing is not None:
            pm_dict["clinical"] = bench.clinical_scores(nn_model, pm_rss, gt_rss, pred_lbl, gt_ref, spacing, device)
        scores["PromptMR+"] = pm_dict

    mech_diag = (
        compute_mechanistic_diagnostics(
            imgs_obs["H"], imgs_obs["D"], imgs_obs["F36"], smaps_obs, var_obs, proj_ref, myo_mask
        )
        if myo_mask is not None
        else None
    )

    return {
        "file": filename,
        "slice_idx": int(slice_idx),
        "excluded": False,
        "has_noise_prescan": has_noise_prescan,
        "ky_support_frac": ky_support_frac,
        "h5_sha256": h5_sha256,
        "mask_sha256": bench.digest(mask),
        "shape": [int(v) for v in sl.kspace.shape],
        "accel": int(accel),
        "r_eff": float(r_eff),
        "mask_source": mask_source,
        "myo_valid": bool(myo_mask is not None),
        "myo_exclusion_reason": myo_exclusion_reason,
        "roi": [int(v) for v in roi],
        "scores": scores,
        "costs": costs_obs,
        "mechanistic": mech_diag,
    }


def summarize_a3(records: list[dict], accel: int) -> dict:
    valid = [r for r in records if not r.get("excluded") and r.get("myo_valid")]
    out: dict = {
        "accel": int(accel),
        "n_total": len(records),
        "n_valid_myo": len(valid),
        "n_excluded_kspace": sum(1 for r in records if r.get("excluded")),
        "n_excluded_myo": sum(1 for r in records if not r.get("excluded") and not r.get("myo_valid")),
        "underpowered": len(valid) < 10,
        "paired_H_minus": {},
        "passes_a3_go": False,
    }
    if not valid:
        return out

    comps = ["D", "F72", "QT", "F36"]
    for syn_arm in SYNERGY_ARMS:
        if all(syn_arm in r["scores"] for r in valid):
            comps.append(syn_arm)

    for comp in comps:
        out["paired_H_minus"][comp] = {}
        for k in (
            "myo_sense_psnr",
            "myo_hfen",
            "myo_dynamic_complex_psnr",
            "myo_xt_ssim",
            "myo_curve_nrmse",
            "valK",
            "sense_psnr_roi",
        ):
            diffs = [
                r["scores"]["H"][k] - r["scores"][comp][k]
                for r in valid
                if r["scores"]["H"].get(k) is not None and r["scores"][comp].get(k) is not None
            ]
            if diffs:
                out["paired_H_minus"][comp][k] = _bootstrap_ci(diffs)

    # Comparative RSS-only summary vs PromptMR+ (explicitly outside GO gate)
    if all("PromptMR+" in r["scores"] for r in valid):
        pm_comp = {}
        for k in ("heart_roi_rss_psnr", "myo_rss_psnr", "myo_rss_hfen"):
            diffs = [
                r["scores"]["H"][k] - r["scores"]["PromptMR+"][k]
                for r in valid
                if r["scores"]["H"].get(k) is not None and r["scores"]["PromptMR+"].get(k) is not None
            ]
            if diffs:
                pm_comp[k] = _bootstrap_ci(diffs)
        out["comparative_H_minus_PromptMR_plus_rss"] = pm_comp

    # Mechanistic per-band error summary (H vs D) & Spearman correlation
    gains = [r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["D"]["myo_sense_psnr"] for r in valid]
    low_k = [r["mechanistic"]["gt_myo_low_k_frac"] for r in valid]
    out["mechanistic_summary"] = {
        "mean_myo_energy_ratio_d_over_h": float(
            np.mean([r["mechanistic"]["myo_energy_ratio_d_over_h"] for r in valid])
        ),
        "mean_gt_myo_low_k_frac": float(np.mean(low_k)),
        "mean_low_k1_3_mse_ratio_H_over_D": float(
            np.mean(
                [
                    r["mechanistic"]["per_harmonic_myo_mse_H"]["low_k1_3"]
                    / max(r["mechanistic"]["per_harmonic_myo_mse_D"]["low_k1_3"], 1e-20)
                    for r in valid
                ]
            )
        ),
        "mean_high_k4plus_mse_ratio_H_over_D": float(
            np.mean(
                [
                    r["mechanistic"]["per_harmonic_myo_mse_H"]["high_k4plus"]
                    / max(r["mechanistic"]["per_harmonic_myo_mse_D"]["high_k4plus"], 1e-20)
                    for r in valid
                ]
            )
        ),
        "max_parseval_rel_err": float(max(r["mechanistic"]["parseval_rel_err"] for r in valid)),
    }
    if len(valid) >= 3:
        rho, pval = spearmanr(gains, low_k)
        out["spearman_gain_vs_low_k"] = {"rho": float(rho), "pvalue": float(pval)}

    hd = out["paired_H_minus"]["D"]
    hf72 = out["paired_H_minus"]["F72"]
    hqt = out["paired_H_minus"]["QT"]
    out["passes_a3_go"] = bool(
        not out["underpowered"]
        and hd["myo_sense_psnr"]["mean"] >= 0.30
        and hd["myo_sense_psnr"]["ci95"][0] > 0.0
        and hd["myo_hfen"]["mean"] <= 0.005
        and hd["valK"]["mean"] <= 0.005
        and hd["myo_dynamic_complex_psnr"]["mean"] > 0.0
        and hf72["myo_sense_psnr"]["mean"] > 0.0
        and hqt["myo_sense_psnr"]["mean"] > 0.0
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/ocmr"))
    parser.add_argument("--nnunet-cache", type=Path, default=Path("data/nnunet_acdc"))
    parser.add_argument("--promptmr-cache", type=Path, default=Path("data/promptmr_cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accels", type=int, nargs="+", default=[8])
    parser.add_argument("--files", type=str, nargs="*", default=None, help="Optional subset for smoke test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-synergy", action="store_true")
    parser.add_argument("--include-clinical", action="store_true")
    parser.add_argument("--include-promptmr", action="store_true")
    parser.add_argument("--allow-fallback-mask", action="store_true")
    args = parser.parse_args()

    mech.require(digest_file(PROTOCOL) == PROTOCOL_SHA, "A3 protocol SHA-256 mismatch")
    cohort = json.loads(COHORT_JSON.read_text(encoding="utf-8"))
    slice_map = {r["file"]: mid_slice_index(int(r.get("slices", 1))) for r in cohort["records"]}
    target_files = args.files if args.files else [r["file"] for r in cohort["records"]]
    dev = torch.device(args.device)

    nn_model, pm_model = load_a3_models(
        args.nnunet_cache,
        args.promptmr_cache,
        need_nnunet=(not args.allow_fallback_mask) or args.include_clinical,
        need_promptmr=args.include_promptmr,
        device=dev,
    )

    state = {
        "protocol_sha256": PROTOCOL_SHA,
        "git_sha": git_head_sha(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "accels": list(args.accels),
        "records": {},
        "summaries": {},
    }
    if args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        mech.require(prev.get("protocol_sha256") == PROTOCOL_SHA, "Resume protocol SHA mismatch")
        state["records"] = prev.get("records", {})

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for acc in args.accels:
        acc_key = f"R{acc}x_vista"
        state["records"].setdefault(acc_key, {})
        for fname in target_files:
            if fname in state["records"][acc_key]:
                print(f"[A3 {acc_key}] resume skip {fname}")
                continue
            h5_path = args.cache_dir / fname
            if not h5_path.exists():
                ensure_ocmr_file(fname, args.cache_dir)
            rec = evaluate_record(
                h5_path,
                acc,
                dev,
                slice_idx=slice_map.get(fname, 0),
                nn_model=nn_model,
                pm_model=pm_model,
                include_synergy=args.include_synergy,
                include_clinical=args.include_clinical,
                allow_fallback_mask=args.allow_fallback_mask,
            )
            state["records"][acc_key][fname] = rec
            _atomic_write_json(str(args.out), state)
            if rec.get("myo_valid"):
                hd = rec["scores"]["H"]["myo_sense_psnr"] - rec["scores"]["D"]["myo_sense_psnr"]
                pm_s = ""
                if "PromptMR+" in rec["scores"] and rec["scores"]["H"].get("myo_rss_psnr") is not None:
                    d_pm = rec["scores"]["H"]["myo_rss_psnr"] - rec["scores"]["PromptMR+"]["myo_rss_psnr"]
                    pm_s = f" | Myo RSS H-PMR+={d_pm:+.3f} dB"
                print(
                    f"[A3 {acc_key}] {fname} | mask={rec['mask_source']} | "
                    f"Myo SENSE H-D={hd:+.3f} dB | D/H_myo={rec['mechanistic']['myo_energy_ratio_d_over_h']:.2f}x{pm_s}"
                )
            else:
                print(
                    f"[A3 {acc_key}] {fname} | myo_valid=False "
                    f"({rec.get('reason') or rec.get('myo_exclusion_reason') or rec.get('mask_source')})"
                )

        state["summaries"][acc_key] = summarize_a3(list(state["records"][acc_key].values()), acc)
        _atomic_write_json(str(args.out), state)
        print(f"=== A3 {acc_key} done | passes_a3_go={state['summaries'][acc_key]['passes_a3_go']} ===")


if __name__ == "__main__":
    main()
