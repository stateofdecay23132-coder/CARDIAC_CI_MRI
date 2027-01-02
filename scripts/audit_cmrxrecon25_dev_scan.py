"""Standalone CPU diagnostic audit for a single dev-only CMRxRecon2025 SAX scan.

Implements Track X0.5 physics/noise diagnostics before locking external
validation protocol X1.  This module is read-only with respect to existing
pipeline artefacts and uses complex128 on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.linalg

from inr4d.recon.multicoil import prewhiten_multicoil_kspace


def _require_kspace_5d(k: np.ndarray, name: str = "k_tzcyx") -> np.ndarray:
    arr = np.asarray(k, dtype=np.complex128)
    if arr.ndim != 5:
        raise ValueError(f"{name} must be 5D [T, Z, C, Ky, Kx], got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


# ---------------------------------------------------------------------------
# 1.1 Loader
# ---------------------------------------------------------------------------
def load_cmrxrecon25_kspace(mat_path: Path) -> tuple[np.ndarray, dict]:
    """Load a CMRxRecon2025 MAT v7.3 multi-coil k-space dataset."""
    import h5py

    path = Path(mat_path)
    with h5py.File(path, "r") as f:
        key = None
        for candidate in ("kspace", "kspace_full"):
            if candidate in f:
                key = candidate
                break
        if key is None:
            raise KeyError(
                f"Neither 'kspace' nor 'kspace_full' found in {path}; "
                f"available keys: {list(f.keys())}"
            )
        ds = f[key]
        raw_dtype = str(ds.dtype)
        raw = ds[()]

    if raw.dtype.names is not None and "real" in raw.dtype.names and "imag" in raw.dtype.names:
        k = (
            np.asarray(raw["real"], dtype=np.float64)
            + 1j * np.asarray(raw["imag"], dtype=np.float64)
        )
    else:
        k = np.asarray(raw, dtype=np.complex128)

    if k.ndim != 5:
        raise ValueError(
            f"Expected 5D kspace [T, Z, C, Ky, Kx], got shape {k.shape} for key '{key}'"
        )
    if not np.isfinite(k).all():
        raise ValueError(f"Loaded kspace key '{key}' contains non-finite values")

    meta = {
        "key": key,
        "raw_dtype": raw_dtype,
        "shape_TZCKyKx": [int(v) for v in k.shape],
    }
    return np.asarray(k, dtype=np.complex128), meta


# ---------------------------------------------------------------------------
# 1.2 FFT / crop helpers
# ---------------------------------------------------------------------------
def ifft2c_np(k: np.ndarray, axes: tuple[int, int] = (-2, -1)) -> np.ndarray:
    """Centered ortho-normalized 2D inverse FFT."""
    arr = np.asarray(k, dtype=np.complex128)
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(arr, axes=axes), axes=axes, norm="ortho"),
        axes=axes,
    )


def center_crop_2d(
    arr: np.ndarray,
    target_h: int,
    target_w: int,
    axes: tuple[int, int] = (-2, -1),
) -> np.ndarray:
    """Central crop matching MATLAB crop.m (0-indexed)."""
    a = np.asarray(arr)
    ax_h = axes[0] % a.ndim
    ax_w = axes[1] % a.ndim
    H = a.shape[ax_h]
    W = a.shape[ax_w]
    start_h = (H // 2) + math.ceil(-target_h / 2.0)
    end_h = (H // 2) + math.ceil(target_h / 2.0)
    start_w = (W // 2) + math.ceil(-target_w / 2.0)
    end_w = (W // 2) + math.ceil(target_w / 2.0)
    slices = [slice(None)] * a.ndim
    slices[ax_h] = slice(start_h, end_h)
    slices[ax_w] = slice(start_w, end_w)
    return a[tuple(slices)]


def _energy_profiles(k_tzcyx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    e_kx = np.mean(np.abs(k_tzcyx) ** 2, axis=(0, 1, 2, 3))
    e_ky = np.mean(np.abs(k_tzcyx) ** 2, axis=(0, 1, 2, 4))
    e_kx_db = 10.0 * np.log10(e_kx / max(float(e_kx.max()), 1e-30) + 1e-30)
    e_ky_db = 10.0 * np.log10(e_ky / max(float(e_ky.max()), 1e-30) + 1e-30)
    return e_kx, e_ky, e_kx_db, e_ky_db


# ---------------------------------------------------------------------------
# 1.3 Geometry and crop audit
# ---------------------------------------------------------------------------
def audit_geometry_and_crop(k_tzcyx: np.ndarray) -> dict:
    k = _require_kspace_5d(k_tzcyx)
    T, Z, C, Ky, Kx = k.shape
    e_kx, e_ky, e_kx_db, e_ky_db = _energy_profiles(k)

    kx_jump = np.abs(np.diff(e_kx_db))
    ky_jump = np.abs(np.diff(e_ky_db))
    kx_jump_idx = int(np.argmax(kx_jump)) if kx_jump.size else 0
    ky_jump_idx = int(np.argmax(ky_jump)) if ky_jump.size else 0

    img = ifft2c_np(k[0], axes=(-2, -1))  # [Z, C, Ky, Kx]
    rss = np.sqrt(np.sum(np.abs(img) ** 2, axis=1))  # [Z, Ky, Kx]
    total = float(np.sum(rss ** 2))

    half_h, half_w = Ky, Kx // 2
    rss_half = center_crop_2d(rss, half_h, half_w, axes=(-2, -1))
    readout_half_crop = float(np.sum(rss_half ** 2) / max(total, 1e-30))

    official_h = int(math.floor(Ky / 2.0 + 0.5))
    official_w = int(math.floor(Kx / 3.0 + 0.5))
    rss_official = center_crop_2d(rss, official_h, official_w, axes=(-2, -1))
    official_ranking_crop = float(np.sum(rss_official ** 2) / max(total, 1e-30))

    return {
        "T": int(T),
        "Z": int(Z),
        "C": int(C),
        "Ky": int(Ky),
        "Kx": int(Kx),
        "kx_peak": int(np.argmax(e_kx)),
        "kx_center": int(Kx // 2),
        "ky_peak": int(np.argmax(e_ky)),
        "ky_center": int(Ky // 2),
        "n_zero_ky_lines": int(np.sum(e_ky <= 1e-24)),
        "n_zero_kx_cols": int(np.sum(e_kx <= 1e-24)),
        "max_kx_jump_db": float(kx_jump[kx_jump_idx]) if kx_jump.size else 0.0,
        "max_kx_jump_idx": int(kx_jump_idx),
        "max_ky_jump_db": float(ky_jump[ky_jump_idx]) if ky_jump.size else 0.0,
        "max_ky_jump_idx": int(ky_jump_idx),
        "readout_half_crop": readout_half_crop,
        "official_ranking_crop": official_ranking_crop,
    }


# ---------------------------------------------------------------------------
# 1.4 Asymmetric echo audit
# ---------------------------------------------------------------------------
def _band_max_jump(db: np.ndarray, lo: int, hi: int) -> tuple[int, float]:
    if lo < 0 or hi > db.size - 1 or lo >= hi:
        raise ValueError(f"Invalid diff band [{lo}, {hi}) for diff length {db.size}")
    sub = np.abs(np.diff(db))[lo:hi]
    idx_local = int(np.argmax(sub))
    idx = lo + idx_local
    return idx + 1, float(abs(db[idx + 1] - db[idx]))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float64).ravel()
    bv = np.asarray(b, dtype=np.float64).ravel()
    av = av - av.mean()
    bv = bv - bv.mean()
    den = math.sqrt(float(np.sum(av ** 2)) * float(np.sum(bv ** 2)))
    if den <= 1e-30:
        return 0.0
    return float(np.sum(av * bv) / den)


def audit_asymmetric_echo(k_tzcyx: np.ndarray, edge_frac: float = 0.10) -> dict:
    k = _require_kspace_5d(k_tzcyx)
    T, Z, C, Ky, Kx = k.shape
    ew = max(4, int(round(Kx * edge_frac)))
    ew = min(ew, Kx)

    e_kx, e_ky, e_kx_db, _e_ky_db = _energy_profiles(k)

    left_lo, left_hi = 2, Kx // 3
    if left_lo >= left_hi:
        left_lo, left_hi = 0, max(1, min(Kx - 1, Kx // 2))
    kx_seam_left, jump_left_db = _band_max_jump(e_kx_db, left_lo, left_hi)

    right_lo, right_hi = (2 * Kx) // 3, Kx - 2
    if right_lo >= right_hi:
        right_lo, right_hi = max(0, Kx // 2), max(1, Kx - 1)
    kx_seam_right, jump_right_db = _band_max_jump(e_kx_db, right_lo, right_hi)

    kx_c = Kx // 2
    ky_c = Ky // 2
    margin = max(4, min(24, Ky // 6))
    ky_grid = np.arange(Ky)
    outer_ky = np.abs(ky_grid - ky_c) > margin
    outer_ky_idx = np.flatnonzero(outer_ky)

    z_mid = Z // 2

    def _hermitian_metrics(
        kx_indices: np.ndarray,
        ky_center: int,
        kx_center: int,
    ) -> dict:
        kx_indices = np.asarray(kx_indices, dtype=int)
        kx_indices = kx_indices[(kx_indices >= 0) & (kx_indices < Kx)]
        kx_m = 2 * kx_center - kx_indices
        valid_x = (kx_m >= 0) & (kx_m < Kx) & (kx_indices != kx_m)
        kx_ok = kx_indices[valid_x]
        kx_m_ok = kx_m[valid_x]

        ky_m = 2 * ky_center - outer_ky_idx
        valid_y = (ky_m >= 0) & (ky_m < Ky)
        ky_ok = outer_ky_idx[valid_y]
        ky_m_ok = ky_m[valid_y]

        if kx_ok.size == 0 or ky_ok.size == 0:
            raise ValueError("Empty Hermitian comparison set; k-space too small or range invalid")

        # Use explicit indexing to keep the [T, C, n_ky, n_kx] layout unambiguous.
        a = k[:, z_mid, :, :, :][:, :, ky_ok, :][:, :, :, kx_ok]
        b = k[:, z_mid, :, :, :][:, :, ky_m_ok, :][:, :, :, kx_m_ok]

        am = np.abs(a).ravel()
        bm = np.abs(b).ravel()
        am_c = am - am.mean()
        bm_c = bm - bm.mean()
        den_mag = math.sqrt(float(np.sum(am_c ** 2)) * float(np.sum(bm_c ** 2)))
        mag_corr = (
            float(np.sum(am_c * bm_c) / den_mag) if den_mag > 1e-30 else 0.0
        )

        num = np.abs(np.sum(a * b, axis=(-2, -1)))
        den = np.sqrt(
            np.sum(np.abs(a) ** 2, axis=(-2, -1))
            * np.sum(np.abs(b) ** 2, axis=(-2, -1))
        ) + 1e-30
        complex_conj_coherence = float(np.mean(num / den))
        return {
            "mag_corr": float(mag_corr),
            "complex_conj_coherence": complex_conj_coherence,
        }

    if kx_seam_left > 2:
        left_hi_idx = max(1, kx_seam_left - 1)
    else:
        left_hi_idx = max(2, min(kx_seam_left, ew))
    left_lo_idx = 1
    left_hi_idx = min(left_hi_idx, Kx - 1)
    if left_lo_idx > left_hi_idx:
        left_lo_idx, left_hi_idx = max(0, kx_c - 2), min(Kx - 1, kx_c)

    ctrl_lo = min(kx_seam_left + 10, kx_c - 6)
    ctrl_hi = max(kx_seam_left + 12, kx_c - 2)
    ctrl_lo = max(1, min(ctrl_lo, Kx - 1))
    ctrl_hi = max(1, min(ctrl_hi, Kx - 1))
    if ctrl_lo > ctrl_hi:
        ctrl_lo, ctrl_hi = max(1, kx_c - 2), min(Kx - 1, kx_c + 2)

    left_range = np.arange(left_lo_idx, left_hi_idx + 1)
    ctrl_range = np.arange(ctrl_lo, ctrl_hi + 1)
    left_metrics = _hermitian_metrics(left_range, ky_c, kx_c)
    ctrl_metrics = _hermitian_metrics(ctrl_range, ky_c, kx_c)

    kx_peak = int(np.argmax(e_kx))
    ky_peak = int(np.argmax(e_ky))
    best_ky_c = ky_c
    best_kx_c = kx_c
    best_left_metrics = left_metrics
    best_ctrl_metrics = ctrl_metrics
    best_corr = -math.inf
    for dky in (-2, -1, 0, 1, 2):
        for dkx in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
            ky_shift = max(1, min(Ky - 2, ky_peak + dky))
            kx_shift = max(1, min(Kx - 2, kx_peak + dkx))
            try:
                cand = _hermitian_metrics(left_range, ky_shift, kx_shift)
                ctrl_cand = _hermitian_metrics(ctrl_range, ky_shift, kx_shift)
            except ValueError:
                continue
            if cand["mag_corr"] > best_corr:
                best_corr = cand["mag_corr"]
                best_left_metrics = cand
                best_ctrl_metrics = ctrl_cand
                best_ky_c = ky_shift
                best_kx_c = kx_shift

    p_left_all = float(np.mean(np.abs(k[..., :ew]) ** 2))
    p_right_all = float(np.mean(np.abs(k[..., -ew:]) ** 2))
    left_vs_right_edge_power_db_all_ky = float(
        10.0 * np.log10(p_left_all / max(p_right_all, 1e-30))
    )

    p_left_outer = float(np.mean(np.abs(k[:, :, :, outer_ky, :ew]) ** 2))
    p_right_outer = float(np.mean(np.abs(k[:, :, :, outer_ky, -ew:]) ** 2))
    left_vs_right_edge_power_db_outer_ky = float(
        10.0 * np.log10(p_left_outer / max(p_right_outer, 1e-30))
    )

    return {
        "ew": int(ew),
        "kx_seam_left": int(kx_seam_left),
        "jump_left_db": float(jump_left_db),
        "kx_seam_right": int(kx_seam_right),
        "jump_right_db": float(jump_right_db),
        "left_suspected_pf": left_metrics,
        "clean_control_mid_left": ctrl_metrics,
        "echo_aligned_center": [int(best_ky_c), int(best_kx_c)],
        "left_suspected_pf_echo_aligned": best_left_metrics,
        "clean_control_mid_left_echo_aligned": best_ctrl_metrics,
        "left_vs_right_edge_power_db_all_ky": left_vs_right_edge_power_db_all_ky,
        "left_vs_right_edge_power_db_outer_ky": left_vs_right_edge_power_db_outer_ky,
    }


# ---------------------------------------------------------------------------
# 1.5 GRAPPA parity audit
# ---------------------------------------------------------------------------
def audit_grappa_parity(
    k_tzcyx: np.ndarray,
    edge_frac: float = 0.10,
    slice_idx: int | None = None,
) -> dict:
    k = _require_kspace_5d(k_tzcyx)
    T, Z, C, Ky, Kx = k.shape
    z = Z // 2 if slice_idx is None else int(slice_idx)
    if z < 0 or z >= Z:
        raise ValueError(f"slice_idx {z} out of range for Z={Z}")

    ew = max(4, int(round(Kx * edge_frac)))
    ew = min(ew, Kx)
    k_sub = k[:, z, :, :, -ew:]  # [T, C, Ky, ew]

    ky_c = Ky // 2
    margin_acs = max(4, min(24, Ky // 6))
    ky_outer = np.array(
        [ky for ky in range(1, Ky - 1) if abs(ky - ky_c) > margin_acs], dtype=int
    )
    if ky_outer.size == 0:
        raise ValueError("No outer Ky lines available for GRAPPA parity audit")
    ky_even = ky_outer[ky_outer % 2 == 0]
    ky_odd = ky_outer[ky_outer % 2 == 1]
    if ky_even.size == 0 or ky_odd.size == 0:
        raise ValueError("Outer Ky set must contain both even and odd lines")

    even_power = float(np.mean(np.abs(k_sub[:, :, ky_even, :]) ** 2))
    odd_power = float(np.mean(np.abs(k_sub[:, :, ky_odd, :]) ** 2))
    even_over_odd_db = float(10.0 * np.log10(even_power / max(odd_power, 1e-30)))

    def _lag_corr(lag: int) -> float:
        pairs = ky_outer[ky_outer + lag < Ky]
        if pairs.size == 0:
            return 0.0
        a = k_sub[:, :, pairs, :]
        b = k_sub[:, :, pairs + lag, :]
        num = abs(np.sum(a * np.conj(b)))
        den = math.sqrt(
            float(np.sum(np.abs(a) ** 2)) * float(np.sum(np.abs(b) ** 2))
        )
        return float(num / den) if den > 1e-30 else 0.0

    lag1_ky_corr = _lag_corr(1)
    lag2_ky_corr = _lag_corr(2)

    k4 = np.transpose(k_sub, (0, 2, 3, 1))  # [T, Ky, ew, C]
    kx_inner = np.arange(1, ew - 1, dtype=int)
    if kx_inner.size == 0:
        raise ValueError("Readout margin too small for interior kx samples")

    def _build(t_indices: np.ndarray, kys: np.ndarray, kx_idx: np.ndarray):
        t_arr = np.asarray(t_indices, dtype=int)
        base = k4[t_arr]  # [nt, Ky, ew, C]
        target = base[:, kys, :, :][:, :, kx_idx, :]
        target = target.reshape(-1, C)
        feats = []
        for dy in (-1, 1):
            for dx in (-1, 0, 1):
                arr = base[:, kys + dy, :, :][:, :, kx_idx + dx, :]
                feats.append(arr.reshape(-1, C))
        X = np.concatenate(feats, axis=1)
        return X, target

    def _r2(target_kys: np.ndarray) -> float:
        if T >= 2:
            split = max(1, T // 2)
            train_t = np.arange(0, split, dtype=int)
            test_t = np.arange(split, T, dtype=int)
            X_tr, Y_tr = _build(train_t, target_kys, kx_inner)
            X_te, Y_te = _build(test_t, target_kys, kx_inner)
        else:
            mid = max(1, kx_inner.size // 2)
            tr_kx = kx_inner[:mid]
            te_kx = kx_inner[mid:]
            if tr_kx.size == 0 or te_kx.size == 0:
                raise ValueError("Not enough interior kx samples for T<2 split")
            X_tr, Y_tr = _build(np.array([0]), target_kys, tr_kx)
            X_te, Y_te = _build(np.array([0]), target_kys, te_kx)

        gram = X_tr.conj().T @ X_tr
        p = gram.shape[0]
        tr_val = float(np.real(np.trace(gram)))
        lam = 1e-8 * (tr_val / max(p, 1))
        if not np.isfinite(lam) or lam <= 0.0:
            lam = 1e-8
        A = gram + lam * np.eye(p, dtype=np.complex128)
        B = np.linalg.solve(A, X_tr.conj().T @ Y_tr)
        resid = Y_te - X_te @ B
        num = float(np.sum(np.abs(resid) ** 2))
        den = max(float(np.sum(np.abs(Y_te) ** 2)), 1e-30)
        return float(1.0 - num / den)

    r2_even_to_odd = _r2(ky_odd)
    r2_odd_to_even = _r2(ky_even)
    detected = bool(
        max(r2_even_to_odd, r2_odd_to_even) > 0.15 or abs(even_over_odd_db) > 0.5
    )

    return {
        "slice_idx": int(z),
        "ew": int(ew),
        "n_ky_outer": int(ky_outer.size),
        "n_ky_even": int(ky_even.size),
        "n_ky_odd": int(ky_odd.size),
        "even_power": even_power,
        "odd_power": odd_power,
        "even_over_odd_db": even_over_odd_db,
        "lag1_ky_corr": lag1_ky_corr,
        "lag2_ky_corr": lag2_ky_corr,
        "r2_even_to_odd": r2_even_to_odd,
        "r2_odd_to_even": r2_odd_to_even,
        "grappa_r2_detected": detected,
    }


# ---------------------------------------------------------------------------
# 1.6 Noise estimator audit
# ---------------------------------------------------------------------------
def _nonzero_filter(mat: np.ndarray, C: int) -> np.ndarray:
    nz = np.sum(np.abs(mat) ** 2, axis=0) > 1e-24
    if int(np.sum(nz)) >= C * 8:
        return mat[:, nz]
    return mat


def audit_noise_estimators(
    k_tzcyx: np.ndarray,
    slice_idx: int,
    edge_frac: float = 0.10,
    shrink: float = 0.02,
) -> dict:
    k = _require_kspace_5d(k_tzcyx)
    T, Z, C, Ky, Kx = k.shape
    if slice_idx < 0 or slice_idx >= Z:
        raise ValueError(f"slice_idx {slice_idx} out of range for Z={Z}")

    k_chwt = np.transpose(k[:, slice_idx, :, :, :], (1, 2, 3, 0)).astype(
        np.complex128, copy=False
    )  # [C, Ky, Kx, T]
    ew = max(4, int(round(Kx * edge_frac)))
    ew = min(ew, Kx)

    ky_c = Ky // 2
    margin_acs = max(4, min(24, Ky // 6))
    ky_grid = np.arange(Ky)
    outer_ky = np.abs(ky_grid - ky_c) > margin_acs
    even_ky = outer_ky & ((ky_grid % 2) == 0)
    odd_ky = outer_ky & ((ky_grid % 2) == 1)

    edges_both = np.concatenate(
        [
            k_chwt[:, :, :ew, :].reshape(C, -1),
            k_chwt[:, :, -ew:, :].reshape(C, -1),
        ],
        axis=1,
    )

    extractors = {
        "A_frozen_both_kx": _nonzero_filter(edges_both, C),
        "B_right_kx_all_ky": _nonzero_filter(
            k_chwt[:, :, -ew:, :].reshape(C, -1), C
        ),
        "C_right_kx_outer_even_ky": _nonzero_filter(
            k_chwt[:, even_ky, :, :][:, :, -ew:, :].reshape(C, -1), C
        ),
        "D_right_kx_outer_odd_ky": _nonzero_filter(
            k_chwt[:, odd_ky, :, :][:, :, -ew:, :].reshape(C, -1), C
        ),
        "E_right_kx_outer_all_ky": _nonzero_filter(
            k_chwt[:, outer_ky, :, :][:, :, -ew:, :].reshape(C, -1), C
        ),
    }

    results: dict[str, dict] = {}
    centered: dict[str, np.ndarray] = {}
    raw_psis: dict[str, np.ndarray] = {}
    W_mats: dict[str, np.ndarray] = {}

    eye = np.eye(C, dtype=np.complex128)
    for name, N_mat in extractors.items():
        N = np.asarray(N_mat, dtype=np.complex128)
        if N.ndim != 2 or N.shape[0] != C:
            raise ValueError(f"Bad noise sample matrix shape for {name}: {N.shape}")
        n_samples = int(N.shape[1])
        if n_samples == 0:
            raise ValueError(f"Empty noise sample matrix for {name}")

        N0 = N - N.mean(axis=1, keepdims=True)
        centered[name] = N0
        Psi_raw = (N0 @ N0.conj().T) / float(max(n_samples - 1, 1))
        raw_psis[name] = Psi_raw
        tr_mean = float(np.real(np.trace(Psi_raw))) / float(C)
        if not np.isfinite(tr_mean):
            raise ValueError(f"Non-finite covariance trace for {name}")

        cond_raw = float(np.linalg.cond(Psi_raw))
        Psi_reg = (1.0 - shrink) * Psi_raw + shrink * tr_mean * eye
        cond_reg = float(np.linalg.cond(Psi_reg))

        eig_raw = np.linalg.eigvalsh(Psi_raw)
        eig_raw_sorted = np.sort(np.real(eig_raw))
        denom_tr = max(tr_mean, 1e-30)
        eigvals_raw_norm = [float(v / denom_tr) for v in eig_raw_sorted]

        eigvals_reg, U = np.linalg.eigh(Psi_reg)
        if tr_mean <= 1e-30:
            raise ValueError(f"Zero noise floor for {name}")
        eigvals_reg = np.maximum(eigvals_reg, 1e-8 * tr_mean)
        W = (U * (1.0 / np.sqrt(eigvals_reg))) @ U.conj().T
        W_mats[name] = W
        w = W @ N0

        abs_w2 = np.abs(w) ** 2
        mean_power = float(np.mean(abs_w2))
        median_var_ratio = float(
            (float(np.median(abs_w2)) / math.log(2.0)) / max(mean_power, 1e-30)
        )
        kurtosis_ratio = float(
            float(np.mean(abs_w2 ** 2)) / max(2.0 * mean_power ** 2, 1e-30)
        )
        cov_herm = (w @ w.conj().T) / float(n_samples)
        cov_pseudo = (w @ w.T) / float(n_samples)
        pseudo_cov_ratio = float(
            np.linalg.norm(cov_pseudo)
            / max(float(np.linalg.norm(cov_herm)), 1e-30)
        )

        results[name] = {
            "n_samples": n_samples,
            "tr_mean_raw": tr_mean,
            "cond_raw": cond_raw,
            "cond_reg": cond_reg,
            "eigvals_raw_norm": eigvals_raw_norm,
            "mean_whitened_power": mean_power,
            "median_var_ratio": median_var_ratio,
            "kurtosis_ratio": kurtosis_ratio,
            "pseudo_cov_ratio": pseudo_cov_ratio,
        }

    ref_E = raw_psis["E_right_kx_outer_all_ky"]
    ref_B = raw_psis["B_right_kx_all_ky"]
    tr_E = float(np.real(np.trace(ref_E))) / float(C)
    tr_B = float(np.real(np.trace(ref_B))) / float(C)
    fro_E = max(float(np.linalg.norm(ref_E)), 1e-30)
    fro_B = max(float(np.linalg.norm(ref_B)), 1e-30)

    for name in results:
        Psi = raw_psis[name]
        tr_n = results[name]["tr_mean_raw"]
        results[name]["var_ratio_vs_E"] = float(tr_n / max(tr_E, 1e-30))
        results[name]["fro_rel_diff_vs_E"] = float(
            np.linalg.norm(Psi - ref_E) / fro_E
        )
        results[name]["var_ratio_vs_B"] = float(tr_n / max(tr_B, 1e-30))
        results[name]["fro_rel_diff_vs_B"] = float(
            np.linalg.norm(Psi - ref_B) / fro_B
        )

    W_A = W_mats["A_frozen_both_kx"]
    _k_white, W_frozen, sigma_w = prewhiten_multicoil_kspace(
        k_chwt, noise_samples=None, shrink=shrink
    )
    max_abs_W_diff = float(np.max(np.abs(W_A - W_frozen)))

    N_E0 = centered["E_right_kx_outer_all_ky"]
    w_clean = W_frozen @ N_E0
    frozen_mean_power = float(np.mean(np.abs(w_clean) ** 2))
    frozen_median_var = float(np.median(np.abs(w_clean) ** 2) / math.log(2.0))

    out = {
        "slice_idx": int(slice_idx),
        "ew": int(ew),
        "edge_frac": float(edge_frac),
        "shrink": float(shrink),
        "estimators": results,
        "max_abs_W_diff": max_abs_W_diff,
        "frozen_W_sigma_w": float(sigma_w),
        "frozen_W_on_clean_E_mean_power": frozen_mean_power,
        "frozen_W_on_clean_E_median_var": frozen_median_var,
    }
    # Also expose estimator dictionaries at top level for convenient inspection.
    for name, vals in results.items():
        out[name] = vals
    return out


# ---------------------------------------------------------------------------
# 1.7 ACS-only slice selection audit
# ---------------------------------------------------------------------------
def audit_slice_selection(k_tzcyx: np.ndarray, ncalib: int = 20) -> dict:
    k = _require_kspace_5d(k_tzcyx)
    T, Z, C, Ky, Kx = k.shape
    m_cal = min(int(ncalib), Ky)
    if m_cal <= 0:
        raise ValueError(f"ncalib must be positive, got {ncalib}")

    k_acs = np.zeros_like(k)
    sl = zpad_slice(Ky, m_cal)
    k_acs[..., sl, :] = k[..., sl, :]

    I_acs = np.sqrt(
        np.sum(np.abs(ifft2c_np(k_acs, axes=(-2, -1))) ** 2, axis=2)
    )  # [T, Z, Ky, Kx]
    I_full = np.sqrt(
        np.sum(np.abs(ifft2c_np(k, axes=(-2, -1))) ** 2, axis=2)
    )

    crop_h = int(math.floor(Ky / 2.0 + 0.5))
    crop_w = int(math.floor(Kx / 3.0 + 0.5))
    I_acs_crop = center_crop_2d(I_acs, crop_h, crop_w, axes=(-2, -1))
    I_full_crop = center_crop_2d(I_full, crop_h, crop_w, axes=(-2, -1))

    acs_tstd_energy = []
    acs_tstd_rel = []
    full_tstd_energy = []
    for z in range(Z):
        var_acs = float(np.mean(np.var(I_acs_crop[:, z], axis=0)))
        mean_sq = float(np.mean(I_acs_crop[:, z] ** 2))
        acs_tstd_energy.append(var_acs)
        acs_tstd_rel.append(var_acs / max(mean_sq, 1e-30))
        full_tstd_energy.append(
            float(np.mean(np.var(I_full_crop[:, z], axis=0)))
        )

    mean_t_acs = np.mean(I_acs_crop, axis=0)  # [Z, crop_h, crop_w]
    adj_ncc = [
        _ncc(mean_t_acs[z], mean_t_acs[z + 1]) for z in range(Z - 1)
    ]
    cyclic_last_to_first_ncc = (
        _ncc(mean_t_acs[-1], mean_t_acs[0]) if Z > 1 else 0.0
    )

    best_acs = int(np.argmax(acs_tstd_energy))
    best_full = int(np.argmax(full_tstd_energy))
    mid_round = int(math.floor(Z / 2.0 + 0.5))
    official_slices = [max(0, mid_round - 2), max(0, mid_round - 1)]

    return {
        "ncalib": int(m_cal),
        "Z": int(Z),
        "crop_shape": [int(crop_h), int(crop_w)],
        "acs_tstd_energy": [float(v) for v in acs_tstd_energy],
        "acs_tstd_rel": [float(v) for v in acs_tstd_rel],
        "full_tstd_energy": [float(v) for v in full_tstd_energy],
        "best_slice_acs_energy": best_acs,
        "best_slice_full_energy": best_full,
        "blind_mid_slice": int(Z // 2),
        "official_ranking_slices_0idx": [int(v) for v in official_slices],
        "adj_ncc": [float(v) for v in adj_ncc],
        "cyclic_last_to_first_ncc": float(cyclic_last_to_first_ncc),
    }


# ---------------------------------------------------------------------------
# 1.8 Official CMRxRecon2025 mask ports and full audit
# ---------------------------------------------------------------------------
def zpad_slice(s: int, m: int) -> slice:
    start_1 = (s // 2) + 1 + math.ceil(-m / 2.0)
    end_1 = (s // 2) + math.ceil(m / 2.0)
    return slice(start_1 - 1, end_1)


def cmrx25_uniform_mask(ny: int, nt: int, ncalib: int, R: int) -> np.ndarray:
    m = np.zeros((ny, nt), dtype=bool)
    m[zpad_slice(ny, ncalib), :] = True
    m[0:ny:R, :] = True
    return m


def cmrx25_kt_uniform_mask(ny: int, nt: int, ncalib: int, R: int) -> np.ndarray:
    ptmp = np.zeros(ny, dtype=int)
    ptmp[np.arange(0, ny, R)] = 1
    ttmp = np.zeros(nt, dtype=int)
    ttmp[np.arange(0, nt, R)] = 1
    m = scipy.linalg.toeplitz(ptmp, ttmp).astype(bool)
    m[zpad_slice(ny, ncalib), :] = True
    return m


def cmrx25_kt_gaussian_mask(
    ny: int,
    nt: int,
    ncalib: int,
    R: int,
    alpha: float = 0.2,
    seed: int = 10,
) -> np.ndarray:
    p1 = np.arange(-(ny // 2), math.ceil(ny / 2.0), dtype=np.float64)
    sig = ny / 5.0
    prob = 0.1 + (alpha / (1.0 - alpha + 1e-10)) * np.exp(
        -(p1 ** 2) / (sig ** 2)
    )
    prob = prob / prob.sum()
    cdf = np.concatenate([[0.0], np.cumsum(prob)])
    cdf[-1] = 1.0
    tr = int(math.floor(ny / float(R) + 0.5))
    if tr > ny:
        raise ValueError(f"Mask requests more lines per frame ({tr}) than ny={ny}")
    rng = np.random.default_rng(seed)
    m = np.zeros((ny, nt), dtype=bool)
    for t in range(nt):
        picks = np.clip(
            np.searchsorted(cdf, rng.random(tr), side="right") - 1,
            0,
            ny - 1,
        )
        occupied = np.zeros(ny, dtype=bool)
        for p in picks:
            p = int(p)
            if not occupied[p]:
                occupied[p] = True
            else:
                vacant = np.flatnonzero(~occupied)
                if vacant.size == 0:
                    raise ValueError("Duplicate resolution failed: no vacant ky lines")
                nearest = vacant[np.argmin(np.abs(vacant - p))]
                occupied[int(nearest)] = True
        m[:, t] = occupied
    m[zpad_slice(ny, ncalib), :] = True
    return m


def run_full_dev_audit(k_tzcyx: np.ndarray, ncalib: int = 20) -> dict:
    k = _require_kspace_5d(k_tzcyx)
    T, Z, C, Ky, Kx = k.shape

    geometry = audit_geometry_and_crop(k)
    asymmetric = audit_asymmetric_echo(k)
    grappa = audit_grappa_parity(k)
    slices = audit_slice_selection(k, ncalib=ncalib)

    blind_slice = int(slices["blind_mid_slice"])
    best_slice = int(slices["best_slice_acs_energy"])
    noise_blind_mid_slice = audit_noise_estimators(k, blind_slice)
    noise_best_slice = audit_noise_estimators(k, best_slice)

    ncal = min(int(ncalib), Ky)
    mask_funcs = {
        "Uniform": cmrx25_uniform_mask,
        "ktUniform": cmrx25_kt_uniform_mask,
        "ktGaussian": cmrx25_kt_gaussian_mask,
    }
    mask_summary: dict[str, dict[str, dict]] = {}
    for mode, func in mask_funcs.items():
        mask_summary[mode] = {}
        for R in (8, 16, 24):
            m = func(Ky, T, ncal, R)
            total = int(m.size)
            n_true = int(m.sum())
            if n_true <= 0:
                raise ValueError(f"Empty mask for {mode} R={R}")
            r_eff = float(total / n_true)
            mean_lines = float(n_true / T)
            mask_summary[mode][f"R{R}"] = {
                "r_eff": r_eff,
                "mean_lines_per_frame": mean_lines,
            }

    return {
        "geometry": geometry,
        "asymmetric_echo": asymmetric,
        "grappa_parity": grappa,
        "slice_selection": slices,
        "noise_blind_mid_slice": noise_blind_mid_slice,
        "noise_best_slice": noise_best_slice,
        "official_masks": mask_summary,
    }


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _print_audit_summary(report: dict) -> None:
    geom = report["geometry"]
    asym = report["asymmetric_echo"]
    grappa = report["grappa_parity"]
    slices = report["slice_selection"]
    masks = report["official_masks"]
    shape = report.get("meta", {}).get(
        "shape_TZCKyKx", [geom["T"], geom["Z"], geom["C"], geom["Ky"], geom["Kx"]]
    )
    print("=== CMRxRecon2025 dev scan audit summary ===")
    print(
        f"geometry: shape [T,Z,C,Ky,Kx]={shape}, "
        f"ky_peak={geom['ky_peak']} (center {geom['ky_center']}), "
        f"kx_peak={geom['kx_peak']} (center {geom['kx_center']}), "
        f"zero_ky_lines={geom['n_zero_ky_lines']}, "
        f"zero_kx_cols={geom['n_zero_kx_cols']}, "
        f"readout_half_crop={geom['readout_half_crop']:.4f}, "
        f"official_ranking_crop={geom['official_ranking_crop']:.4f}"
    )
    print(
        f"seam: left kx={asym['kx_seam_left']} jump={asym['jump_left_db']:.2f} dB, "
        f"right kx={asym['kx_seam_right']} jump={asym['jump_right_db']:.2f} dB, "
        f"edge_power left-vs-right all_ky={asym['left_vs_right_edge_power_db_all_ky']:.2f} dB "
        f"outer_ky={asym['left_vs_right_edge_power_db_outer_ky']:.2f} dB"
    )
    print(
        f"PF geom-center ({geom['ky_center']},{geom['kx_center']}): "
        f"left mag_corr={asym['left_suspected_pf']['mag_corr']:.3f} "
        f"coh={asym['left_suspected_pf']['complex_conj_coherence']:.3f}; "
        f"control mag_corr={asym['clean_control_mid_left']['mag_corr']:.3f} "
        f"coh={asym['clean_control_mid_left']['complex_conj_coherence']:.3f}"
    )
    print(
        f"PF echo-aligned center={asym['echo_aligned_center']}: "
        f"left mag_corr={asym['left_suspected_pf_echo_aligned']['mag_corr']:.3f} "
        f"coh={asym['left_suspected_pf_echo_aligned']['complex_conj_coherence']:.3f}; "
        f"control mag_corr={asym['clean_control_mid_left_echo_aligned']['mag_corr']:.3f} "
        f"coh={asym['clean_control_mid_left_echo_aligned']['complex_conj_coherence']:.3f}"
    )
    print(
        f"GRAPPA slice={grappa['slice_idx']}: "
        f"even_over_odd={grappa['even_over_odd_db']:.2f} dB, "
        f"R2 even->odd={grappa['r2_even_to_odd']:.3f}, "
        f"odd->even={grappa['r2_odd_to_even']:.3f}, "
        f"detected={grappa['grappa_r2_detected']}"
    )
    print(
        f"slice selection (ncalib={slices['ncalib']}): "
        f"ACS-best={slices['best_slice_acs_energy']}, "
        f"full-best={slices['best_slice_full_energy']}, "
        f"blind-mid={slices['blind_mid_slice']}, "
        f"official={slices['official_ranking_slices_0idx']}"
    )
    for key in ("noise_blind_mid_slice", "noise_best_slice"):
        noise = report[key]
        print(
            f"noise [{key}] slice={noise['slice_idx']}: "
            f"frozen_W_on_clean_E mean_power={noise['frozen_W_on_clean_E_mean_power']:.3f} "
            f"median_var={noise['frozen_W_on_clean_E_median_var']:.3f} "
            f"max_abs_W_diff={noise['max_abs_W_diff']:.2e}"
        )
        for name, vals in noise["estimators"].items():
            print(
                f"  {name}: var_ratio_E={vals['var_ratio_vs_E']:.3f} "
                f"cond_raw={vals['cond_raw']:.2f} cond_reg={vals['cond_reg']:.2f} "
                f"gauss median_var={vals['median_var_ratio']:.3f} "
                f"kurtosis={vals['kurtosis_ratio']:.3f} "
                f"pseudo_cov={vals['pseudo_cov_ratio']:.3f}"
            )
    print("official mask R_eff table:")
    for mode, per_r in masks.items():
        cells = " ".join(
            f"{r}={vals['r_eff']:.2f}" for r, vals in per_r.items()
        )
        print(f"  {mode}: {cells}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CPU physics/noise diagnostic audit for a single CMRxRecon2025 dev scan."
    )
    parser.add_argument("--mat", required=True, type=Path, help="Path to HDF5 v7.3 .mat file")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--ncalib", type=int, default=20, help="ACS calibration lines")
    parser.add_argument(
        "--print-json",
        action="store_true",
        default=False,
        help="Also dump the full JSON report to stdout",
    )
    args = parser.parse_args(argv)

    k, meta = load_cmrxrecon25_kspace(args.mat)
    report = {"meta": meta}
    report.update(run_full_dev_audit(k, ncalib=args.ncalib))

    _print_audit_summary(report)
    if args.print_json:
        print(json.dumps(report, indent=2, default=_json_default))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, default=_json_default), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
