"""Deterministic CPU unit tests for Track X0.5 CMRxRecon2025 audit diagnostics."""

import math

import h5py
import numpy as np
import pytest

from scripts import audit_cmrxrecon25_dev_scan as audit


def _cn(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2.0)


def test_clean_gaussian_kspace_has_zero_artifacts():
    rng = np.random.default_rng(20250101)
    T, Z, C, Ky, Kx = 8, 5, 6, 64, 96
    k = _cn(rng, (T, Z, C, Ky, Kx))

    # Compact k-space cardiac blob at z=1, strictly inside the central region
    # so outer readout margins remain pure i.i.d. circular Gaussian noise.
    yy = np.arange(Ky)[:, None]
    xx = np.arange(Kx)[None, :]
    support = ((np.abs(yy - Ky // 2) <= 10) & (np.abs(xx - Kx // 2) <= 14))
    blob = np.exp(
        -(((yy - Ky // 2) ** 2) / (2.0 * 4.0 ** 2)
          + ((xx - Kx // 2) ** 2) / (2.0 * 6.0 ** 2))
    ) * support
    coil_phase = np.exp(1j * 2.0 * np.pi * np.arange(C) / C)
    t_grid = np.linspace(0.0, 2.0 * np.pi, T, endpoint=False)
    for t in range(T):
        amp = 1.0 + 0.3 * math.cos(t_grid[t])
        k[t, 1] += amp * blob[None, :, :] * coil_phase[:, None, None]

    grappa = audit.audit_grappa_parity(k)
    assert abs(grappa["even_over_odd_db"]) < 0.5
    assert grappa["r2_even_to_odd"] < 0.10
    assert grappa["r2_odd_to_even"] < 0.10
    assert grappa["grappa_r2_detected"] is False

    noise = audit.audit_noise_estimators(k, slice_idx=Z // 2)
    assert noise["max_abs_W_diff"] < 1e-12
    assert 0.85 <= noise["frozen_W_on_clean_E_mean_power"] <= 1.15

    for name, vals in noise["estimators"].items():
        assert 0.85 <= vals["median_var_ratio"] <= 1.15, name
        assert 0.85 <= vals["kurtosis_ratio"] <= 1.15, name
        assert vals["pseudo_cov_ratio"] < 0.15, name


def test_asymmetric_echo_detection_and_whitening_bias():
    rng = np.random.default_rng(20250102)
    T, Z, C, Ky, Kx = 8, 3, 6, 64, 96
    k = _cn(rng, (T, Z, C, Ky, Kx))

    ky_m = (-np.arange(Ky)) % Ky
    kx_m = (-np.arange(Kx)) % Kx
    mirrored_orig = np.take(np.take(k, ky_m, axis=-2), kx_m, axis=-1)
    k_mirror_conj = np.conj(mirrored_orig)
    # Exact Hermitian-conjugate POCS-style replacement + 3x power inflation on Kx < 16.
    k[:, :, :, :, :16] = math.sqrt(3.0) * k_mirror_conj[:, :, :, :, :16]

    asym = audit.audit_asymmetric_echo(k)
    assert asym["kx_seam_left"] == 16
    assert asym["left_suspected_pf"]["mag_corr"] > 0.85
    assert asym["clean_control_mid_left"]["mag_corr"] < 0.25

    noise = audit.audit_noise_estimators(k, slice_idx=Z // 2)
    assert noise["frozen_W_on_clean_E_mean_power"] < 0.70


def test_asymmetric_echo_shifted_center_detection():
    rng = np.random.default_rng(20250106)
    T, Z, C, Ky, Kx = 8, 3, 6, 64, 96
    k = _cn(rng, (T, Z, C, Ky, Kx))

    ky_c = 32
    kx_c = 46  # 2-pixel echo shift vs geometric center Kx // 2 == 48
    ky_m = (2 * ky_c - np.arange(Ky)) % Ky
    kx_m = (2 * kx_c - np.arange(Kx)) % Kx
    mirrored_orig = np.take(np.take(k, ky_m, axis=-2), kx_m, axis=-1)
    # Conjugate-symmetric POCS fill on Kx < 16 reflecting around (32, 46).
    k[:, :, :, :, :16] = math.sqrt(1.25) * np.conj(
        mirrored_orig[:, :, :, :, :16]
    )

    # Small echo peak at the shifted center so the peak finder locates it.
    k[:, :, :, ky_c, kx_c] += 4.0 * (1.0 + 1j)

    asym = audit.audit_asymmetric_echo(k)
    assert asym["kx_seam_left"] == 16
    assert asym["left_suspected_pf"]["mag_corr"] < 0.25
    assert asym["left_suspected_pf_echo_aligned"]["mag_corr"] > 0.85
    assert asym["clean_control_mid_left_echo_aligned"]["mag_corr"] < 0.25


def test_grappa_r2_parity_detection():
    rng = np.random.default_rng(20250103)
    T, Z, C, Ky, Kx = 4, 2, 4, 64, 96
    k = np.zeros((T, Z, C, Ky, Kx), dtype=np.complex128)

    even_kys = np.arange(0, Ky, 2)
    k[:, :, :, even_kys, :] = _cn(rng, (T, Z, C, even_kys.size, Kx))

    # Fixed rank-1 multi-coil 2x3 GRAPPA kernel from even neighbors to odd targets.
    shifts = [(dy, dx) for dy in (-1, 1) for dx in (-1, 0, 1)]
    u = (rng.standard_normal(C) + 1j * rng.standard_normal(C))
    u = u * math.sqrt(C) / np.linalg.norm(u)
    w = (rng.standard_normal(C) + 1j * rng.standard_normal(C))
    w = w / np.linalg.norm(w)
    coeffs = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, len(shifts))) / math.sqrt(len(shifts))
    kernels = [c * np.outer(u, np.conj(w)) for c in coeffs]

    def _shift_x(arr: np.ndarray, dx: int) -> np.ndarray:
        # arr shape [T, Z, C, Kx]; return arr[..., x + dx] with zero boundary.
        out = np.zeros_like(arr)
        if dx > 0:
            out[..., :-dx] = arr[..., dx:]
        elif dx < 0:
            out[..., -dx:] = arr[..., :dx]
        else:
            out = arr.copy()
        return out

    for ky in range(1, Ky - 1, 2):
        target = np.zeros((T, Z, C, Kx), dtype=np.complex128)
        for (dy, dx), K_s in zip(shifts, kernels):
            feats = _shift_x(k[:, :, :, ky + dy, :], dx)
            target += np.einsum("op,...px->...ox", K_s, feats)
        target += 0.05 * _cn(rng, target.shape)
        k[:, :, :, ky, :] = target

    grappa = audit.audit_grappa_parity(k)
    assert grappa["r2_even_to_odd"] > 0.75
    assert grappa["r2_even_to_odd"] > grappa["r2_odd_to_even"] + 0.20
    assert grappa["grappa_r2_detected"] is True


def test_acs_slice_selection_and_wrap_detection():
    rng = np.random.default_rng(20250104)
    T, Z, C, Ky, Kx = 6, 7, 4, 64, 96
    base = _cn(rng, (Z, C, Ky, Kx))
    base[6] = base[0]  # wrap-around duplicate of first slice
    k = np.broadcast_to(base[None, ...], (T, Z, C, Ky, Kx)).copy()

    yy, xx = np.mgrid[0:Ky, 0:Kx]
    img0 = np.exp(
        -(((yy - Ky / 2.0) ** 2) / (2.0 * 6.0 ** 2)
          + ((xx - Kx / 2.0) ** 2) / (2.0 * 7.0 ** 2))
    )
    coil_phase = np.exp(1j * 2.0 * np.pi * np.arange(C) / C)
    t_grid = np.linspace(0.0, 2.0 * np.pi, T, endpoint=False)
    for t in range(T):
        amp = 1.0 + 0.8 * math.cos(t_grid[t])
        img = amp * img0
        k_img = np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(img), norm="ortho")
        )
        k[t, 1] += k_img[None, :, :] * coil_phase[:, None, None]

    res = audit.audit_slice_selection(k)
    assert res["best_slice_acs_energy"] == 1
    assert res["best_slice_full_energy"] == 1
    assert res["cyclic_last_to_first_ncc"] > min(res["adj_ncc"])


def test_h5_compound_loader_roundtrip(tmp_path):
    rng = np.random.default_rng(20250105)
    shape = (2, 1, 2, 4, 6)
    arr = _cn(rng, shape)
    data = np.empty(shape, dtype=[("real", "<f8"), ("imag", "<f8")])
    data["real"] = arr.real
    data["imag"] = arr.imag

    mat_path = tmp_path / "cine_sax.mat"
    with h5py.File(mat_path, "w") as f:
        f.create_dataset("kspace", data=data)

    loaded, meta = audit.load_cmrxrecon25_kspace(mat_path)
    assert loaded.dtype == np.complex128
    assert loaded.shape == shape
    assert float(np.max(np.abs(loaded - arr))) == 0.0
    assert meta["key"] == "kspace"
    assert meta["shape_TZCKyKx"] == list(shape)

    bad_path = tmp_path / "missing_key.mat"
    with h5py.File(bad_path, "w") as f:
        f.create_dataset("some_other_key", data=np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(KeyError, match="kspace"):
        audit.load_cmrxrecon25_kspace(bad_path)
