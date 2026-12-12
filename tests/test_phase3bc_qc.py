"""Unit tests for Stage 3B Anti-Shimron simulator and Stage 3C Exact DeLong / Nested-CV QC audit."""

from __future__ import annotations

import numpy as np
import pytest

from inr4d.clinical.qc_audit import (
    compute_auprc,
    compute_ece,
    delong_paired_test,
    delong_roc_ci,
    nested_cv_qc_audit,
    operating_point_metrics,
)
from inr4d.recon.multicoil import (
    audit_kspace_support,
    prewhiten_multicoil_kspace,
    simulate_realistic_multicoil,
)


def _synthetic_beating_heart(H: int = 96, W: int = 96, T: int = 16) -> np.ndarray:
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    vol = np.zeros((H, W, T), dtype=np.float32)
    for t in range(T):
        rad = 0.28 - 0.09 * np.sin(2.0 * np.pi * t / T)
        r = np.sqrt((xx - 0.05) ** 2 + (yy + 0.03) ** 2)
        lv = (r < rad).astype(np.float32)
        myo = ((r >= rad) & (r < rad + 0.11)).astype(np.float32) * 0.55
        chest = (r < 0.80).astype(np.float32) * 0.25
        vol[:, :, t] = chest + myo + lv
    return vol


def test_anti_shimron_simulator_defeats_unitary_phase_and_correlates_coils():
    mag = _synthetic_beating_heart(96, 96, 16)
    k, x_gt, smaps, sw = simulate_realistic_multicoil(
        mag, n_coils=8, snr_db=20.0, seed=7, coil_corr=0.35, flow_phase_rad=1.20
    )
    assert k.shape == (8, 96, 96, 16)
    assert x_gt.shape == (96, 96, 16)
    assert smaps.shape == (8, 96, 96)
    assert sw > 0

    # 1. Verify complex patch singular values exceed magnitude singular values (non-unitary!)
    P = 12
    c0 = 96 // 2 - P // 2
    pc = x_gt[c0 : c0 + P, c0 : c0 + P, :].reshape(P * P, 16)
    pm = np.abs(pc)
    sc = np.linalg.svd(pc, compute_uv=False)
    sm = np.linalg.svd(pm, compute_uv=False)
    ratio = (sc[1:4] / sc[0]) / np.maximum(sm[1:4] / sm[0], 1e-8)
    assert float(np.mean(ratio)) > 1.08, f"Expected non-unitary SV lift > 1.08, got {ratio}"

    # 2. Verify non-diagonal coil noise covariance is genuinely present and removed by pre-whitening
    bw = 10
    e_raw = np.concatenate([k[:, :, :bw, :], k[:, :, -bw:, :]], axis=2).reshape(8, -1)
    cov_raw = (e_raw @ e_raw.conj().T) / e_raw.shape[1]
    off_raw = float(np.mean(np.abs(cov_raw - np.diag(np.diag(cov_raw)))) / np.mean(np.abs(np.diag(cov_raw))))
    assert off_raw > 0.05

    kw, _, _ = prewhiten_multicoil_kspace(k)
    e_w = np.concatenate([kw[:, :, :bw, :], kw[:, :, -bw:, :]], axis=2).reshape(8, -1)
    cov_w = (e_w @ e_w.conj().T) / e_w.shape[1]
    off_w = float(np.mean(np.abs(cov_w - np.diag(np.diag(cov_w)))) / np.mean(np.abs(np.diag(cov_w))))
    assert off_w < off_raw * 0.25


def test_audit_kspace_support_detects_zero_padding():
    rng = np.random.default_rng(0)
    # Full-support random image -> not zero-padded
    full_img = np.abs(rng.standard_normal((64, 64, 4))).astype(np.float32)
    rep_full = audit_kspace_support(full_img)
    assert not rep_full["is_zero_padded"]
    assert rep_full["dead_row_frac"] == 0.0

    # Zero-padded positive image in k-space (scanner sinc interpolation) -> detected cleanly!
    small = np.abs(rng.standard_normal((32, 32, 4))).astype(np.float32) + 2.0
    k_small = np.fft.fftshift(np.fft.fft2(small, axes=(0, 1)), axes=(0, 1))
    k_pad = np.zeros((64, 64, 4), dtype=np.complex64)
    k_pad[16:48, 16:48, :] = k_small
    zp_img = np.real(np.fft.ifft2(np.fft.ifftshift(k_pad, axes=(0, 1)), axes=(0, 1))).astype(np.float32)
    rep_zp = audit_kspace_support(zp_img)
    assert rep_zp["is_zero_padded"]
    assert rep_zp["dead_row_frac"] > 0.4


def test_delong_exact_auroc_ci_and_paired_test():
    rng = np.random.default_rng(123)
    n = 160
    y = np.zeros(n, dtype=bool)
    y[:40] = True
    # Strong score vs weak score on the exact same cohort
    s_strong = rng.normal(0.0, 1.0, n) + 1.8 * y
    s_weak = rng.normal(0.0, 1.0, n) + 0.5 * y

    dl_s = delong_roc_ci(s_strong, y)
    dl_w = delong_roc_ci(s_weak, y)
    assert 0.80 < dl_s["auroc"] < 0.99
    assert dl_s["ci_lo"] < dl_s["auroc"] < dl_s["ci_hi"]
    assert dl_s["auroc"] > dl_w["auroc"]

    pt = delong_paired_test(s_strong, s_weak, y)
    assert pt["delta"] == pytest.approx(dl_s["auroc"] - dl_w["auroc"], abs=1e-12)
    assert pt["p_value"] < 0.01

    # Self-comparison must yield delta=0, p=1
    pt_self = delong_paired_test(s_strong, s_strong, y)
    assert pt_self["delta"] == pytest.approx(0.0, abs=1e-12)
    assert pt_self["p_value"] == pytest.approx(1.0, abs=1e-12)

    assert compute_auprc(s_strong, y) > compute_auprc(s_weak, y)
    op = operating_point_metrics(s_strong, y, target_spec=0.95)
    assert op["spec"] >= 0.95 - 1e-9


def test_nested_cv_qc_audit_and_calibration():
    rng = np.random.default_rng(9)
    n = 120
    y = np.zeros(n, dtype=bool)
    y[:30] = True
    X = np.column_stack([
        rng.normal(0.0, 1.0, n) + 1.2 * y,
        rng.normal(0.0, 1.0, n) + 1.1 * y,
        rng.normal(0.0, 1.0, n) + 0.8 * y,
    ])
    res = nested_cv_qc_audit(X, y, ["r_myo", "fg_entropy", "dc_residual"], n_outer=5, seed=42)
    assert res["delong"]["auroc"] > 0.85
    assert 0.0 <= res["ece"] < 0.25
    assert len(res["oof_probs"]) == n
    assert np.isfinite(res["oof_probs"]).all()


def test_shunt_classifier_no_false_substring_match():
    from scripts.run_phase3bc_cross_vendor_qc import _is_congenital_shunt

    assert _is_congenital_shunt("TOF")
    assert _is_congenital_shunt("TR")
    assert _is_congenital_shunt("CIA")
    assert _is_congenital_shunt("ASD")
    assert not _is_congenital_shunt("HCM")
    assert not _is_congenital_shunt("HYPERTROPHIC")
    assert not _is_congenital_shunt("CONTROL")
    assert not _is_congenital_shunt("DCM")
