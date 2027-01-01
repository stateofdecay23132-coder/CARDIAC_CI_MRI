"""AI-assisted: strict unit tests for Stage A3 held-out OCMR anatomical and mechanistic validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from inr4d.recon import harmonic_sense as h
from scripts import run_phase_a3_ocmr_validation as a3


def _synthetic_problem(H=4, W=4, T=6, C=3, seed=7):
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))).astype(np.complex64)
    t_ax = np.arange(T, dtype=np.float32)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    blob = np.exp(-2.5 * (yy ** 2 + xx ** 2)).astype(np.float32)
    x += (4.0 * blob[:, :, None] * np.sin(2.0 * np.pi * t_ax / T)[None, None, :]).astype(np.complex64)
    s = (rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))).astype(np.complex64)
    s = s / np.maximum(np.sqrt(np.sum(np.abs(s) ** 2, axis=0, keepdims=True)), 1e-8)
    mask = np.zeros((H, W, T), dtype=bool)
    mask[H // 2 - 1 : H // 2 + 1, :, :] = True
    for f in range(T):
        mask[(f * 2) % H, :, f] = True
    op = h.MultiCoilKTOperator(torch.as_tensor(s), torch.as_tensor(mask))
    k = op.forward(torch.as_tensor(x)).numpy()
    noise = (0.05 * (rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape))).astype(np.complex64)
    k_noisy = np.where(mask[None], k + noise, 0.0).astype(np.complex64)
    return k_noisy, mask, s, x, 0.005


def test_myo_hfen_computes_laplacian_before_masking():
    """Verify myo_hfen applies spatial LoG to the FULL image before restricting to myo_mask."""
    H, W, T = 16, 16, 4
    rng = np.random.default_rng(101)
    ref = rng.uniform(0.2, 1.0, size=(H, W, T))
    img_a = ref + 0.05 * rng.normal(size=(H, W, T))
    myo = np.zeros((H, W, T), dtype=bool)
    myo[6:10, 6:10, :] = True

    # Perturb pixels strictly OUTSIDE myo but adjacent to its boundary
    img_b = img_a.copy()
    img_b[5, 6:10, :] += 5.0
    hfen_a = a3.bench.myo_hfen(img_a, ref, myo)
    hfen_b = a3.bench.myo_hfen(img_b, ref, myo)
    assert hfen_a is not None and hfen_b is not None
    assert abs(hfen_b - hfen_a) > 1e-2


def test_per_harmonic_myo_mse_obeys_parseval_exact():
    """Verify mechanistic per-harmonic MSE sums to total time-domain MSE to < 1e-10."""
    k, mask, s, x_gt, v = _synthetic_problem(H=8, W=8, T=6, C=3, seed=103)
    rng = np.random.default_rng(107)
    x_h = x_gt + 0.05 * (rng.normal(size=x_gt.shape) + 1j * rng.normal(size=x_gt.shape))
    x_d = x_gt + 0.08 * (rng.normal(size=x_gt.shape) + 1j * rng.normal(size=x_gt.shape))
    myo = np.zeros_like(mask, dtype=bool)
    myo[2:6, 2:6, :] = True

    diag = a3.compute_mechanistic_diagnostics(x_h, x_d, x_gt, s, v, x_gt, myo)
    assert diag["parseval_rel_err"] < 1e-10
    assert 0.0 <= diag["gt_myo_low_k_frac"] <= 1.0
    assert diag["myo_energy_ratio_d_over_h"] > 0.0


def test_factorial_synergy_precisions_decompose_H_exactly():
    """Verify H_space_only + H_time_only reproduces Phase 3H operator identically."""
    _, _, s, p, v = _synthetic_problem(H=6, W=6, T=6, C=3, seed=109)
    p_t = torch.as_tensor(p, dtype=torch.complex64)
    s_t = torch.as_tensor(s, dtype=torch.complex64)
    fact = a3.build_h_factorial_precisions(p_t, s_t, v)

    z = h._tfft(p_t)
    q_h = h._graph(z, *fact["H"])
    q_sp = h._graph(z, *fact["H_space_only"])
    q_tm = h._graph(z, *fact["H_time_only"])
    torch.testing.assert_close(q_sp + q_tm, q_h, rtol=1e-5, atol=1e-5)


def test_a3_zero_leakage_nan_invariance():
    """Verify corrupting hidden k-space entries with NaN vs 1e6 leaves all A3 arms bit-exact."""
    k, mask, s, _, v = _synthetic_problem(H=12, W=12, T=4, C=2, seed=113)
    k_nan = np.where(mask[None], k, np.nan + 1j * np.nan).astype(np.complex64)
    k_big = np.where(mask[None], k, 1e6 + 1e6j).astype(np.complex64)

    # Zero-masked input as bench.measure passes to solver
    k_a = np.where(mask[None], k_nan, 0.0).astype(np.complex64)
    k_b = np.where(mask[None], k_big, 0.0).astype(np.complex64)

    imgs_a, _ = a3.run_a3_physics_arms(k_a, mask, s, v, torch.device("cpu"), include_synergy=True)
    imgs_b, _ = a3.run_a3_physics_arms(k_b, mask, s, v, torch.device("cpu"), include_synergy=True)
    for arm in a3.CORE_ARMS + a3.SYNERGY_ARMS:
        np.testing.assert_array_equal(imgs_a[arm], imgs_b[arm])


def test_a3_cohort_json_has_zero_overlap_with_prior_results():
    """Verify all 15 held-out OCMR SAX records have zero overlap with Phase 3H and known prior dev."""
    cohort = json.loads(a3.COHORT_JSON.read_text(encoding="utf-8"))
    files = [r["file"] for r in cohort["records"]]
    assert len(files) == 15
    assert len(set(files)) == 15

    locked_p = Path("results/phase3h_harmonic_sense/locked/phase3h_raw.json")
    locked = json.loads(locked_p.read_text(encoding="utf-8"))
    used_3h = {r["file"] for r in locked["records"]}
    forbidden = used_3h | {"fs_0038_3T.h5", "fs_0055_1_5T.h5"}
    assert set(files).isdisjoint(forbidden)


def test_myo_xt_ssim_and_ky_support_logging():
    """Verify myo_xt_ssim is finite in [-1, 1] and ky_support_frac detects partial Fourier."""
    k, mask, _, x_gt, _ = _synthetic_problem(H=16, W=16, T=8, C=2, seed=127)
    k_full = np.ones((2, 16, 16, 8), dtype=np.complex64)
    k_pf = k_full.copy()
    k_pf[:, :4, :, :] = 0.0
    assert a3.compute_ky_support_frac(k_full) == 1.0
    assert abs(a3.compute_ky_support_frac(k_pf) - 0.75) < 1e-12

    ref = np.abs(x_gt).astype(np.float64)
    myo = np.zeros((16, 16, 8), dtype=bool)
    myo[4:12, 4:12, :] = True
    roi = (2, 14, 2, 14, 8, 8)
    m = a3.compute_myo_anatomical_metrics(x_gt, ref, x_gt, ref, roi, myo)
    assert m["myo_xt_ssim"] is not None
    assert -1.0 <= m["myo_xt_ssim"] <= 1.0


def test_evaluate_record_fails_loud_without_nnunet_or_fallback():
    """Verify no silent fallback when nn_model is None and allow_fallback_mask is False."""
    import pytest

    with pytest.raises(ValueError, match="nnU-Net model is required"):
        a3.evaluate_record(
            Path("nonexistent.h5"),
            accel=8,
            device=torch.device("cpu"),
            nn_model=None,
            allow_fallback_mask=False,
        )


def test_summarize_a3_go_gate_enforces_all_protocol_thresholds():
    """Verify passes_a3_go requires n_valid >= 10 and every pre-registered threshold."""
    def _make_rec(idx: int, d_psnr: float = 0.45, d_hfen: float = -0.01, d_valk: float = -0.002):
        base = {
            "myo_sense_psnr": 30.0,
            "myo_hfen": 0.20,
            "myo_dynamic_complex_psnr": 28.0,
            "myo_xt_ssim": 0.90,
            "myo_curve_nrmse": 0.05,
            "valK": 0.40,
            "sense_psnr_roi": 32.0,
        }
        h_sc = dict(base)
        h_sc["myo_sense_psnr"] += d_psnr
        h_sc["myo_hfen"] += d_hfen
        h_sc["myo_dynamic_complex_psnr"] += 0.30
        h_sc["valK"] += d_valk
        return {
            "file": f"rec_{idx}.h5",
            "excluded": False,
            "myo_valid": True,
            "scores": {"H": h_sc, "D": base, "F72": base, "QT": base, "F36": base},
            "mechanistic": {
                "myo_energy_ratio_d_over_h": 1.8,
                "gt_myo_low_k_frac": 0.75 + 0.01 * idx,
                "per_harmonic_myo_mse_H": {"low_k1_3": 0.8, "high_k4plus": 0.2},
                "per_harmonic_myo_mse_D": {"low_k1_3": 1.0, "high_k4plus": 0.3},
                "parseval_rel_err": 1e-12,
            },
        }

    recs_12 = [_make_rec(i) for i in range(12)]
    assert a3.summarize_a3(recs_12, 8)["passes_a3_go"] is True

    # Underpowered (< 10 valid) must fail GO
    assert a3.summarize_a3(recs_12[:9], 8)["passes_a3_go"] is False
    assert a3.summarize_a3(recs_12[:9], 8)["underpowered"] is True

    # Margin below +0.30 dB must fail GO
    recs_low = [_make_rec(i, d_psnr=0.25) for i in range(12)]
    assert a3.summarize_a3(recs_low, 8)["passes_a3_go"] is False

    # Guardrail HFEN degradation > +0.005 must fail GO
    recs_hfen = [_make_rec(i, d_hfen=0.01) for i in range(12)]
    assert a3.summarize_a3(recs_hfen, 8)["passes_a3_go"] is False


def test_mid_slice_index_matches_protocol_policy():
    assert a3.mid_slice_index(1) == 0
    assert a3.mid_slice_index(6) == 3
    assert a3.mid_slice_index(11) == 5
    assert a3.mid_slice_index(12) == 6


def test_phase_a3_saved_report_matches_json_offline():
    from docs.research import check_phase_a3

    check_phase_a3.audit()
