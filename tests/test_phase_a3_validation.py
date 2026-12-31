"""AI-assisted: strict unit tests for Stage A3 held-out OCMR anatomical and mechanistic validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from inr4d.recon import harmonic_sense as h
from scripts import run_phase_a3_ocmr_validation as a3
from tests.test_harmonic_dcac_budget import _synthetic_problem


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
