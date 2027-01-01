"""Unit tests for B1.2 spectral shrinkage, pole-free D-transform, oracle ceiling, and split-guide."""
from __future__ import annotations

import math

import torch

from scripts.pilot_b1_2_shrinkage import (
    d_transform_shrink_curve,
    gd_shrink_curve,
    oracle_shrink_curve,
)
from scripts.pilot_b1_nonlocal_rmt import (
    K_COLS,
    M_DIM,
    ExactSenseNoiseModel,
    build_candidate_coords,
    build_patch_groups,
    build_synthetic_coils,
    mp_upper_edge,
    precompute_coil_transport,
    sample_white_noise,
)


def test_d_transform_matches_exact_gd_on_large_white_mp_bulk():
    """Verify -2 D(s)/D'(s) converges to exact analytical Gavish-Donoho on large white noise."""
    m, k = 200, 160
    gen = torch.Generator().manual_seed(42)
    scale = 1.0 / math.sqrt(2.0)
    svs = []
    for _ in range(15):
        n = torch.complex(
            torch.randn((m, k), generator=gen) * scale,
            torch.randn((m, k), generator=gen) * scale,
        )
        svs.append(torch.linalg.svdvals(n))
    mean_sv = torch.stack(svs, dim=0).mean(dim=0)  # [160]
    tau_mp = math.sqrt(m) + math.sqrt(k)

    # Test spike values cleanly above the MP bulk edge
    s_test = torch.tensor([[1.15 * tau_mp, 1.5 * tau_mp, 2.5 * tau_mp] + [0.5 * tau_mp] * (k - 3)], dtype=torch.float32)
    tau_t = torch.tensor([[tau_mp]], dtype=torch.float32)
    sig_one = torch.tensor([[1.0]], dtype=torch.float32)

    eta_gd, r_gd = gd_shrink_curve(s_test, tau_t, sig_one, m=m, k=k)
    eta_dt, r_dt = d_transform_shrink_curve(s_test, tau_t, mean_sv.unsqueeze(0), m=m, k=k)

    assert int(r_gd.item()) == 3 and int(r_dt.item()) == 3
    # Relative error against asymptotic analytical GD must be < 2%
    rel_err = torch.abs(eta_dt[0, :3] - eta_gd[0, :3]) / eta_gd[0, :3]
    assert float(rel_err.max().item()) < 0.02, f"D-transform mismatch vs GD: {rel_err}"


def test_d_transform_is_pole_free_smooth_and_monotone():
    """Verify pole-free D-transform is finite, non-negative, and strictly increasing above tau."""
    mean_sv = torch.linspace(8.8, 1.2, K_COLS, dtype=torch.float32).unsqueeze(0)
    tau = torch.tensor([[9.5]], dtype=torch.float32)
    s_grid = torch.linspace(15.0, 9.6, K_COLS, dtype=torch.float32).unsqueeze(0)
    eta, r_hat = d_transform_shrink_curve(s_grid, tau, mean_sv, m=M_DIM, k=K_COLS)
    assert int(r_hat.item()) == K_COLS
    assert torch.all(torch.isfinite(eta))
    assert torch.all(eta > 0.0)
    # Strictly decreasing as s decreases from 15.0 to 9.6
    diffs = eta[0, :-1] - eta[0, 1:]
    assert torch.all(diffs > 0.0)


def test_oracle_shrinker_beats_any_perturbed_weights():
    """Verify oracle shrinker achieves exact Frobenius minimum for fixed noisy singular vectors."""
    gen = torch.Generator().manual_seed(101)
    g_true = torch.complex(torch.randn((4, M_DIM, K_COLS), generator=gen), torch.randn((4, M_DIM, K_COLS), generator=gen))
    noise = torch.complex(torch.randn((4, M_DIM, K_COLS), generator=gen), torch.randn((4, M_DIM, K_COLS), generator=gen)) * 0.5
    g_obs = g_true + noise
    u, s, vh = torch.linalg.svd(g_obs, full_matrices=False)
    tau = torch.zeros((4, 1), dtype=s.dtype)  # keep all modes

    eta_or, _ = oracle_shrink_curve(u, s, vh, g_true, tau)
    g_or = torch.matmul(u * eta_or.unsqueeze(1).to(u.dtype), vh)
    mse_or = torch.sum((g_or - g_true).abs() ** 2)

    for delta in (-0.3, -0.05, 0.05, 0.3):
        eta_pert = (eta_or + delta).clamp_min(0.0)
        g_p = torch.matmul(u * eta_pert.unsqueeze(1).to(u.dtype), vh)
        mse_p = torch.sum((g_p - g_true).abs() ** 2)
        assert float(mse_or.item()) <= float(mse_p.item()) + 1e-4


def test_split_guide_has_zero_selection_bias_on_white_noise():
    """Verify indices selected on independent guide Y_guide yield standard MP distribution on Y."""
    _, coords = build_candidate_coords(overlap=0)
    gen_g = torch.Generator().manual_seed(301)
    gen_e = torch.Generator().manual_seed(302)
    e_guide = sample_white_noise(150, gen_g)
    e_eval = sample_white_noise(150, gen_e)
    _, idx_g = build_patch_groups(e_guide, coords, adaptive=1, gauge="none")
    g_split, _ = build_patch_groups(e_eval, coords, adaptive=0, gauge="none", frozen_indices=idx_g)
    g_fixed, _ = build_patch_groups(e_eval, coords, adaptive=0, gauge="none")

    s1_split = float(torch.linalg.svdvals(g_split)[:, 0].mean().item())
    s1_fixed = float(torch.linalg.svdvals(g_fixed)[:, 0].mean().item())
    assert abs(s1_split - s1_fixed) < 0.15
