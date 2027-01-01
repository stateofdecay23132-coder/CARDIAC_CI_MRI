"""Unit tests for B1.1 synthetic 4-factor non-local complex patch RMT benchmark."""
from __future__ import annotations

import math

import torch

from scripts.pilot_b1_nonlocal_rmt import (
    ACCEL_R,
    H_IMG,
    K_COLS,
    M_DIM,
    N_COILS,
    PATCH_P,
    SENSE_LAM,
    W_IMG,
    ExactSenseNoiseModel,
    build_candidate_coords,
    build_patch_groups,
    build_spiked_field,
    build_synthetic_coils,
    gd_optimal_shrink_fro,
    mp_upper_edge,
    precompute_coil_transport,
    sample_white_noise,
)


def test_exact_sense_block_operator_and_g_whitening():
    """Verify block-diagonal SENSE matches explicit dense normal equations and yields unit pixel variance."""
    smaps, _ = build_synthetic_coils()
    model = ExactSenseNoiseModel(smaps)

    # Check exact match to explicit 4x4 dense system on arbitrary (y0, x)
    y0, x = 3, 17
    s_col = torch.stack([smaps[:, y0 + r * model.p, x] for r in range(ACCEL_R)], dim=1).to(torch.complex128)
    a_dense = s_col / math.sqrt(ACCEL_R)  # [4, 4]
    h_dense = a_dense.conj().T @ a_dense + SENSE_LAM * torch.eye(ACCEL_R, dtype=torch.complex128)
    w_dense = torch.linalg.solve(h_dense, a_dense.conj().T)
    assert torch.allclose(model.w_op[y0, x].to(torch.complex128), w_dense, atol=1e-5)

    # Empirical variance across 4000 draws must be ~1.0 at every pixel after g-whitening
    gen = torch.Generator().manual_seed(12345)
    e = model.sample_noise(4000, gen, sigma=1.0)
    emp_var = (e.real ** 2 + e.imag ** 2).mean(dim=0)
    assert torch.allclose(emp_var, torch.ones_like(emp_var), atol=0.10)
    assert abs(float(emp_var.mean().item()) - 1.0) < 0.02


def test_disjoint_vs_overlapping_patch_support():
    """Verify O=0 has zero shared pixels between any two candidate patches, while O=1 overlaps."""
    _, coords_o0 = build_candidate_coords(overlap=0)
    _, coords_o1 = build_candidate_coords(overlap=1)
    assert len(coords_o0) == (H_IMG // PATCH_P) * (W_IMG // PATCH_P) == 64
    assert len(coords_o1) == 15 * 15 == 225

    # O=0: every pixel appears at most once across all 64 candidates
    seen = set()
    for y, x in coords_o0:
        for dy in range(PATCH_P):
            for dx in range(PATCH_P):
                pt = (y + dy, x + dx)
                assert pt not in seen, f"Pixel {pt} overlapped in O=0!"
                seen.add(pt)
    assert len(seen) == H_IMG * W_IMG

    # O=1: first two candidates (adjacent) must share pixels
    s0 = {(coords_o1[0][0] + dy, coords_o1[0][1] + dx) for dy in range(PATCH_P) for dx in range(PATCH_P)}
    s1 = {(coords_o1[1][0] + dy, coords_o1[1][1] + dx) for dy in range(PATCH_P) for dx in range(PATCH_P)}
    assert len(s0 & s1) > 0


def test_exact_pixelwise_gauge_covariance_coil_transport():
    """Verify G=coil singular spectrum and selected indices are invariant to arbitrary pixel-wise phase."""
    smaps, _ = build_synthetic_coils()
    gen = torch.Generator().manual_seed(777)
    x = sample_white_noise(4, gen)

    # Arbitrary random pixel-wise gauge phase phi(y, x)
    phi = torch.rand((H_IMG, W_IMG), generator=gen, dtype=torch.float32) * (2.0 * math.pi)
    u_g = torch.exp(1j * phi.to(torch.complex64))
    x_prime = x * u_g.unsqueeze(0)
    smaps_prime = smaps * u_g.conj().unsqueeze(0)

    for overlap in (0, 1):
        _, coords = build_candidate_coords(overlap=overlap)
        u_c = precompute_coil_transport(smaps, coords)
        u_c_prime = precompute_coil_transport(smaps_prime, coords)

        g1, idx1 = build_patch_groups(x, coords, adaptive=1, gauge="coil", u_coil=u_c)
        g2, idx2 = build_patch_groups(x_prime, coords, adaptive=1, gauge="coil", u_coil=u_c_prime)

        assert torch.equal(idx1, idx2), "Selected indices changed under gauge transform!"
        sv1 = torch.linalg.svdvals(g1)
        sv2 = torch.linalg.svdvals(g2)
        assert torch.allclose(sv1, sv2, atol=1e-4, rtol=1e-4)


def test_spiked_field_exact_rank_and_gd_shrinker_identity():
    """Verify synthetic spiked field has exact rank r in {1,2,3} and GD shrinker zeroes below tau."""
    smaps, phi_bg = build_synthetic_coils()
    for overlap in (0, 1):
        _, coords = build_candidate_coords(overlap=overlap)
        u_coil = precompute_coil_transport(smaps, coords)
        for r in (1, 2, 3):
            x_clean = build_spiked_field(r, snr_mult=1.5, phi_bg=phi_bg, use_coil_phase=True, coords=coords, u_coil=u_coil)
            g_ref, _ = build_patch_groups(x_clean.unsqueeze(0), coords, adaptive=0, gauge="coil", u_coil=u_coil)
            sv = torch.linalg.svdvals(g_ref)[0]
            assert abs(float(sv[r - 1].item()) - 1.5 * mp_upper_edge()) < 1e-3
            assert float(sv[r].item()) < 1e-4

    # GD shrinker zeroes pure sub-threshold matrix
    g_zero = torch.ones((2, M_DIM, K_COLS), dtype=torch.complex64) * 1e-3
    g_hat, r_hat = gd_optimal_shrink_fro(g_zero, mp_upper_edge())
    assert torch.all(r_hat == 0)
    assert float(torch.abs(g_hat).max().item()) == 0.0


def test_independent_rng_and_frozen_vs_rematch_behavior():
    """Verify frozen indices stay fixed across draws while adaptive re-matching changes indices."""
    _, coords = build_candidate_coords(overlap=0)
    gen1 = torch.Generator().manual_seed(11)
    gen2 = torch.Generator().manual_seed(22)
    e1 = sample_white_noise(3, gen1)
    e2 = sample_white_noise(3, gen2)

    _, idx1 = build_patch_groups(e1, coords, adaptive=1, gauge="none")
    _, idx2 = build_patch_groups(e2, coords, adaptive=1, gauge="none")
    assert not torch.equal(idx1, idx2)

    _, idx_frozen = build_patch_groups(e2, coords, adaptive=0, gauge="none", frozen_indices=idx1[0])
    for b in range(3):
        assert torch.equal(idx_frozen[b], idx1[0])
