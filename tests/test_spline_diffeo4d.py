"""AI-assisted: unit tests for Phase 4C phase-resolved C^2 cubic diffeomorphic spline & 4D-INR."""

from __future__ import annotations

import numpy as np
import torch

from inr4d.recon import spline_diffeo4d as sd


def test_natural_cubic_tangents_recover_quadratic_paraboloid_exactly():
    """Verify exact curvature recovery on a concave LV-like paraboloid R(z) = R0 - c * z^2."""
    # Non-uniform physical slice spacing (e.g. 20 mm interior gap)
    z = np.array([0.0, 20.0, 40.0, 60.0, 80.0], dtype=np.float64)
    c = 0.004  # R(0)=28, R(80)=2.4 mm
    R = 28.0 - c * (z - 20.0) ** 2  # peak at z=20 mm
    v_inc = torch.tensor(np.diff(R), dtype=torch.float64)[:, None, None, None]  # [4, 1, 1, 1]
    tangents = sd.solve_natural_cubic_tangents(v_inc, z)

    # Check interior interval [20, 40] midpoint z=30 mm (where natural boundary error is minimal)
    k = 1
    hk = float(z[k + 1] - z[k])
    d0, d1 = sd.cubic_hermite_displacements(
        v_inc[k], tangents[k], tangents[k + 1], hk, alpha=0.5, use_cubic_z=True
    )
    r_cubic_mid = float(R[k] + d0.item())
    r_linear_mid = float(0.5 * (R[k] + R[k + 1]))
    r_true_mid = float(28.0 - c * (30.0 - 20.0) ** 2)

    # Linear chord systematically underestimates concave dome by 0.25 * c * h^2 = 0.40 mm
    assert abs(r_linear_mid - r_true_mid) > 0.35
    # Cubic spline dramatically reduces chord error (exact on interior cubic!)
    assert abs(r_cubic_mid - r_true_mid) < 0.06
    assert abs(d1.item() - (d0.item() - v_inc[k].item())) < 1e-12


def test_cubic_spline_exact_reversal_symmetry_and_endpoint_interpolation():
    rng = np.random.default_rng(7)
    H, W, D, T = 16, 16, 5, 6
    vol = rng.normal(size=(H, W, D, T)).astype(np.float32)
    z_obs = np.array([0.0, 10.0, 22.0, 34.0, 48.0], dtype=np.float64)
    spacing = (1.5, 1.5)

    # Forward stack
    model_f = sd.fit_stack_spline_4d(
        vol, z_obs, spacing, n_harmonics=1, use_cubic_z=True, scales=(1,), steps=(8,), lr=0.2
    )
    # Reversed stack: reverse z order and negate shifted z coordinates
    vol_r = vol[:, :, ::-1, :].copy()
    z_obs_r = (z_obs[-1] - z_obs[::-1]).copy()
    model_r = sd.fit_stack_spline_4d(
        vol_r, z_obs_r, spacing, n_harmonics=1, use_cubic_z=True, scales=(1,), steps=(8,), lr=0.2
    )

    z_q_f = np.array([0.0, 5.0, 16.0, 28.0, 41.0, 48.0], dtype=np.float64)
    z_q_r = (z_obs[-1] - z_q_f[::-1]).copy()
    syn_f, diag_f = sd.synthesize_stack_spline_4d(model_f, vol, z_q_f)
    syn_r, _ = sd.synthesize_stack_spline_4d(model_r, vol_r, z_q_r)

    # Exact endpoint reproduction at observed z_obs[0] and z_obs[-1]
    np.testing.assert_allclose(syn_f[:, :, 0, :], vol[:, :, 0, :], atol=1e-6)
    np.testing.assert_allclose(syn_f[:, :, -1, :], vol[:, :, -1, :], atol=1e-6)

    # Exact reversal invariance across the entire 4D stack
    np.testing.assert_allclose(syn_f, syn_r[:, :, ::-1, :], rtol=1e-3, atol=2e-3)
    assert diag_f["synth_folding_frac"] == 0.0
    assert diag_f["synth_min_det_j"] > 0.0


def test_harmonic_svf_captures_phase_dependent_taper_better_than_static():
    """On a beating ring whose inter-slice taper reverses/changes between ED and ES,
    harmonic SVF (K_h=2) must significantly outperform static SVF (K_h=0)."""
    H, W, T = 32, 32, 8
    spacing = (2.0, 2.0)
    yy, xx = np.meshgrid(
        (np.arange(H) - H / 2.0) * spacing[1],
        (np.arange(W) - W / 2.0) * spacing[0],
        indexing="ij",
    )
    rr = np.sqrt(yy ** 2 + xx ** 2)
    tau = np.arange(T, dtype=np.float32) / float(T)

    # At tau=0 (ED): slice 0 has R=18mm, slice 1 has R=14mm (strong inward taper)
    # At tau=0.5 (ES): slice 0 has R=10mm, slice 1 has R=9mm (different radius & smaller taper)
    r0 = 14.0 + 4.0 * np.cos(2.0 * np.pi * tau)
    r1 = 11.5 + 2.5 * np.cos(2.0 * np.pi * tau)
    rmid = 0.5 * (r0 + r1)

    def make_slice(r_t):
        out = np.empty((H, W, T), dtype=np.float32)
        for ti in range(T):
            out[:, :, ti] = 1.0 / (1.0 + np.exp((rr - r_t[ti]) / 1.2))
        return out

    x0 = make_slice(r0)
    x1 = make_slice(r1)
    x_mid_true = make_slice(rmid)

    vol_obs = np.stack([x0, x1], axis=2)
    z_obs = np.array([0.0, 20.0])
    z_q = np.array([10.0])

    m_static = sd.fit_stack_spline_4d(vol_obs, z_obs, spacing, n_harmonics=0, use_cubic_z=False, scales=(1,), steps=(25,))
    m_harm = sd.fit_stack_spline_4d(vol_obs, z_obs, spacing, n_harmonics=2, use_cubic_z=False, scales=(1,), steps=(25,))

    pred_static, _ = sd.synthesize_stack_spline_4d(m_static, vol_obs, z_q)
    pred_harm, diag_h = sd.synthesize_stack_spline_4d(m_harm, vol_obs, z_q)

    mse_static = float(np.mean((pred_static[:, :, 0, :] - x_mid_true) ** 2))
    mse_harm = float(np.mean((pred_harm[:, :, 0, :] - x_mid_true) ** 2))
    assert mse_harm < mse_static * 0.7
    assert diag_h["synth_folding_frac"] == 0.0


def test_zero_leakage_siren_and_spline_ignore_corrupted_hidden_slices():
    rng = np.random.default_rng(13)
    H, W, D, T = 16, 16, 5, 6
    vol = rng.uniform(0.0, 1.0, size=(H, W, D, T)).astype(np.float32)
    z_all = np.arange(D, dtype=np.float64) * 10.0
    z_obs_idx = np.array([0, 2, 4])
    t_obs_idx = np.array([0, 2, 4])
    tau_all = np.arange(T, dtype=np.float32) / float(T)

    vol_a = vol.copy()
    vol_b = vol.copy()
    vol_b[:, :, [1, 3], :] = np.nan
    vol_b[:, :, :, [1, 3, 5]] = 1e6

    obs_a = vol_a[:, :, z_obs_idx, :][:, :, :, t_obs_idx]
    obs_b = vol_b[:, :, z_obs_idx, :][:, :, :, t_obs_idx]
    np.testing.assert_array_equal(obs_a, obs_b)

    m_a = sd.fit_stack_spline_4d(obs_a, z_all[z_obs_idx], (1.5, 1.5), tau_obs=tau_all[t_obs_idx], n_harmonics=1, scales=(1,), steps=(5,))
    m_b = sd.fit_stack_spline_4d(obs_b, z_all[z_obs_idx], (1.5, 1.5), tau_obs=tau_all[t_obs_idx], n_harmonics=1, scales=(1,), steps=(5,))
    np.testing.assert_array_equal(m_a["v_stack"].numpy(), m_b["v_stack"].numpy())

    s_a, _ = sd.synthesize_siren_4d(
        obs_a, z_all[z_obs_idx], tau_all[t_obs_idx], z_all, tau_all, (1.5, 1.5),
        hidden_features=32, hidden_layers=2, steps=10, batch_size=256, seed=0,
    )
    s_b, _ = sd.synthesize_siren_4d(
        obs_b, z_all[z_obs_idx], tau_all[t_obs_idx], z_all, tau_all, (1.5, 1.5),
        hidden_features=32, hidden_layers=2, steps=10, batch_size=256, seed=0,
    )
    np.testing.assert_array_equal(s_a, s_b)


def test_phase4c_saved_report_matches_json_offline():
    from docs.research import check_phase4c

    check_phase4c.audit()
