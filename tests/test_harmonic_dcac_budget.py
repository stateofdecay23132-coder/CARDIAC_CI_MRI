"""AI-assisted: unit tests for A2c independent DC/AC WLS and equal-budget controls."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from inr4d.recon import harmonic_sense as h
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts import audit_harmonic_dcac_budget as a2c


def _synthetic_problem(H=4, W=4, T=6, C=3, seed=7):
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))).astype(np.complex64)
    # Spatially localized low-frequency cardiac motion so Jensen inequality and dynamic edges are non-trivial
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


@pytest.mark.parametrize("arm,use_u", [("QT_u", True), ("QT", True), ("D", True), ("D1", False)])
def test_image_space_and_spectral_prior_match_by_parseval(arm, use_u):
    _, _, s, p, v = _synthetic_problem(H=4, W=5, T=7, C=3, seed=11)
    rng = np.random.default_rng(19)
    x = rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)

    comp = a2c.build_image_space_components(p, s, v, use_transport=use_u)
    diag, links = a2c.components_to_spectral_precision(comp, arm)

    z = h._tfft(torch.tensor(x, dtype=torch.complex64))
    q_spec = h._tifft(h._graph(z, diag, links)).numpy()

    if arm == "QT_u":
        q_img = a2c.apply_image_space_prior(x, comp["beta_qtu"])
    elif arm == "QT":
        q_img = a2c.apply_image_space_prior(x, comp["beta_qt"])
    else:
        q_img = a2c.apply_image_space_prior(
            x, comp["beta_dcac"], comp["w_dc"], comp["w_ac"], comp["u"]
        )

    np.testing.assert_allclose(q_spec, q_img, rtol=1e-4, atol=1e-5)


def test_jensen_inequality_holds_strictly_on_nontrivial_motion():
    _, _, s, p, v = _synthetic_problem(H=4, W=4, T=8, C=3, seed=23)
    diag = a2c.pilot_ac_energy_diagnostics(p, s, v)
    assert diag["jensen_max_violation"] <= 1e-12
    assert all(r > 1.0 for r in diag["ac_energy_b_over_h"])


@pytest.mark.parametrize("arm", ["QT_u", "QT", "D1", "D"])
def test_hermitian_psd_and_pcg_matches_dense_linear_solve(arm):
    k, mask, s, p, v = _synthetic_problem(H=2, W=3, T=4, C=2, seed=31)
    comp = a2c.build_image_space_components(p, s, v, use_transport=(arm != "D1"))
    diag, links = a2c.components_to_spectral_precision(comp, arm)

    y_t, m_t, s_t, x0 = h._inputs(k, mask, s, p, a2c.CPU)
    op = h.MultiCoilKTOperator(s_t, m_t)
    rhs_z = h._tfft(op.adjoint(y_t))
    n = p.size

    # Assemble explicit dense system matrix in frequency domain
    M = np.zeros((n, n), dtype=np.complex128)
    for idx in range(n):
        e = np.zeros(n, dtype=np.complex64)
        e[idx] = 1.0
        ez = torch.tensor(e.reshape(p.shape), dtype=torch.complex64)
        col = h._tfft(op.normal(h._tifft(ez))) + h._graph(ez, diag, links)
        M[:, idx] = col.numpy().reshape(-1)

    # Verify Hermitian positive-semidefinite
    np.testing.assert_allclose(M, M.conj().T, atol=1e-5)
    eigvals = np.linalg.eigvalsh(M)
    assert float(eigvals.min()) >= -1e-6

    z_dense = np.linalg.solve(M, rhs_z.numpy().reshape(-1)).reshape(p.shape)
    x_dense = np.fft.ifft(z_dense, axis=-1, norm="ortho")

    f36_dummy = {
        "stage1_sec": 0.0,
        "a_calls_total": 0,
        "ah_calls_total": 0,
        "fft_normal_calls": 0,
        "svd_calls": 0,
    }
    imgs, costs, _ = a2c.run_pcg_arms(k, mask, s, p, v, f36_dummy, refine=False)
    assert costs[arm]["residual"] <= 1e-4
    np.testing.assert_allclose(imgs[arm], x_dense, rtol=1e-3, atol=1e-3)


def test_local_static_gauge_covariance_D_passes_and_D1_fails():
    k, mask, s, p, v = _synthetic_problem(H=4, W=4, T=6, C=3, seed=41)
    rng = np.random.default_rng(43)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=s.shape[1:])).astype(np.complex64)
    s_g = s * np.conj(phase)[None, :, :]
    p_g = p * phase[:, :, None]

    f36_dummy = {
        "stage1_sec": 0.0,
        "a_calls_total": 0,
        "ah_calls_total": 0,
        "fft_normal_calls": 0,
        "svd_calls": 0,
    }
    imgs_orig, _, _ = a2c.run_pcg_arms(k, mask, s, p, v, f36_dummy, refine=False)
    imgs_rot, _, _ = a2c.run_pcg_arms(k, mask, s_g, p_g, v, f36_dummy, refine=False)

    # D and H must be strictly gauge-covariant: x' = phase * x
    np.testing.assert_allclose(imgs_rot["D"], imgs_orig["D"] * phase[:, :, None], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(imgs_rot["H"], imgs_orig["H"] * phase[:, :, None], rtol=1e-4, atol=1e-4)
    # QT and QT_u have no spatial neighbor coupling -> also strictly gauge-covariant
    np.testing.assert_allclose(imgs_rot["QT"], imgs_orig["QT"] * phase[:, :, None], rtol=1e-4, atol=1e-4)
    # D1 omits U_ij -> MUST break local gauge covariance (negative control!)
    err_d1 = float(np.linalg.norm(imgs_rot["D1"] - imgs_orig["D1"] * phase[:, :, None]))
    assert err_d1 > 1e-2


def test_instrumented_fista_matches_vamp_bit_exact_and_masks_unseen_data():
    k, mask, s, _, v = _synthetic_problem(H=12, W=12, T=6, C=3, seed=53)
    ref = llr_gd_fista_step_recon(
        k, mask, s, noise_var=v, step_size=0.50, patch_size=6, max_iter=6,
        use_g_map=True, device="cpu", seed=0,
    )["reconstructed"]

    imgs, costs = a2c.run_fista_trajectory(
        k, mask, s, noise_var=v, checkpoints=(6, 12), step_size=0.50, patch_size=6,
        use_g_map=True, seed=0, device=a2c.CPU,
    )
    np.testing.assert_array_equal(imgs["F6"], ref)
    assert costs["F12"]["svd_calls"] == 12
    assert costs["F12"]["fft_normal_calls"] > costs["F6"]["fft_normal_calls"]

    # Corrupt all unmasked k-space with NaN and 1e6 -> fit_split outputs must remain identical
    k_nan = np.where(mask[None], k, np.nan + 1j * np.nan).astype(np.complex64)
    k_big = np.where(mask[None], k, 1e6 + 1e6j).astype(np.complex64)
    rng = np.random.default_rng(61)
    noise_prescan = (0.05 * (rng.normal(size=(3, 64)) + 1j * rng.normal(size=(3, 64)))).astype(np.complex64)

    _, _, imgs_a, _, _, _ = a2c.fit_split(k_nan, noise_prescan, mask, refine=False)
    _, _, imgs_b, _, _, _ = a2c.fit_split(k_big, noise_prescan, mask, refine=False)
    for arm in a2c.ALL_ARMS:
        np.testing.assert_allclose(imgs_a[arm], imgs_b[arm], rtol=0.0, atol=0.0)


def test_assess_pilot_enforces_030db_threshold_and_direction():
    base = {
        "sense_psnr_roi": 35.0,
        "complex_psnr": 33.0,
        "dynamic_complex_psnr": 34.0,
        "sense_hfen_roi": 0.16,
        "sense_xt_ssim": 0.92,
        "valK": 0.45,
    }
    scores = {arm: dict(base) for arm in a2c.ALL_ARMS}
    for comp in a2c.PRIMARY_COMPARATORS:
        scores[comp]["sense_psnr_roi"] = 34.65  # H - comp = +0.35 dB
        scores[comp]["dynamic_complex_psnr"] = 33.8
        scores[comp]["sense_hfen_roi"] = 0.17
        scores[comp]["valK"] = 0.46
    refined = {arm: scores[arm]["sense_psnr_roi"] + 0.001 for arm in a2c.PCG_ARMS}
    ok_cost = {arm: {"residual": 1e-4, "refined_residual": 1e-6} for arm in a2c.PCG_ARMS}

    res_pass = a2c.assess_pilot(scores, refined, ok_cost, ok_cost)
    assert res_pass["passes_screen"] is True

    # Dropping D margin to +0.29 dB must fail screen
    scores["D"]["sense_psnr_roi"] = 34.71
    res_fail = a2c.assess_pilot(scores, refined, ok_cost, ok_cost)
    assert res_fail["passes_vs"]["D"] is False
    assert res_fail["passes_screen"] is False


def test_diagnostic_normal_uncounted_does_not_mutate_counters():
    """Regression test for Audit #3: diagnostic residuals must add 0 to A/A^H/normal counters."""
    for H, W in ((2, 2), (4, 4)):
        k, mask, s, x, _ = _synthetic_problem(H=H, W=W, T=4, C=2, seed=71)
        op = a2c.CountedMultiCoilOperator(torch.as_tensor(s), torch.as_tensor(mask))
        xt = torch.as_tensor(x)
        r_uncounted = op.normal_uncounted(xt)
        assert op.a_calls == 0 and op.ah_calls == 0 and op.normal_calls == 0
        r_counted = op.normal(xt)
        assert op.normal_calls == 1 and op.a_calls == 1 and op.ah_calls == 1
        torch.testing.assert_close(r_uncounted, r_counted, rtol=0.0, atol=0.0)


def test_uses_gram_detection_handles_bound_method_identity(monkeypatch):
    """Regression test for Audit #2: bound method comparison must use != instead of is not."""
    k, mask, s, p, v = _synthetic_problem(H=4, W=4, T=4, C=2, seed=73)
    # Force FFT fallback in _cartesian_normal
    monkeypatch.setattr(h, "_cartesian_normal", lambda op: op.normal)
    f36_dummy = {
        "stage1_sec": 0.0,
        "a_calls_total": 0,
        "ah_calls_total": 0,
        "fft_normal_calls": 0,
        "svd_calls": 0,
    }
    _, costs, _ = a2c.run_pcg_arms(k, mask, s, p, v, f36_dummy, refine=False)
    for arm in a2c.PCG_ARMS:
        assert costs[arm]["gram_normal_calls"] == 0
        assert costs[arm]["fft_normal_calls"] > 0


def test_qt_temporal_only_components_skip_spatial_weights():
    """Regression test for Audit #5: QT/QT_u temporal-only builder matches full builder bit-exact."""
    _, _, s, p, v = _synthetic_problem(H=4, W=5, T=6, C=3, seed=79)
    comp_full = a2c.build_image_space_components(p, s, v, use_transport=True)
    comp_qt = a2c.build_temporal_only_components(p, v)
    assert "w_dc" not in comp_qt and "w_ac" not in comp_qt
    for arm in ("QT_u", "QT"):
        d_full, l_full = a2c.components_to_spectral_precision(comp_full, arm)
        d_qt, l_qt = a2c.components_to_spectral_precision(comp_qt, arm)
        torch.testing.assert_close(d_full, d_qt, rtol=0.0, atol=0.0)
        assert len(l_full) == len(l_qt) == 2


def test_edge_level_concavity_counterexample_with_smoothing():
    """Regression test for Audit #1: with spatial smoothing sigma=1.25, E_D(e)/E_H(e) can be < 1."""
    H, W, T = 4, 4, 4
    # Construct D_{ek} with concentrated spatial spike in k=2 (Nyquist) at a neighbor edge,
    # and k=1,3 active at edge (0,0) so L_{e,2} >> L_{e,1} while D_{e,2} == 0.
    D_arr = np.zeros((H, W, T - 1), dtype=np.float64)
    D_arr[0, 0, 0] = 1.0  # k=1
    D_arr[0, 0, 2] = 1.0  # k=3
    D_arr[1, 1, 1] = 20.0  # k=2 spike on nearby pixel, bleeds into L[0,0,1] via Gaussian sigma=1.25
    L_arr = np.stack([a2c._pool_np(D_arr[:, :, idx]) for idx in range(T - 1)], axis=-1)
    v = 1.0
    D_e = D_arr[0, 0]
    L_e = L_arr[0, 0]
    L_bar = float(np.mean(L_e))
    e_h = float(np.sum(v * D_e / (v + L_e)) / 3.0)
    e_d = float((v / (v + L_bar)) * np.sum(D_e) / 3.0)
    assert e_d / e_h < 1.0


def test_a2c_saved_report_matches_json_offline():
    from docs.research import check_dcac_budget

    check_dcac_budget.audit()
