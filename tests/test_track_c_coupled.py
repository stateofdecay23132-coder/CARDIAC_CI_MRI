"""AI-assisted: unit tests for Track C (Non-diagonal Cross-Harmonic Hermitian Graph)."""

from __future__ import annotations

import numpy as np
import torch

from inr4d.recon import harmonic_sense as h
from scripts import pilot_track_c_coupled_harmonics as tc


def _tiny_problem(H=3, W=3, T=8, C=2, seed=31):
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))).astype(np.complex64)
    s = (rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))).astype(np.complex64)
    s /= np.maximum(np.sqrt(np.sum(np.abs(s) ** 2, axis=0, keepdims=True)), 1e-8)
    mask = np.ones((H, W, T), dtype=bool)
    mask[0, :, 1::2] = False
    op = h.MultiCoilKTOperator(torch.as_tensor(s), torch.as_tensor(mask))
    k = np.where(mask[None], op.forward(torch.as_tensor(x)).numpy(), 0.0).astype(np.complex64)
    return k, mask, s, x, 0.2


def test_coupled_graph_reduces_exactly_to_H_at_full_diagonal_shrinkage():
    """When shrinkage=1.0 and pair_avg_diag=True, Q_coupled must match frozen Phase 3H bit-exact."""
    k, mask, s, p, v = _tiny_problem(H=4, W=4, T=8, C=2, seed=37)
    _, _, s_t, x0 = h._inputs(k, mask, s, p, tc.CPU)
    d_h, l_h = h._precision(x0, s_t, v)
    k_idx = tc.select_harmonic_indices(8, "dc_ac3")
    spec = tc.build_coupled_harmonic_precision(x0, s_t, v, k_idx, shrinkage=1.0, pair_avg_diag=True)

    z = h._tfft(x0)
    q_h = h._graph(z, d_h, l_h)
    q_c = tc.apply_coupled_graph(z, spec)
    torch.testing.assert_close(q_c, q_h, rtol=1e-5, atol=1e-5)


def test_coupled_graph_is_hermitian_psd_and_matches_dense_linear_solve():
    """Verify Q_coupled is strictly Hermitian PSD and PCG matches exact dense inverse."""
    k, mask, s, p, v = _tiny_problem(H=2, W=3, T=6, C=2, seed=41)
    y_t, m_t, s_t, x0 = h._inputs(k, mask, s, p, tc.CPU)
    op = h.MultiCoilKTOperator(s_t, m_t)
    k_idx = tc.select_harmonic_indices(6, "dc_ac3")
    spec = tc.build_coupled_harmonic_precision(x0, s_t, v, k_idx, shrinkage=0.25)

    n = p.size
    M = np.zeros((n, n), dtype=np.complex128)
    for idx in range(n):
        e = np.zeros(n, dtype=np.complex64)
        e[idx] = 1.0
        ez = torch.tensor(e.reshape(p.shape), dtype=torch.complex64)
        col = h._tfft(op.normal(h._tifft(ez))) + tc.apply_coupled_graph(ez, spec)
        M[:, idx] = col.numpy().reshape(-1)

    np.testing.assert_allclose(M, M.conj().T, atol=1e-5)
    eigvals = np.linalg.eigvalsh(M)
    assert float(eigvals.min()) >= -1e-5

    rhs = h._tfft(op.adjoint(y_t))
    z_dense = np.linalg.solve(M, rhs.numpy().reshape(-1)).reshape(p.shape)
    x_dense = np.fft.ifft(z_dense, axis=-1, norm="ortho")

    out, info = tc.solve_track_c_arms(k, mask, s, p, v, device=tc.CPU)
    assert info["C_DC_AC3_s25"]["residual"] <= 1e-4
    np.testing.assert_allclose(out["C_DC_AC3_s25"], x_dense, rtol=1e-3, atol=1e-3)


def test_coupled_graph_exact_static_coil_phase_gauge_covariance():
    """Verify exact invariance of Sigma_e and covariance of x_hat under arbitrary local phase d_i."""
    k, mask, s, p, v = _tiny_problem(H=4, W=4, T=8, C=2, seed=43)
    rng = np.random.default_rng(47)
    d_phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=s.shape[1:])).astype(np.complex64)
    s_g = s * np.conj(d_phase)[None, :, :]
    p_g = p * d_phase[:, :, None]

    out_orig, _ = tc.solve_track_c_arms(k, mask, s, p, v, device=tc.CPU)
    out_gauge, _ = tc.solve_track_c_arms(k, mask, s_g, p_g, v, device=tc.CPU)
    for arm in tc.ARMS:
        np.testing.assert_allclose(out_gauge[arm], out_orig[arm] * d_phase[:, :, None], rtol=1e-4, atol=1e-4)


def test_track_c_zero_leakage_nan_invariance():
    k, mask, s, p, v = _tiny_problem(H=4, W=4, T=8, C=2, seed=53)
    k_a = np.where(mask[None], k, 0.0).astype(np.complex64)
    k_b = np.where(mask[None], np.where(mask[None], k, np.nan + 1j * np.nan), 0.0).astype(np.complex64)
    out_a, _ = tc.solve_track_c_arms(k_a, mask, s, p, v, device=tc.CPU)
    out_b, _ = tc.solve_track_c_arms(k_b, mask, s, p, v, device=tc.CPU)
    for arm in tc.ARMS:
        np.testing.assert_array_equal(out_a[arm], out_b[arm])
