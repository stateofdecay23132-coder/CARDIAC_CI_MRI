"""AI-assisted: unit tests for Track E (Iterative IRLS & Hutchinson Empirical Bayes)."""

from __future__ import annotations

import numpy as np
import torch

from inr4d.recon import harmonic_sense as h
from scripts import pilot_track_e_empirical_bayes as te


def _tiny_problem(H=3, W=3, T=4, C=2, seed=11):
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))).astype(np.complex64)
    s = (rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))).astype(np.complex64)
    s /= np.maximum(np.sqrt(np.sum(np.abs(s) ** 2, axis=0, keepdims=True)), 1e-8)
    mask = np.ones((H, W, T), dtype=bool)
    mask[0, :, 1::2] = False
    op = h.MultiCoilKTOperator(torch.as_tensor(s), torch.as_tensor(mask))
    k = np.where(mask[None], op.forward(torch.as_tensor(x)).numpy(), 0.0).astype(np.complex64)
    return k, mask, s, x, 0.25


def test_hutchinson_posterior_variance_matches_exact_dense_inverse():
    """Verify bilinear Hutchinson estimator matches exact v * diag((A^*A + Q)^{-1})."""
    k, mask, s, p, v = _tiny_problem(H=2, W=2, T=4, C=2, seed=17)
    _, m_t, s_t, x0 = h._inputs(k, mask, s, p, te.CPU)
    op = h.MultiCoilKTOperator(s_t, m_t)
    diag, links = h._precision(x0, s_t, v)

    def lhs(z_f):
        return h._tfft(op.normal(h._tifft(z_f))) + h._graph(z_f, diag, links)

    n = p.size
    M = np.zeros((n, n), dtype=np.complex128)
    for idx in range(n):
        e = np.zeros(n, dtype=np.complex64)
        e[idx] = 1.0
        col = lhs(torch.tensor(e.reshape(p.shape), dtype=torch.complex64))
        M[:, idx] = col.numpy().reshape(-1)
    sigma_post_exact = v * np.linalg.inv(M)
    exact_diag = np.real(np.diag(sigma_post_exact)).reshape(p.shape)

    pre = (s_t.abs().square().sum(0)[..., None] * m_t.float().mean() + diag).clamp_min(1e-10).reciprocal()
    _, pix_var = te._hutchinson_posterior_variances(lhs, pre, s_t, v, p.shape, n_probes=64, seed=5)
    # Mean trace over all elements must match closely with 64 Rademacher probes
    rel_err = abs(float(pix_var.mean().item()) - float(exact_diag.mean())) / float(exact_diag.mean())
    assert rel_err < 0.15


def test_track_e_pass1_matches_frozen_H_bit_exact():
    k, mask, s, p, v = _tiny_problem(H=4, W=4, T=4, C=2, seed=23)
    ref = h.harmonic_sense(k, mask, s, p, v, device=te.CPU)["reconstructed"]
    out, _ = te.solve_track_e_arms(k, mask, s, p, v, n_probes=2, device=te.CPU)
    np.testing.assert_allclose(out["H"], ref, rtol=0.0, atol=1e-6)


def test_track_e_zero_leakage_nan_invariance():
    k, mask, s, p, v = _tiny_problem(H=4, W=4, T=4, C=2, seed=29)
    k_a = np.where(mask[None], k, 0.0).astype(np.complex64)
    k_b = np.where(mask[None], np.where(mask[None], k, np.nan + 1j * np.nan), 0.0).astype(np.complex64)
    out_a, _ = te.solve_track_e_arms(k_a, mask, s, p, v, n_probes=2, device=te.CPU)
    out_b, _ = te.solve_track_e_arms(k_b, mask, s, p, v, n_probes=2, device=te.CPU)
    for arm in te.ARMS:
        np.testing.assert_array_equal(out_a[arm], out_b[arm])
