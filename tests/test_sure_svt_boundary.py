"""Compute SVT criteria without using the implemented spectral divergence."""
import numpy as np
import pytest
import torch

from inr4d.recon.vamp import _llr_svt_or_sure_torch


def test_equal_active_modes_contribute_the_limit_to_sure():
    x = torch.eye(4, 2, dtype=torch.complex64).reshape(2, 2, 2) * 3
    y = _llr_svt_or_sure_torch(x, 2, (0, 0), noise_var=1.)
    # m=4,n=2. div = 2*(1+5*f) + 4*(1-thr/6) for thr < 3.
    grid = 2 * np.linspace(.15, 2.2, 24)
    f = np.maximum(1 - grid / 3, 0)
    div = np.where(grid < 3, 2 * (1 + 5*f) + 4 * (1 - grid/6), 0)
    score = 2 * (3 * (1 - f))**2 + div
    torch.testing.assert_close(y, x * f[score.argmin()])
    assert y[0, 0, 0].real.item() == pytest.approx(1.98695652, abs=1.e-6)
    assert torch.equal(_llr_svt_or_sure_torch(x, 2, (0, 0), noise_var=0), x)


@pytest.mark.parametrize('shape,p', [((3, 4, 2), 3), ((3, 3, 5), 2), ((3, 2, 2), 4)])
def test_sure_selects_by_numerical_risk_on_original_grid(shape, p):
    rng = np.random.default_rng(6)
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    v = .41
    h, w, t = shape
    grid = np.linspace(.15, 2.2, 24) * p * np.sqrt(v)
    # Evaluate all 24 fixed thresholds with an independent complex SVD and
    # central differences in each retained real and imaginary coordinate.
    def candidates(a):
        padded = np.pad(a, ((0, -h % p), (0, -w % p), (0, 0)), mode="reflect")
        out = np.empty((len(grid), *padded.shape), complex)
        for r in range(0, h, p):
            for c in range(0, w, p):
                y = padded[r:r+p, c:c+p].reshape(p*p, t)
                u, s, vh = np.linalg.svd(y, full_matrices=False)
                eta = np.maximum(0, s - grid[:, None])
                estimate = (u * eta[:, None, :]) @ vh
                out[:, r:r+p, c:c+p] = estimate.reshape(-1, p, p, t)
        return out[:, :h, :w]

    ys = candidates(x)
    risk = abs(ys - x)**2
    for idx in np.ndindex(shape):
        for eps in (1.e-5, 1.e-5j):
            dx = np.zeros_like(x)
            dx[idx] = eps
            jac = (candidates(x + dx) - candidates(x - dx)) / (2 * eps)
            risk[(slice(None), *idx)] += v * jac[(slice(None), *idx)].real
    reference = np.empty_like(x)
    for r in range(0, h, p):
        for c in range(0, w, p):
            best = risk[:, r:r+p, c:c+p].sum((1, 2, 3)).argmin()
            reference[r:r+p, c:c+p] = ys[best, r:r+p, c:c+p]
    actual = _llr_svt_or_sure_torch(torch.tensor(x), p, (0, 0), noise_var=v)
    np.testing.assert_allclose(actual.numpy(), reference, atol=5e-6)
