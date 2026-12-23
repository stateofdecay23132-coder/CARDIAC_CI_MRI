import numpy as np
import pytest
import torch

from inr4d.recon.coupled_harmonic import _cross_precision, _penalty, coupled_harmonic
from inr4d.recon.multicoil import MultiCoilKTOperator


def sample(n, t):
    gen = torch.Generator().manual_seed(173)
    def z(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.complex128)
    maps = z(3, n, n)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = torch.ones(n, n, t, dtype=torch.bool)
    mask[0, :, ::2] = False
    mask[-1, :, 1::2] = False
    return MultiCoilKTOperator(maps, mask), z(n, n, t), z(n, n, t), z(n, n, t), z(3, n, n, t)


@pytest.mark.parametrize("t", (2, 3, 4, 5))
def test_weights_and_temporal_phase(t):
    op, g, s, h, _ = sample(4, t)
    v = .7
    gd, svt = g[..., 1:], s[..., 1:]
    weights = _cross_precision(gd, svt, v)
    eigenvalues = torch.linalg.eigvalsh(weights)
    assert eigenvalues.min() > 0 and eigenvalues.max() <= 1 + 1e-12
    torch.testing.assert_close(weights, weights.mH)
    torch.testing.assert_close(weights, _cross_precision(svt, gd, v))
    # Opposite gradients carry no common power.
    eye = torch.eye(t-1, dtype=g.dtype).expand_as(weights)
    torch.testing.assert_close(_cross_precision(gd, -gd, v), eye)
    q, diag = _penalty(g, s, op.smaps, v)
    assert diag.min() > 0
    x = h[..., 1:]
    gauge = h[..., :1]/h[..., :1].abs()
    new_s = op.smaps*gauge[..., 0].conj()
    q2, diag2 = _penalty(g*gauge, s*gauge, new_s, v)
    torch.testing.assert_close(q2(gauge*x), gauge*q(x), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(diag2, diag)
    # Global time-origin change rotates each harmonic, including the Nyquist mode.
    phases = torch.exp(-2j*torch.pi*torch.arange(1, t, dtype=torch.float64)/t)
    shifted, _ = _penalty(g.roll(1, -1), s.roll(1, -1), op.smaps, v)
    torch.testing.assert_close(shifted(x*phases), q(x)*phases, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n,t", [(2, 4), (4, 3)])
def test_dense_constrained_solve_and_missing_kspace(n, t):
    op, gd, sure, base, y = sample(n, t)
    variance = .59
    q, diag = _penalty(gd, sure, op.smaps, variance)
    dim = n*n*(t-1)
    basis = torch.eye(dim, dtype=gd.dtype).reshape(dim, n, n, t-1)
    Q = torch.stack([q(e).flatten() for e in basis], 1)
    torch.testing.assert_close(Q, Q.mH)
    torch.testing.assert_close(Q.diagonal().real, diag.flatten())
    assert torch.linalg.eigvalsh(Q).min() > 0
    # Build a dense rectangular design using the forward operator alone.
    zero = torch.zeros_like(basis[..., :1])
    dynamic = torch.fft.ifft(torch.cat((zero, basis), -1), norm="ortho")
    design = op.forward(dynamic).reshape(dim, -1).T.contiguous()
    mean = base.mean(-1, keepdim=True).expand_as(base)
    response = (torch.where(op.mask, y, 0) - op.forward(mean)).ravel()
    z = torch.linalg.solve(design.mH@design + Q, design.mH@response)
    expected = mean + (z[:, None, None, None]*dynamic).sum(0)
    def run(k):
        return coupled_harmonic(k, op.mask, op.smaps, gd, sure, base, variance)
    out = run(y)
    assert out["relative_residual"] < 3e-6
    np.testing.assert_allclose(out["reconstructed"], expected.numpy(), atol=5e-6, rtol=3e-6)
    np.testing.assert_allclose(out["reconstructed"].mean(-1), mean[..., 0], atol=3e-7)
    other = run(torch.where(op.mask, y, torch.nan))
    np.testing.assert_array_equal(other["reconstructed"], out["reconstructed"])
    with pytest.raises(ValueError):
        coupled_harmonic(y, op.mask, op.smaps, gd, sure, base, 0.)
