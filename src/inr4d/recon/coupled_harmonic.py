"""Phase 3I experiment. Couple nonzero temporal harmonics via two pilot edge fields."""
from __future__ import annotations

import math

import torch

from .harmonic_sense import (
    _cartesian_normal, _inputs, _pcg, _pool, _tfft, _tifft,
)
from .multicoil import MultiCoilKTOperator


def _cross_precision(g, s, variance):
    """Hermitian cross-power, projected to PSD before building v (v I + C)^-1.

    g and s share data. This is a regularization model, not an unbiased
    covariance estimate. Opposite frequencies share energy, not coefficients.
    """
    h, w, n = g.shape
    cross = g.unsqueeze(-1) * s.conj().unsqueeze(-2)
    cross = .5 * (cross + cross.mH)
    # With DC removed, k -> -k mod T reverses the frequency indices.
    cross = .5 * (cross + cross.conj().flip((-2, -1)))
    cov = _pool(cross.reshape(h, w, n*n)).reshape(-1, n, n)
    # Chunk the small eigensystems on CPU. Pooled matrices can have
    # repeated/negative eigenvalues and a large signal-to-noise ratio.
    del cross
    out = torch.empty_like(cov)
    for ck, wk in zip(cov.split(1024), out.split(1024)):
        vals, vectors = torch.linalg.eigh(ck.to("cpu", torch.complex128))
        inv = variance / (variance + vals.clamp_min(0))
        wk.copy_((vectors * inv.unsqueeze(-2)) @ vectors.mH)
    return out.reshape(h, w, n, n)


def _penalty(gd, sure, maps, v):
    """Return the harmonic graph action and its Jacobi diagonal, k=1,...,T-1."""
    t = gd.shape[-1]
    k = torch.arange(1, t, device=gd.device, dtype=gd.real.dtype)
    power = _pool((gd-gd.mean(-1, keepdim=True)).abs().square().mean(-1, keepdim=True))
    temporal = v*(t*t-1)/(12*t) * 4*torch.sin(math.pi*k/t).square() / (power+v/t)
    diag = temporal.clone()
    z, u = _tfft(gd)[..., 1:], _tfft(sure)[..., 1:]
    edges = []
    for axis in (0, 1):
        overlap = (maps.conj()*maps.roll(-1, dims=axis+1)).sum(0)
        valid = overlap.abs() >= 1e-8
        link = (overlap / overlap.abs().clamp_min(1e-8))[..., None]
        g = z - link*z.roll(-1, dims=axis)
        s = u - link*u.roll(-1, dims=axis)
        weight = _cross_precision(g, s, v) * valid[..., None, None]
        wd = weight.diagonal(dim1=-2, dim2=-1).real
        diag += wd + wd.roll(1, dims=axis)
        edges.append((link, weight))

    def action(x):
        result = temporal*x
        for axis, (link, weight) in enumerate(edges):
            delta = x - link*x.roll(-1, dims=axis)
            weighted = (weight @ delta.unsqueeze(-1)).squeeze(-1)
            result += weighted - (link.conj()*weighted).roll(1, dims=axis)
        return result / 3

    return action, diag / 3


@torch.no_grad()
def coupled_harmonic(k, mask, maps, gd, sure, harmonic, noise_var, device="cpu"):
    """Fit a strictly convex dynamic quadratic at the fixed Harmonic SENSE mean."""
    y, m, s, g = _inputs(k, mask, maps, gd, device)
    u, base = (torch.as_tensor(x, device=device, dtype=g.dtype) for x in (sure, harmonic))
    if (not math.isfinite(noise_var) or noise_var <= 0 or min(m.shape) < 2
            or u.shape != g.shape or base.shape != g.shape
            or not torch.isfinite(u).all() or not torch.isfinite(base).all()):
        raise ValueError("Invalid second pilot, reference reconstruction or noise variance")
    op = MultiCoilKTOperator(s, m)
    normal = _cartesian_normal(op)
    penalty, diag = _penalty(g, u, s, float(noise_var))
    mean = base.mean(-1, keepdim=True).expand_as(base).contiguous()
    # With a time-varying mask P_dyn A* A mean is generally nonzero.
    rhs = _tfft(op.adjoint(y) - normal(mean))[..., 1:]
    zero = torch.zeros_like(base[..., :1])

    def synthesize(z):
        return _tifft(torch.cat((zero, z), dim=-1))

    def lhs(z):
        return _tfft(normal(synthesize(z)))[..., 1:] + penalty(z)

    data_diag = s.abs().square().sum(0)[..., None]*m.float().mean()
    inv = (diag + data_diag).clamp_min(1e-10).reciprocal()
    z, steps, rel = _pcg(lhs, rhs, _tfft(base)[..., 1:], inv)
    return dict(reconstructed=(mean+synthesize(z)).cpu().numpy(),
                iterations=steps, relative_residual=rel)
