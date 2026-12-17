"""Phase 3H. Complex SENSE refinement and a separate prediction of scanner RSS.

All arrays use [C, Ky, Kx, T] or [H, W, T]. The solver is for periodic cine.
The pilot, sensitivities and whitening must use the SAME acquired subset.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from .multicoil import MultiCoilKTOperator, fft2c_torch, ifft2c_torch


PCG_STEPS = 28
POOL_SIGMA_PX = 1.25


def _tfft(x):
    return torch.fft.fft(x, dim=-1, norm="ortho")


def _tifft(z):
    return torch.fft.ifft(z, dim=-1, norm="ortho")


def _pool(power):
    # Same small deterministic filter on CPU and GPU. No mixing of harmonics.
    y = gaussian_filter(power.detach().cpu().numpy(), (POOL_SIGMA_PX, POOL_SIGMA_PX, 0),
                        mode="wrap")
    return torch.as_tensor(y, device=power.device)


def _precision(pilot, smaps, variance):
    """Freeze a positive semidefinite graph precision in cardiac harmonics."""
    t = pilot.shape[-1]
    z = _tfft(pilot)
    k = torch.arange(t, device=z.device)
    lap = 4 * torch.sin(math.pi * k.to(z.real.dtype) / t).square()
    power = _pool((pilot - pilot.mean(-1, keepdim=True)).abs().square().mean(-1, keepdim=True))
    # tr(L_cycle^+) / T = (T^2 - 1)/(12 T). The constant harmonic is free.
    diagonal = variance * (t*t - 1) / (12*t) * lap / (power + variance/t)
    edges = []
    for axis in (0, 1):
        overlap = (smaps.conj() * smaps.roll(-1, dims=axis+1)).sum(0)
        transport = (overlap / overlap.abs().clamp_min(1e-8))[..., None]
        delta = z - transport * z.roll(-1, dims=axis)
        e = delta.abs().square()
        # Pool opposite frequencies for the power estimate only. No assumption
        # of Hermitian symmetry on the complex cine or measured k-space.
        local = _pool(0.5 * (e + e.index_select(-1, (-k) % t)))
        weight = variance / (variance + local)
        weight = weight * (overlap.abs() >= 1e-8)[..., None]
        diagonal = diagonal + weight + weight.roll(1, dims=axis)
        edges.append(weight * transport)
    # Average the two spatial penalties and, for non-DC modes, the temporal one.
    n_terms = 2 + (k != 0).to(z.real.dtype)
    return diagonal / n_terms, [edge / n_terms for edge in edges]


def _graph(z, diagonal, edges):
    out = diagonal * z
    for axis, link in enumerate(edges):
        out = out - link * z.roll(-1, dims=axis) - (link.conj() * z).roll(1, dims=axis)
    return out


def _cartesian_normal(op):
    """Exact A* A. Full readouts decouple columns after inverse readout FFT."""
    h, w, t = op.mask.shape
    memory = h*h*w*t*op.smaps.element_size()
    if memory > 2**30 or not torch.equal(op.mask, op.mask[:, :1].expand_as(op.mask)):
        return op.normal
    eye = torch.eye(h, dtype=op.smaps.dtype, device=op.smaps.device)
    f = torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(eye, dim=0),
                                       dim=0, norm="ortho"), dim=0)
    projection = f.mH @ (op.mask[:, 0, :].T[..., None] * f)
    s = op.smaps.permute(2, 1, 0).contiguous()
    gram = (s.conj() @ s.transpose(1, 2))[:, None] * projection[None]

    def normal(x):
        v = x.permute(1, 2, 0).contiguous()
        return (gram @ v[..., None])[..., 0].permute(2, 0, 1)
    return normal


def _dot(x, y):
    return torch.vdot(x.reshape(-1), y.reshape(-1)).real


def _pcg(matvec, b, initial, inv_diag):
    x = initial.clone()
    r = b - matvec(x)
    d = inv_diag * r
    energy = _dot(r, d)
    stop = energy * 1e-12
    it = 0
    for _ in range(PCG_STEPS):
        if energy <= stop:
            break
        q = matvec(d)
        curvature = _dot(d, q)
        if not torch.isfinite(curvature) or curvature <= 0:
            raise FloatingPointError("Invalid curvature in harmonic SENSE")
        alpha = energy / curvature
        x = x + alpha * d
        r = r - alpha * q
        z = inv_diag * r
        new = _dot(r, z)
        d = z + (new / energy) * d
        energy = new
        it += 1
    residual = torch.linalg.vector_norm(b - matvec(x)) / torch.linalg.vector_norm(b).clamp_min(1e-12)
    if not torch.isfinite(residual):
        raise FloatingPointError("Nonfinite harmonic SENSE solution")
    return x, it, float(residual)


def _inputs(k, mask, smaps, image, device):
    m = torch.as_tensor(mask, dtype=torch.bool, device=device)
    s = torch.as_tensor(smaps, dtype=torch.complex64, device=device)
    x = torch.as_tensor(image, dtype=torch.complex64, device=device)
    y = torch.as_tensor(k, dtype=torch.complex64, device=device)
    if (m.ndim != 3 or x.shape != m.shape or y.shape != (s.shape[0], *m.shape)
            or s.shape != y.shape[:-1] or not m.any()):
        raise ValueError("Incompatible or empty multicoil input")
    y = torch.where(m[None], y, 0)
    if not all(torch.isfinite(v).all() for v in (s, x, y)):
        raise ValueError("Nonfinite input")
    return y, m, s, x


@torch.no_grad()
def harmonic_sense(k, mask, smaps, pilot, noise_var, device="cpu"):
    """Solve a single scan-adaptive quadratic, retaining a complex image."""
    y, m, s, x0 = _inputs(k, mask, smaps, pilot, device)
    if not math.isfinite(noise_var) or noise_var <= 0 or m.shape[-1] < 2:
        raise ValueError("Expected a positive thermal variance and at least two phases")
    op = MultiCoilKTOperator(s, m)
    normal = _cartesian_normal(op)
    diag, edges = _precision(x0, s, float(noise_var))
    density = m.float().mean()
    data_diag = s.abs().square().sum(0)[..., None] * density

    def lhs(z):
        return _tfft(normal(_tifft(z))) + _graph(z, diag, edges)

    z, n, rel = _pcg(lhs, _tfft(op.adjoint(y)), _tfft(x0),
                     (diag + data_diag).clamp_min(1e-10).reciprocal())
    return dict(reconstructed=_tifft(z).cpu().numpy(), iterations=n, relative_residual=rel)


@lru_cache(maxsize=1)
def _quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(32)
    return tuple(zip(((nodes + 1)/2).tolist(), (weights/2).tolist()))


def mean_rss(power, variance, coils):
    """E ||mu + e||, e ~ CN(0, variance I), power = ||mu||^2.

    Use the Laplace transform of the squared norm. After rescaling by its
    mean and substituting t = (u/(1-u))^2, only a bounded integral remains.
    This is a plug-in prediction of noisy RSS, never a new complex signal.
    """
    if coils < 1 or (variance < 0).any() or (power < 0).any():
        raise ValueError("Invalid coil count or energy")
    scale2 = power + coils * variance
    inv = scale2.clamp_min(torch.finfo(power.dtype).tiny).reciprocal()
    a, b = power * inv, variance * inv
    total = torch.zeros_like(power)
    for u, weight in _quadrature():
        t = (u/(1-u))**2
        log_laplace = -coils * torch.log1p(b*t) - a*t/(1+b*t)
        total = total - (weight/(u*u)) * torch.expm1(log_laplace)
    return torch.where(variance == 0, power.sqrt(), total * (scale2 / math.pi).sqrt())


@torch.no_grad()
def coil_prediction(k, mask, smaps, image, noise_var, device="cpu"):
    """Preserve every observed sample and predict only the missing k-space.

    Return both the direct RSS of this completion and the expected magnitude
    if missing samples carry independent thermal noise. No random noise added.
    """
    y, m, s, x = _inputs(k, mask, smaps, image, device)
    if not math.isfinite(noise_var) or noise_var < 0:
        raise ValueError("Expected nonnegative thermal variance")
    pred = fft2c_torch(s[..., None] * x)
    fit = torch.linalg.vector_norm(torch.where(m[None], pred, 0) - y)
    fit = fit / torch.linalg.vector_norm(y).clamp_min(1e-12)
    completed = ifft2c_torch(torch.where(m[None], y, pred))
    power = completed.abs().square().sum(0)
    uncertainty = (~m).float().mean(dim=(0, 1)) * float(noise_var)
    return dict(dc_rss=power.sqrt().cpu().numpy(),
                expected_rss=mean_rss(power, uncertainty, len(s)).cpu().numpy(),
                train_residual=float(fit))
