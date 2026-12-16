"""Experimental dynamic subspace for Phase 3F (FISTA only)."""

import math

import torch

from .stein_gd import llr_gd_denoise_and_div_torch


def contrasts(x):
    """Helmert basis Q for 1-perp. Q^H Q = I keeps white temporal noise white."""
    t = x.shape[-1]
    i = torch.arange(t, device=x.device)[:, None]
    j = torch.arange(1, t, device=x.device)
    q = torch.where(i < j, 1, torch.where(i == j, -j, 0))
    return (q / (j * (j + 1)).to(x.real.dtype).sqrt()).to(x.dtype)


def denoise_template(x, q, **kwargs):
    if q is None:
        return llr_gd_denoise_and_div_torch(x, **kwargs)[0]
    if x.shape[-1] == 1:
        return x
    mean = x.mean(-1, keepdim=True)
    dynamic = llr_gd_denoise_and_div_torch((x - mean) @ q, **kwargs)[0]
    return mean + dynamic @ q.mH


def spectral_scale(x, p, variance):
    # Fixed through registration. The MP edge is a scale heuristic after warping.
    edge2 = variance * (p + math.sqrt(x.shape[-1] - 1)) ** 2
    return (1e-5 * p * p * x.abs().square().mean()).clamp_min(max(1e-8, edge2))


def dynamic_logdet(x, p, tau2):
    """Mean log(1+s²/tau²) over non-DC temporal modes of complete patches."""
    h, w, t = x.shape
    a, b = h // p, w // p
    if not a or not b or t < 2:
        raise ValueError("Spectral registration needs a full patch and at least two frames")
    patches = x[:a*p, :b*p].reshape(a, p, b, p, t).transpose(1, 2).reshape(-1, p*p, t)
    z = patches - patches.mean(-1, keepdim=True)
    # The extra null mode contributes log(1)=0. Cholesky avoids SVD gradients
    # at repeated singular values. Accumulate Gram products in double precision.
    z = z.to(torch.complex128)
    gram = (z.mH @ z) / tau2 + torch.eye(t, device=x.device, dtype=z.dtype)
    chol = torch.linalg.cholesky(gram)
    return 2 * chol.diagonal(dim1=-2, dim2=-1).real.log().sum(-1).mean() / (t - 1)
