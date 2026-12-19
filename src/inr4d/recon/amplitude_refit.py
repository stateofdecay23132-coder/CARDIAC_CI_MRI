"""Experimental, phase-preserving refit of periodic complex SENSE dynamics.

The inputs are the SAME acquired subset, calibration, FISTA pilot and frozen
harmonic reconstruction. Never feed a full-data reference or withheld samples.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import harmonic_sense as frozen
from .harmonic_grid import synthesis_matrix
from .multicoil import MultiCoilKTOperator


def _cycle_weights(tau):
    gaps = np.diff(np.r_[tau, tau[0] + 1])
    return (gaps + np.roll(gaps, 1)) / 2


def _direction(x, weights):
    """One real coefficient per pixel, with a nonnegative envelope."""
    r = x.abs()
    # Subtract the common floor before taking the mean. This keeps the
    # centring accurate when a nearly static curve hits a large upper bound.
    low = r.amin(-1, keepdim=True)
    span = r - low
    mean_span = (span * weights).sum(-1, keepdim=True)
    delta = span - mean_span
    # At a zero there is no defined phase. Static curves need no correction.
    active = (low > 0) & (mean_span > 0)
    phase = x / torch.where(r > 0, r, 1)
    direction = torch.where(active, phase * delta, 0)
    cap = torch.where(active, low / torch.where(active, mean_span, 1), 0)
    return direction, cap, delta


@torch.no_grad()
def refit_amplitude(k, mask, smaps, pilot, noise_var, baseline, *, tau_obs, device="cpu"):
    """Minimise a regularised residual along each pixel's magnitude fluctuation.

    Fit a real image a. U a is the sample-domain change; V a is its harmonic
    representation. The objective is
        ||A(x + U a) - y||² + <V a, Q V a> + noise_var ||a||².
    Q is frozen at the SAME pilot as the baseline. The last term corresponds
    to unit precision on the dimensionless fractional change in contrast.
    A clipped PCG direction and exact segment minimisation yield a feasible
    descent step, not a claim of solving the box-constrained problem exactly.
    """
    if not math.isfinite(noise_var) or noise_var <= 0:
        raise ValueError("Expected positive finite thermal variance")
    var = float(noise_var)
    y, m, s, x0 = frozen._inputs(k, mask, smaps, pilot, device)
    x = torch.as_tensor(baseline, device=x0.device, dtype=x0.dtype)
    if x.shape != x0.shape or not torch.isfinite(x).all():
        raise ValueError("Invalid harmonic baseline")
    tau = np.asarray(tau_obs)
    E = synthesis_matrix(tau, x.shape[-1])
    weights = torch.as_tensor(
        _cycle_weights(tau.astype(float)), dtype=x.real.dtype, device=x.device
    )
    u, cap, delta = _direction(x, weights)

    if E is None:
        v = frozen._tfft(u)
        virtual = x0
    else:
        # U is in the sample domain. Q acts on coefficients, so use E^{-1}
        # only for the change of coordinates. The data term stays in samples.
        inv = torch.as_tensor(np.linalg.inv(E).T.copy(), dtype=x.dtype, device=x.device)
        v = u @ inv
        virtual = frozen._tifft(x0 @ inv)
    diag, edges = frozen._precision(virtual, s, var)
    op = MultiCoilKTOperator(s, m)
    normal = frozen._cartesian_normal(op)

    def adj(vec, image):
        # Coefficients are REAL even when phase and sensitivity are complex.
        return (vec.conj() * image).real.sum(-1, keepdim=True)

    def hessian(a):
        return adj(u, normal(u * a)) + adj(v, frozen._graph(v * a, diag, edges)) + var * a

    rhs = adj(u, op.adjoint(y) - normal(x))
    density = m.float().mean((0, 1))
    scale = s.abs().square().sum(0)[..., None]
    jacobi = scale * adj(u, u * density) + adj(v, v * diag) + var
    unconstrained, steps, residual = frozen._pcg(
        hessian, rhs, torch.zeros_like(rhs), jacobi.reciprocal()
    )
    # -1 <= a <= min(r)/(mean(r)-min(r)) preserves temporal order and phase.
    bounded = torch.minimum(unconstrained.clamp_min(-1), cap)
    slope = frozen._dot(rhs, bounded)
    curvature = frozen._dot(bounded, hessian(bounded))
    if not torch.isfinite(slope) or not torch.isfinite(curvature) or curvature < 0:
        raise FloatingPointError("Invalid refit line search")
    step = float((slope / curvature).clamp(0, 1)) if curvature > 0 else 0.0
    change = step * bounded
    # Evaluate on the original complex ray also at the upper bound, where
    # subtractive rounding in x + u * change could flip the sign at a minimum.
    mag = x.abs()
    factor = 1 + change * delta / torch.where(mag > 0, mag, 1)
    result = x * factor.clamp_min(0)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite amplitude refit")
    return {
        "reconstructed": result.cpu().numpy(),
        "iterations": steps,
        "unconstrained_relative_residual": residual,
        "bound_fraction": float((unconstrained != bounded).float().mean()),
        "step": step,
        "objective_reduction": float(step * (2 * slope - step * curvature)),
    }
