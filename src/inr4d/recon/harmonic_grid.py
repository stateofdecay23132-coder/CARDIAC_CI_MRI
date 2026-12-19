"""Periodic SENSE on actual observed phases. The Phase 3H solver stays frozen."""

from __future__ import annotations

import math

import numpy as np
import torch

from . import harmonic_sense as frozen
from .multicoil import MultiCoilKTOperator


def synthesis_matrix(tau_obs, n: int) -> np.ndarray | None:
    """Return E[j,k] for x=Ez, or None for a uniform periodic grid.

    Use the complex FFT frequency convention (including negative Nyquist).
    A common time shift on a uniform grid only rephases each harmonic; it
    cancels in the quadratic and in the requested samples.
    """
    tau = np.asarray(tau_obs)
    if tau.shape != (n,) or n < 2 or tau.dtype.kind not in "iuf":
        raise ValueError("Expected one real phase per observed frame (at least two)")
    tau = tau.astype(np.float64)
    if not np.isfinite(tau).all() or tau[0] < 0 or tau[-1] >= 1 or np.any(np.diff(tau) <= 0):
        raise ValueError("Observed phases must increase strictly in [0, 1)")
    gaps = np.diff(np.r_[tau, tau[0] + 1])
    if np.allclose(gaps, 1 / n, rtol=0, atol=1e-12):
        return None
    k = np.rint(np.fft.fftfreq(n) * n)
    E = np.exp(2j * np.pi * np.outer(tau, k)) / np.sqrt(n)
    # Reject grids where normal equations would lose single precision.
    if np.linalg.cond(E) ** 2 * np.finfo(np.float32).eps >= 1:
        raise ValueError("Ill-conditioned harmonic grid for complex64")
    return E


@torch.no_grad()
def harmonic_sense_at_phases(k, mask, smaps, pilot, noise_var, *, tau_obs, device="cpu"):
    """Minimise ||A E z - y||² + z* Q z, returning samples at tau_obs.

    E is nonunitary in general. Only the pilot uses E^{-1}. Both right-hand
    side and normal operator use the adjoint E*. The prior is still defined
    on the uniform virtual cycle with the same number of harmonics. No
    interpolation of measurements or of the k-space mask is involved.
    """
    E = synthesis_matrix(tau_obs, np.shape(mask)[-1])
    if E is None:
        return frozen.harmonic_sense(k, mask, smaps, pilot, noise_var, device=device)
    if not math.isfinite(noise_var) or noise_var <= 0:
        raise ValueError("Expected a positive thermal variance")
    y, m, s, x0 = frozen._inputs(k, mask, smaps, pilot, device)
    op = MultiCoilKTOperator(s, m)
    normal = frozen._cartesian_normal(op)
    # Arrays store samples along the last axis, hence right multiplication by E.T.
    synthesis = torch.as_tensor(E.T.copy(), dtype=x0.dtype, device=x0.device)
    analysis = torch.as_tensor(np.linalg.inv(E).T.copy(), dtype=x0.dtype, device=x0.device)
    z0 = x0 @ analysis
    diag, edges = frozen._precision(frozen._tifft(z0), s, float(noise_var))
    # Each entry of E has squared magnitude 1/n even on irregular grids.
    data_diag = s.abs().square().sum(0)[..., None] * m.float().mean()

    def lhs(z):
        return normal(z @ synthesis) @ synthesis.mH + frozen._graph(z, diag, edges)

    z, steps, residual = frozen._pcg(
        lhs,
        op.adjoint(y) @ synthesis.mH,
        z0,
        (diag + data_diag).clamp_min(1e-10).reciprocal(),
    )
    return {
        "reconstructed": (z @ synthesis).cpu().numpy(),
        "iterations": steps,
        "relative_residual": residual,
    }
