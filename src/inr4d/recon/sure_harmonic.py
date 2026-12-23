"""Experimental Phase 3I. Calibrate one dynamic correction on disjoint ky histories.

Both images in a pair must share a time-independent SENSE gauge. Only predictions
of a held-out line may be scored on that line. No image reference is an input.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .multicoil import MultiCoilKTOperator


FOLDS = 4


def inner_blocks(support):
    """Interleave eligible ky histories, preserving the centre and all ACS lines."""
    m = np.asarray(support)
    if (m.ndim != 3 or m.dtype != np.bool_ or min(m.shape) < 1 or m.shape[-1] < 2
            or not m.any() or not np.all(m == m[:, :1])):
        raise ValueError("Expected a nonempty Cartesian cine mask")
    hits = m[:, 0].sum(-1)
    outer = abs(np.arange(len(hits)) - len(hits)//2) > 6
    rows = np.flatnonzero(outer & (hits >= 2) & (hits < m.shape[-1]))
    if len(rows) < FOLDS:
        return ()
    blocks = []
    for i in range(FOLDS):
        block = np.zeros_like(m)
        selected = rows[i::FOLDS]
        block[selected] = m[selected]
        blocks.append(block)
    return tuple(blocks)


def dynamic_direction(harmonic, sure):
    """P_t(S-H) with P_t = I - 11*/T, never a magnitude or RSS correction."""
    x, y = np.asarray(harmonic), np.asarray(sure)
    if (x.ndim != 3 or x.shape != y.shape or x.shape[-1] < 2
            or not np.iscomplexobj(x) or not np.iscomplexobj(y)):
        raise ValueError("Expected matching complex cine images")
    delta = y - x
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite pilot difference")
    mean = delta.mean(-1, keepdims=True, dtype=np.complex128)
    return (delta - mean).astype(delta.dtype)


def combine(harmonic, sure, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid mixing coefficient")
    delta = dynamic_direction(harmonic, sure)
    return harmonic + np.asarray(alpha, dtype=delta.real.dtype) * delta


def _center(x, acquired):
    """Remove one complex constant per coil, ky and kx on the observed phases."""
    x = np.where(acquired, x, 0).astype(np.complex128)
    mean = x.sum(-1, keepdims=True) / acquired.sum(-1, keepdims=True)
    return np.where(acquired, x - mean, 0)


@torch.no_grad()
def fold_statistics(held_k, held_mask, maps, harmonic, sure, device="cpu"):
    """Return B,D for the centered held-out loss change D a² - 2 B a.

    held_k is whitened with the *fit subset's* transform. No re-estimation
    of maps or whitening from held-out data is permitted here.
    """
    m = np.asarray(held_mask)
    if (m.dtype != np.bool_ or m.shape != np.shape(harmonic) or m.ndim != 3
            or np.shape(held_k) != (len(maps), *m.shape) or not m.any()
            or not np.all(m == m[:, :1])):
        raise ValueError("Invalid held-out measurement support")
    rows = np.flatnonzero(m[:, 0].any(-1))
    acquired = m[rows]
    if np.any(acquired[:, 0].sum(-1) < 2):
        raise ValueError("Each calibration line needs at least two phases")
    delta = dynamic_direction(harmonic, sure)
    op = MultiCoilKTOperator(torch.as_tensor(maps, device=device),
                            torch.as_tensor(m, device=device))
    index = torch.as_tensor(rows, device=device)

    def predict(x):
        k = op.forward(torch.as_tensor(x, device=device))
        return k.index_select(1, index).cpu().numpy()

    residual = _center(held_k[:, rows] - predict(harmonic), acquired)
    direction = _center(predict(delta), acquired)
    values = dict(b=float(np.vdot(direction, residual).real),
                  d=float(np.vdot(direction, direction).real),
                  residual2=float(np.vdot(residual, residual).real))
    if not all(map(math.isfinite, values.values())):
        raise FloatingPointError("Nonfinite calibration statistic")
    return values


def robust_alpha(stats):
    """Minimize maximum normalized loss change after omitting any one fold.

    Each remaining set gives a² - 2 a sum(B)/sum(D). For a>=0 the
    smallest slope determines the maximum. No correction without evidence.
    """
    if len(stats) == 0:
        return 0.0
    if len(stats) != FOLDS:
        raise ValueError("Incomplete calibration")
    if any(not math.isfinite(s["b"]) or not math.isfinite(s["d"]) or s["d"] < 0
           for s in stats):
        raise ValueError("Invalid calibration statistic")
    alpha = 1.0
    for i in range(FOLDS):
        keep = [s for j, s in enumerate(stats) if j != i]
        b = math.fsum(s["b"] for s in keep)
        d = math.fsum(s["d"] for s in keep)
        if d <= 0 or b <= 0:
            return 0.0
        alpha = min(alpha, b/d)
    return alpha
