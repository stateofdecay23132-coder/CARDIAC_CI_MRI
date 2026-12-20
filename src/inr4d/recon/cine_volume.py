"""Magnitude cine interpolation on a fixed set of measured slices and phases."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .metamorphosis4d import synthesize_volume_4d
from .phase4a_temporal import _periodic_coordinates, synthesize_cubic_periodic


def positive_periodic_cubic(samples, phases, query_phases):
    """Periodic C1 cubic with nonnegative Bézier controls on every interval.

    Project each shared knot slope onto its feasible interval. No clipping of
    image samples or evaluated outputs. Positive overshoot remains possible.
    """
    y = np.asarray(samples)
    if np.iscomplexobj(y) or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("The positive spline requires nonnegative real magnitude knots")
    t, q = _periodic_coordinates(y, phases, query_phases)
    knots = np.r_[t, t[0] + 1.0]
    right = np.diff(knots)
    left = np.roll(right, 1)
    spline = CubicSpline(
        knots, np.concatenate((y, y[..., :1]), axis=-1), axis=-1, bc_type="periodic"
    )
    derivative = spline(t, 1) / 3
    lower, upper = -y.astype(float) / right, y / left
    slope = np.clip(derivative, lower, upper)
    # Write saturated controls as exact zeros, avoiding floating point cancellation.
    outgoing = np.where(derivative <= lower, 0.0, y + slope * right)
    incoming = np.where(derivative >= upper, 0.0, y - slope * left)
    i = np.minimum(np.searchsorted(knots, q, side="right") - 1, t.size - 1)
    j = (i + 1) % t.size
    u = (q - t[i]) / right[i]
    v = 1 - u
    return (
        y[..., i] * v**3 + 3 * outgoing[..., i] * v**2 * u
        + 3 * incoming[..., j] * v * u**2 + y[..., j] * u**3
    ).astype(np.float32)


def interpolate_cine(
    observed_yxzt,
    z_mm,
    phases,
    query_z_mm,
    query_phases,
    spacing_xy_mm,
    *,
    method="linear_z_mag",
    temporal="positive_cubic",
    device="cpu",
    steps=(30, 30),
):
    """Interpolate z at measured phases, then evaluate the periodic time spline.

    A fixed set of observations determines each fitted deformation independently
    of the requested temporal resolution. Do not include withheld samples in the
    input array. No segmentations, normalization statistics or masks are used.
    """
    x = np.asarray(observed_yxzt)
    z = np.asarray(z_mm, dtype=float)
    t = np.asarray(phases, dtype=float)
    zq = np.asarray(query_z_mm, dtype=float)
    tq = np.asarray(query_phases, dtype=float)
    if x.ndim != 4 or x.shape[2:] != (z.size, t.size) or min(x.shape) < 2:
        raise ValueError("Expected [Y,X,Z,T] matching at least two slices and two phases")
    if np.iscomplexobj(x) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Expected a finite nonnegative magnitude cine")
    if any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in (z, t, zq, tq)):
        raise ValueError("Expected nonempty finite coordinate vectors")
    if np.any(np.diff(z) <= 0) or zq.min() < z[0] or zq.max() > z[-1]:
        raise ValueError("Require increasing z and queries within the observed slab")
    if np.any(np.diff(t) <= 0) or t[0] < 0 or t[-1] >= 1:
        raise ValueError("Phases must be strictly increasing in [0,1)")
    if method not in ("linear_z_mag", "metamorphosis_magnitude"):
        raise ValueError("Expected linear_z_mag or metamorphosis_magnitude")
    if temporal not in ("positive_cubic", "cubic"):
        raise ValueError("Expected positive_cubic or cubic")
    sx, sy = map(float, spacing_xy_mm)
    if min(sx, sy) <= 0 or not np.isfinite([sx, sy]).all():
        raise ValueError("Invalid spatial spacing")
    result = synthesize_volume_4d(
        x, z, zq, (sx, sy), method=method, device=device, steps=steps, cell_policy="repair"
    )
    spatial = result.pop("synthesized")
    if temporal == "positive_cubic" and np.any(spatial < 0):
        raise ValueError("Negative spatial knots. Use linear_z_mag or inspect with cubic.")
    if np.array_equal(t, tq):
        dense = spatial
    else:
        # Bound spline work space to one plane and copy all exact knots directly.
        dense = np.empty((*spatial.shape[:3], tq.size), dtype=np.float32)
        tq = tq % 1.0
        idx = np.minimum(np.searchsorted(t, tq), t.size - 1)
        known = t[idx] == tq
        for k in range(zq.size):
            plane = spatial[:, :, k, :]
            out = dense[:, :, k, :]
            out[..., known] = plane[..., idx[known]]
            if not known.all() and temporal == "positive_cubic":
                out[..., ~known] = positive_periodic_cubic(plane, t, tq[~known])
            elif not known.all():
                out[..., ~known] = synthesize_cubic_periodic(plane, t, tq[~known]).real
    if not np.isfinite(dense).all():
        raise FloatingPointError("Nonfinite interpolated intensity")
    # Retain any overshoot of the ordinary spline for an honest comparison.
    return {
        "volume": dense,
        "geometry": result.get("query_geometry", {}),
        "negative_voxels": int(np.count_nonzero(dense < 0)),
    }
