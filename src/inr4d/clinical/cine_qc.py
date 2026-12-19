"""Prediction-only checks on the ACDC label convention. No masking of scores."""

from __future__ import annotations

import numpy as np

STRUCTURES = ("rv", "myo", "lv")


def slice_counts(pred: np.ndarray) -> np.ndarray:
    """Raw voxel counts [z, time, class], last axis RV / myocardium / LV."""
    a = np.asarray(pred)
    if a.ndim != 4 or min(a.shape) == 0 or a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 3:
        raise ValueError("Expected a nonempty integer [H,W,Z,T] label map in 0..3")
    return np.stack([np.count_nonzero(a == i, axis=(0, 1)) for i in (1, 2, 3)], axis=-1).astype(
        np.int32
    )


def profile_qc(counts, spacing_yxz, z_hidden=()):
    """Report full-cycle failures and spatial consistency, without expert timing.

    Slice support can legitimately vary. Excess outside the range of the two
    nearest observed sections is a diagnostic in mL, never a clamp or a label.
    """
    n = np.asarray(counts)
    sp = np.asarray(spacing_yxz, dtype=float)
    if (
        n.ndim != 3
        or n.shape[-1] != 3
        or min(n.shape) == 0
        or n.dtype.kind not in "iu"
        or n.min() < 0
        or sp.shape != (3,)
        or not np.isfinite(sp).all()
        or np.any(sp <= 0)
    ):
        raise ValueError("Expected nonnegative [Z,T,3] counts and positive [dy,dx,dz]")
    hidden = np.asarray(z_hidden)
    if hidden.ndim != 1 or (
        hidden.size
        and (
            hidden.dtype.kind not in "iu"
            or np.any(hidden[1:] <= hidden[:-1])
            or hidden[0] <= 0
            or hidden[-1] >= n.shape[0] - 1
        )
    ):
        raise ValueError("Hidden indices must be increasing and strictly inside the stack")
    hidden = hidden.astype(int)
    observed = np.setdiff1d(np.arange(len(n)), hidden)
    right = np.searchsorted(observed, hidden)
    ml = n * (sp.prod() / 1000.0)
    left_ml, right_ml = ml[observed[right - 1]], ml[observed[right]]
    lower, upper = np.minimum(left_ml, right_ml), np.maximum(left_ml, right_ml)
    outside = np.maximum(lower - ml[hidden], 0) + np.maximum(ml[hidden] - upper, 0)
    present = n > 0
    internal = (
        ~present
        & np.maximum.accumulate(present, axis=0)
        & np.maximum.accumulate(present[::-1], axis=0)[::-1]
    )
    totals = n.sum(axis=0)
    lv, rv = totals[:, 2], totals[:, 0]
    ed, es = int(lv.argmax()), int(lv.argmin())
    findings = {}
    for j, name in enumerate(STRUCTURES):
        findings[name] = {
            "empty_frames": np.flatnonzero(totals[:, j] == 0).tolist(),
            "gap_zt": np.argwhere(internal[..., j]).tolist(),
            "max_hidden_excess_ml": float(outside[..., j].sum(axis=0).max()),
        }
    no_excursion = ed == es
    rv_nonpositive = not no_excursion and bool(rv[ed] <= rv[es])
    return {
        **findings,
        "lv_flat": no_excursion,
        "rv_nonpositive_sv_at_lv_frames": rv_nonpositive,
        "review": bool(np.any(totals == 0) or no_excursion or rv_nonpositive),
        "has_internal_gap": bool(internal.any()),
    }
