"""Nested slice holdout for a diagnostic choice between two fixed interpolators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scripts.phase437_volume import _relative_errors, check_hidden, read_cine

from inr4d.recon.cine_volume import interpolate_cine

METHODS = ("linear_z_mag", "metamorphosis_magnitude")


def _retained(depth):
    indices = np.arange(depth)
    return (indices % 2 == 0) | (indices == depth - 1)


def choose(observed, z_mm, phases, spacing_xy, *, device="cpu"):
    """One choice per stack. Only measured planes/times enter either prediction."""
    z_mm = np.asarray(z_mm, dtype=float)
    keep = _retained(len(z_mm))
    if not (~keep).any():
        raise ValueError("Need an interior measured plane for the inner holdout")
    training = np.ascontiguousarray(observed[:, :, keep, :])
    scores = {}
    for method in METHODS:
        predicted = interpolate_cine(
            training, z_mm[keep], phases, z_mm[~keep], phases, spacing_xy,
            method=method, steps=(30, 30), device=device, temporal="cubic",
        )["volume"]
        scores[method] = _relative_errors(predicted, observed[:, :, ~keep, :])["nrmse"]
        if scores[method] is None or not np.isfinite(scores[method]):
            raise ValueError("Undefined inner NRMSE")
    return {
        "selected": min(METHODS, key=scores.__getitem__),
        "inner_nrmse": scores,
        "inner_target_count": int((~keep).sum()),
    }


def forecast(cine, spacing, *, device="cpu"):
    """Apply the 4A.3.7 outer sampling pattern before choosing the model."""
    z_keep = _retained(cine.shape[2])
    observed = np.ascontiguousarray(cine[:, :, z_keep, ::2])
    z_mm = np.flatnonzero(z_keep) * float(spacing[2])
    phases = np.arange(0, cine.shape[-1], 2) / cine.shape[-1]
    return choose(observed, z_mm, phases, spacing[:2], device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cine", type=Path)
    parser.add_argument("--assume-mm", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate", action="store_true", help="Also score both outer predictions")
    args = parser.parse_args()
    _, cine, spacing = read_cine(args.cine, assume_mm=args.assume_mm)
    decision = forecast(cine, spacing, device=args.device)
    print(json.dumps(decision, allow_nan=False), flush=True)
    if args.evaluate:
        outer = check_hidden(cine, spacing, temporal="positive_cubic", device=args.device)
        print(json.dumps({"outer": outer}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
