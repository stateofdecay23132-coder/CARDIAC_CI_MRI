"""One local fully sampled OCMR scan, no models and no downloads.

The held-out lines use a completely new calibration, pilot and reconstruction.
Neither validation nor full-data signal scores select settings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scripts import run_phase3h as phase3h

from inr4d.recon.amplitude_refit import refit_amplitude


def _solve(sl, mask, device):
    k, w, s, var = phase3h.measure(sl.kspace, sl.noise_samples, mask, device)
    xs, _ = phase3h.solve(k, mask, s, var, device)
    baseline = xs["harmonic"]
    tau = np.arange(mask.shape[-1]) / mask.shape[-1]
    details = refit_amplitude(k, mask, s, xs["fista"], var, baseline, tau_obs=tau, device=device)
    return s, w, {"physical": baseline, "refit": details.pop("reconstructed")}, details


def evaluate(sl, device):
    mask, eff = phase3h.make_vista_kt_mask(*sl.kspace.shape[1:], accel=8, pe_axis=0)
    train, val = phase3h.val_split(mask)
    s, w, recon, val_details = _solve(sl, train, device)
    target = phase3h.whiten_with(w, np.where(val[None], sl.kspace, 0))
    if not np.linalg.norm(target):
        raise ValueError("Empty validation target")
    val_scores = {
        name: phase3h._compute_dc_residual(x, target, val, s, device) for name, x in recon.items()
    }
    del target, recon
    s, w, recon, details = _solve(sl, mask, device)
    _, proj, sense, roi = phase3h.reference(phase3h.whiten_with(w, sl.kspace), s, device)
    return {
        "effective_R": eff,
        "mask_sha256": phase3h.digest(mask),
        "validation_sha256": phase3h.digest(val),
        "validation_refit": val_details,
        "refit": details,
        "scores": {
            key: {**phase3h.signal_scores(x, sense, proj, roi), "val_k_res": val_scores[key]}
            for key, x in recon.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.file.name.startswith("fs_"):
        parser.error("Requires fully sampled periodic OCMR fs_*")
    result = evaluate(phase3h.load_ocmr_h5(str(args.file)), torch.device(args.device))
    print(json.dumps(result, allow_nan=False, indent=2))
