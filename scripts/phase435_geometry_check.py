"""Paired two-phase spatial test from local M&Ms-2 files, no CNN or downloads.

Run as python -m scripts.phase435_geometry_check /path/to/NNN_SA_ED.nii
with the matching SA_ES, SA_ED_gt and SA_ES_gt NIfTIs beside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from scripts import run_phase4a_4a3 as runner

from inr4d.data.mnms import remap_mnms_to_acdc
from inr4d.recon import metamorphosis4d as meta
from inr4d.recon.cell_geometry import min_cell_jacobian, summarize_cells


def _predict(observed, z_obs, z_hidden, spacing):
    """Re-use a single fit per interval for both policies and every query."""
    stack = torch.as_tensor(observed, dtype=torch.float32)
    pairs, diagnostics = {}, []
    # Only the evaluator can intersect this map of counts with a heart ROI.
    failures = np.zeros((stack.shape[0] - 1, stack.shape[1] - 1), dtype=np.int64)
    center_count = 0
    outputs = {"audit": [], "repair": []}
    for q in z_hidden:
        j = int(np.searchsorted(z_obs, q))
        if j == 0 or j == len(z_obs) or z_obs[j] == q:
            raise ValueError("Only interior hidden slices are supported")
        dz = int(z_obs[j] - z_obs[j - 1])
        alpha = float((q - z_obs[j - 1]) / dz)
        left, right = stack[:, :, j - 1], stack[:, :, j]
        if j not in pairs:
            pairs[j] = meta.fit_pair_metamorphosis(
                left, right, spacing[:2], dz * spacing[2], steps=(30, 30), device="cpu"
            )
        with torch.no_grad():
            for t in (-alpha, 1 - alpha):
                u = meta.integrate_svf_mm(pairs[j]["v_mm"], t, spacing[:2])
                center_count += int((meta.jacobian_det_mm(u, spacing[:2]) <= 0).sum())
                failures += (min_cell_jacobian(u, spacing[:2]) <= 0).numpy()
        for policy, images in outputs.items():
            info = {}
            with torch.no_grad():
                result = meta._synthesize_pair_at_alpha(
                    pairs[j], left, right, alpha, cell_policy=policy, diagnostics=info
                )
            if policy == "repair":
                diagnostics.append(info)
            images.append(result.numpy())
    geometry = summarize_cells(diagnostics)
    if int(failures.sum()) != geometry["query_nonpositive_before"]:
        raise RuntimeError("Mismatch between raw and synthesis cell counts")
    geometry["query_center_nonpositive_nodes"] = center_count
    geometry["fit_midpoint_min_center_det"] = min(
        p["diagnostics"]["min_det_j"] for p in pairs.values()
    )
    return {k: np.stack(v, axis=2) for k, v in outputs.items()}, geometry, failures


def compare(vol, spacing, labels):
    """Expert labels define only the evaluation ROI and the LV boundary."""
    output = {}
    if vol.shape != labels.shape or vol.ndim != 4 or vol.shape[-1] != 2:
        raise ValueError("Expected matching [H,W,Z,2] ED/ES volumes")
    for key, split in [
        ("spatial_only", runner._spatial_split),
        ("leave_2of3_slices", runner._spatial_split_2of3),
    ]:
        obs, hidden = split(vol.shape[2])
        # A file-backed NIfTI and an in-memory volume can have different strides.
        # Keep the reduction order during fitting identical in both cases.
        x = np.ascontiguousarray(np.abs(vol[:, :, obs, :]), dtype=np.float32)
        predictions, geometry, failures = _predict(x, obs, hidden, spacing)
        target = np.abs(vol[:, :, hidden, :])
        roi = runner._eval_roi(vol, labels[..., 0], labels[..., 1])
        y0, y1, x0, x1 = roi
        geometry["query_nonpositive_before_roi"] = int(failures[y0:y1, x0:x1].sum())
        lv = labels[:, :, hidden, :] == 3
        kernel = np.ones((3, 3, 1, 1), bool)
        band = ndimage.binary_dilation(lv, kernel) ^ ndimage.binary_erosion(lv, kernel)
        denom = np.linalg.norm(target[band].astype(float))
        metrics = {}
        for name, y in predictions.items():
            metric = runner._metrics_dict(y, target, roi)
            metric["lv_band_nrmse"] = (
                float(np.linalg.norm(y[band].astype(float) - target[band]) / denom)
                if denom
                else None
            )
            metrics[name] = metric
        output[key] = {
            "geometry": geometry,
            "identical": np.array_equal(predictions["audit"], predictions["repair"]),
            "metrics": metrics,
        }
    return output


def check_case(path: Path):
    tag = "_SA_ED.nii"
    if not path.name.endswith((tag, tag + ".gz")):
        raise ValueError("Supply an M&Ms-2 *_SA_ED.nii or .nii.gz file")
    stem, suffix = path.name.rsplit(tag, 1)
    images = [
        nib.load(path.with_name(f"{stem}_SA_{key}.nii{suffix}"))
        for key in ("ED", "ES", "ED_gt", "ES_gt")
    ]
    first = images[0]
    if len(first.shape) != 3 or any(
        img.shape != first.shape or not np.allclose(img.affine, first.affine, atol=0.01, rtol=0)
        for img in images
    ):
        raise ValueError("Mismatched image and label geometry")
    spacing = tuple(map(float, first.header.get_zooms()[:3]))
    axes = first.affine[:3, :3] / np.asarray(spacing)
    if not np.allclose(axes.T @ axes, np.eye(3), atol=0.002):
        raise ValueError("Expected orthogonal spatial axes")
    cine = np.stack([im.get_fdata(dtype=np.float32) for im in images[:2]], -1)
    lab = np.stack([remap_mnms_to_acdc(np.asanyarray(im.dataobj)) for im in images[2:]], -1)
    return compare(cine.transpose(1, 0, 2, 3), spacing, lab.transpose(1, 0, 2, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ed", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_case(args.ed), indent=2, allow_nan=False))
