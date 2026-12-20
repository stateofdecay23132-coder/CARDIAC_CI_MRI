"""Validate or export a dense 3D+t cine from one local magnitude NIfTI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_laplace

from inr4d.recon.cine_volume import interpolate_cine


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_cine(path, *, assume_mm=False):
    image = nib.load(path)
    if not isinstance(image, nib.Nifti1Image) or len(image.shape) != 4 or min(image.shape) < 2:
        raise ValueError("Expected a 4D NIfTI cine [X,Y,Z,T]")
    if image.get_data_dtype().kind not in "iuf":
        raise ValueError("Expected real-valued magnitude samples")
    space_unit, time_unit = image.header.get_xyzt_units()
    if space_unit != "mm" and not (assume_mm and space_unit == "unknown"):
        raise ValueError("Expected millimetres. For missing units only, verify and use --assume-mm")
    if time_unit not in ("sec", "msec", "usec", "unknown"):
        raise ValueError("Fourth axis must represent cardiac time")
    spacing = np.array(image.header.get_zooms(), dtype=float)
    if not np.isfinite(spacing).all() or spacing.min() <= 0:
        raise ValueError("Expected positive finite voxel spacing")
    axes = image.affine[:3, :3] / spacing[:3]
    if not np.isfinite(image.affine).all() or not np.allclose(
        axes.T @ axes, np.eye(3), atol=2e-3, rtol=0
    ):
        raise ValueError("Expected orthogonal spatial axes consistent with voxel spacing")
    # Solver convention [row, column, slice, phase] with spacing (sx, sy).
    cine = image.get_fdata(dtype=np.float32, caching="unchanged").swapaxes(0, 1)
    if not np.isfinite(cine).all() or cine.min() < 0:
        raise ValueError("Expected finite nonnegative input")
    return image, cine, spacing


def _relative_errors(pred, target):
    """Full FOV, pooled energy ratios over selected planes, never across z or t in LoG."""
    energy = np.zeros(4)
    for k in range(target.shape[2]):
        for i in range(target.shape[3]):
            g = target[:, :, k, i].astype(float)
            e = pred[:, :, k, i] - g
            lg = gaussian_laplace(g, 1.5)
            le = gaussian_laplace(e, 1.5)
            energy += [np.sum(v * v) for v in (e, g, le, lg)]
    a, b, c, d = energy
    return {
        "nrmse": float(np.sqrt(a / b)) if b > 0 else None,
        "hfen": float(np.sqrt(c / d)) if d > 0 else None,
    }


def check_hidden(cine, spacing, *, temporal="positive_cubic", device="cpu", steps=(30, 30)):
    """Leave out odd interior slices and odd phases. The final slice stays observed."""
    depth, frames = cine.shape[2:]
    if min(depth, frames) < 3:
        raise ValueError("Holdout requires at least three slices and three frames")
    iz, it = np.arange(depth), np.arange(frames)
    known_z = (iz % 2 == 0) | (iz == depth - 1)
    known_t = it % 2 == 0
    z, t = iz * float(spacing[2]), it / frames
    observed = np.ascontiguousarray(cine[:, :, known_z, :][..., known_t])
    report = {}
    for method in ("linear_z_mag", "metamorphosis_magnitude"):
        result = interpolate_cine(
            observed, z[known_z], t[known_t], z, t, spacing[:2],
            method=method, temporal=temporal, device=device, steps=steps,
        )
        pred = result.pop("volume")
        if not np.array_equal(pred[:, :, known_z, :][..., known_t], observed):
            raise RuntimeError("Measured samples changed")
        for key, zs, ts in (
            ("hidden_z", ~known_z, known_t),
            ("hidden_t", known_z, ~known_t),
            ("hidden_z_and_t", ~known_z, ~known_t),
        ):
            result[key] = _relative_errors(
                pred[:, :, zs, :][..., ts], cine[:, :, zs, :][..., ts]
            )
        report[method] = result
    return report


def _header_and_data(source, dense, factors):
    """Retain spatial frames, not arbitrary text, patient fields or extensions."""
    fz, ft = factors
    step = np.diag([1, 1, 1 / fz, 1])
    affine = source.affine @ step
    new = nib.Nifti1Image(dense.swapaxes(0, 1), affine)
    q, qc = source.get_qform(coded=True)
    s, sc = source.get_sform(coded=True)
    if qc:
        new.set_qform(q @ step, code=int(qc))
    if sc:
        new.set_sform(s @ step, code=int(sc))
    elif qc:
        new.set_sform(None, code=0)
    # With no original spatial codes the explicit sform keeps the origin
    # unchanged even though the number of planes has changed.
    sx, sy, sz, dt = map(float, source.header.get_zooms())
    _, time_unit = source.header.get_xyzt_units()
    if time_unit == "unknown":
        dt_out = 1 / dense.shape[-1]
    else:
        dt_out = dt / ft
        new.header["toffset"] = source.header["toffset"]
    new.header.set_xyzt_units("mm", time_unit)
    new.header.set_zooms((sx, sy, sz / fz, dt_out))
    new.header["descrip"] = b"Research cine interpolation. See geometry.json for observed samples."
    return new


def export_cine(
    image, cine, spacing, out_dir, *, z_factor=2, time_factor=2,
    method="linear_z_mag", temporal="positive_cubic", device="cpu", steps=(30, 30),
):
    """Export one regular cine grid without extending the slab or duplicating phase 0."""
    for factor in (z_factor, time_factor):
        if not isinstance(factor, int) or factor < 1:
            raise ValueError("Expected positive integer upsampling factors")
    folder = Path(out_dir)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    depth, frames = cine.shape[2:]
    z = np.arange(depth) * float(spacing[2])
    t = np.arange(frames) / frames
    zq = np.arange((depth - 1) * z_factor + 1) / z_factor * float(spacing[2])
    tq = np.arange(frames * time_factor) / time_factor / frames
    result = interpolate_cine(
        cine, z, t, zq, tq, spacing[:2], method=method, temporal=temporal,
        device=device, steps=steps,
    )
    dense = result.pop("volume")
    new = _header_and_data(image, dense, (z_factor, time_factor))
    output = folder / "cine_dense.nii"
    nib.save(new, output)
    check = nib.load(output)
    loaded = np.asanyarray(check.dataobj)
    if not np.array_equal(loaded, dense.swapaxes(0, 1)) or not np.array_equal(
        loaded[:, :, ::z_factor, ::time_factor], cine.swapaxes(0, 1)
    ):
        raise RuntimeError("NIfTI round trip changed image samples")
    if not np.allclose(
        check.affine @ np.diag([1, 1, z_factor, 1]), image.affine, rtol=1e-6, atol=1e-5
    ):
        raise RuntimeError("NIfTI round trip changed physical slice coordinates")
    if not np.allclose(check.header.get_zooms(), new.header.get_zooms()):
        raise RuntimeError("NIfTI round trip changed grid spacing")
    space, time_unit = image.header.get_xyzt_units()
    report = {
        "volume_sha256": file_hash(output),
        "spatial_method": method,
        "temporal_method": temporal,
        "steps": list(steps) if method == "metamorphosis_magnitude" else None,
        "input_shape_xyzt": list(image.shape),
        "shape_xyzt": list(check.shape),
        "measured_stride_zt": [z_factor, time_factor],
        "observed_samples_bitwise_equal_float32": True,
        "spacing_xyzt": list(map(float, check.header.get_zooms())),
        "assumed_mm": space == "unknown",
        "time_unit": "cycle_fraction" if time_unit == "unknown" else time_unit,
        "phase_at_frame_j": "j / number_of_output_frames",
        **result,
    }
    # A missing report means the export did not finish validation.
    (folder / "geometry.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cine", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Evaluate joint holdout, no files saved")
    mode.add_argument("--out", type=Path, help="New private output directory for full interpolation")
    parser.add_argument("--assume-mm", action="store_true", help="Missing spatial units mean mm")
    parser.add_argument("--z-factor", type=int, default=2)
    parser.add_argument("--time-factor", type=int, default=2)
    parser.add_argument("--method", choices=("linear_z_mag", "metamorphosis_magnitude"),
                        default="linear_z_mag", help="For export only. --check evaluates both.")
    parser.add_argument("--temporal", choices=("positive_cubic", "cubic"), default="positive_cubic")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    image, cine, spacing = read_cine(args.cine, assume_mm=args.assume_mm)
    if args.check:
        report = {
            "temporal_method": args.temporal,
            "shape_xyzt": list(image.shape),
            "assumed_mm": image.header.get_xyzt_units()[0] == "unknown",
            "holdout": check_hidden(cine, spacing, temporal=args.temporal, device=args.device),
        }
    else:
        report = export_cine(
            image, cine, spacing, args.out,
            z_factor=args.z_factor, time_factor=args.time_factor, device=args.device,
            method=args.method, temporal=args.temporal,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
