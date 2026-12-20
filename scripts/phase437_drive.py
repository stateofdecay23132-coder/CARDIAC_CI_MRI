"""One private cached M&Ms-2 cine, no downloads, GPU, weights or segmentation."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scripts.phase437_volume import export_cine, file_hash, read_cine

FILES = Path(__file__).resolve().parents[1] / "configs/phase431_files.json"


def cached_series(project, index, revision):
    """Use a stable zero-based index into the frozen manifest, smallest cine first."""
    rows = json.loads(FILES.read_text(encoding="utf-8"))
    cines = sorted((size, path) for path, size in rows.items() if path.endswith("_SA_CINE.nii"))
    if not 0 <= index < len(cines):
        raise ValueError(f"Choose a series from 0 to {len(cines) - 1}")
    size, name = cines[index]
    project = Path(project)
    source = project / "phase431" / "inputs" / "mnms" / name
    if not source.is_file() or source.stat().st_size != size:
        raise ValueError("Missing or incomplete selected cine in phase431/inputs/mnms")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Expected a pinned git revision")
    prefix = f"{revision[:12]}_{file_hash(source)[:16]}"
    dest = project / "phase437" / prefix
    # Leave incomplete or corrupted exports untouched. Reuse a verified retry.
    attempt = 0
    while dest.exists():
        try:
            info = json.loads((dest / "geometry.json").read_text(encoding="utf-8"))
            if (
                info["measured_stride_zt"] == [2, 2]
                and info["volume_sha256"] == file_hash(dest / "cine_dense.nii")
            ):
                return dest, info, True
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            pass
        attempt += 1
        dest = dest.with_name(f"{prefix}_retry{attempt}")
    image, cine, spacing = read_cine(source, assume_mm=True)
    info = export_cine(image, cine, spacing, dest)
    return dest, info, False


def preview(folder, *, phase=0.0, plane=0.5):
    """Three native-axis cuts at one time point with physical in-plane aspect."""
    import matplotlib.pyplot as plt

    if not 0 <= phase < 1 or not 0 <= plane <= 1:
        raise ValueError("Expected 0 <= phase < 1 and 0 <= plane <= 1")
    folder = Path(folder)
    info = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    fz, ft = info["measured_stride_zt"]
    image = nib.load(folder / "cine_dense.nii")
    nx, ny, nz, nt = image.shape
    sx, sy, sz, _ = image.header.get_zooms()
    xi, yi, zi, ti = nx // 2, ny // 2, round(plane * (nz - 1)), int(phase * nt)
    a = np.asarray(image.dataobj[..., ti])
    first = np.asarray(image.dataobj[..., 0])
    vmax = max(float(np.percentile(first[:, :, ::fz], 99.9)), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), facecolor="#0d1924", layout="constrained")
    for ax, data, dx, dy, title in (
        (axes[0], a[:, :, zi], sx, sy, f"XY   z = {zi}"),
        (axes[1], a[:, yi, :], sx, sz, f"XZ   y = {yi}"),
        (axes[2], a[xi, :, :], sy, sz, f"YZ   x = {xi}"),
    ):
        ax.imshow(data.T, origin="lower", aspect=dy / dx, cmap="gray", vmin=0,
                  vmax=vmax, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=10)
        ax.set_axis_off()
    for ax in axes[1:]:
        ax.axhline(zi, color="#30d5c8", lw=0.8)
    status = "input" if ti % ft == 0 and zi % fz == 0 else "interpolated"
    fig.suptitle(
        f"Cardiac phase {ti / nt:.3f}   ·   XY {status}   ·   Native axes",
        fontsize=12, color="white",
    )
    return fig
