"""Overlap and surface-distance metrics for binary masks (segmentation quality).

dice     2|A∩B| / (|A| + |B|)                           1 = identical
jaccard  |A∩B| / |A∪B|
Surface distances use the voxel spacing in mm (anisotropic grids are handled):
hd       Hausdorff distance: the largest distance from a boundary point of one mask to the
         boundary of the other (worst local miss), mm
hd95     95th percentile of those distances (robust to a few outlier voxels), mm
assd     average symmetric surface distance, mm
Empty masks give NaN for the distances (and dice 1 if both are empty).
"""

from __future__ import annotations

import numpy as np


def dice(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)


def jaccard(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def _boundary(m):
    from scipy import ndimage

    return m & ~ndimage.binary_erosion(m, border_value=0)


def surface_distances(a, b, spacing):
    """Distances (mm) from the boundary of a to the boundary of b and back."""
    from scipy import ndimage

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return None
    ba, bb = _boundary(a), _boundary(b)
    da = ndimage.distance_transform_edt(~bb, sampling=spacing)[ba]
    db = ndimage.distance_transform_edt(~ba, sampling=spacing)[bb]
    return da, db


def surface_distances_nonuniform(a, b, spacing_yx, z_coords_mm):
    """Exact physical 3D symmetric surface distances (mm) for non-uniform z coordinates.

    a, b         : boolean 3D arrays [H, W, D_sub] on the selected slice subset.
    spacing_yx   : (dy_mm, dx_mm) in-plane pixel spacing matching axes (0, 1).
    z_coords_mm  : 1D array of length D_sub giving true physical z positions (mm).

    Uses 2D in-plane boundary contours placed at their exact physical z coordinates
    and queries exact Euclidean nearest-neighbor distances via ``scipy.spatial.cKDTree``
    (handles arbitrary non-uniform slice gaps without inventing flat end-caps at
    missing slices or dropping the z axis).
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    if a.ndim != 3 or b.ndim != 3 or a.shape != b.shape:
        raise ValueError(f"Expected matching 3D masks, got {a.shape} vs {b.shape}")
    if not a.any() or not b.any():
        return None
    z_mm = np.asarray(z_coords_mm, dtype=np.float64).reshape(-1)
    if z_mm.size != a.shape[2]:
        raise ValueError(
            f"z_coords_mm length {z_mm.size} does not match depth {a.shape[2]}"
        )
    dy, dx = float(spacing_yx[0]), float(spacing_yx[1])

    def _boundary_pts(mask: np.ndarray) -> np.ndarray:
        pts = []
        for k in range(mask.shape[2]):
            m2 = mask[:, :, k]
            if not m2.any():
                continue
            b2 = m2 & ~ndimage.binary_erosion(m2, border_value=0)
            ys, xs = np.nonzero(b2)
            if ys.size == 0:
                continue
            zs = np.full(ys.size, z_mm[k], dtype=np.float64)
            pts.append(np.column_stack((ys.astype(np.float64) * dy, xs.astype(np.float64) * dx, zs)))
        if not pts:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack(pts)

    pa = _boundary_pts(a)
    pb = _boundary_pts(b)
    if pa.shape[0] == 0 or pb.shape[0] == 0:
        return None
    da, _ = cKDTree(pb).query(pa, k=1)
    db, _ = cKDTree(pa).query(pb, k=1)
    return da.astype(np.float64), db.astype(np.float64)


def compare_nonuniform(pred, ref, spacing_yx, z_coords_mm) -> dict:
    """Volumetric Dice/Jaccard and exact physical 3D surface distances for non-uniform z."""
    out = {
        "dice": dice(pred, ref),
        "jaccard": jaccard(pred, ref),
        "voxels_pred": int(np.sum(pred)),
        "voxels_ref": int(np.sum(ref)),
    }
    sd = surface_distances_nonuniform(pred, ref, spacing_yx, z_coords_mm)
    if sd is None:
        out.update(hd=float("nan"), hd95=float("nan"), assd=float("nan"))
    else:
        da, db = sd
        alld = np.concatenate([da, db])
        out.update(
            hd=float(max(da.max(), db.max())),
            hd95=float(np.percentile(alld, 95)),
            assd=float(alld.mean()),
        )
    return out


def compare(pred, ref, spacing) -> dict:
    """All metrics for one structure; spacing = voxel size in mm per axis."""
    out = {"dice": dice(pred, ref), "jaccard": jaccard(pred, ref),
           "voxels_pred": int(np.sum(pred)), "voxels_ref": int(np.sum(ref))}
    sd = surface_distances(pred, ref, spacing)
    if sd is None:
        out.update(hd=float("nan"), hd95=float("nan"), assd=float("nan"))
    else:
        da, db = sd
        alld = np.concatenate([da, db])
        out.update(hd=float(max(da.max(), db.max())), hd95=float(np.percentile(alld, 95)),
                   assd=float(alld.mean()))
    return out


def components(mask) -> int:
    from scipy import ndimage

    return int(ndimage.label(np.asarray(mask, bool))[1])
