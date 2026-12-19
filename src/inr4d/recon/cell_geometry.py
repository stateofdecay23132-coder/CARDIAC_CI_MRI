"""Local orientation of the actual sampled 2D warp, before border extension.

Displacements have channels (dy, dx) in mm. Spacing is (sx, sy) in mm.
These tests apply to bilinear coordinate cells, not global injectivity.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize

# Same orientation floor as the earlier Phase 3E pixel-grid check. The solve
# aims inside this bound so float32 conversion has a margin. Recheck afterwards.
CELL_FLOOR = 1e-4
_TARGET = 10 * CELL_FLOOR


def sampling_grid(disp, spacing_xy):
    """Normalized (x,y) coordinates for grid_sample(..., align_corners=True)."""
    sx, sy = map(float, spacing_xy)
    h, w = disp.shape[-2:]
    ys = torch.linspace(-1.0, 1.0, h, device=disp.device, dtype=disp.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=disp.device, dtype=disp.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dy = 2.0 * disp[0] / max((h - 1) * sy, 1e-6)
    dx = 2.0 * disp[1] / max((w - 1) * sx, 1e-6)
    return torch.stack((xx + dx, yy + dy), dim=-1).unsqueeze(0)


def _cell_min(dy, dx):
    # det(dF) is affine inside a bilinear cell. The mixed terms cancel.
    a, b = dy.diff(dim=0), 1 + dx.diff(dim=1)
    c, d = dy.diff(dim=1), dx.diff(dim=0)
    corners = [
        (1 + a[:, col]) * b[row, :] - c[row, :] * d[:, col]
        for row in (slice(None, -1), slice(1, None))
        for col in (slice(None, -1), slice(1, None))
    ]
    return torch.stack(corners).amin(0)


def min_cell_jacobian(disp, spacing_xy):
    """Minimum corner determinant per cell, also accounting for grid rounding."""
    if disp.ndim != 3 or disp.shape[0] != 2 or min(disp.shape[-2:]) < 2:
        raise ValueError("Expected [2,H,W] with both spatial dimensions >= 2")
    sx, sy = map(float, spacing_xy)
    if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
        raise ValueError("Expected positive finite spacing in mm")
    if disp.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected a real floating displacement in mm")
    h, w = disp.shape[-2:]
    exact = _cell_min(disp[0].double() / sy, disp[1].double() / sx)
    # grid_sample receives rounded normalized coordinates. Recover their pixel
    # locations in the sampling dtype before testing the bilinear extension.
    grid = sampling_grid(disp, spacing_xy)[0]
    gy = ((grid[..., 1] + 1) / 2 * (h - 1)).double()
    gx = ((grid[..., 0] + 1) / 2 * (w - 1)).double()
    rounded = _cell_min(
        gy - torch.arange(h, device=disp.device)[:, None],
        gx - torch.arange(w, device=disp.device)[None, :],
    )
    return torch.minimum(exact, rounded)


def _area_penalty(position, tri):
    """Squared hinge loss and gradient for oriented triangular double areas."""
    pts = position[tri]
    u, v = pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]
    area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    bad = area < _TARGET
    gap = area[bad] - _TARGET
    p = pts[bad]
    edges = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    grad = edges[..., ::-1] * np.array([1.0, -1.0])
    total = np.zeros_like(position)
    np.add.at(total, tri[bad], grad * gap[:, None, None])
    return 0.5 * (gap @ gap), total


def _untangle(disp, spacing_xy, failing):
    """Move only corners of flagged cells and their immediate neighbours.

    Lengths use the geometric mean pixel spacing. Each signed double area is
    then a dimensionless Jacobian. Every cell touching a free node participates,
    including cells outside the initial failure set. The final test is global.
    """
    h, w = disp.shape[-2:]
    spacing = np.asarray(spacing_xy, dtype=float)[::-1]
    unit = np.sqrt(spacing.prod())
    r, c = np.nonzero(failing.detach().cpu().numpy())
    if not r.size:
        return disp

    # Include the four cell corners and one axial-neighbour ring.
    nodes = np.unique((r * w + c)[:, None] + np.array([0, 1, w, w + 1]))
    y, x = np.divmod(nodes, w)
    ring = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    free = np.unique(
        (y[:, None] + ring[:, 0]).clip(0, h - 1) * w + (x[:, None] + ring[:, 1]).clip(0, w - 1)
    )
    y, x = np.divmod(free, w)
    cells = np.unique(
        (y[:, None] - [0, 0, 1, 1]).clip(0, h - 2) * w + (x[:, None] - [0, 1, 0, 1]).clip(0, w - 2)
    )
    # One counterclockwise triangle per corner in (y,x) coordinates.
    offsets = np.array([[0, w, 1], [1, 0, w + 1], [w, w + 1, 0], [w + 1, 1, w]])
    tris = (cells[:, None, None] + offsets).reshape(-1, 3)
    nodes, idx = np.unique(tris, return_inverse=True)
    tri = idx.reshape(tris.shape)
    active = np.searchsorted(nodes, free)
    original = disp.detach().cpu().numpy().reshape(2, -1).T
    start = (original[nodes] + np.stack(np.divmod(nodes, w), axis=1) * spacing) / unit
    work = start.copy()

    def objective(flat):
        work[active] = flat.reshape(-1, 2)
        loss, grad = _area_penalty(work, tri)
        return loss, grad[active].ravel()

    result = minimize(
        objective,
        start[active].ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "gtol": 1e-7, "ftol": 1e-16},
    )
    # Solver status alone cannot certify feasibility. Never use nonfinite nodes.
    if not np.isfinite(result.x).all():
        return disp
    delta = (result.x.reshape(-1, 2) - start[active]) * unit
    repaired = original.copy()
    repaired[free] = original[free] + delta
    return torch.as_tensor(repaired.T.reshape(disp.shape), device=disp.device, dtype=disp.dtype)


def _stats(cells):
    det = torch.stack(cells)
    if not torch.isfinite(det).all():
        raise FloatingPointError("Nonfinite warp Jacobian")
    return {
        "cells": det.numel(),
        "min_det": float(det.amin()),
        "nonpositive": int((det <= 0).sum()),
        "below_margin": int((det <= CELL_FLOOR).sum()),
    }


@torch.no_grad()
def checked_pullbacks(velocity, alpha, spacing_xy, integrate, *, policy="repair"):
    """Check BOTH actual query maps. Training and fitting remain untouched.

    Local untangling changes the sampled pullback, not the fitted SVF.
    If it fails, retry integration at a common reduced velocity for the pair.
    """
    if policy not in ("repair", "audit"):
        raise ValueError("Expected 'repair' or 'audit'")
    if not 0 <= alpha <= 1:
        raise ValueError("Interpolation fraction outside [0,1]")

    def maps(v):
        return (integrate(v, -alpha, spacing_xy), integrate(v, 1 - alpha, spacing_xy))

    def check(pair):
        return tuple(min_cell_jacobian(u, spacing_xy) for u in pair)

    original = maps(velocity)
    cells = check(original)
    before = _stats(cells)
    pair = original
    after = before
    scale = 1.0
    if policy == "repair" and before["below_margin"]:
        pair = tuple(_untangle(u, spacing_xy, j <= CELL_FLOOR) for u, j in zip(original, cells))
        after = _stats(check(pair))
        if after["below_margin"]:
            for _ in range(10):
                scale *= 0.5
                pair = maps(velocity * scale)
                after = _stats(check(pair))
                if not after["below_margin"]:
                    break
            else:
                raise FloatingPointError("Cannot certify local orientation of query maps")
    changed = 0
    max_mm = 0.0
    if pair is not original:
        difference = torch.stack([u - v for u, v in zip(pair, original)]).norm(dim=1)
        changed = int((difference > 0).sum())
        max_mm = float(difference.amax())
    report = {
        "alpha": float(alpha),
        "policy": policy,
        "before": before,
        "after": after,
        "velocity_scale": scale,
        "changed_nodes": changed,
        "max_shift_mm": max_mm,
    }
    return pair, report


def summarize_cells(reports):
    """Pool counts across the actual queried slices, not across fit midpoints."""
    if not reports:
        return {}
    return {
        "query_count": len(reports),
        "query_cells": sum(d["before"]["cells"] for d in reports),
        "query_min_det_before": min(d["before"]["min_det"] for d in reports),
        "query_min_det_after": min(d["after"]["min_det"] for d in reports),
        "query_nonpositive_before": sum(d["before"]["nonpositive"] for d in reports),
        "query_nonpositive_after": sum(d["after"]["nonpositive"] for d in reports),
        "query_below_margin_before": sum(d["before"]["below_margin"] for d in reports),
        "query_below_margin_after": sum(d["after"]["below_margin"] for d in reports),
        "query_changed_nodes": sum(d["changed_nodes"] for d in reports),
        "query_max_shift_mm": max(d["max_shift_mm"] for d in reports),
        "query_velocity_backtracks": sum(d["velocity_scale"] < 1 for d in reports),
    }
