"""Phase 4C / 4C.1. Phase-resolved harmonic SVF, natural cubic-z velocity spline, and 4D-INR.

Zero-training (patient-specific) continuous 4D volume synthesis along physical coordinates (mm, tau):
  * Phase-resolved harmonic stationary velocity fields v_k(x, y, tau) with exact temporal
    periodicity and Sobolev + harmonic RKHS regularization;
  * Natural cubic spline interpolation of pairwise velocity-field increments in physical z (mm)
    mapped through scaling-and-squaring exponential maps (with exact bilinear cell-Jacobian
    regularity verification and exact reversal symmetry);
  * Symmetric 2D Signed Distance Field (SDF) mask transport/interpolation (class-permutation
    invariant, eliminating one-hot argmax tie-breaking bias);
  * Periodic 4D-INR (SIREN) baseline fit strictly on observed (z_obs, t_obs) voxels.

All frozen Phase 3H and Phase 4A.3 modules remain untouched.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

from inr4d.models.siren import SIREN
from inr4d.recon.metamorphosis4d import (
    SVF_STEPS,
    _central_grad_2d,
    gaussian_smooth_2d_mm,
    jacobian_det_mm,
    synthesize_cubic_bspline_z,
    synthesize_linear_z,
)

DEFAULT_RKHS_SIGMA_MM = 4.5
DEFAULT_LAM_V = 0.02
DEFAULT_GAMMA_H = 1.0


# ---------------------------------------------------------------------------
# 1. Batched physical-mm warping and Lie-group exponential map
# ---------------------------------------------------------------------------
def _base_grid(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)  # [H, W, 2]


def warp_batched_mm(
    imgs: torch.Tensor,
    disp_mm: torch.Tensor,
    spacing_xy: tuple[float, float],
) -> torch.Tensor:
    """Backward warp batched frames ``imgs[b](x + disp_mm[b](x))``.

    Parameters
    ----------
    imgs : [B, C, H, W] real tensor
    disp_mm : [B, 2, H, W] physical displacement (dy_mm, dx_mm)
    spacing_xy : (sx_mm, sy_mm)
    """
    if imgs.ndim != 4 or disp_mm.ndim != 4:
        raise ValueError(f"Expected 4D tensors, got {tuple(imgs.shape)} and {tuple(disp_mm.shape)}")
    B, _, H, W = imgs.shape
    if disp_mm.shape != (B, 2, H, W):
        raise ValueError(f"Incompatible disp shape {tuple(disp_mm.shape)} for imgs {tuple(imgs.shape)}")
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    base = _base_grid(H, W, imgs.device, imgs.dtype).unsqueeze(0)  # [1, H, W, 2]
    dy_norm = 2.0 * disp_mm[:, 0] / max((H - 1) * sy, 1e-6)
    dx_norm = 2.0 * disp_mm[:, 1] / max((W - 1) * sx, 1e-6)
    grid = base + torch.stack([dx_norm, dy_norm], dim=-1)  # [B, H, W, 2]
    return F.grid_sample(
        imgs,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def compose_disp_batched_mm(
    u_mm: torch.Tensor,
    v_mm: torch.Tensor,
    spacing_xy: tuple[float, float],
) -> torch.Tensor:
    """Batched displacement composition ``u(x + v(x)) + v(x)`` for [B, 2, H, W]."""
    return warp_batched_mm(u_mm, v_mm, spacing_xy) + v_mm


def integrate_svf_batched_mm(
    v_mm: torch.Tensor,
    scale: float,
    spacing_xy: tuple[float, float],
    n_steps: int = SVF_STEPS,
) -> torch.Tensor:
    """Batched scaling-and-squaring exponential map exp(scale * v_mm) for [B, 2, H, W]."""
    if int(n_steps) <= 0:
        return float(scale) * v_mm
    u = (float(scale) / float(2 ** int(n_steps))) * v_mm
    for _ in range(int(n_steps)):
        u = compose_disp_batched_mm(u, u, spacing_xy)
    return u


def bilinear_cell_jacobian_mm(
    disp_mm: torch.Tensor,
    spacing_xy: tuple[float, float],
) -> tuple[float, float]:
    """Exact minimum Jacobian determinant and folding fraction over all 1x1 bilinear grid cells.

    For a 2D bilinear warp on cell [0, sy] x [0, sx], det J(u, v) is strictly bilinear in
    (u, v) in [0, 1]^2, so its continuous minimum over the cell is attained at one of the
    four cell corners (u, v) in {(0, 0), (1, 0), (0, 1), (1, 1)}.
    """
    if disp_mm.ndim != 3 or disp_mm.shape[0] != 2:
        raise ValueError(f"Expected [2, H, W] displacement field, got {tuple(disp_mm.shape)}")
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    dy = disp_mm[0]  # [H, W]
    dx = disp_mm[1]  # [H, W]

    dy_y0 = 1.0 + (dy[1:, :-1] - dy[:-1, :-1]) / sy
    dy_y1 = 1.0 + (dy[1:, 1:] - dy[:-1, 1:]) / sy
    dx_y0 = (dx[1:, :-1] - dx[:-1, :-1]) / sy
    dx_y1 = (dx[1:, 1:] - dx[:-1, 1:]) / sy

    dy_x0 = (dy[:-1, 1:] - dy[:-1, :-1]) / sx
    dy_x1 = (dy[1:, 1:] - dy[1:, :-1]) / sx
    dx_x0 = 1.0 + (dx[:-1, 1:] - dx[:-1, :-1]) / sx
    dx_x1 = 1.0 + (dx[1:, 1:] - dx[1:, :-1]) / sx

    j00 = dy_y0 * dx_x0 - dy_x0 * dx_y0
    j10 = dy_y0 * dx_x1 - dy_x1 * dx_y0
    j01 = dy_y1 * dx_x0 - dy_x0 * dx_y1
    j11 = dy_y1 * dx_x1 - dy_x1 * dx_y1

    cell_min = torch.minimum(torch.minimum(j00, j10), torch.minimum(j01, j11))
    min_cell_det_j = float(cell_min.min().item())
    cell_folding_frac = float((cell_min <= 0.0).float().mean().item())
    return min_cell_det_j, cell_folding_frac


def _strain_reg_mode(
    v_mm: torch.Tensor,
    spacing_xy: tuple[float, float],
    dz_mm: float,
) -> torch.Tensor:
    """Physical strain-rate regularization on one [2, H, W] velocity mode."""
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    inv_dz2 = 1.0 / max(float(dz_mm) ** 2, 1e-6)
    vy, vx = v_mm[0], v_mm[1]
    grad2 = (
        _central_grad_2d(vy, 0, sy) ** 2
        + _central_grad_2d(vy, 1, sx) ** 2
        + _central_grad_2d(vx, 0, sy) ** 2
        + _central_grad_2d(vx, 1, sx) ** 2
    )
    mag2 = (vy ** 2 + vx ** 2) * inv_dz2
    return grad2.mean() + 0.1 * mag2.mean()


# ---------------------------------------------------------------------------
# 2. Periodic cardiac harmonic basis
# ---------------------------------------------------------------------------
def harmonic_basis_matrix(tau: np.ndarray | torch.Tensor, n_harmonics: int) -> torch.Tensor:
    """Build real periodic Fourier basis [B, 1 + 2*K] at cardiac phases tau in [0, 1)."""
    t = torch.as_tensor(tau, dtype=torch.float32).reshape(-1)
    cols = [torch.ones_like(t)]
    for m in range(1, int(n_harmonics) + 1):
        ang = 2.0 * math.pi * float(m) * t
        cols.append(torch.cos(ang))
        cols.append(torch.sin(ang))
    return torch.stack(cols, dim=-1)


def evaluate_harmonic_velocity(
    v_modes: torch.Tensor,
    tau: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Evaluate v(x, y, tau) [B, 2, H, W] from harmonic modes [M, 2, H, W]."""
    M = v_modes.shape[0]
    if M < 1 or (M - 1) % 2 != 0:
        raise ValueError(f"Expected odd number of harmonic modes 1 + 2*K, got {M}")
    n_harmonics = (M - 1) // 2
    basis = harmonic_basis_matrix(tau, n_harmonics).to(device=v_modes.device, dtype=v_modes.dtype)
    return torch.einsum("bm,mchw->bchw", basis, v_modes)


# ---------------------------------------------------------------------------
# 3. Phase-resolved harmonic SVF pair registration
# ---------------------------------------------------------------------------
def fit_pair_harmonic_svf(
    x0: np.ndarray | torch.Tensor,
    x1: np.ndarray | torch.Tensor,
    spacing_xy: tuple[float, float],
    dz_mm: float,
    tau_obs: np.ndarray | torch.Tensor | None = None,
    *,
    n_harmonics: int = 2,
    lam_v: float = DEFAULT_LAM_V,
    gamma_h: float = DEFAULT_GAMMA_H,
    rkhs_sigma_mm: float = DEFAULT_RKHS_SIGMA_MM,
    scales: tuple[int, ...] = (2, 1),
    steps: tuple[int, ...] = (30, 30),
    n_steps: int = SVF_STEPS,
    lr: float = 0.4,
    device: str | torch.device = "cpu",
) -> dict:
    """Fit reversal-symmetric phase-resolved harmonic SVF between two slices [H, W, T]."""
    dev = torch.device(device)
    x0_t = torch.as_tensor(x0, dtype=torch.float32, device=dev)
    x1_t = torch.as_tensor(x1, dtype=torch.float32, device=dev)
    if x0_t.ndim != 3 or x0_t.shape != x1_t.shape:
        raise ValueError(f"Expected matching [H, W, T] slices, got {tuple(x0_t.shape)} and {tuple(x1_t.shape)}")
    H, W, T = x0_t.shape
    if tau_obs is None:
        tau_t = torch.arange(T, dtype=torch.float32, device=dev) / float(T)
    else:
        tau_t = torch.as_tensor(tau_obs, dtype=torch.float32, device=dev).reshape(-1)
        if tau_t.numel() != T:
            raise ValueError(f"tau_obs length {tau_t.numel()} != T {T}")

    # Normalize strictly using the two observed slices
    norm_scale = torch.sqrt(0.5 * (x0_t.square() + x1_t.square()).mean()).clamp_min(1e-8)
    y0_full = (x0_t / norm_scale).permute(2, 0, 1).unsqueeze(1)  # [T, 1, H, W]
    y1_full = (x1_t / norm_scale).permute(2, 0, 1).unsqueeze(1)  # [T, 1, H, W]

    n_modes = 1 + 2 * int(n_harmonics)
    basis = harmonic_basis_matrix(tau_t, int(n_harmonics)).to(device=dev, dtype=torch.float32)  # [T, M]

    # Exact L^2(T) harmonic regularization weights: m=0 -> 1, m>=1 -> 0.5*(1 + gamma_h * m^2)
    reg_weights = [1.0]
    for m in range(1, int(n_harmonics) + 1):
        w_m = 0.5 * (1.0 + float(gamma_h) * float(m * m))
        reg_weights.extend([w_m, w_m])

    w_param: torch.Tensor | None = None
    sx_full, sy_full = float(spacing_xy[0]), float(spacing_xy[1])

    for scale, n_step in zip(scales, steps, strict=True):
        s = int(scale)
        if s > 1:
            Hs = max(4, H // s)
            Ws = max(4, W // s)
            y0_s = F.interpolate(y0_full, size=(Hs, Ws), mode="bilinear", align_corners=True)
            y1_s = F.interpolate(y1_full, size=(Hs, Ws), mode="bilinear", align_corners=True)
            sp_s = (sx_full * (W - 1) / max(Ws - 1, 1), sy_full * (H - 1) / max(Hs - 1, 1))
        else:
            Hs, Ws = H, W
            y0_s, y1_s = y0_full, y1_full
            sp_s = (sx_full, sy_full)

        if w_param is None:
            w_init = torch.zeros((n_modes, 2, Hs, Ws), dtype=torch.float32, device=dev)
        else:
            w_init = F.interpolate(
                w_param.detach(), size=(Hs, Ws), mode="bilinear", align_corners=True
            )
        w_param = w_init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([w_param], lr=float(lr))

        for _ in range(int(n_step)):
            opt.zero_grad(set_to_none=True)
            v_modes = gaussian_smooth_2d_mm(w_param, rkhs_sigma_mm, sp_s)  # [M, 2, Hs, Ws]
            v_t = torch.einsum("tm,mchw->tchw", basis, v_modes)  # [T, 2, Hs, Ws]
            u_neg = integrate_svf_batched_mm(v_t, -0.5, sp_s, n_steps=n_steps)
            u_pos = integrate_svf_batched_mm(v_t, 0.5, sp_s, n_steps=n_steps)
            w0 = warp_batched_mm(y0_s, u_neg, sp_s)
            w1 = warp_batched_mm(y1_s, u_pos, sp_s)
            data_loss = 0.5 * (w1 - w0).square().mean()

            reg_loss = torch.zeros((), dtype=torch.float32, device=dev)
            for m_idx, rw in enumerate(reg_weights):
                reg_loss = reg_loss + float(rw) * _strain_reg_mode(v_modes[m_idx], sp_s, dz_mm)
            loss = data_loss + float(lam_v) * reg_loss
            loss.backward()
            opt.step()

    assert w_param is not None
    with torch.no_grad():
        v_modes_final = gaussian_smooth_2d_mm(w_param.detach(), rkhs_sigma_mm, (sx_full, sy_full))
        v_t = torch.einsum("tm,mchw->tchw", basis, v_modes_final)
        u_neg = integrate_svf_batched_mm(v_t, -0.5, (sx_full, sy_full), n_steps=n_steps)
        u_pos = integrate_svf_batched_mm(v_t, 0.5, (sx_full, sy_full), n_steps=n_steps)

        min_det = float("inf")
        fold_sum = 0.0
        min_cell_det = float("inf")
        cell_fold_sum = 0.0
        for t_idx in range(T):
            d_neg = jacobian_det_mm(u_neg[t_idx], (sx_full, sy_full))
            d_pos = jacobian_det_mm(u_pos[t_idx], (sx_full, sy_full))
            min_det = min(min_det, float(d_neg.min().item()), float(d_pos.min().item()))
            fold_sum += 0.5 * (
                float((d_neg <= 0).float().mean().item())
                + float((d_pos <= 0).float().mean().item())
            )
            cmin_neg, cfold_neg = bilinear_cell_jacobian_mm(u_neg[t_idx], (sx_full, sy_full))
            cmin_pos, cfold_pos = bilinear_cell_jacobian_mm(u_pos[t_idx], (sx_full, sy_full))
            min_cell_det = min(min_cell_det, cmin_neg, cmin_pos)
            cell_fold_sum += 0.5 * (cfold_neg + cfold_pos)
        comp_fwd = compose_disp_batched_mm(u_pos, u_neg, (sx_full, sy_full))
        comp_bwd = compose_disp_batched_mm(u_neg, u_pos, (sx_full, sy_full))
        ice_fwd = torch.sqrt(comp_fwd[:, 0] ** 2 + comp_fwd[:, 1] ** 2)
        ice_bwd = torch.sqrt(comp_bwd[:, 0] ** 2 + comp_bwd[:, 1] ** 2)
        ice_mean = float(0.5 * (ice_fwd.mean().item() + ice_bwd.mean().item()))

    return {
        "v_modes": v_modes_final.detach(),  # [M, 2, H, W]
        "n_harmonics": int(n_harmonics),
        "n_steps": int(n_steps),
        "spacing_xy": (sx_full, sy_full),
        "dz_mm": float(dz_mm),
        "diagnostics": {
            "min_det_j": float(min_det),
            "folding_frac": float(fold_sum / max(T, 1)),
            "min_cell_det_j": float(min_cell_det),
            "cell_folding_frac": float(cell_fold_sum / max(T, 1)),
            "inv_cons_mean_mm": ice_mean,
        },
    }


# ---------------------------------------------------------------------------
# 4. Exact global C^2 natural cubic spline tangents in physical z (mm)
# ---------------------------------------------------------------------------
def solve_natural_cubic_tangents(
    v_increments: torch.Tensor,
    z_obs_mm: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Solve the exact global C^2 natural cubic spline for knot tangents m_0..m_{D-1}.

    Parameters
    ----------
    v_increments : [D - 1, ...] tensor of pairwise increments v_k = P(z_{k+1}) - P(z_k)
    z_obs_mm : [D] strictly increasing physical slice positions in mm

    Returns
    -------
    tangents : [D, ...] tensor of knot slopes m_k = dP/dz(z_k) in (units / mm_z).
    """
    z = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    D = z.size
    if D < 2 or v_increments.shape[0] != D - 1:
        raise ValueError(f"Expected D >= 2 and v_increments.shape[0] == D - 1, got D={D}, shape={tuple(v_increments.shape)}")
    h = np.diff(z)
    if np.any(h <= 0):
        raise ValueError(f"z_obs_mm must be strictly increasing, got diffs {h}")

    if D == 2:
        slope = v_increments[0] / float(h[0])
        return torch.stack([slope, slope], dim=0)

    # Assemble strictly diagonally dominant D x D tridiagonal natural-spline system
    A = np.zeros((D, D), dtype=np.float64)
    A[0, 0] = 2.0
    A[0, 1] = 1.0
    A[D - 1, D - 2] = 1.0
    A[D - 1, D - 1] = 2.0
    for k in range(1, D - 1):
        A[k, k - 1] = 1.0 / h[k - 1]
        A[k, k] = 2.0 * (1.0 / h[k - 1] + 1.0 / h[k])
        A[k, k + 1] = 1.0 / h[k]

    # Build linear operator M_inv_B mapping v_increments [D-1] -> tangents [D]
    B = np.zeros((D, D - 1), dtype=np.float64)
    B[0, 0] = 3.0 / h[0]
    B[D - 1, D - 2] = 3.0 / h[D - 2]
    for k in range(1, D - 1):
        B[k, k - 1] = 3.0 / (h[k - 1] ** 2)
        B[k, k] = 3.0 / (h[k] ** 2)

    W = np.linalg.solve(A, B)  # [D, D - 1]
    W_t = torch.as_tensor(W, dtype=v_increments.dtype, device=v_increments.device)
    flat = v_increments.reshape(D - 1, -1)
    tangents = (W_t @ flat).reshape(D, *v_increments.shape[1:])
    return tangents


def cubic_hermite_displacements(
    v_k: torch.Tensor,
    m_lo: torch.Tensor,
    m_hi: torch.Tensor,
    h_k: float,
    alpha: float,
    use_cubic_z: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Lie-algebra displacements (d0, d1) at alpha in [0, 1] with exact reversal symmetry."""
    a = float(alpha)
    if not use_cubic_z:
        d0 = a * v_k
    else:
        one_m_a = 1.0 - a
        hk = float(h_k)
        d0 = (
            a * v_k
            + (a * one_m_a * one_m_a) * (hk * m_lo - v_k)
            + (a * a * one_m_a) * (v_k - hk * m_hi)
        )
    d1 = d0 - v_k
    return d0, d1


# ---------------------------------------------------------------------------
# 5. Full 4D stack fitting, synthesis, and label transport
# ---------------------------------------------------------------------------
def fit_stack_spline_4d(
    vol_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    spacing_xy: tuple[float, float],
    tau_obs: np.ndarray | None = None,
    *,
    n_harmonics: int = 2,
    use_cubic_z: bool = True,
    lam_v: float = DEFAULT_LAM_V,
    gamma_h: float = DEFAULT_GAMMA_H,
    rkhs_sigma_mm: float = DEFAULT_RKHS_SIGMA_MM,
    scales: tuple[int, ...] = (2, 1),
    steps: tuple[int, ...] = (30, 30),
    n_steps: int = SVF_STEPS,
    lr: float = 0.4,
    device: str | torch.device = "cpu",
) -> dict:
    """Fit a full 4D phase-resolved (and optionally natural cubic-z) diffeomorphic stack model."""
    t0 = time.perf_counter()
    vol = np.asarray(vol_obs, dtype=np.float32)
    z_o = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    if vol.ndim != 4 or z_o.size != vol.shape[2]:
        raise ValueError(f"Incompatible vol_obs {vol.shape} and z_obs_mm {z_o.shape}")
    D = vol.shape[2]
    if D < 2:
        raise ValueError("Need at least 2 observed slices for 4D diffeomorphic spline")

    pairs = []
    diags = []
    for k in range(D - 1):
        dz = float(z_o[k + 1] - z_o[k])
        res = fit_pair_harmonic_svf(
            vol[:, :, k, :],
            vol[:, :, k + 1, :],
            spacing_xy,
            dz,
            tau_obs=tau_obs,
            n_harmonics=n_harmonics,
            lam_v=lam_v,
            gamma_h=gamma_h,
            rkhs_sigma_mm=rkhs_sigma_mm,
            scales=scales,
            steps=steps,
            n_steps=n_steps,
            lr=lr,
            device=device,
        )
        pairs.append(res["v_modes"])
        diags.append(res["diagnostics"])

    v_stack = torch.stack(pairs, dim=0)  # [D-1, M, 2, H, W]
    tangents = solve_natural_cubic_tangents(v_stack, z_o) if use_cubic_z else None

    return {
        "v_stack": v_stack,
        "tangents": tangents,
        "z_obs_mm": z_o,
        "spacing_xy": (float(spacing_xy[0]), float(spacing_xy[1])),
        "n_harmonics": int(n_harmonics),
        "n_steps": int(n_steps),
        "use_cubic_z": bool(use_cubic_z),
        "fit_seconds": float(time.perf_counter() - t0),
        "diagnostics": {
            "min_det_j": float(min(d["min_det_j"] for d in diags)),
            "max_folding_frac": float(max(d["folding_frac"] for d in diags)),
            "min_cell_det_j": float(min(d["min_cell_det_j"] for d in diags)),
            "max_cell_folding_frac": float(max(d["cell_folding_frac"] for d in diags)),
            "mean_inv_cons_mean_mm": float(np.mean([d["inv_cons_mean_mm"] for d in diags])),
        },
    }


@torch.no_grad()
def synthesize_stack_spline_4d(
    model: dict,
    vol_obs_dense_t: np.ndarray,
    z_query_mm: np.ndarray,
    tau_query: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Synthesize [H, W, D_q, T_q] using the fitted 4D diffeomorphic spline model."""
    t0 = time.perf_counter()
    vol = np.asarray(vol_obs_dense_t, dtype=np.float32)
    H, W, D_obs, T_q = vol.shape
    z_o = model["z_obs_mm"]
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    if z_o.size != D_obs:
        raise ValueError("Observed slice count mismatch")

    dev = model["v_stack"].device
    if tau_query is None:
        tau_t = torch.arange(T_q, dtype=torch.float32, device=dev) / float(T_q)
    else:
        tau_t = torch.as_tensor(tau_query, dtype=torch.float32, device=dev).reshape(-1)
        if tau_t.numel() != T_q:
            raise ValueError("tau_query length mismatch")

    spacing_xy = model["spacing_xy"]
    v_stack = model["v_stack"]
    tangents = model["tangents"]
    use_cubic_z = bool(model["use_cubic_z"])
    n_steps = int(model.get("n_steps", SVF_STEPS))

    out = np.empty((H, W, z_q.size, T_q), dtype=np.float32)
    min_det_synth = float("inf")
    fold_synth = 0.0
    min_cell_det_synth = float("inf")
    cell_fold_synth = 0.0
    n_interior = 0

    for qi, z_val in enumerate(z_q):
        if z_val <= z_o[0]:
            out[:, :, qi, :] = vol[:, :, 0, :]
            continue
        if z_val >= z_o[-1]:
            out[:, :, qi, :] = vol[:, :, D_obs - 1, :]
            continue
        hi = int(np.searchsorted(z_o, z_val, side="right"))
        lo = hi - 1
        hk = float(z_o[hi] - z_o[lo])
        alpha = float(np.clip((z_val - z_o[lo]) / max(hk, 1e-12), 0.0, 1.0))

        if alpha <= 1e-7:
            out[:, :, qi, :] = vol[:, :, lo, :]
            continue
        if alpha >= 1.0 - 1e-7:
            out[:, :, qi, :] = vol[:, :, hi, :]
            continue

        v_k = evaluate_harmonic_velocity(v_stack[lo], tau_t)  # [T_q, 2, H, W]
        if use_cubic_z and tangents is not None:
            m_lo = evaluate_harmonic_velocity(tangents[lo], tau_t)
            m_hi = evaluate_harmonic_velocity(tangents[hi], tau_t)
        else:
            m_lo = m_hi = v_k

        d0, d1 = cubic_hermite_displacements(v_k, m_lo, m_hi, hk, alpha, use_cubic_z=use_cubic_z)
        u0 = integrate_svf_batched_mm(-d0, 1.0, spacing_xy, n_steps=n_steps)
        u1 = integrate_svf_batched_mm(-d1, 1.0, spacing_xy, n_steps=n_steps)

        x_lo = torch.as_tensor(vol[:, :, lo, :], dtype=torch.float32, device=dev).permute(2, 0, 1).unsqueeze(1)
        x_hi = torch.as_tensor(vol[:, :, hi, :], dtype=torch.float32, device=dev).permute(2, 0, 1).unsqueeze(1)
        w0 = warp_batched_mm(x_lo, u0, spacing_xy)
        w1 = warp_batched_mm(x_hi, u1, spacing_xy)
        syn = ((1.0 - alpha) * w0 + alpha * w1).squeeze(1).permute(1, 2, 0)
        out[:, :, qi, :] = syn.cpu().numpy()

        # Check synthesized Jacobian regularity (central-diff and exact bilinear cell-Jacobian)
        for t_idx in range(T_q):
            det0 = jacobian_det_mm(u0[t_idx], spacing_xy)
            det1 = jacobian_det_mm(u1[t_idx], spacing_xy)
            min_det_synth = min(min_det_synth, float(det0.min().item()), float(det1.min().item()))
            fold_synth += 0.5 * (
                float((det0 <= 0).float().mean().item())
                + float((det1 <= 0).float().mean().item())
            )
            cmin0, cfold0 = bilinear_cell_jacobian_mm(u0[t_idx], spacing_xy)
            cmin1, cfold1 = bilinear_cell_jacobian_mm(u1[t_idx], spacing_xy)
            min_cell_det_synth = min(min_cell_det_synth, cmin0, cmin1)
            cell_fold_synth += 0.5 * (cfold0 + cfold1)
            n_interior += 1

    diag = dict(model["diagnostics"])
    if n_interior > 0:
        diag["synth_min_det_j"] = float(min_det_synth)
        diag["synth_folding_frac"] = float(fold_synth / n_interior)
        diag["synth_min_cell_det_j"] = float(min_cell_det_synth)
        diag["synth_cell_folding_frac"] = float(cell_fold_synth / n_interior)
    else:
        diag["synth_min_det_j"] = diag["min_det_j"]
        diag["synth_folding_frac"] = diag["max_folding_frac"]
        diag["synth_min_cell_det_j"] = diag.get("min_cell_det_j", diag["min_det_j"])
        diag["synth_cell_folding_frac"] = diag.get("max_cell_folding_frac", diag["max_folding_frac"])
    diag["synth_seconds"] = float(time.perf_counter() - t0)
    diag["total_seconds"] = float(model["fit_seconds"] + diag["synth_seconds"])
    return out, diag


@torch.no_grad()
def transport_onehot_masks_3d(
    model: dict,
    masks_obs_onehot: np.ndarray,
    z_query_mm: np.ndarray,
    tau_frame: float,
) -> np.ndarray:
    """Transport observed-slice one-hot masks [C_cls, H, W, D_obs] to z_query_mm at phase tau_frame.

    Used purely for leak-free geometric evaluation of the learned diffeomorphism.
    """
    probs = np.asarray(masks_obs_onehot, dtype=np.float32)
    C_cls, H, W, D_obs = probs.shape
    z_o = model["z_obs_mm"]
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    dev = model["v_stack"].device
    tau_t = torch.tensor([float(tau_frame)], dtype=torch.float32, device=dev)
    spacing_xy = model["spacing_xy"]
    v_stack = model["v_stack"]
    tangents = model["tangents"]
    use_cubic_z = bool(model["use_cubic_z"])
    n_steps = int(model.get("n_steps", SVF_STEPS))

    out = np.empty((C_cls, H, W, z_q.size), dtype=np.float32)
    for qi, z_val in enumerate(z_q):
        if z_val <= z_o[0]:
            out[:, :, :, qi] = probs[:, :, :, 0]
            continue
        if z_val >= z_o[-1]:
            out[:, :, :, qi] = probs[:, :, :, D_obs - 1]
            continue
        hi = int(np.searchsorted(z_o, z_val, side="right"))
        lo = hi - 1
        hk = float(z_o[hi] - z_o[lo])
        alpha = float(np.clip((z_val - z_o[lo]) / max(hk, 1e-12), 0.0, 1.0))
        if alpha <= 1e-7:
            out[:, :, :, qi] = probs[:, :, :, lo]
            continue
        if alpha >= 1.0 - 1e-7:
            out[:, :, :, qi] = probs[:, :, :, hi]
            continue

        v_k = evaluate_harmonic_velocity(v_stack[lo], tau_t)  # [1, 2, H, W]
        if use_cubic_z and tangents is not None:
            m_lo = evaluate_harmonic_velocity(tangents[lo], tau_t)
            m_hi = evaluate_harmonic_velocity(tangents[hi], tau_t)
        else:
            m_lo = m_hi = v_k

        d0, d1 = cubic_hermite_displacements(v_k, m_lo, m_hi, hk, alpha, use_cubic_z=use_cubic_z)
        u0 = integrate_svf_batched_mm(-d0, 1.0, spacing_xy, n_steps=n_steps)
        u1 = integrate_svf_batched_mm(-d1, 1.0, spacing_xy, n_steps=n_steps)

        p_lo = torch.as_tensor(probs[:, :, :, lo], dtype=torch.float32, device=dev).unsqueeze(0)  # [1, C, H, W]
        p_hi = torch.as_tensor(probs[:, :, :, hi], dtype=torch.float32, device=dev).unsqueeze(0)
        w0 = warp_batched_mm(p_lo, u0, spacing_xy).squeeze(0)
        w1 = warp_batched_mm(p_hi, u1, spacing_xy).squeeze(0)
        out[:, :, :, qi] = ((1.0 - alpha) * w0 + alpha * w1).cpu().numpy()
    return out


def interpolate_onehot_masks_baseline(
    masks_obs_onehot: np.ndarray,
    z_obs_mm: np.ndarray,
    z_query_mm: np.ndarray,
    mode: str = "linear",
) -> np.ndarray:
    """Linear or cubic B-spline interpolation of observed-slice one-hot masks along physical z."""
    probs = np.asarray(masks_obs_onehot, dtype=np.float32)  # [C, H, W, D_obs]
    # Reuse synthesize_linear_z / synthesize_cubic_bspline_z expecting [H, W, D, T]
    vol = np.transpose(probs, (1, 2, 3, 0))
    if mode == "linear":
        syn = synthesize_linear_z(vol, z_obs_mm, z_query_mm)
    elif mode == "cubic":
        syn = synthesize_cubic_bspline_z(vol, z_obs_mm, z_query_mm)
    else:
        raise ValueError(f"Unknown mask interpolation mode: {mode}")
    return np.transpose(syn, (3, 0, 1, 2))


def masks_to_sdf_2d_stack(
    masks_3d: np.ndarray,
    spacing_xy: tuple[float, float],
    n_classes: int = 4,
    empty_dist_mm: float = 20.0,
) -> np.ndarray:
    """Convert integer label stack [H, W, D] to class-symmetric 2D Signed Distance Fields [C, H, W, D].

    For each slice and class c: SDF = d_out - d_in (in mm; negative inside class c, positive outside).
    Guarantees bit-exact identity argmin_c SDF == masks_3d on observed slices and exact invariance
    to any permutation of class indices 0..n_classes-1.
    """
    m = np.asarray(masks_3d, dtype=np.int32)
    if m.ndim != 3:
        raise ValueError(f"Expected 3D mask stack [H, W, D], got {m.shape}")
    H, W, D = m.shape
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    sdf = np.empty((int(n_classes), H, W, D), dtype=np.float32)
    for d in range(D):
        sl = m[:, :, d]
        for c in range(int(n_classes)):
            fg = sl == c
            if not np.any(fg):
                sdf[c, :, :, d] = float(empty_dist_mm)
            elif np.all(fg):
                sdf[c, :, :, d] = -float(empty_dist_mm)
            else:
                d_out = distance_transform_edt(~fg, sampling=(sy, sx))
                d_in = distance_transform_edt(fg, sampling=(sy, sx))
                sdf[c, :, :, d] = (d_out - d_in).astype(np.float32)
    return sdf


def sdf_to_masks_3d(sdf: np.ndarray) -> np.ndarray:
    """Decode class-symmetric SDF stack [C, H, W, D] to integer labels [H, W, D] via argmin."""
    return np.argmin(np.asarray(sdf, dtype=np.float32), axis=0).astype(np.int32)


@torch.no_grad()
def transport_sdf_masks_3d(
    model: dict,
    sdf_obs: np.ndarray,
    z_query_mm: np.ndarray,
    tau_frame: float,
) -> np.ndarray:
    """Transport observed-slice 2D SDF stacks [C, H, W, D_obs] via the fitted 4D diffeomorphism."""
    return transport_onehot_masks_3d(model, sdf_obs, z_query_mm, tau_frame)


def interpolate_sdf_masks_baseline(
    sdf_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    z_query_mm: np.ndarray,
    mode: str = "linear",
) -> np.ndarray:
    """Shape-based (Raya-Udupa) linear or cubic B-spline interpolation of 2D SDF stacks along z."""
    return interpolate_onehot_masks_baseline(sdf_obs, z_obs_mm, z_query_mm, mode=mode)


# ---------------------------------------------------------------------------
# 6. Zero-training periodic 4D-INR (SIREN) baseline
# ---------------------------------------------------------------------------
def synthesize_siren_4d(
    vol_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    tau_obs: np.ndarray,
    z_query_mm: np.ndarray,
    tau_query: np.ndarray,
    spacing_xy: tuple[float, float],
    *,
    hidden_features: int = 128,
    hidden_layers: int = 3,
    omega_0: float = 15.0,
    steps: int = 300,
    batch_size: int = 16384,
    lr: float = 1e-3,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, dict]:
    """Fit a patient-specific periodic 4D SIREN strictly on observed (z_obs, t_obs) voxels."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    vol = np.asarray(vol_obs, dtype=np.float32)
    H, W, D_obs, T_obs = vol.shape
    z_o = np.asarray(z_obs_mm, dtype=np.float32).reshape(-1)
    z_q = np.asarray(z_query_mm, dtype=np.float32).reshape(-1)
    tau_o = np.asarray(tau_obs, dtype=np.float32).reshape(-1)
    tau_q = np.asarray(tau_query, dtype=np.float32).reshape(-1)

    if z_o.size != D_obs or tau_o.size != T_obs:
        raise ValueError("Observed coordinate lengths do not match vol_obs shape")

    # Normalize intensities strictly on observed voxels
    obs_mean = float(vol.mean())
    obs_std = max(float(vol.std()), 1e-6)
    y_norm_obs = (vol - obs_mean) / obs_std

    # Physical coordinates normalized to [-1, 1] using full physical FOV
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    y_mm = np.linspace(-0.5 * (H - 1) * sy, 0.5 * (H - 1) * sy, H, dtype=np.float32)
    x_mm = np.linspace(-0.5 * (W - 1) * sx, 0.5 * (W - 1) * sx, W, dtype=np.float32)
    z_mid = 0.5 * (float(z_o[0]) + float(z_o[-1]))
    z_half = max(0.5 * (float(z_o[-1]) - float(z_o[0])), 1.0)
    xy_scale = max(0.5 * (H - 1) * sy, 0.5 * (W - 1) * sx, 1.0)

    y_c = y_mm / xy_scale
    x_c = x_mm / xy_scale
    z_o_c = (z_o - z_mid) / z_half
    z_q_c = (z_q - z_mid) / z_half
    cos_o = np.cos(2.0 * np.pi * tau_o).astype(np.float32)
    sin_o = np.sin(2.0 * np.pi * tau_o).astype(np.float32)
    cos_q = np.cos(2.0 * np.pi * tau_q).astype(np.float32)
    sin_q = np.sin(2.0 * np.pi * tau_q).astype(np.float32)

    # Pre-build observed spatial coordinates [H*W, 2]
    gy, gx = np.meshgrid(y_c, x_c, indexing="ij")
    yx_flat = torch.as_tensor(np.stack([gy.reshape(-1), gx.reshape(-1)], axis=-1), device=dev)  # [HW, 2]
    z_o_t = torch.as_tensor(z_o_c, device=dev)
    cos_o_t = torch.as_tensor(cos_o, device=dev)
    sin_o_t = torch.as_tensor(sin_o, device=dev)
    y_obs_t = torch.as_tensor(y_norm_obs.reshape(H * W, D_obs, T_obs), device=dev)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    torch.manual_seed(int(seed))
    model = SIREN(
        in_features=5,
        hidden_features=int(hidden_features),
        hidden_layers=int(hidden_layers),
        out_features=1,
        first_omega_0=float(omega_0),
        hidden_omega_0=float(omega_0),
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(steps), 1))

    n_hw = H * W
    bs = int(batch_size)
    last_loss = 0.0
    for _ in range(int(steps)):
        i_hw = torch.randint(0, n_hw, (bs,), generator=gen).to(dev)
        i_z = torch.randint(0, D_obs, (bs,), generator=gen).to(dev)
        i_t = torch.randint(0, T_obs, (bs,), generator=gen).to(dev)

        coords = torch.cat(
            [
                yx_flat[i_hw],
                z_o_t[i_z].unsqueeze(-1),
                cos_o_t[i_t].unsqueeze(-1),
                sin_o_t[i_t].unsqueeze(-1),
            ],
            dim=-1,
        )
        target = y_obs_t[i_hw, i_z, i_t].unsqueeze(-1)
        opt.zero_grad(set_to_none=True)
        pred = model(coords)
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    # Evaluate on full query grid [H, W, D_q, T_q]
    out = np.empty((H, W, z_q.size, tau_q.size), dtype=np.float32)
    with torch.no_grad():
        for qi in range(z_q.size):
            zc = torch.full((n_hw, 1), float(z_q_c[qi]), device=dev, dtype=torch.float32)
            for ti in range(tau_q.size):
                ct = torch.full((n_hw, 1), float(cos_q[ti]), device=dev, dtype=torch.float32)
                st = torch.full((n_hw, 1), float(sin_q[ti]), device=dev, dtype=torch.float32)
                coords = torch.cat([yx_flat, zc, ct, st], dim=-1)
                pred = model(coords).reshape(H, W).cpu().numpy()
                out[:, :, qi, ti] = pred * obs_std + obs_mean

    return out, {
        "total_seconds": float(time.perf_counter() - t0),
        "final_train_mse": last_loss,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
