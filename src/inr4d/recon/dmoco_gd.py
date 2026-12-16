"""Frozen Forward-Model Diffeomorphic Motion-Compensated LLR-GD (DMoCo-Fwd-GD).

Implements:
  - Low-rank anchored diffeomorphic velocity & scaling-and-squaring flow integration
  - Exact complex adjoints for cubic/bilinear grid-sample warps (FP32 & FP64)
  - Frozen forward-model LLR-GD reconstruction with continuous cardiac phase synthesis
  - Fair post-hoc diffeomorphic flow interpolation baseline

All formulas follow the frozen Phase 3D/3E DMoCo-Fwd-GD specification.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline

from inr4d.recon.multicoil import MultiCoilKTOperator, fft2c_torch
from inr4d.recon.stein_gd import llr_gd_denoise_and_div_torch
from inr4d.recon.vamp import kt_linear_multicoil_recon


DMOCO_FROZEN_CFG = dict(
    mode="frozen",            # {"frozen", "euler_zero_motion", "joint"}
    noise_mode="no_corr",     # {"no_corr", "scalar", "pseudo_replica"}
    rank_k=4,
    grid_ds=4,
    vel_iters=60,
    vel_lr=0.015,
    v_max=0.12,
    ss_steps=5,
    init_iters=12,
    moco_iters=24,
    patch_size=12,
    lipschitz_iters=10,
    step_safety=0.90,
    pseudo_rep_n=6,
)


def _identity_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
    yy = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def _coarse_hw(H: int, W: int, grid_ds: int) -> tuple[int, int]:
    ds = max(int(grid_ds), 1)
    return max(H // ds, 2), max(W // ds, 2)


def scaling_and_squaring(v: torch.Tensor, n_steps: int = 5) -> torch.Tensor:
    """Integrate stationary velocity field `v` [T,2,H,W] via scaling-and-squaring."""
    if v.ndim != 4 or v.shape[1] != 2:
        raise ValueError(f"Expected velocity shape [T,2,H,W], got {tuple(v.shape)}")
    T, _, H, W = v.shape
    base = _identity_grid(H, W, v.device).to(dtype=v.dtype).unsqueeze(0)
    disp = v / float(2 ** int(n_steps))
    for _ in range(int(n_steps)):
        grid = base + disp.permute(0, 2, 3, 1)
        disp = disp + F.grid_sample(
            disp, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
    return disp


def build_anchored_velocity_from_c(
    u_basis: torch.Tensor,
    c_query: torch.Tensor,
    c_ref: torch.Tensor,
    H: int,
    W: int,
    v_max: float = 0.12,
) -> torch.Tensor:
    """Build bounded velocity [Q,2,H,W] anchored so v(c_ref) == 0 identically."""
    c_ref_vec = c_ref.to(device=c_query.device, dtype=c_query.dtype).reshape(1, -1)
    c_anch = c_query - c_ref_vec
    v_c = v_max * torch.tanh(
        torch.einsum("tk,kchw->tchw", c_anch, u_basis) / float(v_max)
    )
    return F.interpolate(v_c, size=(H, W), mode="bilinear", align_corners=True)


def build_anchored_velocity(
    u_basis: torch.Tensor,
    c_temp: torch.Tensor,
    t_ref: int,
    H: int,
    W: int,
    v_max: float = 0.12,
) -> torch.Tensor:
    """Anchored low-rank velocity field [T,2,H,W] with phi_{t_ref} == Id identically."""
    T = c_temp.shape[0]
    if not (0 <= int(t_ref) < T):
        raise ValueError(f"t_ref={t_ref} out of range for T={T}")
    c_anch = c_temp - c_temp[int(t_ref) : int(t_ref) + 1, :]
    v_c = v_max * torch.tanh(
        torch.einsum("tk,kchw->tchw", c_anch, u_basis) / float(v_max)
    )
    return F.interpolate(v_c, size=(H, W), mode="bilinear", align_corners=True)


def warp_complex_fwd(
    z_hwt: torch.Tensor, disp: torch.Tensor, mode: str = "bicubic"
) -> torch.Tensor:
    """Warp complex cine [H,W,T] by displacement [T,2,H,W]; preserves complex64/128."""
    if not z_hwt.is_complex():
        raise TypeError(f"warp_complex_fwd expects complex tensor, got {z_hwt.dtype}")
    rdtype = torch.float64 if z_hwt.dtype == torch.complex128 else torch.float32
    cdtype = torch.complex128 if z_hwt.dtype == torch.complex128 else torch.complex64
    H, W, T = z_hwt.shape
    z_t = z_hwt.permute(2, 0, 1).to(dtype=cdtype)  # [T,H,W]
    z_ri = torch.stack([z_t.real, z_t.imag], dim=1).to(dtype=rdtype)  # [T,2,H,W]
    disp_r = disp.to(device=z_hwt.device, dtype=rdtype)
    base = _identity_grid(H, W, z_hwt.device).to(dtype=rdtype)
    grid = base.unsqueeze(0) + disp_r.permute(0, 2, 3, 1)
    out = F.grid_sample(
        z_ri, grid, mode=mode, padding_mode="border", align_corners=True
    )
    return torch.complex(out[:, 0], out[:, 1]).permute(1, 2, 0).to(dtype=cdtype)


def warp_complex_adjoint(
    g_hwt: torch.Tensor, disp: torch.Tensor, mode: str = "bicubic"
) -> torch.Tensor:
    """Exact VJP adjoint of `warp_complex_fwd` via autograd.grad (FP32/FP64 safe)."""
    if not g_hwt.is_complex():
        raise TypeError(f"warp_complex_adjoint expects complex tensor, got {g_hwt.dtype}")
    rdtype = torch.float64 if g_hwt.dtype == torch.complex128 else torch.float32
    cdtype = torch.complex128 if g_hwt.dtype == torch.complex128 else torch.complex64
    H, W, T = g_hwt.shape
    g_t = g_hwt.permute(2, 0, 1).to(dtype=cdtype)
    g_ri = torch.stack([g_t.real, g_t.imag], dim=1).to(dtype=rdtype)
    disp_r = disp.to(device=g_hwt.device, dtype=rdtype)
    base = _identity_grid(H, W, g_hwt.device).to(dtype=rdtype)
    grid = base.unsqueeze(0) + disp_r.permute(0, 2, 3, 1)
    with torch.enable_grad():
        dummy = torch.zeros_like(g_ri, dtype=rdtype, device=g_hwt.device, requires_grad=True)
        out = F.grid_sample(
            dummy, grid, mode=mode, padding_mode="border", align_corners=True
        )
        grad = torch.autograd.grad(
            out,
            dummy,
            grad_outputs=g_ri,
            retain_graph=False,
            create_graph=False,
        )[0]
    return torch.complex(grad[:, 0], grad[:, 1]).permute(1, 2, 0).to(dtype=cdtype)


def _warp_real_fwd(
    x_hwt: torch.Tensor, disp: torch.Tensor, mode: str = "bicubic"
) -> torch.Tensor:
    """Warp a real volume [H,W,T] by disp [T,2,H,W]."""
    rdtype = x_hwt.dtype if x_hwt.dtype in (torch.float32, torch.float64) else torch.float32
    H, W, T = x_hwt.shape
    x_t = x_hwt.permute(2, 0, 1).unsqueeze(1).to(dtype=rdtype)  # [T,1,H,W]
    disp_r = disp.to(device=x_hwt.device, dtype=rdtype)
    base = _identity_grid(H, W, x_hwt.device).to(dtype=rdtype)
    grid = base.unsqueeze(0) + disp_r.permute(0, 2, 3, 1)
    out = F.grid_sample(
        x_t, grid, mode=mode, padding_mode="border", align_corners=True
    )
    return out.squeeze(1).permute(1, 2, 0)


def _lag_forward(
    op: MultiCoilKTOperator,
    Z: torch.Tensor,
    disp_inv: torch.Tensor,
    remod: torch.Tensor,
) -> torch.Tensor:
    x = warp_complex_fwd(Z, disp_inv, mode="bicubic") * remod
    return op.forward(x)


def _lag_adjoint(
    op: MultiCoilKTOperator,
    r: torch.Tensor,
    disp_inv: torch.Tensor,
    demod: torch.Tensor,
) -> torch.Tensor:
    return warp_complex_adjoint(op.adjoint(r) * demod, disp_inv, mode="bicubic")


def power_iter_lipschitz(
    op: MultiCoilKTOperator,
    disp_inv: torch.Tensor,
    demod: torch.Tensor,
    remod: torch.Tensor,
    n_iters: int = 10,
    seed: int = 0,
) -> tuple[float, float]:
    """Estimate ||W_{inv}^H R^H A^H A R W_{inv}||_2 via power iteration."""
    H, W, T = op.mask.shape
    dev = op.smaps.device
    cdtype = torch.complex128 if op.smaps.dtype == torch.complex128 else torch.complex64
    rdtype = torch.float64 if cdtype == torch.complex128 else torch.float32
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    qr = torch.randn((H, W, T), generator=gen, dtype=rdtype)
    qi = torch.randn((H, W, T), generator=gen, dtype=rdtype)
    q = (torch.complex(qr, qi) / math.sqrt(2.0)).to(device=dev, dtype=cdtype)
    q = q / torch.linalg.norm(q).clamp(min=1e-12)
    demod_c = demod.to(device=dev, dtype=cdtype)
    remod_c = remod.to(device=dev, dtype=cdtype)
    disp_c = disp_inv.to(device=dev, dtype=rdtype)
    L_prev = 0.0
    L_curr = 0.0
    for _ in range(int(n_iters)):
        tq = _lag_adjoint(
            op, _lag_forward(op, q, disp_c, remod_c), disp_c, demod_c
        )
        nrm = torch.linalg.norm(tq).item()
        L_prev, L_curr = L_curr, float(nrm)
        q = tq / max(float(nrm), 1e-12)
    rel_diff = abs(L_curr - L_prev) / max(L_curr, 1e-12)
    return float(L_curr), float(rel_diff)


def estimate_pseudo_replica_noise_map(
    op: MultiCoilKTOperator,
    disp_inv: torch.Tensor,
    demod: torch.Tensor,
    step_lag: float,
    noise_var: float,
    n_rep: int = 6,
    seed: int = 0,
) -> torch.Tensor:
    """Pseudo-replica noise-std map via exact A^H (already contains 1/R_eff diagonal)."""
    C, H, W = op.C, op.H, op.W
    T = op.T
    dev = op.smaps.device
    cdtype = torch.complex128 if op.smaps.dtype == torch.complex128 else torch.complex64
    rdtype = torch.float64 if op.smaps.dtype == torch.complex128 else torch.float32
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    nv = max(float(noise_var), 0.0)
    demod_c = demod.to(device=dev, dtype=cdtype)
    disp_c = disp_inv.to(device=dev, dtype=rdtype)
    acc = torch.zeros((H, W), dtype=rdtype, device=dev)
    n_rep_i = int(n_rep)
    for _ in range(n_rep_i):
        nr = torch.randn((C, H, W, T), generator=gen, dtype=rdtype)
        ni = torch.randn((C, H, W, T), generator=gen, dtype=rdtype)
        n_k = (torch.complex(nr, ni) * math.sqrt(nv / 2.0)).to(device=dev, dtype=cdtype)
        n_adj = op.adjoint(n_k) * demod_c
        n_lag = float(step_lag) * warp_complex_adjoint(
            n_adj, disp_c, mode="bicubic"
        )
        acc = acc + (n_lag.real ** 2 + n_lag.imag ** 2).mean(dim=-1)
        del n_k, n_adj, n_lag
    var_map = acc / float(max(n_rep_i, 1))
    std_map = torch.sqrt(var_map.clamp(min=0.0)).to(dtype=torch.float32)
    std_s = F.avg_pool2d(
        std_map[None, None], kernel_size=5, stride=1, padding=2, count_include_pad=False
    ).squeeze(0).squeeze(0)
    return std_s.to(dtype=torch.float32)


def _d_axis(a: torch.Tensor, axis: int) -> torch.Tensor:
    """First derivative along spatial axis (axis=-1 cols/x, -2 rows/y) with one-sided edges."""
    d = torch.zeros_like(a)
    if axis == -1:
        if a.shape[-1] > 1:
            d[..., 1:-1] = 0.5 * (a[..., 2:] - a[..., :-2])
            d[..., 0] = a[..., 1] - a[..., 0]
            d[..., -1] = a[..., -1] - a[..., -2]
    elif axis == -2:
        if a.shape[-2] > 1:
            d[..., 1:-1, :] = 0.5 * (a[..., 2:, :] - a[..., :-2, :])
            d[..., 0, :] = a[..., 1, :] - a[..., 0, :]
            d[..., -1, :] = a[..., -1, :] - a[..., -2, :]
    else:
        raise ValueError(f"Unsupported axis {axis}")
    return d


def compute_jacobian_and_inv_consistency(
    disp_fwd: torch.Tensor, disp_inv: torch.Tensor
) -> dict:
    """Discrete Jacobian determinant stats and inverse-consistency error in pixels."""
    if disp_fwd.shape != disp_inv.shape or disp_fwd.ndim != 4:
        raise ValueError(
            f"disp_fwd/disp_inv must match [T,2,H,W], got {tuple(disp_fwd.shape)} vs {tuple(disp_inv.shape)}"
        )
    rdtype = torch.float64 if disp_fwd.dtype == torch.float64 else torch.float32
    df = disp_fwd.detach().to(dtype=rdtype)
    di = disp_inv.detach().to(dtype=rdtype)
    T, _, H, W = df.shape
    ux = df[:, 0] * (0.5 * (W - 1)) if W > 1 else torch.zeros_like(df[:, 0])
    uy = df[:, 1] * (0.5 * (H - 1)) if H > 1 else torch.zeros_like(df[:, 1])
    jxx = 1.0 + _d_axis(ux, -1)
    jxy = _d_axis(ux, -2)
    jyx = _d_axis(uy, -1)
    jyy = 1.0 + _d_axis(uy, -2)
    det = (jxx * jyy - jxy * jyx).cpu().numpy().astype(np.float64)

    base = _identity_grid(H, W, di.device).to(dtype=rdtype).unsqueeze(0)
    grid = base + di.permute(0, 2, 3, 1)
    sampled = F.grid_sample(
        df, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    resid = di + sampled
    rx_px = resid[:, 0] * (0.5 * (W - 1)) if W > 1 else torch.zeros_like(resid[:, 0])
    ry_px = resid[:, 1] * (0.5 * (H - 1)) if H > 1 else torch.zeros_like(resid[:, 1])
    err_px = torch.sqrt(rx_px * rx_px + ry_px * ry_px).cpu().numpy().astype(np.float64)
    return {
        "min_det_j": float(np.min(det)),
        "max_det_j": float(np.max(det)),
        "p01": float(np.percentile(det, 1.0)),
        "p05": float(np.percentile(det, 5.0)),
        "p50": float(np.percentile(det, 50.0)),
        "p95": float(np.percentile(det, 95.0)),
        "p99": float(np.percentile(det, 99.0)),
        "fold_pct": float(100.0 * np.mean(det <= 0.0)),
        "inv_cons_mean_px": float(np.mean(err_px)),
        "inv_cons_max_px": float(np.max(err_px)),
    }


def _rank_metrics(P: np.ndarray) -> tuple[float, float]:
    s = np.linalg.svd(P, compute_uv=False)
    s2 = s * s
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0.0, 0.0
    stable = float(tot / max(float(s2[0]), 1e-30))
    p = s2 / tot
    nz = p > 1e-30
    eff = float(np.exp(-np.sum(p[nz] * np.log(p[nz]))))
    return stable, eff


def compute_pre_shrinkage_ranks(
    x_hwt: torch.Tensor,
    roi_box: tuple[int, int, int, int, int, int],
    patch_size: int = 12,
) -> dict:
    """Patch Casorati pre-shrinkage stable/effective ranks (raw and mean-centered)."""
    if torch.is_tensor(x_hwt):
        arr = x_hwt.detach().cpu().numpy().astype(np.complex64)
    else:
        arr = np.asarray(x_hwt, dtype=np.complex64)
    if arr.ndim != 3:
        raise ValueError(f"Expected x_hwt [H,W,T], got {arr.shape}")
    r0, r1, c0, c1, _, _ = roi_box
    roi = arr[int(r0) : int(r1), int(c0) : int(c1), :]
    Psz = int(patch_size)
    Hr, Wr, T = roi.shape
    if Hr < Psz or Wr < Psz:
        raise ValueError(
            f"Heart ROI [{Hr}x{Wr}] smaller than patch_size={Psz}"
        )
    vals = {"stable_rank": [], "eff_rank": [], "dyn_stable_rank": [], "dyn_eff_rank": []}
    for rr in range(0, Hr - Psz + 1, Psz):
        for cc in range(0, Wr - Psz + 1, Psz):
            patch = roi[rr : rr + Psz, cc : cc + Psz, :].reshape(Psz * Psz, T)
            P = patch.astype(np.complex64)
            P_dyn = (P - P.mean(axis=-1, keepdims=True)).astype(np.complex64)
            sr, er = _rank_metrics(P.astype(np.complex128))
            dsr, der = _rank_metrics(P_dyn.astype(np.complex128))
            vals["stable_rank"].append(sr)
            vals["eff_rank"].append(er)
            vals["dyn_stable_rank"].append(dsr)
            vals["dyn_eff_rank"].append(der)
    if not vals["stable_rank"]:
        raise ValueError("No complete patches inside ROI")
    return {k: float(np.mean(v)) for k, v in vals.items()}


def _motion_regularizers(
    u_basis: torch.Tensor, c_temp: torch.Tensor, v_full: torch.Tensor
) -> torch.Tensor:
    du_r = u_basis[:, :, :, 1:] - u_basis[:, :, :, :-1]
    du_c = u_basis[:, :, 1:, :] - u_basis[:, :, :-1, :]
    smooth = du_r.pow(2).mean() + du_c.pow(2).mean()
    div = _d_axis(v_full[:, 0], -1) + _d_axis(v_full[:, 1], -2)
    soft_div = div.pow(2).mean()
    c_next = torch.roll(c_temp, shifts=-1, dims=0)
    c_prev = torch.roll(c_temp, shifts=1, dims=0)
    d2 = c_next - 2.0 * c_temp + c_prev
    temporal_d2 = d2.pow(2).mean()
    l1 = u_basis.abs().mean() + c_temp.abs().mean()
    return 0.01 * smooth + 0.01 * soft_div + 0.01 * temporal_d2 + 1e-4 * l1


def fit_initial_velocity(
    x_init: torch.Tensor,
    t_ref: int,
    rank_k: int = 4,
    grid_ds: int = 4,
    n_iters: int = 60,
    lr: float = 0.015,
    v_max: float = 0.12,
    ss_steps: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit low-rank anchored diffeomorphic velocity to normalized |x_init| magnitude."""
    if not torch.is_tensor(x_init):
        x_init = torch.as_tensor(x_init)
    dev = x_init.device
    if x_init.is_complex():
        mag = x_init.abs().to(dtype=torch.float32)
    else:
        mag = x_init.to(dtype=torch.float32).abs()
    H, W, T = mag.shape
    if not (0 <= int(t_ref) < T):
        raise ValueError(f"t_ref={t_ref} out of range for T={T}")
    scale = mag.max().clamp(min=1e-8)
    mag_n = mag / scale
    ref = mag_n[:, :, int(t_ref)].detach()
    hc, wc = _coarse_hw(H, W, grid_ds)
    gen = torch.Generator(device="cpu").manual_seed(0)
    u0 = 0.05 * torch.randn((int(rank_k), 2, hc, wc), generator=gen)
    c0 = 0.05 * torch.randn((T, int(rank_k)), generator=gen)
    u_basis = u0.to(device=dev, dtype=torch.float32).requires_grad_(True)
    c_temp = c0.to(device=dev, dtype=torch.float32).requires_grad_(True)
    opt = torch.optim.Adam([u_basis, c_temp], lr=float(lr))
    n_it = int(n_iters)
    if n_it <= 0:
        return u_basis.detach(), c_temp.detach()
    ref_b = ref.unsqueeze(-1)
    for _ in range(n_it):
        opt.zero_grad()
        v_full = build_anchored_velocity(
            u_basis, c_temp, int(t_ref), H, W, v_max=float(v_max)
        )
        disp = scaling_and_squaring(v_full, n_steps=int(ss_steps))
        warped = _warp_real_fwd(mag_n, disp, mode="bilinear")
        loss_data = ((warped - ref_b) ** 2).mean() / ref_b.pow(2).mean().clamp(min=1e-8)
        loss = loss_data + _motion_regularizers(u_basis, c_temp, v_full)
        loss.backward()
        opt.step()
    return u_basis.detach(), c_temp.detach()


def _refine_motion_kspace(
    op: MultiCoilKTOperator,
    y_t: torch.Tensor,
    Z_cur: torch.Tensor,
    u_basis: torch.Tensor,
    c_temp: torch.Tensor,
    t_ref: int,
    demod: torch.Tensor,
    remod: torch.Tensor,
    v_max: float,
    ss_steps: int,
    lr: float,
    n_steps: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, W, _ = op.mask.shape
    dev = op.smaps.device
    u_p = u_basis.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True)
    c_p = c_temp.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True)
    Z_d = Z_cur.detach()
    y_masked = torch.where(op.mask.unsqueeze(0), y_t, torch.zeros_like(y_t))
    denom = y_masked.abs().pow(2).sum().clamp(min=1e-12)
    opt = torch.optim.Adam([u_p, c_p], lr=float(lr))
    for _ in range(int(n_steps)):
        opt.zero_grad()
        v = build_anchored_velocity(u_p, c_p, int(t_ref), H, W, v_max=float(v_max))
        disp_inv = scaling_and_squaring(-v, n_steps=int(ss_steps))
        X = warp_complex_fwd(Z_d, disp_inv, mode="bicubic") * remod
        pred = op.forward(X)
        res = pred - y_masked
        loss_dc = (res.real.pow(2) + res.imag.pow(2)).sum() / denom
        loss = loss_dc + _motion_regularizers(u_p, c_p, v)
        loss.backward()
        opt.step()
    return u_p.detach(), c_p.detach()


def _scalar_warp_attenuation(disp_inv: torch.Tensor, H: int, W: int) -> float:
    rdtype = disp_inv.dtype
    base = _identity_grid(H, W, disp_inv.device).to(dtype=rdtype).unsqueeze(0)
    grid = base + disp_inv.permute(0, 2, 3, 1)
    x_px = (grid[..., 0] + 1.0) * 0.5 * max(W - 1, 1)
    y_px = (grid[..., 1] + 1.0) * 0.5 * max(H - 1, 1)
    fx = x_px - torch.floor(x_px)
    fy = y_px - torch.floor(y_px)
    att = torch.mean(((1.0 - fx) ** 2 + fx ** 2) * ((1.0 - fy) ** 2 + fy ** 2))
    return float(att.item())


def _calibrate_noise(
    noise_mode: str,
    op: MultiCoilKTOperator,
    disp_inv: torch.Tensor,
    demod: torch.Tensor,
    step_lag: float,
    noise_var: float,
    v_eff: float,
    g_map_eul: torch.Tensor,
    H: int,
    W: int,
    seed: int,
    pseudo_rep_n: int,
) -> tuple[float, torch.Tensor]:
    if noise_mode == "no_corr":
        return float(v_eff), g_map_eul
    if noise_mode == "scalar":
        att = _scalar_warp_attenuation(disp_inv, H, W)
        return float(v_eff * max(att, 0.4)), g_map_eul
    if noise_mode == "pseudo_replica":
        rep_std = estimate_pseudo_replica_noise_map(
            op,
            disp_inv,
            demod,
            step_lag=float(step_lag),
            noise_var=float(noise_var),
            n_rep=int(pseudo_rep_n),
            seed=int(seed),
        )
        rms = torch.sqrt((rep_std ** 2).mean()).clamp(min=1e-12)
        v_lag = float((rms ** 2).item())
        g_lag = (rep_std / rms).clamp(min=0.4, max=2.5).to(dtype=torch.float32)
        return v_lag, g_lag
    raise ValueError(f"Unsupported noise_mode: {noise_mode}")


def dmoco_fwd_gd_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float = 1.0,
    roi_box: tuple[int, int, int, int, int, int] | None = None,
    mode: str = "frozen",            # "frozen" | "euler_zero_motion" | "joint"
    noise_mode: str = "no_corr",     # "no_corr" | "scalar" | "pseudo_replica"
    patch_size: int = 12,
    init_iters: int = 12,
    moco_iters: int = 24,
    rank_k: int = 4,
    grid_ds: int = 4,
    vel_iters: int = 60,
    vel_lr: float = 0.015,
    v_max: float = 0.12,
    ss_steps: int = 5,
    lipschitz_iters: int = 10,
    step_safety: float = 0.90,
    device: str | torch.device = "cpu",
    seed: int = 0,
    val_mask: np.ndarray | None = None,
    k_val_gt: np.ndarray | None = None,
) -> dict:
    """Frozen Forward-Model Diffeomorphic Motion-Compensated LLR-GD reconstruction."""
    if mode not in ("frozen", "euler_zero_motion", "joint"):
        raise ValueError(f"Unsupported mode: {mode}")
    if noise_mode not in ("no_corr", "scalar", "pseudo_replica"):
        raise ValueError(f"Unsupported noise_mode: {noise_mode}")
    if (val_mask is None) != (k_val_gt is None):
        raise ValueError("val_mask and k_val_gt must be provided together")

    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    H, W, T = m_t.shape
    t_ref = T // 2

    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    v_eff = max(float(noise_var), 1e-10) / math.sqrt(r_eff)
    g_map_eul = op.estimate_g_map(
        gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=int(seed)
    )

    # Stage 1: k-t linear warm-start + Eulerian FISTA
    rng = np.random.default_rng(int(seed))
    x = torch.as_tensor(
        kt_linear_multicoil_recon(k_under, mask, smaps, device=dev),
        dtype=torch.complex64,
        device=dev,
    )
    Ahy = op.adjoint(y_t)
    z_f = x.clone()
    t_f = 1.0
    for _ in range(int(init_iters)):
        grad = op.normal(z_f) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next, _, _ = llr_gd_denoise_and_div_torch(
            z_f - 0.95 * grad,
            noise_var=float(v_eff),
            patch_size=int(patch_size),
            shift=sh,
            g_map=g_map_eul,
            use_fp64=False,
            compute_div=False,
        )
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        z_f = x_next + ((t_f - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_f = t_next
    x_init = x

    # Phase demodulation around static spatial phase
    phi0 = torch.angle(x_init.mean(dim=-1))
    demod = torch.exp(-1j * phi0).unsqueeze(-1)
    remod = torch.exp(1j * phi0).unsqueeze(-1)

    # Stage 2: Motion estimation
    hc, wc = _coarse_hw(H, W, grid_ds)
    if mode == "euler_zero_motion":
        u_basis = torch.zeros((int(rank_k), 2, hc, wc), dtype=torch.float32, device=dev)
        c_temp = torch.zeros((T, int(rank_k)), dtype=torch.float32, device=dev)
        v_full = torch.zeros((T, 2, H, W), dtype=torch.float32, device=dev)
        disp_fwd = torch.zeros_like(v_full)
        disp_inv = torch.zeros_like(v_full)
    else:
        u_basis, c_temp = fit_initial_velocity(
            x_init,
            t_ref,
            rank_k=int(rank_k),
            grid_ds=int(grid_ds),
            n_iters=int(vel_iters),
            lr=float(vel_lr),
            v_max=float(v_max),
            ss_steps=int(ss_steps),
        )
        u_basis = u_basis.to(device=dev, dtype=torch.float32)
        c_temp = c_temp.to(device=dev, dtype=torch.float32)
        v_full = build_anchored_velocity(
            u_basis, c_temp, t_ref, H, W, v_max=float(v_max)
        ).to(dtype=torch.float32)
        disp_fwd = scaling_and_squaring(v_full, n_steps=int(ss_steps))
        disp_inv = scaling_and_squaring(-v_full, n_steps=int(ss_steps))

    # Pre-shrinkage T5 ranks (before LLR shrinkage)
    ranks_t5 = None
    if roi_box is not None:
        x_demod_init = (x_init * demod).detach()
        eul_vol = x_demod_init
        lag_vol = warp_complex_fwd(x_demod_init, disp_fwd, mode="bicubic")
        if T > 1:
            disp_wrong = torch.roll(disp_fwd, shifts=1, dims=0)
        else:
            disp_wrong = disp_fwd
        ctrl_vol = warp_complex_fwd(x_demod_init, disp_wrong, mode="bicubic")
        ranks_t5 = {
            "eul": compute_pre_shrinkage_ranks(eul_vol, roi_box, patch_size=int(patch_size)),
            "lag": compute_pre_shrinkage_ranks(lag_vol, roi_box, patch_size=int(patch_size)),
            "ctrl_wrong_warp": compute_pre_shrinkage_ranks(
                ctrl_vol, roi_box, patch_size=int(patch_size)
            ),
        }

    # Lipschitz constant & step size
    L_v, L_v_rel_diff = power_iter_lipschitz(
        op,
        disp_inv,
        demod,
        remod,
        n_iters=int(lipschitz_iters),
        seed=int(seed),
    )
    step_lag = float(step_safety) / max(float(L_v), 1e-12)

    # Noise calibration
    v_lag, g_lag = _calibrate_noise(
        noise_mode,
        op,
        disp_inv,
        demod,
        step_lag,
        float(noise_var),
        v_eff,
        g_map_eul,
        H,
        W,
        seed,
        int(DMOCO_FROZEN_CFG["pseudo_rep_n"]),
    )

    # Stage 3: Frozen forward-model LLR-GD FISTA on Lagrangian template Z
    x_demod = (x_init * demod).detach()
    Z = warp_complex_fwd(x_demod, disp_fwd, mode="bicubic")
    Zy = Z.clone()
    t_f = 1.0
    y_masked = torch.where(m_t.unsqueeze(0), y_t, torch.zeros_like(y_t))
    for it in range(1, int(moco_iters) + 1):
        if mode == "joint" and it in (8, 16):
            u_basis, c_temp = _refine_motion_kspace(
                op,
                y_t,
                Z,
                u_basis,
                c_temp,
                t_ref,
                demod,
                remod,
                v_max=float(v_max),
                ss_steps=int(ss_steps),
                lr=float(vel_lr),
                n_steps=12,
            )
            with torch.no_grad():
                v_full = build_anchored_velocity(
                    u_basis, c_temp, t_ref, H, W, v_max=float(v_max)
                ).to(dtype=torch.float32)
                disp_fwd = scaling_and_squaring(v_full, n_steps=int(ss_steps))
                disp_inv = scaling_and_squaring(-v_full, n_steps=int(ss_steps))
                L_v, L_v_rel_diff = power_iter_lipschitz(
                    op,
                    disp_inv,
                    demod,
                    remod,
                    n_iters=int(lipschitz_iters),
                    seed=int(seed),
                )
                step_lag = float(step_safety) / max(float(L_v), 1e-12)
                v_lag, g_lag = _calibrate_noise(
                    noise_mode,
                    op,
                    disp_inv,
                    demod,
                    step_lag,
                    float(noise_var),
                    v_eff,
                    g_map_eul,
                    H,
                    W,
                    seed,
                    int(DMOCO_FROZEN_CFG["pseudo_rep_n"]),
                )
                t_f = 1.0
                Zy = Z.clone()
        with torch.no_grad():
            res = _lag_forward(op, Zy, disp_inv, remod) - y_masked
            grad = _lag_adjoint(op, res, disp_inv, demod)
            u = Zy - float(step_lag) * grad
            sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
            Z_next, _, _ = llr_gd_denoise_and_div_torch(
                u,
                noise_var=float(v_lag),
                patch_size=int(patch_size),
                shift=sh,
                g_map=g_lag,
                use_fp64=False,
                compute_div=False,
            )
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
            Zy = Z_next + ((t_f - 1.0) / t_next) * (Z_next - Z)
            Z = Z_next
            t_f = t_next

    Z_lag = Z
    X_final = warp_complex_fwd(Z_lag, disp_inv, mode="bicubic") * remod

    with torch.no_grad():
        pred_k = op.forward(X_final)
        num_tr = torch.linalg.norm((pred_k - y_masked).reshape(-1)).item()
        den_tr = max(torch.linalg.norm(y_masked.reshape(-1)).item(), 1e-12)
        train_k_res = float(num_tr / den_tr)
        val_k_res = None
        if val_mask is not None and k_val_gt is not None:
            vm_t = torch.as_tensor(val_mask, dtype=torch.bool, device=dev)
            kv_t = torch.as_tensor(k_val_gt, dtype=torch.complex64, device=dev)
            op_val = MultiCoilKTOperator(s_t, vm_t)
            y_val_masked = torch.where(vm_t.unsqueeze(0), kv_t, torch.zeros_like(kv_t))
            pred_val = op_val.forward(X_final)
            num_v = torch.linalg.norm((pred_val - y_val_masked).reshape(-1)).item()
            den_v = max(torch.linalg.norm(y_val_masked.reshape(-1)).item(), 1e-12)
            val_k_res = float(num_v / den_v)

    jac = compute_jacobian_and_inv_consistency(disp_fwd, disp_inv)
    elapsed = time.time() - t0

    return {
        "reconstructed": X_final.detach().cpu().numpy().astype(np.complex64),
        "Z_lag": Z_lag.detach().cpu().numpy().astype(np.complex64),
        "u_basis": u_basis.detach().cpu().numpy().astype(np.float32),
        "c_temp": c_temp.detach().cpu().numpy().astype(np.float32),
        "phi0": phi0.detach().cpu().numpy().astype(np.float32),
        "t_ref": int(t_ref),
        "v_max": float(v_max),
        "ss_steps": int(ss_steps),
        "mode": str(mode),
        "noise_mode": str(noise_mode),
        "L_v": float(L_v),
        "L_v_rel_diff": float(L_v_rel_diff),
        "step_lag": float(step_lag),
        "v_lag": float(v_lag),
        "train_k_res": float(train_k_res),
        "val_k_res": val_k_res,
        "jac": jac,
        "ranks_t5": ranks_t5,
        "seconds": float(elapsed),
    }


def _check_times(t: np.ndarray, name: str) -> None:
    if t.ndim != 1 or t.size < 2:
        raise ValueError(f"{name} must be 1D with at least 2 points")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")


def _spline_eval_time(
    values_time_last: np.ndarray,
    measured_times: np.ndarray,
    query_times: np.ndarray,
    T_total: float,
    periodic: bool,
) -> np.ndarray:
    """CubicSpline along last axis from measured_times to query_times."""
    x = np.asarray(measured_times, dtype=np.float64)
    q = np.asarray(query_times, dtype=np.float64)
    y = np.asarray(values_time_last)
    if periodic:
        period_end = float(x[0]) + float(T_total)
        if x[-1] < period_end - 1e-12:
            x_ext = np.concatenate([x, np.array([period_end], dtype=np.float64)])
            y_ext = np.concatenate([y, y[..., :1]], axis=-1)
        elif abs(float(x[-1]) - period_end) <= 1e-9 * max(abs(float(T_total)), 1.0):
            x_ext = x
            y_ext = y.copy()
        else:
            raise ValueError(
                f"measured_times span [{x[0]}, {x[-1]}] incompatible with T_total={T_total}"
            )
        bc = "periodic"
    else:
        x_ext = x
        y_ext = y
        bc = "natural"
    cs = CubicSpline(x_ext, y_ext, axis=-1, bc_type=bc)
    return cs(q)


def synthesize_continuous_phases(
    dmoco_res: dict,
    measured_times: np.ndarray,
    query_times: np.ndarray,
    T_total: float,
    periodic: bool = True,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Synthesize continuous cardiac phases x(r, tau) from frozen DMoCo reconstruction."""
    dev = torch.device(device)
    t_meas = np.asarray(measured_times, dtype=np.float64)
    t_query = np.asarray(query_times, dtype=np.float64)
    _check_times(t_meas, "measured_times")
    _check_times(t_query, "query_times")

    Z_np = np.asarray(dmoco_res["Z_lag"], dtype=np.complex64)
    H, W, Tm = Z_np.shape
    if Tm != t_meas.size:
        raise ValueError(f"Z_lag T={Tm} does not match measured_times len={t_meas.size}")
    c_temp = np.asarray(dmoco_res["c_temp"], dtype=np.float64)
    if c_temp.shape[0] != Tm:
        raise ValueError("c_temp length mismatch with measured_times")
    phi0 = np.asarray(dmoco_res["phi0"], dtype=np.float32)
    u_basis = np.asarray(dmoco_res["u_basis"], dtype=np.float32)
    t_ref = int(dmoco_res["t_ref"])
    if not (0 <= t_ref < Tm):
        raise ValueError(f"t_ref={t_ref} out of range")
    v_max = float(dmoco_res["v_max"])
    ss_steps = int(dmoco_res["ss_steps"])

    # CubicSpline on c_temp -> c_query
    c_q_t = _spline_eval_time(c_temp.T, t_meas, t_query, float(T_total), periodic).T
    c_ref_np = c_temp[t_ref]
    c_q = torch.as_tensor(c_q_t, dtype=torch.float32, device=dev)
    c_ref = torch.as_tensor(c_ref_np, dtype=torch.float32, device=dev)
    u_t = torch.as_tensor(u_basis, dtype=torch.float32, device=dev)
    v_q = build_anchored_velocity_from_c(u_t, c_q, c_ref, H, W, v_max=v_max)
    disp_inv_q = scaling_and_squaring(-v_q, n_steps=ss_steps)

    # CubicSpline on Z_lag.real and Z_lag.imag
    zr = _spline_eval_time(Z_np.real.astype(np.float64), t_meas, t_query, float(T_total), periodic)
    zi = _spline_eval_time(Z_np.imag.astype(np.float64), t_meas, t_query, float(T_total), periodic)
    Z_q = torch.complex(
        torch.as_tensor(zr, dtype=torch.float32, device=dev),
        torch.as_tensor(zi, dtype=torch.float32, device=dev),
    )
    phi0_t = torch.as_tensor(phi0, dtype=torch.float32, device=dev)
    out = torch.exp(1j * phi0_t).unsqueeze(-1) * warp_complex_fwd(
        Z_q, disp_inv_q, mode="bicubic"
    )
    return out.detach().cpu().numpy().astype(np.complex64)


def posthoc_diffeo_flow_interpolate(
    x_frames: np.ndarray,
    measured_times: np.ndarray,
    query_times: np.ndarray,
    T_total: float,
    rank_k: int = 4,
    grid_ds: int = 4,
    vel_iters: int = 60,
    periodic: bool = True,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Fair PostFlow baseline: fit diffeomorphic flow on frames and interpolate at query_times."""
    dev = torch.device(device)
    t_meas = np.asarray(measured_times, dtype=np.float64)
    t_query = np.asarray(query_times, dtype=np.float64)
    _check_times(t_meas, "measured_times")
    _check_times(t_query, "query_times")
    arr = np.asarray(x_frames)
    if arr.ndim != 3:
        raise ValueError(f"Expected x_frames [H,W,T], got {arr.shape}")
    H, W, Tm = arr.shape
    if Tm != t_meas.size:
        raise ValueError(f"x_frames T={Tm} does not match measured_times len={t_meas.size}")
    is_complex = np.iscomplexobj(arr)
    t_ref = Tm // 2
    cfg = DMOCO_FROZEN_CFG
    v_max = float(cfg["v_max"])
    ss_steps = int(cfg["ss_steps"])

    if is_complex:
        x_c = torch.as_tensor(arr, dtype=torch.complex64, device=dev)
        u_basis, c_temp = fit_initial_velocity(
            x_c,
            t_ref,
            rank_k=int(rank_k),
            grid_ds=int(grid_ds),
            n_iters=int(vel_iters),
            lr=float(cfg["vel_lr"]),
            v_max=v_max,
            ss_steps=ss_steps,
        )
        v = build_anchored_velocity(u_basis, c_temp, t_ref, H, W, v_max=v_max)
        disp_fwd = scaling_and_squaring(v, n_steps=ss_steps)
        phi0 = torch.angle(x_c.mean(dim=-1))
        x_demod = x_c * torch.exp(-1j * phi0).unsqueeze(-1)
        Z_post = warp_complex_fwd(x_demod, disp_fwd, mode="bicubic")
        c_np = c_temp.detach().cpu().numpy().astype(np.float64)
        c_q_t = _spline_eval_time(c_np.T, t_meas, t_query, float(T_total), periodic).T
        c_q = torch.as_tensor(c_q_t, dtype=torch.float32, device=dev)
        c_ref = torch.as_tensor(c_np[t_ref], dtype=torch.float32, device=dev)
        v_q = build_anchored_velocity_from_c(
            u_basis.to(device=dev, dtype=torch.float32),
            c_q,
            c_ref,
            H,
            W,
            v_max=v_max,
        )
        disp_inv_q = scaling_and_squaring(-v_q, n_steps=ss_steps)
        Z_post_np = Z_post.detach().cpu().numpy()
        zr = _spline_eval_time(Z_post_np.real.astype(np.float64), t_meas, t_query, float(T_total), periodic)
        zi = _spline_eval_time(Z_post_np.imag.astype(np.float64), t_meas, t_query, float(T_total), periodic)
        Z_q = torch.complex(
            torch.as_tensor(zr, dtype=torch.float32, device=dev),
            torch.as_tensor(zi, dtype=torch.float32, device=dev),
        )
        out = torch.exp(1j * phi0).unsqueeze(-1) * warp_complex_fwd(
            Z_q, disp_inv_q, mode="bicubic"
        )
        return out.detach().cpu().numpy().astype(np.complex64)

    x_r = torch.as_tensor(arr, dtype=torch.float32, device=dev)
    u_basis, c_temp = fit_initial_velocity(
        x_r,
        t_ref,
        rank_k=int(rank_k),
        grid_ds=int(grid_ds),
        n_iters=int(vel_iters),
        lr=float(cfg["vel_lr"]),
        v_max=v_max,
        ss_steps=ss_steps,
    )
    v = build_anchored_velocity(u_basis, c_temp, t_ref, H, W, v_max=v_max)
    disp_fwd = scaling_and_squaring(v, n_steps=ss_steps)
    Z_post = _warp_real_fwd(x_r, disp_fwd, mode="bicubic")
    c_np = c_temp.detach().cpu().numpy().astype(np.float64)
    c_q_t = _spline_eval_time(c_np.T, t_meas, t_query, float(T_total), periodic).T
    c_q = torch.as_tensor(c_q_t, dtype=torch.float32, device=dev)
    c_ref = torch.as_tensor(c_np[t_ref], dtype=torch.float32, device=dev)
    v_q = build_anchored_velocity_from_c(
        u_basis.to(device=dev, dtype=torch.float32),
        c_q,
        c_ref,
        H,
        W,
        v_max=v_max,
    )
    disp_inv_q = scaling_and_squaring(-v_q, n_steps=ss_steps)
    Z_post_np = Z_post.detach().cpu().numpy().astype(np.float64)
    Z_q_np = _spline_eval_time(Z_post_np, t_meas, t_query, float(T_total), periodic)
    Z_q = torch.as_tensor(Z_q_np, dtype=torch.float32, device=dev)
    out = _warp_real_fwd(Z_q, disp_inv_q, mode="bicubic")
    return out.detach().cpu().numpy().astype(np.float32)
