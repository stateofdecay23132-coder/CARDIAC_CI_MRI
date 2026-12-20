"""Phase 4A.3. Physical 4D volume synthesis along millimetre coordinates.

Classical / geometric / variational 4D methods only (no INR4D):
  * linear and natural cubic B-spline interpolation along physical z (mm),
  * smooth empirical inter-slice phase alignment + symmetric SVF registration
    with RKHS velocity smoothing,
  * symmetric half-angle VarPro image metamorphosis (transport + topological source),
  * strict zero-leakage multi-coil observation simulator,
  * breath-hold slice-stack alignment estimated from observed data only.

Terminology note: ``estimate_z_phase_transport`` is a smooth empirical inter-slice
phase-alignment heuristic. It is exactly equivariant to global U(1) slice phase
shifts in the high-SNR limit and approximate for slowly varying spatial phase
ramps (smoothing error O(sigma^2 ||grad psi||^2)); it is NOT a strictly locally
U(1)-gauge-covariant fiber-bundle connection.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation

from inr4d.recon.cell_geometry import checked_pullbacks, sampling_grid, summarize_cells
from inr4d.recon.multicoil import (
    _build_coil_noise_cov,
    fft2c_torch,
    make_vista_kt_mask,
)

SVF_STEPS = 6
GAUGE_SIGMA_MM = 3.0
GAUGE_NOISE_FLOOR = 1e-4


# ---------------------------------------------------------------------------
# 1.1 Physical coordinates and helper primitives
# ---------------------------------------------------------------------------
def warp_2dt_mm(
    img: torch.Tensor, disp_mm: torch.Tensor, spacing_xy: tuple[float, float]
) -> torch.Tensor:
    """Backward warp ``img(x + disp(x))`` with displacement in physical mm.

    img: [H, W, T] real or complex tensor; disp_mm: [2, H, W] (dy_mm, dx_mm).
    """
    if not isinstance(img, torch.Tensor):
        img = torch.as_tensor(img)
    if not isinstance(disp_mm, torch.Tensor):
        disp_mm = torch.as_tensor(disp_mm, dtype=img.real.dtype, device=img.device)
    else:
        disp_mm = disp_mm.to(device=img.device, dtype=img.real.dtype)
    if img.ndim != 3 or disp_mm.shape != (2, img.shape[0], img.shape[1]):
        raise ValueError(
            f"Expected img [H,W,T] and disp [2,H,W], got {tuple(img.shape)} "
            f"{tuple(disp_mm.shape)}"
        )
    grid = sampling_grid(disp_mm, spacing_xy)

    def _sample(channels_hwt: torch.Tensor) -> torch.Tensor:
        inp = channels_hwt.permute(2, 0, 1).unsqueeze(0)
        out = F.grid_sample(
            inp,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return out.squeeze(0).permute(1, 2, 0)

    if img.is_complex():
        out = torch.complex(_sample(img.real), _sample(img.imag))
    else:
        out = _sample(img)
    return out


def compose_disp_mm(
    u_mm: torch.Tensor, v_mm: torch.Tensor, spacing_xy: tuple[float, float]
) -> torch.Tensor:
    """Composition ``u(x + v(x)) + v(x)`` in physical mm."""
    u_w = warp_2dt_mm(u_mm.permute(1, 2, 0), v_mm, spacing_xy).permute(2, 0, 1)
    return u_w + v_mm


def integrate_svf_mm(
    v_mm: torch.Tensor,
    alpha: float,
    spacing_xy: tuple[float, float],
    n_steps: int = SVF_STEPS,
) -> torch.Tensor:
    """Scaling-and-squaring exponential map of a stationary velocity field."""
    if not isinstance(v_mm, torch.Tensor):
        v_mm = torch.as_tensor(v_mm)
    if int(n_steps) <= 0:
        return float(alpha) * v_mm
    u = (float(alpha) / float(2 ** int(n_steps))) * v_mm
    for _ in range(int(n_steps)):
        u = compose_disp_mm(u, u, spacing_xy)
    return u


def _central_grad_2d(t: torch.Tensor, dim: int, h: float) -> torch.Tensor:
    """Central differences in the interior, one-sided at borders, divided by h."""
    n = t.shape[dim]
    if n == 1:
        return torch.zeros_like(t)
    if dim == 0:
        edge0 = (t[1:2] - t[0:1]) / h
        edge1 = (t[-1:] - t[-2:-1]) / h
        if n == 2:
            return torch.cat([edge0, edge1], dim=0)
        interior = (t[2:] - t[:-2]) / (2.0 * h)
        return torch.cat([edge0, interior, edge1], dim=0)
    edge0 = (t[:, 1:2] - t[:, 0:1]) / h
    edge1 = (t[:, -1:] - t[:, -2:-1]) / h
    if n == 2:
        return torch.cat([edge0, edge1], dim=1)
    interior = (t[:, 2:] - t[:, :-2]) / (2.0 * h)
    return torch.cat([edge0, interior, edge1], dim=1)


def jacobian_det_mm(
    disp_mm: torch.Tensor, spacing_xy: tuple[float, float]
) -> torch.Tensor:
    """Jacobian determinant [H, W] of a 2D displacement field in physical mm."""
    if not isinstance(disp_mm, torch.Tensor):
        disp_mm = torch.as_tensor(disp_mm)
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    uy, ux = disp_mm[0], disp_mm[1]
    duy_dy = _central_grad_2d(uy, 0, sy)
    duy_dx = _central_grad_2d(uy, 1, sx)
    dux_dy = _central_grad_2d(ux, 0, sy)
    dux_dx = _central_grad_2d(ux, 1, sx)
    return (1.0 + duy_dy) * (1.0 + dux_dx) - duy_dx * dux_dy


def _gaussian_kernel_1d(
    sigma_px: float, max_radius: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor | None:
    if sigma_px <= 1e-8 or max_radius <= 0:
        return None
    radius = min(max(1, int(math.ceil(3.0 * sigma_px))), int(max_radius))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / float(sigma_px)) ** 2)
    return k / k.sum()


def gaussian_smooth_2d_mm(
    field: torch.Tensor, sigma_mm: float, spacing_xy: tuple[float, float]
) -> torch.Tensor:
    """Differentiable separable Gaussian smoothing in physical mm.

    Spatial dimensions are the last two; leading dimensions are channels.
    """
    if not isinstance(field, torch.Tensor):
        field = torch.as_tensor(field)
    if float(sigma_mm) <= 0.0:
        return field
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    H, W = field.shape[-2], field.shape[-1]
    sigma_y = float(sigma_mm) / sy
    sigma_x = float(sigma_mm) / sx
    is_complex = field.is_complex()
    base = field.real if is_complex else field
    dr = base.dtype
    dev = base.device
    lead = base.shape[:-2]
    x = base.reshape(-1, 1, H, W)
    ky = _gaussian_kernel_1d(sigma_y, max(H - 1, 0), dr, dev)
    kx = _gaussian_kernel_1d(sigma_x, max(W - 1, 0), dr, dev)
    if ky is not None:
        r = ky.numel() // 2
        x = F.pad(x, (0, 0, r, r), mode="reflect")
        x = F.conv2d(x, ky.reshape(1, 1, -1, 1))
    if kx is not None:
        r = kx.numel() // 2
        x = F.pad(x, (r, r, 0, 0), mode="reflect")
        x = F.conv2d(x, kx.reshape(1, 1, 1, -1))
    x = x.reshape(*lead, H, W)

    if is_complex:
        # The real and imaginary channels were smoothed together if lead was
        # non-empty; smooth each part separately for exactness.
        re = gaussian_smooth_2d_mm(field.real, sigma_mm, spacing_xy)
        im = gaussian_smooth_2d_mm(field.imag, sigma_mm, spacing_xy)
        return torch.complex(re, im)
    return x


# ---------------------------------------------------------------------------
# 1.2 Smooth empirical inter-slice phase-alignment heuristic
# ---------------------------------------------------------------------------
def estimate_z_phase_transport(
    x0: torch.Tensor,
    x1: torch.Tensor,
    spacing_xy: tuple[float, float],
    noise_floor: float = GAUGE_NOISE_FLOOR,
    sigma_mm: float = GAUGE_SIGMA_MM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth empirical inter-slice phase-alignment heuristic between two slices.

    Exact global U(1) slice-phase equivariance in the high-SNR limit; approximate
    for slowly varying spatial phase ramps with smoothing error
    O(sigma^2 ||grad psi||^2). This is NOT a strictly locally U(1)-gauge-covariant
    fiber-bundle connection.
    """
    if not isinstance(x0, torch.Tensor):
        x0 = torch.as_tensor(x0)
    H, W = x0.shape[0], x0.shape[1]
    if not x0.is_complex():
        return (
            torch.ones((H, W), dtype=x0.dtype, device=x0.device),
            torch.zeros((H, W), dtype=x0.dtype, device=x0.device),
        )
    g = (x0 * x1.conj()).mean(dim=-1)
    sr = gaussian_smooth_2d_mm(g.real, sigma_mm, spacing_xy)
    si = gaussian_smooth_2d_mm(g.imag, sigma_mm, spacing_xy)
    s = torch.complex(sr, si)
    mag = s.abs()
    scale = float(noise_floor) + 1e-8 * (mag.mean() + 1.0)
    gamma = mag / (mag + scale)
    ang = torch.where(mag > 1e-12, torch.angle(s), torch.zeros_like(mag))
    theta_eff = gamma * ang
    u_z = torch.complex(torch.cos(theta_eff), torch.sin(theta_eff))
    return u_z, theta_eff


def _phase_exp(alpha: float, theta_eff: torch.Tensor) -> torch.Tensor:
    return torch.complex(
        torch.cos(float(alpha) * theta_eff), -torch.sin(float(alpha) * theta_eff)
    )


def _symmetric_half_angle_frame(
    w0: torch.Tensor,
    w1: torch.Tensor,
    spacing_xy: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reversal-invariant half-angle midpoint frame for two slices.

    With h = exp(i * theta_eff / 2), define w0_sym = h^* w0 and w1_sym = h w1.
    Under slice swap theta_eff -> -theta_eff, so w0_sym and w1_sym swap and
    r_mid = w1_sym - w0_sym flips sign exactly even for spatially varying phase.
    """
    if not w0.is_complex():
        theta_eff = torch.zeros(
            (w0.shape[0], w0.shape[1]), dtype=w0.dtype, device=w0.device
        )
        return w0, w1, theta_eff
    _, theta_eff = estimate_z_phase_transport(
        w0, w1, spacing_xy,
        noise_floor=GAUGE_NOISE_FLOOR, sigma_mm=GAUGE_SIGMA_MM,
    )
    h = torch.complex(torch.cos(0.5 * theta_eff), torch.sin(0.5 * theta_eff))
    w0_sym = h.conj()[..., None] * w0
    w1_sym = h[..., None] * w1
    return w0_sym, w1_sym, theta_eff


# ---------------------------------------------------------------------------
# 1.3 Classical physical z-baselines
# ---------------------------------------------------------------------------
def synthesize_linear_z(
    vol_obs: np.ndarray, z_obs_mm: np.ndarray, z_query_mm: np.ndarray
) -> np.ndarray:
    """Piecewise linear interpolation along physical z (mm), clamped at ends."""
    vol = np.asarray(vol_obs)
    complex_in = np.iscomplexobj(vol)
    z_o = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    H, W, D, T = vol.shape
    if z_o.size != D:
        raise ValueError("z_obs_mm length must match axis 2 of vol_obs")
    if D == 1:
        out = np.repeat(vol, z_q.size, axis=2)
        return out.astype(np.complex64 if complex_in else np.float32)
    lo = np.clip(np.searchsorted(z_o, z_q, side="right") - 1, 0, D - 2)
    hi = lo + 1
    denom = z_o[hi] - z_o[lo]
    alpha = np.clip((z_q - z_o[lo]) / np.where(denom == 0, 1.0, denom), 0.0, 1.0)
    v_lo = vol[:, :, lo, :]
    v_hi = vol[:, :, hi, :]
    a = alpha[None, None, :, None]
    out = (1.0 - a) * v_lo + a * v_hi
    return out.astype(np.complex64 if complex_in else np.float32)


def synthesize_cubic_bspline_z(
    vol_obs: np.ndarray, z_obs_mm: np.ndarray, z_query_mm: np.ndarray
) -> np.ndarray:
    """Natural cubic B-spline interpolation along physical z (mm)."""
    vol = np.asarray(vol_obs)
    complex_in = np.iscomplexobj(vol)
    z_o = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    D = vol.shape[2]
    if z_o.size != D:
        raise ValueError("z_obs_mm length must match axis 2 of vol_obs")
    if D == 1:
        out = np.repeat(vol, z_q.size, axis=2)
        return out.astype(np.complex64 if complex_in else np.float32)

    def _interp(vals: np.ndarray) -> np.ndarray:
        if D >= 4:
            sp = CubicSpline(z_o, vals, axis=2, bc_type="natural")
        else:
            sp = make_interp_spline(z_o, vals, k=min(D - 1, 2), axis=2)
        return sp(z_q)

    if complex_in:
        out = _interp(vol.real.astype(np.float64)) + 1j * _interp(
            vol.imag.astype(np.float64)
        )
        return out.astype(np.complex64)
    return _interp(vol.astype(np.float64)).astype(np.float32)


def _z_alpha_interval(
    z_obs_mm: np.ndarray, z_query_mm: float, D: int
) -> tuple[int, int, float]:
    """Clamped linear interval (lo, hi, alpha) for one physical z query."""
    if D == 1:
        return 0, 0, 0.0
    if z_query_mm <= z_obs_mm[0]:
        return 0, 1, 0.0
    if z_query_mm >= z_obs_mm[-1]:
        return D - 2, D - 1, 1.0
    hi = int(np.searchsorted(z_obs_mm, z_query_mm, side="right"))
    lo = hi - 1
    denom = z_obs_mm[hi] - z_obs_mm[lo]
    alpha = float((z_query_mm - z_obs_mm[lo]) / denom) if denom != 0 else 0.0
    return lo, hi, float(np.clip(alpha, 0.0, 1.0))


def _synthesize_gauge_linear_z(
    vol_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    z_query_mm: np.ndarray,
    spacing_xy: tuple[float, float],
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Zero-warping pairwise empirical phase alignment + linear z blend."""
    vol = np.asarray(vol_obs)
    z_o = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    if not np.iscomplexobj(vol):
        return synthesize_linear_z(vol, z_o, z_q)
    H, W, D, T = vol.shape
    if z_o.size != D:
        raise ValueError("z_obs_mm length must match axis 2 of vol_obs")
    if D == 1:
        return synthesize_linear_z(vol, z_o, z_q)
    dev = torch.device(device)
    torch_vol = _to_float32_complex64(torch.as_tensor(vol), dev)
    cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for zq in z_q:
            lo, hi, alpha = _z_alpha_interval(z_o, float(zq), D)
            key = (lo, hi)
            if key not in cache:
                x0 = torch_vol[:, :, lo, :]
                x1 = torch_vol[:, :, hi, :]
                u_z, theta_eff = estimate_z_phase_transport(
                    x0, x1, spacing_xy
                )
                cache[key] = (u_z.detach(), theta_eff.detach())
            u_z, theta_eff = cache[key]
            x0 = torch_vol[:, :, lo, :]
            x1 = torch_vol[:, :, hi, :]
            base = (1.0 - alpha) * x0 + alpha * (u_z[..., None] * x1)
            xq = _phase_exp(alpha, theta_eff)[..., None] * base
            outputs.append(xq.detach().cpu().numpy().astype(np.complex64))
    if not outputs:
        return np.zeros((H, W, 0, T), dtype=np.complex64)
    return np.stack(outputs, axis=2).astype(np.complex64)


def _synthesize_gauge_cubic_z(
    vol_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    z_query_mm: np.ndarray,
    spacing_xy: tuple[float, float],
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Zero-warping cumulative empirical phase alignment + cubic B-spline."""
    vol = np.asarray(vol_obs)
    z_o = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    if not np.iscomplexobj(vol):
        return synthesize_cubic_bspline_z(vol, z_o, z_q)
    H, W, D, T = vol.shape
    if z_o.size != D:
        raise ValueError("z_obs_mm length must match axis 2 of vol_obs")
    if D == 1:
        return synthesize_cubic_bspline_z(vol, z_o, z_q)
    dev = torch.device(device)
    torch_vol = _to_float32_complex64(torch.as_tensor(vol), dev)
    cum_theta = torch.zeros((D, H, W), dtype=torch.float32, device=dev)
    with torch.no_grad():
        for d in range(D - 1):
            _, th_d = estimate_z_phase_transport(
                torch_vol[:, :, d, :], torch_vol[:, :, d + 1, :], spacing_xy
            )
            cum_theta[d + 1] = cum_theta[d] + th_d
        unwrapped = torch.empty_like(torch_vol)
        for d in range(D):
            phase = torch.complex(
                torch.cos(cum_theta[d]), torch.sin(cum_theta[d])
            )
            unwrapped[:, :, d, :] = phase[..., None] * torch_vol[:, :, d, :]
    unwrapped_np = unwrapped.detach().cpu().numpy().astype(np.complex64)
    synth_unwrapped = synthesize_cubic_bspline_z(unwrapped_np, z_o, z_q)
    cum_np = cum_theta.detach().cpu().numpy().astype(np.float64)  # [D, H, W]
    Q = z_q.size
    theta_q = np.empty((H, W, Q), dtype=np.float64)
    for qi, zq in enumerate(z_q):
        lo, hi, alpha = _z_alpha_interval(z_o, float(zq), D)
        theta_q[:, :, qi] = (1.0 - alpha) * cum_np[lo] + alpha * cum_np[hi]
    back_phase = np.exp(-1j * theta_q)[:, :, :, None]
    out = back_phase * synth_unwrapped.astype(np.complex128)
    return out.astype(np.complex64)


# ---------------------------------------------------------------------------
# 1.4 Pairwise SVF and VarPro image metamorphosis
# ---------------------------------------------------------------------------
def _strain_reg(
    v_mm: torch.Tensor, spacing_xy: tuple[float, float], dz_mm: float
) -> torch.Tensor:
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    duy_dy = _central_grad_2d(v_mm[0], 0, sy)
    duy_dx = _central_grad_2d(v_mm[0], 1, sx)
    dux_dy = _central_grad_2d(v_mm[1], 0, sy)
    dux_dx = _central_grad_2d(v_mm[1], 1, sx)
    strain = (
        (duy_dy ** 2 + duy_dx ** 2 + dux_dy ** 2 + dux_dx ** 2).mean()
        + 0.02 * (v_mm ** 2).mean()
    )
    return (1.0 / max(float(dz_mm) / 10.0, 0.25)) * strain


def _omega2(
    H: int, W: int, spacing_xy: tuple[float, float], device, dtype
) -> torch.Tensor:
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    fy = torch.fft.fftfreq(H, d=sy, device=device, dtype=dtype)
    fx = torch.fft.fftfreq(W, d=sx, device=device, dtype=dtype)
    ky = 2.0 * math.pi * fy
    kx = 2.0 * math.pi * fx
    return ky[:, None] ** 2 + kx[None, :] ** 2


def _apply_meta_filter(
    field: torch.Tensor,
    spacing_xy: tuple[float, float],
    lam_q: float,
    mu_q: float,
) -> torch.Tensor:
    H, W = field.shape[0], field.shape[1]
    dr = field.real.dtype
    om = _omega2(H, W, spacing_xy, field.device, dr).unsqueeze(-1)
    fhat = torch.fft.fft2(field, dim=(0, 1), norm="ortho")
    out = torch.fft.ifft2(fhat / (1.0 + float(lam_q) + float(mu_q) * om),
                         dim=(0, 1), norm="ortho")
    if not field.is_complex():
        out = out.real
    return out


def _to_float32_complex64(t: torch.Tensor, device) -> torch.Tensor:
    t = t.to(device=device)
    if t.is_complex():
        return t.to(torch.complex64)
    return t.to(torch.float32)


def _downsample_img(x: torch.Tensor, scale: int) -> torch.Tensor:
    H, W, _ = x.shape
    Hc, Wc = max(1, H // int(scale)), max(1, W // int(scale))
    if Hc == H and Wc == W:
        return x

    def _interp_real(a: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            a.permute(2, 0, 1).unsqueeze(0),
            size=(Hc, Wc),
            mode="bilinear",
            align_corners=True,
        )[0].permute(1, 2, 0)

    if x.is_complex():
        return torch.complex(_interp_real(x.real), _interp_real(x.imag))
    return _interp_real(x)


def _upsample_w(w: torch.Tensor, H: int, W: int) -> torch.Tensor:
    if w.shape[-2] == H and w.shape[-1] == W:
        return w
    return F.interpolate(
        w.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=True
    )[0]


def _pair_loss_terms(
    y0: torch.Tensor,
    y1: torch.Tensor,
    v_mm: torch.Tensor,
    spacing_xy: tuple[float, float],
    dz_mm: float,
    objective: str,
    lam_v: float,
    lam_q: float,
    mu_q: float,
):
    u_neg = integrate_svf_mm(v_mm, -0.5, spacing_xy)
    u_pos = integrate_svf_mm(v_mm, 0.5, spacing_xy)
    w0 = warp_2dt_mm(y0, u_neg, spacing_xy)
    w1 = warp_2dt_mm(y1, u_pos, spacing_xy)
    w0_sym, w1_sym, _ = _symmetric_half_angle_frame(
        w0, w1, spacing_xy
    )
    r_mid = w1_sym - w0_sym
    reg = _strain_reg(v_mm, spacing_xy, dz_mm)
    if objective == "svf":
        loss = 0.5 * (r_mid.abs() ** 2).mean() + float(lam_v) * reg
    elif objective == "metamorphosis":
        H, W = r_mid.shape[0], r_mid.shape[1]
        om = _omega2(H, W, spacing_xy, r_mid.device, r_mid.real.dtype).unsqueeze(-1)
        r_hat = torch.fft.fft2(r_mid, dim=(0, 1), norm="ortho")
        ratio = (float(lam_q) + float(mu_q) * om) / (
            1.0 + float(lam_q) + float(mu_q) * om
        )
        e_meta = 0.5 * (ratio * r_hat.abs() ** 2).mean()
        loss = e_meta + float(lam_v) * reg
    else:
        raise ValueError(f"Unknown pair objective: {objective}")
    return loss


def _optimize_multiscale_w(
    y0: torch.Tensor,
    y1: torch.Tensor,
    spacing_xy: tuple[float, float],
    dz_mm: float,
    *,
    objective: str,
    lam_v: float,
    lam_q: float,
    mu_q: float,
    rkhs_sigma_mm: float,
    scales: tuple[int, ...],
    steps: tuple[int, ...],
    lr: float,
    device,
) -> torch.Tensor:
    H, W = y0.shape[0], y0.shape[1]
    scales = tuple(int(s) for s in scales)
    steps = tuple(int(s) for s in steps)
    if len(scales) != len(steps):
        raise ValueError("scales and steps must have the same length")
    if not scales:
        raise ValueError("scales must not be empty")
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])

    def _run_coarse_to_fine(
        phase_obj: str,
        phase_steps: tuple[int, ...],
        init_w: torch.Tensor | None,
    ) -> torch.Tensor | None:
        w_prev = init_w
        for scale, n_steps in zip(scales, phase_steps):
            if int(n_steps) <= 0:
                continue
            y0s = _downsample_img(y0, scale) if scale > 1 else y0
            y1s = _downsample_img(y1, scale) if scale > 1 else y1
            Hc, Wc = y0s.shape[0], y0s.shape[1]
            # align_corners=True preserves the span between voxel centres.
            sp_s = (sx * (W - 1) / (Wc - 1) if Wc > 1 else sx,
                    sy * (H - 1) / (Hc - 1) if Hc > 1 else sy)
            if w_prev is None:
                w = torch.zeros((2, Hc, Wc), dtype=torch.float32, device=device)
            else:
                w = _upsample_w(w_prev, Hc, Wc).clone()
            w.requires_grad_(True)
            opt = torch.optim.Adam([w], lr=float(lr))
            for _ in range(int(n_steps)):
                v_mm = gaussian_smooth_2d_mm(w, rkhs_sigma_mm, sp_s)
                loss = _pair_loss_terms(
                    y0s, y1s, v_mm, sp_s, dz_mm, phase_obj, lam_v, lam_q, mu_q
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            w_prev = w.detach()
        return w_prev

    if objective == "metamorphosis":
        # Stage 1: transport-first SVF coarse-to-fine initialization.
        svf_steps = tuple(
            max(1, int(s) // 2) if int(s) >= 2 else int(s) for s in steps
        )
        meta_steps = tuple(
            int(s) - max(1, int(s) // 2) if int(s) >= 2 else 0 for s in steps
        )
        w_stage1 = _run_coarse_to_fine("svf", svf_steps, None)
        # Stage 2: exact VarPro metamorphosis joint refinement.
        w_prev = _run_coarse_to_fine("metamorphosis", meta_steps, w_stage1)
    else:
        w_prev = _run_coarse_to_fine(objective, steps, None)
    if w_prev is None:
        return torch.zeros((2, H, W), dtype=torch.float32, device=device)
    return _upsample_w(w_prev, H, W)


def _pair_result(
    x0,
    x1,
    spacing_xy: tuple[float, float],
    dz_mm: float,
    *,
    objective: str,
    lam_v: float,
    lam_q: float,
    mu_q: float,
    rkhs_sigma_mm: float,
    scales: tuple[int, ...],
    steps: tuple[int, ...],
    lr: float,
    device,
) -> dict:
    dev = torch.device(device)
    x0_t = _to_float32_complex64(torch.as_tensor(x0), dev)
    x1_t = _to_float32_complex64(torch.as_tensor(x1), dev)
    if x0_t.shape != x1_t.shape or x0_t.ndim != 3:
        raise ValueError("x0 and x1 must both have shape [H, W, T]")
    norm_scale = torch.sqrt(
        0.5 * (x0_t.abs() ** 2 + x1_t.abs() ** 2).mean()
    ).clamp_min(1e-8)
    y0 = x0_t / norm_scale
    y1 = x1_t / norm_scale

    w_full = _optimize_multiscale_w(
        y0, y1, spacing_xy, dz_mm,
        objective=objective, lam_v=lam_v, lam_q=lam_q, mu_q=mu_q,
        rkhs_sigma_mm=rkhs_sigma_mm, scales=scales, steps=steps,
        lr=lr, device=dev,
    )
    v_mm = gaussian_smooth_2d_mm(w_full, rkhs_sigma_mm, spacing_xy)

    with torch.no_grad():
        u_neg = integrate_svf_mm(v_mm, -0.5, spacing_xy)
        u_pos = integrate_svf_mm(v_mm, 0.5, spacing_xy)
        w0 = warp_2dt_mm(y0, u_neg, spacing_xy)
        w1 = warp_2dt_mm(y1, u_pos, spacing_xy)
        w0_sym, w1_sym, _ = _symmetric_half_angle_frame(w0, w1, spacing_xy)
        r_mid = w1_sym - w0_sym
        raw_w0_sym, raw_w1_sym, _ = _symmetric_half_angle_frame(
            y0, y1, spacing_xy
        )
        raw_r = raw_w1_sym - raw_w0_sym
        raw_diff_energy = float(0.5 * (raw_r.abs() ** 2).mean().item())
        residual_energy = float(0.5 * (r_mid.abs() ** 2).mean().item())
        if objective == "metamorphosis":
            q_star = _apply_meta_filter(r_mid, spacing_xy, lam_q, mu_q)
            source_energy = float(0.5 * (q_star.abs() ** 2).mean().item())
        else:
            source_energy = 0.0

        transport_energy = float(0.5 * _strain_reg(v_mm, spacing_xy, dz_mm).item())
        disp_mag = torch.sqrt(v_mm[0] ** 2 + v_mm[1] ** 2)
        disp_mean = float(disp_mag.mean().item())
        disp_max = float(disp_mag.max().item())
        det_neg = jacobian_det_mm(u_neg, spacing_xy)
        det_pos = jacobian_det_mm(u_pos, spacing_xy)
        min_det_j = float(min(det_neg.min().item(), det_pos.min().item()))
        if det_neg.numel() > 1 and det_pos.numel() > 1:
            std_det_j = float(0.5 * (det_neg.std().item() + det_pos.std().item()))
        else:
            std_det_j = 0.0
        folding_frac = float(
            0.5
            * (
                (det_neg <= 0).to(torch.float32).mean().item()
                + (det_pos <= 0).to(torch.float32).mean().item()
            )
        )
        log_j = torch.log(
            torch.cat([det_neg.reshape(-1), det_pos.reshape(-1)]).clamp_min(1e-8)
        )
        log_det_j_mean_abs = float(log_j.abs().mean().item())
        log_det_j_std = float(log_j.std(unbiased=False).item())
        log_det_j_p99_abs = float(torch.quantile(log_j.abs(), 0.99).item())
        max_det_j = float(max(det_neg.max().item(), det_pos.max().item()))
        extreme_deform_frac = float(
            ((det_neg < 0.25) | (det_neg > 4.0)).float().mean().item() * 0.5
            + ((det_pos < 0.25) | (det_pos > 4.0)).float().mean().item() * 0.5
        )
        comp_fwd = compose_disp_mm(u_pos, u_neg, spacing_xy)
        comp_bwd = compose_disp_mm(u_neg, u_pos, spacing_xy)
        ice_fwd = torch.sqrt(comp_fwd[0] ** 2 + comp_fwd[1] ** 2)
        ice_bwd = torch.sqrt(comp_bwd[0] ** 2 + comp_bwd[1] ** 2)
        inv_cons_mean_mm = float(
            0.5 * (ice_fwd.mean().item() + ice_bwd.mean().item())
        )
        inv_cons_max_mm = float(max(ice_fwd.max().item(), ice_bwd.max().item()))
        if raw_diff_energy < 1e-10:
            transport_explained_frac = 1.0
            source_ratio = 0.0
        else:
            transport_explained_frac = float(
                1.0 - residual_energy / max(raw_diff_energy, 1e-12)
            )
            source_ratio = float(source_energy / max(raw_diff_energy, 1e-12))

    diagnostics = {
        "transport_energy": transport_energy,
        "transport_disp_mm_mean": disp_mean,
        "transport_disp_mm_max": disp_max,
        "source_energy": source_energy,
        "raw_diff_energy": raw_diff_energy,
        "residual_energy": residual_energy,
        "transport_explained_frac": transport_explained_frac,
        "source_ratio": source_ratio,
        "min_det_j": min_det_j,
        "std_det_j": std_det_j,
        "folding_frac": folding_frac,
        "log_det_j_mean_abs": log_det_j_mean_abs,
        "log_det_j_std": log_det_j_std,
        "log_det_j_p99_abs": log_det_j_p99_abs,
        "max_det_j": max_det_j,
        "extreme_deform_frac": extreme_deform_frac,
        "inv_cons_mean_mm": inv_cons_mean_mm,
        "inv_cons_max_mm": inv_cons_max_mm,
    }
    return {
        "v_mm": v_mm.detach(),
        "norm_scale": float(norm_scale.item()),
        "diagnostics": diagnostics,
        "spacing_xy": (float(spacing_xy[0]), float(spacing_xy[1])),
        "dz_mm": float(dz_mm),
        "mode": objective,
        "lam_v": float(lam_v),
        "lam_q": float(lam_q),
        "mu_q": float(mu_q),
        "rkhs_sigma_mm": float(rkhs_sigma_mm),
    }


def fit_pair_svf(
    x0,
    x1,
    spacing_xy: tuple[float, float],
    dz_mm: float,
    *,
    lam_v: float = 0.02,
    rkhs_sigma_mm: float = 4.5,
    scales: tuple[int, ...] = (2, 1),
    steps: tuple[int, ...] = (35, 35),
    lr: float = 0.4,
    device: str | torch.device = "cpu",
) -> dict:
    """Fit a symmetric diffeomorphic SVF between two adjacent observed slices."""
    return _pair_result(
        x0, x1, spacing_xy, dz_mm,
        objective="svf", lam_v=lam_v, lam_q=0.0, mu_q=0.0,
        rkhs_sigma_mm=rkhs_sigma_mm, scales=scales, steps=steps,
        lr=lr, device=device,
    )


def fit_pair_metamorphosis(
    x0,
    x1,
    spacing_xy: tuple[float, float],
    dz_mm: float,
    *,
    lam_v: float = 0.02,
    lam_q: float = 1.0,
    mu_q: float = 2.0,
    rkhs_sigma_mm: float = 4.5,
    scales: tuple[int, ...] = (2, 1),
    steps: tuple[int, ...] = (35, 35),
    lr: float = 0.4,
    device: str | torch.device = "cpu",
) -> dict:
    """Fit half-angle reversal-symmetric VarPro image metamorphosis between two slices."""
    return _pair_result(
        x0, x1, spacing_xy, dz_mm,
        objective="metamorphosis", lam_v=lam_v, lam_q=lam_q, mu_q=mu_q,
        rkhs_sigma_mm=rkhs_sigma_mm, scales=scales, steps=steps,
        lr=lr, device=device,
    )


def _synthesize_pair_at_alpha(
    pair_result: dict, x0: torch.Tensor, x1: torch.Tensor, alpha: float,
    *, cell_policy: str = "repair", diagnostics: dict | None = None,
) -> torch.Tensor:
    alpha = float(alpha)
    spacing_xy = pair_result["spacing_xy"]
    v_mm = pair_result["v_mm"].to(device=x0.device, dtype=x0.real.dtype)
    (u_0, u_1), report = checked_pullbacks(
        v_mm, alpha, spacing_xy, integrate_svf_mm, policy=cell_policy
    )
    if diagnostics is not None:
        diagnostics.update(report)
    w0 = warp_2dt_mm(x0, u_0, spacing_xy)
    w1 = warp_2dt_mm(x1, u_1, spacing_xy)
    w0_sym, w1_sym, theta_eff = _symmetric_half_angle_frame(
        w0, w1, spacing_xy
    )
    mid = 0.5 * (w0_sym + w1_sym)
    d_comov = w1_sym - w0_sym
    mode = pair_result["mode"]
    if mode == "svf":
        x_sym = mid + (alpha - 0.5) * d_comov
    elif mode == "metamorphosis":
        q_comov = _apply_meta_filter(
            d_comov, spacing_xy, pair_result["lam_q"], pair_result["mu_q"]
        )
        g_alpha = 1.0 - 2.0 * alpha * (1.0 - alpha)
        x_sym = mid + (alpha - 0.5) * (
            q_comov + g_alpha * (d_comov - q_comov)
        )
    else:
        raise ValueError(f"Unknown pair mode: {mode!r}")
    if x0.is_complex():
        angle = (0.5 - alpha) * theta_eff
        phase_out = torch.complex(torch.cos(angle), torch.sin(angle))
        return phase_out[..., None] * x_sym
    return x_sym


# ---------------------------------------------------------------------------
# 1.5 Slice-stack alignment and full-volume wrappers
# ---------------------------------------------------------------------------
def estimate_slice_stack_alignment(
    vol_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    spacing_xy: tuple[float, float],
    max_shift_mm: float = 6.0,
) -> np.ndarray:
    """Estimate rigid in-plane breath-hold jitter [D_obs, 2] from vol_obs only."""
    vol = np.asarray(vol_obs)
    H, W, D = vol.shape[0], vol.shape[1], vol.shape[2]
    z = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    if z.size != D:
        raise ValueError("z_obs_mm length must match axis 2 of vol_obs")
    if D <= 1:
        return np.zeros((D, 2), dtype=np.float64)
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    mag = np.abs(vol).mean(axis=-1).astype(np.float64)  # [H, W, D]
    max_dy_px = float(max_shift_mm) / sy
    max_dx_px = float(max_shift_mm) / sx
    positions = np.zeros((D, 2), dtype=np.float64)
    for k in range(D - 1):
        ref = mag[:, :, k]
        mov = mag[:, :, k + 1]
        raw_shift, _, _ = phase_cross_correlation(
            ref, mov, upsample_factor=20, normalization="phase"
        )
        # phase_cross_correlation returns the shift mapping mov -> ref; the
        # physical content offset of slice k+1 relative to k is its negative.
        dp_y_px = float(-raw_shift[0])
        dp_x_px = float(-raw_shift[1])
        dp_y_px = float(np.clip(dp_y_px, -max_dy_px, max_dy_px))
        dp_x_px = float(np.clip(dp_x_px, -max_dx_px, max_dx_px))
        positions[k + 1, 0] = positions[k, 0] + dp_y_px * sy
        positions[k + 1, 1] = positions[k, 1] + dp_x_px * sx
    # Remove the full OLS linear trend (oblique LV axis + constant offset),
    # leaving zero-mean, tilt-orthogonal breath-hold jitter.
    design = np.stack([np.ones(D), z], axis=1)
    for c in range(2):
        coef, _, _, _ = np.linalg.lstsq(design, positions[:, c], rcond=None)
        positions[:, c] = positions[:, c] - design @ coef
    return positions


def apply_slice_shifts_mm(
    vol: np.ndarray, shifts_mm: np.ndarray, spacing_xy: tuple[float, float]
) -> np.ndarray:
    """Shift every slice of a [H, W, D, T] volume with warp_2dt_mm."""
    arr = np.asarray(vol)
    is_complex = np.iscomplexobj(arr)
    shifts = np.asarray(shifts_mm, dtype=np.float64)
    H, W, D, T = arr.shape
    if shifts.shape != (D, 2):
        raise ValueError("shifts_mm must have shape [D, 2]")
    out = np.empty_like(arr)
    with torch.no_grad():
        for d in range(D):
            x = torch.as_tensor(arr[:, :, d, :])
            x = _to_float32_complex64(x, torch.device("cpu"))
            disp = torch.zeros((2, H, W), dtype=torch.float32)
            disp[0] = float(shifts[d, 0])
            disp[1] = float(shifts[d, 1])
            y = warp_2dt_mm(x, disp, spacing_xy)
            out[:, :, d, :] = y.numpy().astype(
                np.complex64 if is_complex else np.float32
            )
    return out


def _summary_from_diagnostics(diags: list[dict]) -> dict:
    if not diags:
        return {
            "mean_transport_energy": 0.0,
            "mean_source_energy": 0.0,
            "mean_transport_explained_frac": 0.0,
            "mean_source_ratio": 0.0,
            "min_det_j": 1.0,
            "max_folding_frac": 0.0,
            "std_det_j": 0.0,
            "mean_log_det_j_mean_abs": 0.0,
            "mean_log_det_j_std": 0.0,
            "max_log_det_j_p99_abs": 0.0,
            "max_det_j": 1.0,
            "mean_extreme_deform_frac": 0.0,
            "mean_inv_cons_mean_mm": 0.0,
            "max_inv_cons_max_mm": 0.0,
        }
    return {
        "mean_transport_energy": float(np.mean([d["transport_energy"] for d in diags])),
        "mean_source_energy": float(np.mean([d["source_energy"] for d in diags])),
        "mean_transport_explained_frac": float(
            np.mean([d["transport_explained_frac"] for d in diags])
        ),
        "mean_source_ratio": float(np.mean([d["source_ratio"] for d in diags])),
        "min_det_j": float(min(d["min_det_j"] for d in diags)),
        "max_folding_frac": float(max(d["folding_frac"] for d in diags)),
        "std_det_j": float(np.mean([d["std_det_j"] for d in diags])),
        "mean_log_det_j_mean_abs": float(
            np.mean([d["log_det_j_mean_abs"] for d in diags])
        ),
        "mean_log_det_j_std": float(
            np.mean([d["log_det_j_std"] for d in diags])
        ),
        "max_log_det_j_p99_abs": float(
            max(d["log_det_j_p99_abs"] for d in diags)
        ),
        "max_det_j": float(max(d["max_det_j"] for d in diags)),
        "mean_extreme_deform_frac": float(
            np.mean([d["extreme_deform_frac"] for d in diags])
        ),
        "mean_inv_cons_mean_mm": float(
            np.mean([d["inv_cons_mean_mm"] for d in diags])
        ),
        "max_inv_cons_max_mm": float(
            max(d["inv_cons_max_mm"] for d in diags)
        ),
    }


def synthesize_volume_4d(
    vol_obs: np.ndarray,
    z_obs_mm: np.ndarray,
    z_query_mm: np.ndarray,
    spacing_xy: tuple[float, float],
    *,
    method: str = "gauge_metamorphosis_4d",
    align_stack: bool = False,
    lam_v: float = 0.02,
    lam_q: float = 1.0,
    mu_q: float = 2.0,
    rkhs_sigma_mm: float = 4.5,
    steps: tuple[int, ...] = (35, 35),
    cell_policy: str = "repair",
    device: str | torch.device = "cpu",
) -> dict:
    """Synthesize at physical z coordinates. For warped methods, check each map.

    'repair' enforces local orientation before resampling. 'audit' reports
    the same diagnostics without changing maps, for historical comparisons.
    Existing fit diagnostics still describe the raw midpoint, not these maps.
    Exact matches to acquired z coordinates return the original samples in
    the output dtype and representation, without fitting or resampling them.
    """
    if cell_policy not in ("repair", "audit"):
        raise ValueError("cell_policy must be repair or audit")
    allowed = (
        "linear_z",
        "cubic_bspline_z",
        "linear_z_mag",
        "cubic_bspline_z_mag",
        "gauge_linear_z",
        "gauge_cubic_z",
        "svf_magnitude",
        "metamorphosis_magnitude",
        "gauge_svf_4d",
        "gauge_metamorphosis_4d",
    )
    if method not in allowed:
        raise ValueError(f"Unknown method {method!r}; expected one of {allowed}")
    vol = np.asarray(vol_obs)
    if vol.ndim != 4:
        raise ValueError("vol_obs must have shape [H, W, D_obs, T]")
    H, W, D, T = vol.shape
    z_o = np.asarray(z_obs_mm, dtype=np.float64).reshape(-1)
    z_q = np.asarray(z_query_mm, dtype=np.float64).reshape(-1)
    if z_o.size != D:
        raise ValueError("z_obs_mm length must match axis 2 of vol_obs")
    if D == 0 or not np.isfinite(z_o).all() or np.any(np.diff(z_o) <= 0):
        raise ValueError("z_obs_mm must be finite, nonempty and strictly increasing")
    if not np.isfinite(z_q).all():
        raise ValueError("z_query_mm must be finite")
    if D < 2 and method.startswith("gauge_"):
        raise ValueError("At least two observed slices are required for gauge methods")

    if method in ("svf_magnitude", "metamorphosis_magnitude"):
        mag = np.abs(vol).astype(np.float32)
        target = (
            "gauge_svf_4d" if method == "svf_magnitude"
            else "gauge_metamorphosis_4d"
        )
        return synthesize_volume_4d(
            mag,
            z_o,
            z_q,
            spacing_xy,
            method=target,
            cell_policy=cell_policy,
            align_stack=align_stack,
            lam_v=lam_v,
            lam_q=lam_q,
            mu_q=mu_q,
            rkhs_sigma_mm=rkhs_sigma_mm,
            steps=steps,
            device=device,
        )

    align_source = (
        np.abs(vol).astype(np.float32)
        if method in ("linear_z_mag", "cubic_bspline_z_mag")
        else vol
    )
    # A fractional shift followed by its negative is not the identity for
    # bilinear interpolation. Never put acquired samples through this path.
    # Exact equality keeps arbitrarily close, distinct queries interpolated.
    indices = np.minimum(np.searchsorted(z_o, z_q), D - 1)
    acquired = z_o[indices] == z_q
    z_q = z_q[~acquired]
    out_dtype = np.complex64 if np.iscomplexobj(align_source) else np.float32
    shifts_obs = None
    if align_stack:
        shifts_obs = estimate_slice_stack_alignment(
            align_source, z_o, spacing_xy
        )
    if z_q.size == 0:
        return {
            "synthesized": align_source[:, :, indices, :].astype(out_dtype, copy=False),
            "pair_diagnostics": [],
            "summary": _summary_from_diagnostics([]),
            "query_geometry": {},
            "query_diagnostics": [],
            "align_shifts_mm": shifts_obs,
        }
    work_vol = (
        apply_slice_shifts_mm(align_source, shifts_obs, spacing_xy)
        if align_stack else align_source
    )

    def native_grid(predicted):
        if align_stack:
            shifts_q = np.stack(
                [np.interp(z_q, z_o, shifts_obs[:, c]) for c in range(2)], axis=1
            )
            predicted = apply_slice_shifts_mm(predicted, -shifts_q, spacing_xy)
        if not acquired.any():
            return predicted
        result = np.empty((H, W, acquired.size, T), dtype=out_dtype)
        result[:, :, ~acquired, :] = predicted
        result[:, :, acquired, :] = align_source[:, :, indices[acquired], :]
        return result

    if method in (
        "linear_z",
        "cubic_bspline_z",
        "linear_z_mag",
        "cubic_bspline_z_mag",
        "gauge_linear_z",
        "gauge_cubic_z",
    ):
        if method == "linear_z":
            synth = synthesize_linear_z(work_vol, z_o, z_q)
        elif method == "cubic_bspline_z":
            synth = synthesize_cubic_bspline_z(work_vol, z_o, z_q)
        elif method == "linear_z_mag":
            synth = synthesize_linear_z(
                np.abs(work_vol).astype(np.float32), z_o, z_q
            )
        elif method == "cubic_bspline_z_mag":
            synth = synthesize_cubic_bspline_z(
                np.abs(work_vol).astype(np.float32), z_o, z_q
            )
        elif method == "gauge_linear_z":
            synth = _synthesize_gauge_linear_z(
                work_vol, z_o, z_q, spacing_xy, device=device
            )
        else:
            synth = _synthesize_gauge_cubic_z(
                work_vol, z_o, z_q, spacing_xy, device=device
            )
        return {
            "synthesized": native_grid(synth),
            "pair_diagnostics": [],
            "summary": _summary_from_diagnostics([]),
            "align_shifts_mm": shifts_obs,
        }

    dev = torch.device(device)
    torch_vol = _to_float32_complex64(torch.as_tensor(work_vol), dev)

    pair_cache: dict[tuple[int, int], dict] = {}
    pair_diags: list[dict] = []
    query_diags: list[dict] = []
    outputs: list[np.ndarray] = []

    for zq in z_q:
        lo, hi, alpha = _z_alpha_interval(z_o, float(zq), D)
        key = (lo, hi)
        if key not in pair_cache:
            x0 = torch_vol[:, :, lo, :]
            x1 = torch_vol[:, :, hi, :]
            dz_mm = float(z_o[hi] - z_o[lo])
            if dz_mm <= 0:
                raise ValueError("z_obs_mm must be strictly increasing")
            if method == "gauge_svf_4d":
                res = fit_pair_svf(
                    x0, x1, spacing_xy, dz_mm,
                    lam_v=lam_v, rkhs_sigma_mm=rkhs_sigma_mm,
                    steps=tuple(steps), device=dev,
                )
            else:
                res = fit_pair_metamorphosis(
                    x0, x1, spacing_xy, dz_mm,
                    lam_v=lam_v, lam_q=lam_q, mu_q=mu_q,
                    rkhs_sigma_mm=rkhs_sigma_mm, steps=tuple(steps),
                    device=dev,
                )
            pair_cache[key] = res
            diag = dict(res["diagnostics"])
            diag["z_lo_mm"] = float(z_o[lo])
            diag["z_hi_mm"] = float(z_o[hi])
            pair_diags.append(diag)
        res = pair_cache[key]
        x0 = torch_vol[:, :, lo, :]
        x1 = torch_vol[:, :, hi, :]
        with torch.no_grad():
            query = {"z_mm": float(zq), "z_lo_mm": float(z_o[lo]), "z_hi_mm": float(z_o[hi])}
            x_q = _synthesize_pair_at_alpha(
                res, x0, x1, alpha, cell_policy=cell_policy, diagnostics=query,
            )
            query_diags.append(query)
        outputs.append(x_q.detach().cpu().numpy().astype(out_dtype))

    synth = np.stack(outputs, axis=2)
    del outputs
    return {
        "synthesized": native_grid(synth),
        "pair_diagnostics": pair_diags,
        "summary": _summary_from_diagnostics(pair_diags),
        "query_geometry": summarize_cells(query_diags),
        "query_diagnostics": query_diags,
        "align_shifts_mm": shifts_obs,
    }


# ---------------------------------------------------------------------------
# 1.6 Zero-leakage multi-coil simulator wrapper (Directive 7)
# ---------------------------------------------------------------------------
def simulate_observed_slices_zero_leakage(
    vol_obs: np.ndarray,
    z_obs_idx: np.ndarray,
    *,
    accel: float = 8.0,
    snr_db: float = 20.0,
    n_coils: int = 8,
    coil_corr: float = 0.30,
    base_seed: int = 1000,
    device: str = "cpu",
    t_obs_idx: np.ndarray | None = None,
    T_full: int | None = None,
    calib_vol: np.ndarray | None = None,
) -> list[dict]:
    """Simulate multi-coil k-space using ONLY observed slices/frames/calibration.

    All slice-level physics (sensitivity maps, B0 phase, flow modes, coil noise
    covariance) depends only on ``calib_vol`` and ``(z, base_seed)``. All
    frame-level physics (pulsatile phase at ``tau = t / T_full``, drift, noise)
    depends only on global physical ``(z, t, T_full)`` and a per-frame RNG.
    Hidden slices and hidden frames therefore cannot leak into the intersection
    of observed slices/frames, and spatial-only vs joint spatiotemporal
    observations are bit-identical on their common intersection.
    """
    arr = np.asarray(vol_obs, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError("vol_obs must have shape [H, W, D_obs, T_obs]")
    H, W, D_obs, T_obs = arr.shape
    z_idx = np.asarray(z_obs_idx).astype(int).reshape(-1)
    if z_idx.size != D_obs:
        raise ValueError("z_obs_idx length must match axis 2 of vol_obs")
    if t_obs_idx is None:
        t_idx = np.arange(T_obs, dtype=int)
    else:
        t_idx = np.asarray(t_obs_idx).astype(int).reshape(-1)
        if t_idx.size != T_obs:
            raise ValueError("t_obs_idx length must match axis 3 of vol_obs")
    T_full_int = int(T_obs) if T_full is None else int(T_full)
    if T_full_int <= 0:
        raise ValueError("T_full must be positive")
    if np.any(t_idx < 0) or np.any(t_idx >= T_full_int):
        raise ValueError("t_obs_idx entries must lie in 0..T_full-1")
    if calib_vol is None:
        calib = arr
    else:
        calib = np.asarray(calib_vol, dtype=np.float32)
        if calib.ndim != 4:
            raise ValueError(
                "calib_vol must have shape [H, W, D_obs, T_shared]"
            )
        if calib.shape[:3] != (H, W, D_obs):
            raise ValueError(
                "calib_vol spatial/slice shape must match vol_obs"
            )
        if calib.shape[3] < 1:
            raise ValueError("calib_vol must contain at least one frame")
    fg = calib > np.percentile(calib, 70)
    if np.any(fg):
        ref_sig_rms = float(np.sqrt(np.mean(calib[fg] ** 2)))
    else:
        ref_sig_rms = float(np.sqrt(np.mean(calib ** 2)))
    sigma_w = ref_sig_rms * (10.0 ** (-float(snr_db) / 20.0))

    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij",
    )
    base_mask_full, _ = make_vista_kt_mask(
        H, W, T_full_int, accel=float(accel), pe_axis=0
    )

    out: list[dict] = []
    for i in range(D_obs):
        z = int(z_idx[i])
        calib_slice = calib[:, :, i, :]
        slice_rng = np.random.default_rng(int(base_seed) + 97 * z)

        # Deterministic slice-level spatial fields from calib_vol only.
        c1, c2, c3, c4 = slice_rng.uniform(-1.8, 1.8, size=4)
        phi_b0 = (
            c1 * xx
            + c2 * yy
            + c3 * (xx ** 2 - yy ** 2)
            + c4 * np.sin(1.5 * xx + 1.2 * yy)
        )
        t_std = gaussian_filter(
            np.std(calib_slice, axis=-1), sigma=max(H, W) * 0.03
        )
        p98 = max(float(np.percentile(t_std, 98)), 1e-6)
        dyn_env = np.clip(t_std / p98, 0.0, 1.0).astype(np.float32)
        cy_i, cx_i = np.unravel_index(
            int(np.argmax(gaussian_filter(t_std, sigma=max(H, W) * 0.05))),
            (H, W),
        )
        dy_c = (yy - yy[cy_i, cx_i]) * 4.5
        dx_c = (xx - xx[cy_i, cx_i]) * 4.5
        r2_c = dx_c ** 2 + dy_c ** 2
        psi1, psi2, psi3 = slice_rng.uniform(0.0, 2.0 * np.pi, size=3)
        m1 = dyn_env * np.exp(-0.5 * r2_c) * np.sin(2.4 * dx_c + 1.6 * dy_c)
        m2 = dyn_env * np.exp(-0.35 * r2_c) * np.cos(1.8 * dx_c - 2.6 * dy_c)
        m3 = dyn_env * (np.sin(4.2 * dx_c) * np.cos(4.2 * dy_c))

        # Circular Biot-Savart-like coil array (identical to multicoil.py).
        smaps = np.zeros((n_coils, H, W), dtype=np.complex64)
        radius = 1.28
        for c in range(n_coils):
            ang = 2.0 * np.pi * c / float(n_coils) + slice_rng.uniform(
                -0.08, 0.08
            )
            cx_p, cy_p = radius * math.cos(ang), radius * math.sin(ang)
            dist2 = (xx - cx_p) ** 2 + (yy - cy_p) ** 2 + 0.22
            amp = 1.0 / np.sqrt(dist2)
            c_phase = np.arctan2(yy - cy_p, xx - cx_p) + 0.3 * slice_rng.normal()
            smaps[c] = (amp * np.exp(1j * c_phase)).astype(np.complex64)
        rss = np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
        smaps = (smaps / np.maximum(rss, 1e-12)).astype(np.complex64)
        if coil_corr > 1e-6 and n_coils > 1:
            psi = _build_coil_noise_cov(
                n_coils, coil_corr=coil_corr, rng=slice_rng
            )
            L = np.linalg.cholesky(psi.astype(np.complex128)).astype(
                np.complex64
            )
        else:
            L = None

        # Per-frame exact physical phase at tau = global t / T_full.
        x_gt_frames = np.empty((H, W, T_obs), dtype=np.complex64)
        for j in range(T_obs):
            t_global = int(t_idx[j])
            tau = float(t_global) / float(T_full_int)
            w_cyc = 2.0 * np.pi * tau
            amp_f = 1.10
            phi_flow = amp_f * (
                0.55 * m1 * np.sin(w_cyc + psi1)
                + 0.45 * m2 * np.cos(2.0 * w_cyc + psi2)
                + 0.35 * m3 * np.sin(3.0 * w_cyc + psi3)
            )
            drift = tau - 0.5
            phi_drift = 0.25 * (0.7 * xx - 0.5 * yy) * drift
            phi = (phi_b0 + phi_flow + phi_drift).astype(np.float32)
            mag_frame = arr[:, :, i, j]
            x_gt_frames[:, :, j] = (
                mag_frame * np.exp(1j * phi)
            ).astype(np.complex64)

        s_t = torch.as_tensor(
            smaps, dtype=torch.complex64, device=torch.device(device)
        )
        x_t = torch.as_tensor(
            x_gt_frames, dtype=torch.complex64, device=torch.device(device)
        )
        k_full = np.empty((n_coils, H, W, T_obs), dtype=np.complex64)
        for j in range(T_obs):
            k_clean_j = (
                fft2c_torch(
                    s_t * x_t[:, :, j].unsqueeze(0), dims=(-2, -1)
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.complex64, copy=False)
            )
            t_global = int(t_idx[j])
            noise_rng = np.random.default_rng(
                int(base_seed) + 100003 * z + 997 * t_global
            )
            z_iid = (
                noise_rng.normal(0.0, 1.0, (n_coils, H, W)).astype(np.float32)
                + 1j
                * noise_rng.normal(0.0, 1.0, (n_coils, H, W)).astype(np.float32)
            ) * np.float32(sigma_w / math.sqrt(2.0))
            if L is not None:
                noise = (L @ z_iid.reshape(n_coils, -1)).reshape(
                    n_coils, H, W
                )
            else:
                noise = z_iid
            k_full[:, :, :, j] = (
                k_clean_j + noise.astype(np.complex64)
            ).astype(np.complex64)

        # Frozen make_vista_kt_mask has no seed argument: build the full-T
        # deterministic VISTA mask, apply the per-slice z-seeded temporal
        # permutation (preserving per-frame line counts / acceleration), and
        # slice out the observed global frame indices.
        perm_rng = np.random.default_rng(int(base_seed) + 131 * z)
        perm = perm_rng.permutation(T_full_int)
        mask_full = base_mask_full[:, :, perm]
        mask = mask_full[:, :, t_idx].copy()
        r_eff = float(mask.size / max(float(mask.sum()), 1.0))
        k_under = np.where(mask[None], k_full, 0).astype(np.complex64)
        out.append(
            {
                "z_idx": z,
                "k_under": k_under,
                "mask": mask,
                "x_gt": np.asarray(x_gt_frames, dtype=np.complex64),
                "smaps_gt": np.asarray(smaps, dtype=np.complex64),
                "sigma_w": float(sigma_w),
                "r_eff": r_eff,
            }
        )
    return out
