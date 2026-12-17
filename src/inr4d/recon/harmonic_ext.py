"""Phase 4A.1. Modular, gauge-covariant extensions of harmonic SENSE for isolated ablations."""

from __future__ import annotations

import math

import torch
from scipy.ndimage import gaussian_filter

from .harmonic_sense import (
    POOL_SIGMA_PX,
    _cartesian_normal,
    _dot,
    _inputs,
    _pool,
)
from .multicoil import MultiCoilKTOperator
from .stein_gd import llr_gd_denoise_and_div_torch


def _dct_matrix(t: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Orthonormal DCT-II matrix C with C C^T = I_T."""
    idx = torch.arange(t, dtype=dtype, device=device)
    alpha = torch.full((t,), math.sqrt(2.0 / t), dtype=dtype, device=device)
    alpha[0] = math.sqrt(1.0 / t)
    angles = math.pi * torch.outer(idx, idx + 0.5) / float(t)
    return alpha[:, None] * torch.cos(angles)


def _ttransform(x: torch.Tensor, periodic: bool) -> torch.Tensor:
    if periodic:
        return torch.fft.fft(x, dim=-1, norm="ortho")
    c = _dct_matrix(x.shape[-1], x.real.dtype, x.device)
    return torch.complex(x.real @ c.T, x.imag @ c.T)


def _ittransform(z: torch.Tensor, periodic: bool) -> torch.Tensor:
    if periodic:
        return torch.fft.ifft(z, dim=-1, norm="ortho")
    c = _dct_matrix(z.shape[-1], z.real.dtype, z.device)
    return torch.complex(z.real @ c, z.imag @ c)


def _edge_transport(
    smaps: torch.Tensor,
    z0: torch.Tensor,
    variance: float,
    dy: int,
    dx: int,
    use_static_phase: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauge-covariant neighbor transport with singularity-free static-phase gate."""
    overlap = (smaps.conj() * smaps.roll((-dy, -dx), dims=(1, 2))).sum(0)
    valid = overlap.abs() >= 1e-8
    u_base = overlap / overlap.abs().clamp_min(1e-8)
    if not use_static_phase:
        return u_base, valid

    g = u_base.conj() * z0 * z0.roll((-dy, -dx), dims=(0, 1)).conj()
    real_np = gaussian_filter(
        g.real.detach().cpu().numpy(), sigma=POOL_SIGMA_PX, mode="wrap"
    )
    imag_np = gaussian_filter(
        g.imag.detach().cpu().numpy(), sigma=POOL_SIGMA_PX, mode="wrap"
    )
    s_smooth = torch.complex(
        torch.as_tensor(real_np, dtype=smaps.real.dtype, device=smaps.device),
        torch.as_tensor(imag_np, dtype=smaps.real.dtype, device=smaps.device),
    )
    mag = s_smooth.abs()
    gamma = mag / (mag + float(variance))
    ang = torch.where(mag > 1e-12, torch.angle(s_smooth), torch.zeros_like(mag))
    phi = torch.complex(torch.cos(gamma * ang), torch.sin(gamma * ang))
    return u_base * phi, valid


def _precision_ext(
    pilot,
    smaps,
    variance,
    *,
    periodic=True,
    use_static_phase=False,
    per_harmonic_temporal=False,
    use_8_neighbors=False,
    vectorial_edges=False,
):
    t = pilot.shape[-1]
    z = _ttransform(pilot, periodic=periodic)
    k = torch.arange(t, device=z.device)
    dtype = z.real.dtype

    if not per_harmonic_temporal:
        if periodic:
            lap = 4 * torch.sin(math.pi * k.to(dtype) / t).square()
            scale = (t * t - 1) / (12.0 * t)
        else:
            lap = 4 * torch.sin(math.pi * k.to(dtype) / (2.0 * t)).square()
            scale = (t * t - 1) / (6.0 * t)
        power = _pool(
            (pilot - pilot.mean(-1, keepdim=True)).abs().square().mean(-1, keepdim=True)
        )
        diagonal = variance * scale * lap / (power + variance / t)
    else:
        ez = z.abs().square()
        if periodic:
            spec = _pool(0.5 * (ez + ez.index_select(-1, (-k) % t)))
        else:
            spec = _pool(ez)
        diagonal = (variance / (spec + variance)) * (k != 0).to(dtype)

    if not use_8_neighbors:
        neighbors = [(1, 0, 1.0), (0, 1, 1.0)]
        spatial_weight_sum = 2.0
    else:
        neighbors = [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.5), (1, -1, 0.5)]
        spatial_weight_sum = 3.0

    edges = []
    for dy, dx, geo_w in neighbors:
        u_edge, valid = _edge_transport(
            smaps, z[..., 0], variance, dy, dx, use_static_phase=use_static_phase
        )
        transport = u_edge[..., None]
        delta = z - transport * z.roll((-dy, -dx), dims=(0, 1))
        e = delta.abs().square()
        if vectorial_edges:
            local = _pool(e.mean(dim=-1, keepdim=True)).expand_as(e)
        else:
            if periodic:
                local = _pool(0.5 * (e + e.index_select(-1, (-k) % t)))
            else:
                local = _pool(e)
        weight = geo_w * (variance / (variance + local)) * valid[..., None]
        diagonal = diagonal + weight + weight.roll((dy, dx), dims=(0, 1))
        edges.append((dy, dx, weight * transport))

    n_terms = spatial_weight_sum + (k != 0).to(dtype)
    return diagonal / n_terms, [(dy, dx, link / n_terms) for dy, dx, link in edges]


def _graph_ext(z, diagonal, edges):
    out = diagonal * z
    for dy, dx, link in edges:
        out = (
            out
            - link * z.roll((-dy, -dx), dims=(0, 1))
            - (link.conj() * z).roll((dy, dx), dims=(0, 1))
        )
    return out


def _pcg_ext(matvec, b, initial, inv_diag, steps):
    x = initial.clone()
    r = b - matvec(x)
    d = inv_diag * r
    energy = _dot(r, d)
    stop = energy * 1e-12
    it = 0
    for _ in range(int(steps)):
        if energy <= stop:
            break
        q = matvec(d)
        curvature = _dot(d, q)
        if not torch.isfinite(curvature) or curvature <= 0:
            raise FloatingPointError("Invalid curvature in harmonic SENSE")
        alpha = energy / curvature
        x = x + alpha * d
        r = r - alpha * q
        z = inv_diag * r
        new = _dot(r, z)
        d = z + (new / energy) * d
        energy = new
        it += 1
    residual = torch.linalg.vector_norm(b - matvec(x)) / torch.linalg.vector_norm(b).clamp_min(1e-12)
    if not torch.isfinite(residual):
        raise FloatingPointError("Nonfinite harmonic SENSE solution")
    return x, it, float(residual)


@torch.no_grad()
def harmonic_sense_ext(
    k,
    mask,
    smaps,
    pilot,
    noise_var,
    *,
    periodic=True,
    use_static_phase=False,
    per_harmonic_temporal=False,
    use_8_neighbors=False,
    vectorial_edges=False,
    irls_passes=1,
    pcg_steps=28,
    device="cpu",
) -> dict:
    y, m, s, x0 = _inputs(k, mask, smaps, pilot, device)
    if not math.isfinite(noise_var) or noise_var <= 0 or m.shape[-1] < 2:
        raise ValueError("Expected a positive thermal variance and at least two phases")
    if irls_passes < 1:
        raise ValueError("Expected at least one IRLS pass")
    op = MultiCoilKTOperator(s, m)
    normal = _cartesian_normal(op)
    density = m.float().mean()
    data_diag = s.abs().square().sum(0)[..., None] * density
    rhs = _ttransform(op.adjoint(y), periodic=periodic)

    x_cur = x0
    total_its = 0
    rel = None
    for _ in range(int(irls_passes)):
        diagonal, edges = _precision_ext(
            x_cur,
            s,
            float(noise_var),
            periodic=periodic,
            use_static_phase=use_static_phase,
            per_harmonic_temporal=per_harmonic_temporal,
            use_8_neighbors=use_8_neighbors,
            vectorial_edges=vectorial_edges,
        )

        def lhs(z):
            x_img = _ittransform(z, periodic=periodic)
            return (
                _ttransform(normal(x_img), periodic=periodic)
                + _graph_ext(z, diagonal, edges)
            )

        initial = _ttransform(x_cur, periodic=periodic)
        inv_diag = (diagonal + data_diag).clamp_min(1e-10).reciprocal()
        z, n, rel = _pcg_ext(lhs, rhs, initial, inv_diag, pcg_steps)
        x_cur = _ittransform(z, periodic=periodic)
        total_its += n
    return dict(
        reconstructed=x_cur.cpu().numpy(),
        iterations=total_its,
        relative_residual=rel,
        irls_passes=irls_passes,
    )


@torch.no_grad()
def harmonic_pnp_hqs(
    k,
    mask,
    smaps,
    pilot,
    noise_var,
    *,
    outer_iters=2,
    rho_scale=0.15,
    patch_size=12,
    periodic=True,
    use_static_phase=False,
    per_harmonic_temporal=False,
    use_8_neighbors=False,
    vectorial_edges=False,
    pcg_steps=28,
    device="cpu",
    seed=0,
) -> dict:
    y, m, s, x0 = _inputs(k, mask, smaps, pilot, device)
    if not math.isfinite(noise_var) or noise_var <= 0 or m.shape[-1] < 2:
        raise ValueError("Expected a positive thermal variance and at least two phases")
    op = MultiCoilKTOperator(s, m)
    normal = _cartesian_normal(op)
    density = m.float().mean()
    data_diag = s.abs().square().sum(0)[..., None] * density
    y_norm = torch.linalg.vector_norm(y).clamp_min(1e-12)

    def data_residual(x):
        return float((torch.linalg.vector_norm(op.forward(x) - y) / y_norm).item())

    x_best = x0.clone()
    x_cur = x0.clone()
    v_cur = x0.clone()
    best_train_res = data_residual(x0)
    rb = False
    m_done = 0
    ahy = op.adjoint(y)
    rho = float(rho_scale) * float(data_diag.mean().item())

    for m_idx in range(int(outer_iters)):
        diagonal, edges = _precision_ext(
            x_cur,
            s,
            float(noise_var),
            periodic=periodic,
            use_static_phase=use_static_phase,
            per_harmonic_temporal=per_harmonic_temporal,
            use_8_neighbors=use_8_neighbors,
            vectorial_edges=vectorial_edges,
        )
        rho_m = 0.0 if m_idx == 0 else rho
        rhs = _ttransform(ahy + rho_m * v_cur, periodic=periodic)

        def lhs(z):
            x_img = _ittransform(z, periodic=periodic)
            return (
                _ttransform(normal(x_img), periodic=periodic)
                + _graph_ext(z, diagonal, edges)
                + rho_m * z
            )

        initial = _ttransform(x_cur, periodic=periodic)
        inv_diag = (diagonal + data_diag + rho_m).clamp_min(1e-10).reciprocal()
        z, _, _ = _pcg_ext(lhs, rhs, initial, inv_diag, pcg_steps)
        x_new = _ittransform(z, periodic=periodic)
        if not bool(torch.isfinite(x_new).all()):
            rb = True
            break
        res_new = data_residual(x_new)
        if not math.isfinite(res_new) or res_new > 1.25 * max(best_train_res, 1e-6):
            rb = True
            break
        x_cur = x_new
        x_best = x_new
        best_train_res = min(best_train_res, res_new)
        m_done = m_idx + 1
        if m_idx < int(outer_iters) - 1:
            eff_var = (
                float(noise_var)
                * float(density)
                / max(float(density) + rho, 1e-6)
            )
            v_cur, _, _ = llr_gd_denoise_and_div_torch(
                x_cur,
                noise_var=eff_var,
                patch_size=patch_size,
                shift=((m_idx * 3) % patch_size, (m_idx * 5) % patch_size),
            )

    return dict(
        reconstructed=x_best.cpu().numpy(),
        outer_completed=m_done,
        rolled_back=rb,
        train_residual=float(best_train_res),
    )
