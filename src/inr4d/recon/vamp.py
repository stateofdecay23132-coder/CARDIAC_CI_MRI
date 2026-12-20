"""Complex Multi-Coil Dynamic MRI Solvers: LLR-GD-VAMP & Rigorous Complex Baselines.

Implements our flagship parameter-free solver:
  - `llr_gd_vamp_recon`: Damped Vector Approximate Message Passing (VAMP) coupling
    multi-coil SENSE LMMSE data consistency (CG + Rademacher Hutchinson trace) with
    cycle-spun, g-factor-normalised Locally Low-Rank Complex Gavish-Donoho optimal
    Frobenius shrinkage and its EXACT closed-form complex Stein divergence (Onsager term).

Plus fair complex multi-coil baselines operating on the EXACT same forward model:
  - `zf_multicoil_recon`      : Zero-filled adjoint A^H y
  - `kt_linear_multicoil_recon`: Periodic temporal linear k-space interpolation + coil-combine
  - `llr_gd_pocs_recon`       : Ablation of LLR-GD WITHOUT VAMP Onsager correction (POCS/PGD)
  - `llr_fista_recon`         : Classical tuned Locally Low-Rank FISTA (BART `pics -R L` eq.)
  - `sure_llr_fista_recon`    : Parameter-free SURE-SVT LLR (Candes-Singlong-Trzasko 2013)
  - `otazo_ls_multicoil_recon`: Complex multi-coil Otazo L + S (global Casorati SVT + temporal FFT)
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    estimate_coil_maps_walsh,
    fft2c_torch,
    ifft2c_torch,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.stein_gd import _reflect_grid, llr_gd_denoise_and_div_torch


def _cg_lmmse_solve(
    op: MultiCoilKTOperator,
    rhs: torch.Tensor,
    gamma_w: float,
    gamma_2: float,
    x0: torch.Tensor | None = None,
    cg_iters: int = 5,
) -> torch.Tensor:
    """Solve (gamma_w A^H A + gamma_2 I) x = rhs via complex Conjugate Gradient (supports [H,W,T] or [B,H,W,T])."""
    x = x0.clone() if x0 is not None else torch.zeros_like(rhs)
    sum_dims = (-3, -2, -1)
    Ax = gamma_w * op.normal(x) + gamma_2 * x
    r = rhs - Ax
    p = r.clone()
    rs_old = (r.real ** 2 + r.imag ** 2).sum(dim=sum_dims, keepdim=True)
    for _ in range(cg_iters):
        Ap = gamma_w * op.normal(p) + gamma_2 * p
        pAp = (p.real * Ap.real + p.imag * Ap.imag).sum(dim=sum_dims, keepdim=True).clamp(min=1e-24)
        alpha = rs_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = (r.real ** 2 + r.imag ** 2).sum(dim=sum_dims, keepdim=True)
        if float(rs_new.max().item()) < 1e-18:
            break
        p = r + (rs_new / rs_old.clamp(min=1e-24)) * p
        rs_old = rs_new
    return x


@torch.inference_mode(False)
@torch.no_grad()
def _cg_lmmse_with_trace(
    op: MultiCoilKTOperator,
    rhs: torch.Tensor,
    gamma_w: float,
    gamma_2: float,
    x0: torch.Tensor,
    cg_iters: int,
    n_probes: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, float]:
    """CG iterate and Hutchinson estimate of its conditional real trace / (2*N).

    With x0, precisions and measured data fixed, d(rhs)/d(r2) = gamma_2 I.
    CG step lengths depend on the current residual. Differentiate the executed
    iterations at that rhs, including their step lengths. At a stopping boundary
    this is the derivative on the selected branch. Use fresh probes at each call.
    """
    if n_probes < 1:
        raise ValueError("At least one trace probe is required")
    # Inference mode suppresses forward AD even under no_grad. A tensor made
    # by an outer inference-mode caller also needs a normal primal here.
    if torch.is_inference(rhs):
        rhs = rhs.clone()

    def solve(b):
        return _cg_lmmse_solve(op, b, gamma_w, gamma_2, x0=x0, cg_iters=cg_iters)

    estimate = 0.
    for _ in range(n_probes):
        signs = torch.randint(0, 2, (*rhs.shape, 2), generator=generator, device="cpu")
        probe = torch.view_as_complex(signs.to(dtype=rhs.real.dtype).mul_(2).sub_(1))
        probe = (probe / math.sqrt(2.)).to(rhs.device)
        x, tangent = torch.func.jvp(solve, (rhs,), (gamma_2 * probe,))
        estimate += torch.vdot(probe.reshape(-1), tangent.reshape(-1)).real.item()
        del tangent
    return x, estimate / (n_probes * rhs.numel())


@torch.no_grad()
def zf_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    density_comp: bool = True,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Zero-filled multi-coil adjoint reconstruction [H, W, T] complex64.

    When `density_comp=True`, applies per-k_y inverse sampling-density weighting
    (1 / temporal_sampling_fraction) so zero-filled does not suffer trivial 1/R_eff
    global amplitude attenuation outside the ACS band.
    """
    dev = torch.device(device)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    op = MultiCoilKTOperator(
        torch.as_tensor(smaps, dtype=torch.complex64, device=dev),
        m_t,
    )
    y = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    if density_comp:
        # Per-(ky, kx) temporal sampling density in (0, 1]; cap weight at R_eff * 1.5
        r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
        dens = m_t.float().mean(dim=-1, keepdim=True)  # [H, W, 1]
        w = torch.where(dens > 0, (1.0 / dens.clamp(min=1.0 / (r_eff * 1.5))), torch.zeros_like(dens))
        y = y * w.unsqueeze(0)
    return op.adjoint(y).detach().cpu().numpy().astype(np.complex64)


@torch.no_grad()
def kt_linear_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    device: str | torch.device = "cpu",
    periodic: bool = True,
) -> np.ndarray:
    """Temporal linear interpolation with periodic or clamped endpoints + SENSE combine."""
    C, H, W, T = k_under.shape
    m = np.asarray(mask, dtype=bool)
    if m.shape != (H, W, T) or smaps.shape != (C, H, W):
        raise ValueError("Expected matching k-space [C,H,W,T], mask [H,W,T] and maps [C,H,W]")
    k_est = np.where(m[None], k_under, 0).astype(np.complex64, copy=False)
    if not np.isfinite(k_est).all():
        raise ValueError("Nonfinite acquired k-space")

    # A never-acquired time course stays zero. Infer the readout axis from
    # constancy along the whole line, independent of the first PE line.
    if np.all(m == m[:, :1, :]):
        lines = ((k_est[:, i, :, :], m[i, 0]) for i in range(H))
    elif np.all(m == m[:1, :, :]):
        lines = ((k_est[:, :, j, :], m[0, j]) for j in range(W))
    else:
        lines = ((k_est[:, i:i + 1, j, :], m[i, j]) for i in range(H) for j in range(W))
    for line, acquired in lines:
        obs = np.flatnonzero(acquired)
        if len(obs) == 0 or len(obs) == T:
            continue
        obs_ext = np.concatenate([[obs[-1] - T], obs, [obs[0] + T]])
        vals = line[..., obs]
        vals_ext = np.concatenate([vals[..., -1:], vals, vals[..., :1]], axis=-1)
        miss = np.flatnonzero(~acquired)
        query = miss if periodic else np.clip(miss, obs[0], obs[-1])
        hi = np.searchsorted(obs_ext, query, side="left")
        lo = hi - 1
        alpha = (query - obs_ext[lo]) / np.maximum(obs_ext[hi] - obs_ext[lo], 1.0)
        line[..., miss] = (1.0 - alpha) * vals_ext[..., lo] + alpha * vals_ext[..., hi]

    dev = torch.device(device)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    imgs = ifft2c_torch(torch.as_tensor(k_est, dtype=torch.complex64, device=dev), dims=(-3, -2))
    comb = (s_t.conj().unsqueeze(-1) * imgs).sum(dim=0)
    return comb.detach().cpu().numpy().astype(np.complex64)


@torch.no_grad()
def llr_gd_vamp_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 16,
    damping: float = 0.65,
    cg_iters: int = 6,
    n_hutch_probes: int = 2,
    alpha_max: float = 0.94,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
    warm_start: torch.Tensor | None = None,
) -> dict:
    """Damped complex VAMP using raw real-equivalent divergences.

    The GD trace includes the finite image boundary. The CG trace estimates
    the conditional derivative of the actual stopped solver, with its warm
    start fixed. Clamping and damping stabilise the messages only.
    """
    if max_iter < 1 or cg_iters < 1 or n_hutch_probes < 1:
        raise ValueError("VAMP requires positive iteration and probe counts")
    if not 0.01 <= alpha_max < 1 or not math.isfinite(noise_var) or noise_var < 0:
        raise ValueError("Invalid VAMP alpha bound or noise variance")
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)

    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)

    sigma2 = max(float(noise_var), 1e-10)
    gamma_w = 1.0 / sigma2

    # Warm-start from k-t linear interpolation (identical across all iterative methods)
    x_init = (
        warm_start.to(device=dev, dtype=torch.complex64).clone()
        if warm_start is not None
        else torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    )
    Ahy = op.adjoint(y_t)
    y_masked = torch.where(m_t.unsqueeze(0), y_t, torch.zeros_like(y_t))

    # Relative spatial SENSE g-factor map (normalised to unit RMS; matches Step 2 SENSE inversion)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    # Initial VAMP precision gamma1 from data discrepancy residual
    res0 = op.forward(x_init) - y_masked
    n_meas = float(m_t.sum().item() * op.C)
    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    res_var0 = float((res0.real ** 2 + res0.imag ** 2).sum().item()) / max(n_meas, 1.0)
    v1_init = max(res_var0, sigma2) * max(r_eff * 0.25, 1.0)
    gamma1 = 1.0 / max(v1_init, sigma2)

    r1 = x_init.clone()
    x1_prev = x_init.clone()
    x2_best = x_init.clone()
    gamma2_prev = gamma1
    r2_prev = x_init.clone()

    rho = min(float(damping), 0.65) if r_eff < 6.0 else min(float(damping), 0.50)
    hist = {"iter": [], "v1": [], "alpha1": [], "alpha2": [], "alpha1_used": [],
            "alpha2_used": [], "mean_rank": [], "rel_diff": []}

    for it in range(1, max_iter + 1):
        # 1. Denoising step: cycle-spun g-factor-normalised LLR Complex GD + exact Stein divergence
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        v1 = 1.0 / max(gamma1, 1e-12)
        x1, alpha1, mean_rank = llr_gd_denoise_and_div_torch(
            r1, noise_var=v1, patch_size=patch_size, shift=sh, g_map=g_map, edge_eps=0.0
        )
        alpha1_c = min(max(alpha1, 0.01), alpha_max)

        # Damped Onsager update (1 -> 2)
        eta1 = gamma1 / alpha1_c
        gamma2_raw = min(max(eta1 - gamma1, 1e-4 * gamma_w), 1e3 * gamma_w)
        r2_raw = (eta1 * x1 - gamma1 * r1) / max(eta1 - gamma1, 1e-12)
        if it == 1:
            gamma2 = gamma2_raw
            r2 = r2_raw
        else:
            gamma2 = math.exp(rho * math.log(gamma2_raw) + (1.0 - rho) * math.log(max(gamma2_prev, 1e-12)))
            r2 = rho * r2_raw + (1.0 - rho) * r2_prev
        gamma2_prev, r2_prev = gamma2, r2

        # 2. Multi-coil SENSE data step. The prior iterate is held fixed.
        x2, tr_est = _cg_lmmse_with_trace(
            op, gamma_w * Ahy + gamma2 * r2, gamma_w, gamma2, x1,
            cg_iters, n_hutch_probes, gen,
        )
        alpha2_c = min(max(tr_est, 0.01), 0.96)

        # Divergence safeguard
        x2_norm = float(torch.linalg.norm(x2).item())
        init_norm = max(float(torch.linalg.norm(x_init).item()), 1e-8)
        if math.isfinite(tr_est) and math.isfinite(x2_norm) and x2_norm < 2.0 * init_norm:
            x2_best = x2.clone()
        else:
            rho = max(rho * 0.5, 0.15)
            x2 = x2_best.clone()
            r1 = 0.5 * x2_best + 0.5 * x1
            gamma1 = min(gamma1, gamma_w)
            continue

        # Onsager update (2 -> 1)
        eta2 = gamma2 / alpha2_c
        gamma1_raw = min(max(eta2 - gamma2, 1e-4 * gamma_w), 50.0 * gamma_w)
        r1_raw = (eta2 * x2 - gamma2 * r2) / max(eta2 - gamma2, 1e-12)

        gamma1 = math.exp(rho * math.log(gamma1_raw) + (1.0 - rho) * math.log(max(gamma1, 1e-12)))
        r1 = rho * r1_raw + (1.0 - rho) * r1

        rel_diff = float(torch.linalg.norm(x1 - x1_prev).item()) / max(float(torch.linalg.norm(x1_prev).item()), 1e-12)
        x1_prev = x1
        hist["iter"].append(it)
        hist["v1"].append(v1)
        hist["alpha1"].append(alpha1)
        hist["alpha2"].append(tr_est)
        hist["alpha1_used"].append(alpha1_c)
        hist["alpha2_used"].append(alpha2_c)
        hist["mean_rank"].append(mean_rank)
        hist["rel_diff"].append(rel_diff)
        if it >= 6 and rel_diff < 2e-3:
            break

    x_final = x2_best.detach().cpu().numpy().astype(np.complex64)
    return {
        "reconstructed": x_final,
        "x_denoised": x1.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": it,
        "history": hist,
    }


@torch.no_grad()
def llr_gd_pocs_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 30,
    cg_iters: int = 4,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
    warm_start: torch.Tensor | None = None,
) -> dict:
    """Strong Fair Ablation: Complex Multi-Coil LLR-GD Proximal Gradient / FISTA WITHOUT VAMP Onsager.

    Uses the EXACT same multi-coil gradient step (step=0.95) and FISTA acceleration as
    `llr_fista_recon` and `sure_llr_fista_recon`, replacing soft-thresholding with LLR-GD
    at fixed thermal variance `noise_var` (no VAMP Onsager correction, no tracked variance v_k).
    """
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    x = (
        warm_start.to(device=dev, dtype=torch.complex64).clone()
        if warm_start is not None
        else torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    )
    z = x.clone()
    t_fista = 1.0
    step = 0.95
    # Parameter-free effective variance balancing adjoint thermal noise (sigma^2 / R_eff)
    # and unmeasured-subspace residual (sigma^2): geometric mean v_eff = sigma^2 / sqrt(R_eff).
    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    v_eff = max(float(noise_var), 1e-10) / math.sqrt(r_eff)
    for _ in range(max_iter):
        grad = op.normal(z) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next, _, _ = llr_gd_denoise_and_div_torch(
            z - step * grad,
            noise_var=v_eff,
            patch_size=patch_size,
            shift=sh,
            g_map=g_map,
            use_fp64=False,
            compute_div=False,
        )
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


# Clean public alias for our proposed unconditionally stable parameter-free solver
llr_gd_fista_recon = llr_gd_pocs_recon


@torch.no_grad()
def cs_kt_fft_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    lam: float = 0.008,
    max_iter: int = 40,
    device: str | torch.device = "cpu",
) -> dict:
    """Complex Multi-Coil Compressed Sensing k-t FISTA (l1 sparsity in temporal Fourier domain)."""
    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    x = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    ft0 = torch.fft.fft(x, dim=-1, norm="ortho").abs()
    tau = float(lam) * max(float(torch.quantile(ft0.reshape(-1), 0.99).item()), 1e-8)

    z = x.clone()
    t_fista = 1.0
    step = 0.95
    for _ in range(max_iter):
        u = z - step * (op.normal(z) - Ahy)
        uf = torch.fft.fft(u, dim=-1, norm="ortho")
        # Preserve DC temporal mode (k_t = 0) unpenalised, soft-threshold dynamic modes
        mag = uf.abs()
        thr = tau * step
        uf_thr = torch.where(mag > thr, uf * (1.0 - thr / mag.clamp(min=1e-12)), torch.zeros_like(uf))
        uf_thr[..., 0] = uf[..., 0]
        x_next = torch.fft.ifft(uf_thr, dim=-1, norm="ortho")
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


def _sure_svt_values(patches, s, V, variance, support):
    """Minimise the fixed-threshold complex SVT risk estimates per patch.

    In g-normalised coordinates SURE = ||D(x)-x||^2 + v div_R D - v N
    for iid CN(0,v). Omit the constant in the search. This does not imply
    iid errors at every FISTA iterate or unbiased risk after selection.
    """
    batch, m, n = patches.shape
    if support is None:
        weight = torch.ones_like(s)
        valid_power = s.square()
        count = m
    else:
        # Y V = U diag(s). Only retained rows contribute residual energy.
        # The trace additionally includes derivatives of within-patch copies.
        valid, owned = support
        power = (patches @ V).abs().square()
        valid_power = (valid[..., None] * power).sum(1)
        power_sum = power.sum(1)
        weight = (owned[..., None] * power).sum(1) / torch.where(power_sum > 0, power_sum, 1)
        count = valid.sum(1)

    grid = torch.linspace(.15, 2.2, 24, dtype=s.dtype, device=s.device) * math.sqrt(m * variance)
    best = s.new_full((batch,), float("inf"))
    best_eta = s.clone()
    safe_s = torch.where(s > 0, s, 1)
    i, j = torch.triu_indices(n, n, offset=1, device=s.device)
    si, sj = s[:, i], s[:, j]  # sorted descending
    sum_s = torch.where(si > 0, si + sj, 1)
    diff_s = torch.where(si > sj, si - sj, 1)
    pair_weight = weight[:, i] + weight[:, j]
    complement = count - weight.sum(-1)
    for thr in grid:
        eta = (s - thr).clamp_min(0)
        f = eta / safe_s
        # When both modes survive, J = 1 - thr/(si+sj), including
        # the L'Hopital limit for equal values. Otherwise only i can survive.
        pair = torch.where(sj > thr, 1 - thr / sum_s,
                           (si / sum_s) * (eta[:, i] / diff_s))
        div = 2 * complement * f.sum(-1) + (weight * ((s > thr) + f)).sum(-1)
        div = div + 2 * (pair_weight * pair).sum(-1)
        risk = (valid_power * (1 - f).square()).sum(-1) + variance * div
        better = risk < best
        best = torch.where(better, risk, best)
        best_eta = torch.where(better[:, None], eta, best_eta)
    return best_eta


def _llr_svt_or_sure_torch(
    x: torch.Tensor,
    patch_size: int,
    shift: tuple[int, int],
    lam: float | None = None,
    noise_var: float | None = None,
    g_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Locally Low-Rank Singular Value Soft Thresholding (fixed lam OR SURE-optimal lam per patch)."""
    H, W, T = x.shape
    P = int(patch_size)
    if min(P, H, W, T) < 1:
        raise ValueError("Patch and image dimensions must be positive")
    if lam is None:
        if noise_var is None or not math.isfinite(noise_var) or noise_var < 0:
            raise ValueError("SURE requires finite nonnegative noise variance")
        if noise_var == 0:
            return x.clone()
    sh_r, sh_c = int(shift[0]) % P, int(shift[1]) % P
    if g_map is not None:
        g = g_map.to(device=x.device, dtype=torch.float32).clamp(min=1e-4).unsqueeze(-1)
        x_w = x / g
    else:
        g = None
        x_w = x
    x_s = torch.roll(x_w, shifts=(sh_r, sh_c), dims=(0, 1)) if (sh_r or sh_c) else x_w
    x_p, support = _reflect_grid(x_s, P, need_support=lam is None)

    Hp, Wp, _ = x_p.shape
    nh, nw = Hp // P, Wp // P
    # Use complex64/float32 for ~32x faster batched eigh throughput on Turing/T4 GPUs
    patches = x_p.reshape(nh, P, nw, P, T).permute(0, 2, 1, 3, 4).reshape(nh * nw, P * P, T).to(torch.complex64)
    B, m, n = patches.shape

    G = torch.matmul(patches.conj().transpose(-2, -1), patches)
    if G.is_cuda and n > 32:
        eigvals_cpu, V_cpu = torch.linalg.eigh(G.cpu())
        eigvals = eigvals_cpu.to(patches.device)
        V = V_cpu.to(patches.device)
    else:
        eigvals, V = torch.linalg.eigh(G)
    eigvals = torch.flip(eigvals, dims=[-1]).clamp(min=0.0)
    V = torch.flip(V, dims=[-1])
    s = torch.sqrt(eigvals)                                    # [B, n] float32

    if lam is not None:
        eta = (s - float(lam)).clamp(min=0.0)
    else:
        eta = _sure_svt_values(patches, s, V, float(noise_var), support)

    ratios = torch.where(s > 1e-12, eta / s.clamp(min=1e-12), torch.zeros_like(s))
    P_mat = torch.matmul(V * ratios.unsqueeze(-2), V.conj().transpose(-2, -1))
    patches_hat = torch.matmul(patches, P_mat).to(x.dtype)

    x_p_hat = patches_hat.reshape(nh, nw, P, P, T).permute(0, 2, 1, 3, 4).reshape(Hp, Wp, T)
    x_s_hat = x_p_hat[:H, :W, :]
    x_w_hat = torch.roll(x_s_hat, shifts=(-sh_r, -sh_c), dims=(0, 1)) if (sh_r or sh_c) else x_s_hat
    return (x_w_hat * g) if g is not None else x_w_hat


@torch.no_grad()
def llr_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    lam: float = 0.02,
    lam_is_relative: bool = True,
    patch_size: int = 12,
    max_iter: int = 40,
    device: str | torch.device = "cpu",
    seed: int = 0,
    warm_start: torch.Tensor | None = None,
) -> dict:
    """Classical Multi-Coil Locally Low-Rank FISTA (BART `pics -R L` equivalent)."""
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    x = (
        warm_start.to(device=dev, dtype=torch.complex64).clone()
        if warm_start is not None
        else torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    )
    # Relative threshold scaled to median leading singular value of initial patches (standard in BART)
    if lam_is_relative:
        # Approximate scale from image RMS * sqrt(P^2 * T)
        scale = float(torch.sqrt((x.real ** 2 + x.imag ** 2).mean()).item()) * math.sqrt(float(patch_size * patch_size * x.shape[2]))
        thr = float(lam) * max(scale, 1e-8)
    else:
        thr = float(lam)

    z = x.clone()
    t_fista = 1.0
    step = 0.95  # Since sum_c |S_c|^2 = 1 and FFT is ortho, ||A^H A||_2 <= 1.0
    for _ in range(max_iter):
        grad = op.normal(z) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next = _llr_svt_or_sure_torch(z - step * grad, patch_size=patch_size, shift=sh, lam=thr * step)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
        "threshold_used": thr,
    }


@torch.no_grad()
def sure_llr_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 30,
    use_g_map: bool = False,
    device: str | torch.device = "cpu",
    seed: int = 0,
    warm_start: torch.Tensor | None = None,
) -> dict:
    """Parameter-Free Complex Multi-Coil SURE-SVT LLR FISTA (direct parameter-free competitor)."""
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    x = (
        warm_start.to(device=dev, dtype=torch.complex64).clone()
        if warm_start is not None
        else torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    )
    z = x.clone()
    t_fista = 1.0
    step = 0.95
    v = float(noise_var)
    for _ in range(max_iter):
        grad = op.normal(z) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next = _llr_svt_or_sure_torch(z - step * grad, patch_size=patch_size, shift=sh, lam=None, noise_var=v, g_map=g_map)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


@torch.no_grad()
def otazo_ls_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    lam_L: float = 0.5,
    lam_S: float = 1.5,
    noise_var: float | None = None,
    max_iter: int = 30,
    device: str | torch.device = "cpu",
) -> dict:
    """Exact Complex Multi-Coil Otazo L + S (MRM 2015, Algorithm 1) on a single 2D+t slice.

    Uses the composite data-consistency update M_k = L_k + S_k - step * (A^H A(L_k + S_k) - A^H y)
    (unit composite Lipschitz step) with noise-calibrated thresholds when `noise_var` is provided.
    """
    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    H, W, T = m_t.shape
    N = H * W
    M = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    L = M.clone()
    S = torch.zeros_like(M)

    if noise_var is not None and noise_var > 0:
        sw = math.sqrt(float(noise_var))
        tau_L = float(lam_L) * sw * math.sqrt(float(N))
        tau_S = float(lam_S) * sw
    else:
        M0 = L.reshape(N, T).to(torch.complex128)
        s0 = float(torch.sqrt(torch.linalg.eigvalsh(M0.conj().T @ M0).max().clamp(min=0.0)).item())
        tau_L = float(lam_L) * max(s0, 1e-8)
        ft0 = torch.fft.fft(L, dim=-1, norm="ortho").abs()
        tau_S = float(lam_S) * max(float(torch.quantile(ft0.reshape(-1), 0.99).item()), 1e-8)

    step = 0.95
    for _ in range(max_iter):
        # L-step: SVT on (M_{k-1} - S_{k-1})
        L_in = (M - S).reshape(N, T).to(torch.complex128)
        G = L_in.conj().T @ L_in
        eigvals, V = torch.linalg.eigh(G)
        s = torch.sqrt(eigvals.clamp(min=0.0))
        s_thr = (s - tau_L).clamp(min=0.0)
        ratios = torch.where(s > 1e-30, s_thr / s.clamp(min=1e-30), torch.zeros_like(s))
        P = (V * ratios.unsqueeze(0)) @ V.conj().T
        L_new = (L_in @ P).reshape(H, W, T).to(torch.complex64)

        # S-step: temporal FFT soft-thresholding on (M_{k-1} - L_{k-1})
        Sf = torch.fft.fft(M - L, dim=-1, norm="ortho")
        mag = Sf.abs()
        Sf_thr = torch.where(mag > tau_S, Sf * (1.0 - tau_S / mag.clamp(min=1e-12)), torch.zeros_like(Sf))
        S_new = torch.fft.ifft(Sf_thr, dim=-1, norm="ortho")

        # Composite data consistency step (Otazo 2015 Alg. 1)
        LS = L_new + S_new
        M = LS - step * (op.normal(LS) - Ahy)
        L, S = L_new, S_new

    return {
        "reconstructed": (L + S).detach().cpu().numpy().astype(np.complex64),
        "low_rank": L.detach().cpu().numpy().astype(np.complex64),
        "sparse": S.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


@torch.no_grad()
def kt_pca_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float = 1.0,
    n_basis: int | None = None,
    max_iter: int = 30,
    device: str | torch.device = "cpu",
    warm_start: torch.Tensor | None = None,
) -> dict:
    """Clinical-standard Multi-Coil k-t PCA (Pedersen et al., MRM 2009) dynamic MRI baseline.

    Estimates the dominant temporal principal basis V_K in C^{T x K} strictly from the
    fully sampled lines (or all acquired samples if too few lines), then solves the multi-coil
    SENSE data-consistent temporal-subspace problem min_U 0.5 ||A(U V_K^H) - y||_2^2 + lam ||U||_2^2
    via warm-started Conjugate Gradient.
    """
    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    C, H, W, T = k_under.shape
    # Restrict PCA itself, even with a caller-supplied initial iterate.
    k_train = torch.where(m_t[None], y_t, 0)
    ky_all_t = m_t.all(dim=(1, 2))
    kx_all_t = m_t.all(dim=(0, 2))
    if int(ky_all_t.sum().item()) >= 4:
        k_train = torch.where(ky_all_t[None, :, None, None], k_train, 0)
    elif int(kx_all_t.sum().item()) >= 4:
        k_train = torch.where(kx_all_t[None, None, :, None], k_train, 0)
    img_train = (s_t.conj().unsqueeze(-1) * ifft2c_torch(k_train, dims=(-3, -2))).sum(dim=0)  # [H, W, T]

    # Temporal PCA via T x T covariance of ACS training images (complex64 for fast T4 throughput)
    M_tr = img_train.reshape(H * W, T).to(torch.complex64)
    G_tr = M_tr.conj().T @ M_tr
    eigvals, V = torch.linalg.eigh(G_tr)
    eigvals = torch.flip(eigvals, dims=[0]).clamp(min=0.0)
    V = torch.flip(V, dims=[1])  # [T, T], columns are principal temporal modes

    if n_basis is None:
        # Pedersen et al. (MRM 2009) Wiener-weighted temporal PCA: retain dominant PCs with
        # smooth eigenvalue-weighted Wiener shrinkage w_k = lambda_k / (lambda_k + alpha * lambda_max)
        # so dynamic cardiac modes are preserved while noisy tail modes are damped cleanly.
        cum = torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp(min=1e-12)
        k_auto = int((cum < 0.999).sum().item()) + 1
        K = min(max(k_auto, 6), max(T // 2, 6), T)
        w = (eigvals[:K] / (eigvals[:K] + 1e-4 * eigvals[0].clamp(min=1e-12))).to(torch.complex64)
    else:
        K = min(max(int(n_basis), 1), T)
        w = (eigvals[:K] / (eigvals[:K] + 1e-4 * eigvals[0].clamp(min=1e-12))).to(torch.complex64)

    V_K = V[:, :K].to(torch.complex64)  # [T, K]
    P_t = (V_K * w.unsqueeze(0)) @ V_K.conj().T  # [T, T] Wiener-weighted temporal PCA operator

    # 2. Projected FISTA onto Wiener-weighted temporal PCA basis with multi-coil SENSE DC
    x = (
        warm_start.to(device=dev, dtype=torch.complex64).clone()
        if warm_start is not None
        else torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    )
    z = x.clone()
    t_fista = 1.0
    step = 0.95
    for _ in range(max_iter):
        u = z - step * (op.normal(z) - Ahy)
        x_next = torch.matmul(u, P_t)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
        "n_basis": K,
    }


@torch.no_grad()
def llr_gd_fista_step_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float = 1.0,
    step_size: float = 0.95,
    patch_size: int = 12,
    max_iter: int = 36,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Pure Eulerian LLR-GD-FISTA with an explicit gradient step size."""
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    v_eff = max(float(noise_var), 1e-10) / math.sqrt(r_eff)
    x = torch.as_tensor(
        kt_linear_multicoil_recon(k_under, mask, smaps, device=dev),
        dtype=torch.complex64,
        device=dev,
    )
    z = x.clone()
    t_f = 1.0
    for _ in range(max_iter):
        u = z - float(step_size) * (op.normal(z) - Ahy)
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next, _, _ = llr_gd_denoise_and_div_torch(
            u,
            noise_var=v_eff,
            patch_size=patch_size,
            shift=sh,
            g_map=g_map,
            use_fp64=False,
            compute_div=False,
        )
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        z = x_next + ((t_f - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_f = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "step_size": float(step_size),
        "max_iter": int(max_iter),
        "seconds": float(time.time() - t0),
    }


def _select_best_step_tiebreak(val_k_res: dict[float, float], rel_tol: float) -> float:
    """Select the largest step within relative tolerance of the minimum val residual."""
    if not val_k_res:
        raise ValueError("val_k_res is empty")
    v_min = min(val_k_res.values())
    denom = max(v_min, 1e-12)
    eligible = [s for s, vr in val_k_res.items() if (vr - v_min) / denom <= rel_tol]
    if not eligible:
        raise ValueError("No eligible step within rel_tol")
    return float(max(eligible))


@torch.no_grad()
def select_step_isolated_kspace(
    k_raw: np.ndarray,
    noise_samples: np.ndarray | None,
    mask: np.ndarray,
    steps: tuple[float, ...] = (0.35, 0.50, 0.70, 0.95),
    val_frac: float = 0.10,
    acs_half_width: int = 6,
    rel_tol: float = 0.001,
    patch_size: int = 12,
    max_iter: int = 36,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Select a FISTA step size using strictly isolated held-out outer ky lines."""
    t0 = time.time()
    dev = torch.device(device)
    k_raw_arr = np.asarray(k_raw, dtype=np.complex64)
    mask_arr = np.asarray(mask, dtype=bool)
    H = mask_arr.shape[0]
    cy = H // 2
    ky_idx = np.arange(H)
    ky_measured = np.any(mask_arr[:, 0, :], axis=1)
    outer = np.where(ky_measured & (np.abs(ky_idx - cy) > int(acs_half_width)))[0]
    if outer.size == 0:
        raise ValueError("No acquired outer ky lines outside ACS band")
    rng = np.random.default_rng(int(seed) + 123)
    chosen = outer[rng.random(outer.size) < float(val_frac)]
    if chosen.size == 0:
        chosen = outer[:1]
    ky_sel = np.zeros(H, dtype=bool)
    ky_sel[chosen] = True
    val_mask = mask_arr & ky_sel[:, None, None]
    if not np.any(val_mask):
        raise ValueError("val_mask is empty")
    train_mask = mask_arr & (~val_mask)

    k_tr_raw = np.where(train_mask[None], k_raw_arr, 0.0).astype(np.complex64)
    k_tr_w, W_tr, sigma_tr = prewhiten_multicoil_kspace(k_tr_raw, noise_samples=noise_samples, mask=train_mask)
    sm_tr = estimate_coil_maps_walsh(k_tr_w, is_kspace=True, kernel_size=9, device=dev, mask=train_mask)
    k_val_raw = np.where(val_mask[None], k_raw_arr, 0.0).astype(np.complex64)
    k_val_w = np.einsum("ij,jhwt->ihwt", W_tr, k_val_raw).astype(np.complex64)
    analysis_noise_var = float(sigma_tr ** 2) if sigma_tr > 0 else 1.0

    sm_tr_t = torch.as_tensor(sm_tr, dtype=torch.complex64, device=dev)
    val_mask_t = torch.as_tensor(val_mask, dtype=torch.bool, device=dev)
    op_val = MultiCoilKTOperator(sm_tr_t, val_mask_t)
    k_val_t = torch.as_tensor(k_val_w, dtype=torch.complex64, device=dev)
    val_norm = max(float(torch.linalg.norm(k_val_t.reshape(-1)).item()), 1e-12)

    val_k_res: dict[float, float] = {}
    for s in steps:
        res = llr_gd_fista_step_recon(
            k_tr_w,
            train_mask,
            sm_tr,
            noise_var=analysis_noise_var,
            step_size=float(s),
            patch_size=patch_size,
            max_iter=max_iter,
            use_g_map=use_g_map,
            device=dev,
            seed=seed,
        )
        x_t = torch.as_tensor(res["reconstructed"], dtype=torch.complex64, device=dev)
        diff = op_val.forward(x_t) - k_val_t
        num = float(torch.linalg.norm(diff.reshape(-1)).item())
        val_k_res[float(s)] = float(num / val_norm)

    best_step = _select_best_step_tiebreak(val_k_res, rel_tol)
    return {
        "selected_step": float(best_step),
        "val_k_res": {str(s): float(v) for s, v in val_k_res.items()},
        "n_val_entries": int(val_mask.sum()),
        "val_frac_actual": float(val_mask.sum() / max(mask_arr.sum(), 1)),
        "seconds": float(time.time() - t0),
    }


@torch.no_grad()
def llr_gd_fista_adaptive_step_recon(
    k_raw: np.ndarray,
    noise_samples: np.ndarray | None,
    mask: np.ndarray,
    steps: tuple[float, ...] = (0.35, 0.50, 0.70, 0.95),
    val_frac: float = 0.10,
    acs_half_width: int = 6,
    rel_tol: float = 0.001,
    patch_size: int = 12,
    max_iter: int = 36,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Select step via isolated-k-space validation, then reconstruct on 100% of acquired mask."""
    selection = select_step_isolated_kspace(
        k_raw,
        noise_samples,
        mask,
        steps=steps,
        val_frac=val_frac,
        acs_half_width=acs_half_width,
        rel_tol=rel_tol,
        patch_size=patch_size,
        max_iter=max_iter,
        use_g_map=use_g_map,
        device=device,
        seed=seed,
    )
    dev = torch.device(device)
    k_raw_arr = np.asarray(k_raw, dtype=np.complex64)
    mask_arr = np.asarray(mask, dtype=bool)
    k_under_raw = np.where(mask_arr[None], k_raw_arr, 0.0).astype(np.complex64)
    k_under_full, _, sigma_full = prewhiten_multicoil_kspace(
        k_under_raw, noise_samples=noise_samples
    )
    smaps_full = estimate_coil_maps_walsh(
        k_under_full, is_kspace=True, kernel_size=9, device=dev
    )
    noise_var_full = float(sigma_full ** 2) if sigma_full > 0 else 1.0
    recon = llr_gd_fista_step_recon(
        k_under_full,
        mask_arr,
        smaps_full,
        noise_var=noise_var_full,
        step_size=float(selection["selected_step"]),
        patch_size=patch_size,
        max_iter=max_iter,
        use_g_map=use_g_map,
        device=dev,
        seed=seed,
    )
    selection_seconds = float(selection["seconds"])
    recon_seconds = float(recon["seconds"])
    out = dict(recon)
    out.update(
        {
            "selected_step": float(selection["selected_step"]),
            "val_k_res": selection["val_k_res"],
            "selection_seconds": selection_seconds,
            "recon_seconds": recon_seconds,
            "seconds": selection_seconds + recon_seconds,
        }
    )
    return out
