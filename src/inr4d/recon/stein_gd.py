"""Exact Complex Gavish-Donoho Optimal Frobenius Shrinkage & Closed-Form Stein Divergence.

Implements the optimal Frobenius-norm singular-value shrinker for complex matrices
Y = X + Z in C^{m x n} (m >= n) with i.i.d. circular complex Gaussian noise
Z_{ij} ~ CN(0, v) (i.e. E[|Z_{ij}|^2] = v, real & imag parts independent N(0, v/2)),
together with its EXACT closed-form real-equivalent divergence (2*m*n real DOFs)
for Onsager correction inside Vector Approximate Message Passing (VAMP):

    eta*(sigma_i; tau, beta) = (tau / y_i) * sqrt((y_i^2 - 1 - beta)^2 - 4*beta)
                               for y_i = sigma_i / tau > 1 + sqrt(beta), else 0,
    where tau = sqrt(m * v), beta = n / m.

    (eta*)'(sigma_i) = (y_i^4 - (1 - beta)^2) / (y_i^2 * sqrt((y_i^2 - 1 - beta)^2 - 4*beta)).

    div_R(f)(Y) = sum_i eta'(s_i)
                + (2*m - 2*n + 1) * sum_i (eta(s_i) / s_i)
                + 4 * sum_{i < j} (s_i * eta(s_i) - s_j * eta(s_j)) / (s_i^2 - s_j^2).

Note on the square-root edge singularity:
    As y_i -> (1 + sqrt(beta))+, (eta*)'(sigma_i) -> +infinity.
    The divergence is defined almost everywhere and may exceed 2*m*n. The
    optional positive edge margin is a discontinuous rank gate. An explicit
    derivative cap gives an approximation. VAMP uses neither in its raw trace.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def complex_gd_shrink_and_div(
    Y: np.ndarray,
    noise_var: float,
    edge_eps: float = 0.0,
    max_deriv: float | None = None,
) -> tuple[np.ndarray, float, int]:
    """NumPy reference implementation of Complex GD Shrinker + Exact Stein Divergence.

    Parameters
    ----------
    Y         : complex array [m, n] (if m < n, internally transposed)
    noise_var : complex noise variance v = E[|Z_ij|^2] >= 0
    edge_eps  : relative margin above MP bulk edge (1 + sqrt(beta)) to avoid 1/0 slope
    max_deriv : upper cap on individual eta'(s_i) near the square-root MP edge

    Returns
    -------
    Y_hat : denoised complex matrix [m, n]
    div   : real-equivalent divergence div_R(f)(Y) before VAMP safeguards
    rank  : number of non-zero shrunk singular values
    """
    arr = np.asarray(Y, dtype=np.complex128)
    transposed = arr.shape[0] < arr.shape[1]
    A = arr.T if transposed else arr
    m, n = A.shape
    beta = float(n) / float(m)

    if not math.isfinite(noise_var) or noise_var < 0 or not math.isfinite(edge_eps) or edge_eps < 0:
        raise ValueError("Variance and edge margin must be finite and nonnegative")
    if noise_var == 0:
        return arr.copy(), float(2 * m * n), n

    tau = math.sqrt(float(m) * float(noise_var))
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    upper, lower = tau * (1 + math.sqrt(beta)), tau * (1 - math.sqrt(beta))
    keep = s > upper * (1 + edge_eps)
    f, deta = np.zeros_like(s), np.zeros_like(s)
    sk = s[keep]
    f[keep] = np.sqrt(((sk - upper) / sk) * (1 + upper / sk) * (1 - (lower / sk)**2))
    deta[keep] = (1 - ((1 - beta) * (tau / sk)**2)**2) / f[keep]
    if max_deriv is not None:
        deta[keep] = np.minimum(deta[keep], max_deriv)
    A_hat = (U * (s * f)) @ Vh
    div = deta.sum() + (2 * (m - n) + 1) * f.sum()
    # J is a divided difference of lambda*f(lambda), lambda=s**2.
    # Rationalising two retained roots also evaluates their repeated limit.
    lam = s**2
    u = lam * f
    i, j = np.triu_indices(n, k=1)
    both = keep[i] & keep[j]
    mixed = keep[i] ^ keep[j]
    ii, jj = i[both], j[both]
    div += 4 * np.sum((lam[ii] + lam[jj] - 2 * (1 + beta) * tau**2) / (u[ii] + u[jj]))
    ii, jj = i[mixed], j[mixed]
    gap = np.abs(s[ii] - s[jj]) * (s[ii] + s[jj])
    div += 4 * np.sum((u[ii] + u[jj]) / gap)
    return (A_hat.T if transposed else A_hat), float(div), int(keep.sum())


def _half_trace(A, V, s, f, deta, tau, keep, beta, transposed, row_support):
    """Real Jacobian trace / 2, optionally through reflection and cropping.

    After tracing the time coordinates the spatial Jacobian is
    b I + U diag(d - b) U^H, with b=sum(f), d_i=sum_j J_ij (including
    any extra zero temporal eigenvalues). A reflected row copying a retained
    row in this patch has identical nonzero left singular coordinates. It
    contributes its leverage, but no extra identity term. A copy from a
    different patch has zero derivative with respect to the retained rows.
    """
    lam = s.square()
    u = lam * f
    both = keep[:, :, None] & keep[:, None, :]
    mixed = keep[:, :, None] ^ keep[:, None, :]
    total = u[:, :, None] + u[:, None, :]
    gap = (s[:, :, None] - s[:, None, :]).abs() * (s[:, :, None] + s[:, None, :])
    numerator = lam[:, :, None] + lam[:, None, :] - 2 * (1 + beta) * tau[:, :, None].square()
    # Rationalised formula remains valid at repeated active singular values.
    pair = torch.where(both, numerator / torch.where(both, total, 1), 0)
    pair = torch.where(mixed, total / torch.where(mixed, gap, 1), pair)
    pair.diagonal(dim1=-2, dim2=-1).copy_((f + deta) * 0.5)

    m, n = A.shape[-2:]
    b = f.sum(-1)
    d = pair.sum(-1)
    if transposed:
        d = d + (m - n) * f
    if row_support is None:
        return d.sum(-1) if transposed else d.sum(-1) + (m - n) * b

    count, owned = row_support
    if transposed:
        # V of the transposed matrix is the conjugate of the original U.
        leverage = V.abs().square()
    else:
        left = (A @ V) / torch.where(s > 0, s, 1)[:, None, :]
        leverage = left.abs().square()
    weight = (owned[:, :, None] * leverage).sum(1)
    return count * b + (weight * (d - b[:, None])).sum(-1)


def complex_gd_shrink_and_div_torch(
    Y: torch.Tensor,
    noise_var: torch.Tensor | float,
    edge_eps: float = 0.0,
    max_deriv: float | None = None,
    use_fp64: bool = True,
    compute_div: bool = True,
    *,
    _row_support: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched PyTorch Complex GD Shrinker + Exact Stein Divergence for [..., m, n] tensors.

    Supports both single complex matrices [m, n] and batched LLR patches [B, m, n] on CPU/CUDA.
    Uses complex128/float64 by default and complex64/float32 for the fast FISTA path.

    Returns
    -------
    Y_hat : denoised complex tensor of same shape/dtype as Y
    alpha : raw normalised divergence per matrix (div_R / (2*m*n)), shape [...]
    rank  : kept signal rank per matrix, shape [...]
    """
    orig_dtype = Y.dtype
    orig_shape = Y.shape
    m, n = orig_shape[-2], orig_shape[-1]
    transposed = m < n
    if transposed:
        A = Y.transpose(-2, -1)
        m, n = n, m
    else:
        A = Y

    c_dt = torch.complex128 if use_fp64 else torch.complex64
    r_dt = torch.float64 if use_fp64 else torch.float32

    batch_shape = A.shape[:-2]
    A_flat = A.reshape(-1, m, n).to(c_dt)
    B = A_flat.shape[0]
    dev = A_flat.device
    beta = float(n) / float(m)

    if not math.isfinite(edge_eps) or edge_eps < 0:
        raise ValueError("Edge margin must be finite and nonnegative")
    if isinstance(noise_var, torch.Tensor):
        v = noise_var.to(device=dev, dtype=r_dt).reshape(-1)
        if v.numel() == 1:
            v = v.expand(B)
        if v.numel() != B or not torch.all(torch.isfinite(v) & (v >= 0)):
            raise ValueError("Expected one finite nonnegative complex variance per matrix")
    else:
        if not math.isfinite(noise_var) or noise_var < 0:
            raise ValueError("Variance must be finite and nonnegative")
        v = torch.full((B,), float(noise_var), dtype=r_dt, device=dev)

    # Exact Hermitian Gram matrix G = A^H A [B, n, n] — avoids tall U allocation
    # Note: CUDA cuSOLVER batched eigh drops out of fast warp-level Jacobi for n > 32 (~5x slower on T4);
    # offloading tiny [B, n, n] matrices to CPU LAPACK when n > 32 avoids the cuSOLVER cliff cleanly.
    G = torch.matmul(A_flat.conj().transpose(-2, -1), A_flat)
    if G.is_cuda and n > 32:
        eigvals_cpu, V_cpu = torch.linalg.eigh(G.cpu())
        eigvals = eigvals_cpu.to(dev)
        V = V_cpu.to(dev)
    else:
        eigvals, V = torch.linalg.eigh(G)                      # ascending real eigenvalues [B, n]
    eigvals = torch.flip(eigvals, dims=[-1]).clamp(min=0.0)
    V = torch.flip(V, dims=[-1])
    s = torch.sqrt(eigvals)                                    # [B, n]

    tau = torch.sqrt(float(m) * v)[:, None]
    zero_noise = v == 0
    edge = 1.0 + math.sqrt(beta)
    if not compute_div and not use_fp64:
        # Preserve the arithmetic order of the frozen FP32 FISTA pilot.
        # Guard only exact zeros. An absolute floor changes the shrinker
        # under Y -> cY, v -> c^2 v even at perfectly representable scales.
        y = s / torch.where(tau > 0, tau, 1)
        keep = y > edge * (1.0 + edge_eps)
        rad = ((y * y - 1.0 - beta) ** 2 - 4.0 * beta).clamp_min(0)
        eta = torch.where(keep, tau * torch.sqrt(rad) / torch.where(keep, y, 1), 0)
        ratios = eta / torch.where(s > 0, s, 1)
        # Beyond FP32's y**4 range the relative attenuation rounds to zero.
        ratios = torch.where(torch.isinf(rad) & keep, 1, ratios)
    else:
        upper, lower = tau * edge, tau * (1 - math.sqrt(beta))
        keep = s > upper * (1 + edge_eps)
        sk = torch.where(keep, s, 1)
        rad = ((sk - upper) / sk) * (1 + upper / sk) * (1 - (lower / sk).square())
        ratios = torch.sqrt(torch.where(keep, rad, 0))

    P = torch.matmul(V * ratios.unsqueeze(-2), V.conj().transpose(-2, -1))
    A_hat = A_flat @ P
    rank = torch.where(zero_noise, n, keep.sum(dim=-1))

    if compute_div:
        numerator = 1 - ((1 - beta) * (tau / sk).square()).square()
        deta = torch.where(keep, numerator / torch.where(keep, ratios, 1), 0)
        if max_deriv is not None:
            deta = deta.clamp(max=float(max_deriv))
        trace = _half_trace(A_flat, V, s, ratios, deta, tau, keep, beta, transposed, _row_support)
        identity = 1.0 if _row_support is None else _row_support[0].to(r_dt) / orig_shape[-2]
        alpha = torch.where(zero_noise, identity, trace / (m * n))
    else:
        alpha = torch.zeros((B,), dtype=r_dt, device=dev)

    Y_hat = A_hat.reshape(*batch_shape, m, n).to(orig_dtype)
    if transposed:
        Y_hat = Y_hat.transpose(-2, -1)
    Y_hat = torch.where(zero_noise.reshape(*batch_shape, 1, 1), Y, Y_hat)
    return Y_hat, alpha.reshape(batch_shape), rank.reshape(batch_shape)


def _reflect_grid(x, p, need_support):
    """Reflect on the right/bottom. Return retained rows and within-patch copies."""
    h, w = x.shape[:2]
    nh, nw = (h + p - 1) // p, (w + p - 1) // p
    if (h, w) == (nh * p, nw * p):
        return x, None

    def reflected(length, padded):
        index = torch.arange(padded, device=x.device)
        last = length - 1
        source = last - (index % max(2 * last, 1) - last).abs()
        return source, index < length, (source // p) == (index // p)

    def patch_rows(grid):
        return grid.reshape(nh, p, nw, p).permute(0, 2, 1, 3).reshape(nh * nw, p * p)

    iy, valid_y, own_y = reflected(h, nh * p)
    ix, valid_x, own_x = reflected(w, nw * p)
    padded = x.index_select(0, iy).index_select(1, ix)
    if not need_support:
        return padded, None
    valid = patch_rows(valid_y[:, None] & valid_x[None, :])
    owned = patch_rows(own_y[:, None] & own_x[None, :])
    return padded, (valid, owned)


def llr_gd_denoise_and_div_torch(
    x: torch.Tensor,
    noise_var: float | torch.Tensor,
    patch_size: int = 12,
    shift: tuple[int, int] = (0, 0),
    g_map: torch.Tensor | None = None,
    edge_eps: float = 1e-3,
    max_deriv: float | None = None,
    use_fp64: bool = True,
    compute_div: bool = True,
) -> tuple[torch.Tensor, float, float]:
    """Non-overlapping cycle-spun Locally Low-Rank (LLR) Complex GD denoiser + exact divergence.

    Applies optional spatial g-factor / noise-level normalisation `g_map` [H, W] before
    non-overlapping `patch_size x patch_size` LLR Gavish-Donoho shrinkage (with periodic
    cycle-spinning `shift`), then un-normalises. Fixed positive g is a
    diagonal similarity and the roll is a permutation. Reflection followed
    by cropping requires a partial trace, normalised on the original grid.
    The legacy FISTA margin is retained here. VAMP sets edge_eps=0.

    Parameters
    ----------
    x          : complex 2D+t slice [H, W, T]
    noise_var  : complex variance after g scaling, scalar or one per patch
    patch_size : spatial patch width P (recommended 12 or 16 so P^2 >> T)
    shift      : (sh_r, sh_c) periodic cycle-spinning shift for shift-invariance
    g_map      : optional positive real [H, W] local noise-std multiplier (e.g. g-factor)
    """
    H, W, T = x.shape
    P = int(patch_size)
    if min(P, H, W, T) < 1:
        raise ValueError("Patch and image dimensions must be positive")
    sh_r, sh_c = int(shift[0]) % P, int(shift[1]) % P

    # Optional spatial noise whitening by g_map (note: J[g * f(x/g)] = g * f'(x/g) * g^{-1} -> same trace!)
    if g_map is not None:
        g = g_map.to(device=x.device, dtype=x.real.dtype).clamp(min=1e-4).unsqueeze(-1)
        x_w = x / g
    else:
        g = None
        x_w = x

    # Cycle-spin and reflect to multiples of P, also for length-one axes.
    if sh_r or sh_c:
        x_s = torch.roll(x_w, shifts=(sh_r, sh_c), dims=(0, 1))
    else:
        x_s = x_w

    x_p, support = _reflect_grid(x_s, P, compute_div)
    Hp, Wp = x_p.shape[:2]
    nh, nw = Hp // P, Wp // P
    row_support = None if support is None else (support[0].sum(-1), support[1])

    # [nh, P, nw, P, T] -> [nh*nw, P*P, T]
    patches = x_p.reshape(nh, P, nw, P, T).permute(0, 2, 1, 3, 4).reshape(nh * nw, P * P, T)

    patches_hat, alphas, ranks = complex_gd_shrink_and_div_torch(
        patches,
        noise_var=noise_var,
        edge_eps=edge_eps,
        max_deriv=max_deriv,
        use_fp64=use_fp64,
        compute_div=compute_div,
        _row_support=row_support,
    )

    x_p_hat = patches_hat.reshape(nh, nw, P, P, T).permute(0, 2, 1, 3, 4).reshape(Hp, Wp, T)
    x_s_hat = x_p_hat[:H, :W, :]
    if sh_r or sh_c:
        x_w_hat = torch.roll(x_s_hat, shifts=(-sh_r, -sh_c), dims=(0, 1))
    else:
        x_w_hat = x_s_hat

    x_hat = (x_w_hat * g) if g is not None else x_w_hat
    if not compute_div:
        return x_hat, 0.0, 0.0
    alpha_mean = float((alphas.sum() * (P * P) / (H * W)).item())
    rank_mean = float(ranks.float().mean().item())
    return x_hat, alpha_mean, rank_mean
