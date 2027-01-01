#!/usr/bin/env python3
"""B1.1 Synthetic Mathematical Verification of Non-Local Complex Patch RMT Calibration.

Tests 4 factors:
  - A: adaptive matching (0=independent fixed indices, 1=adaptive nearest-K on noisy data)
  - O: overlapping patches (0=disjoint stride-p grid, 1=stride-1 15x15 search window)
  - C: correlated reconstruction noise (0=white CN(0,1), 1=exact 4-coil R=4x SENSE with exact g-whitening)
  - G: gauge transport ("none", "coil"=pixel-wise coil-phase transport, "data"=noisy inner-product phase align)

Compares 4 calibration regimes:
  - MP_GD: analytical Marchenko-Pastur upper edge sigma*(sqrt(m)+sqrt(K))
  - Indep_MC: empirical q95 on independent disjoint white-noise draws (finite-sample TW only)
  - MC_Frozen: empirical q95 on M_cal noise draws using frozen indices I(Y) of the current realization
  - MC_Rematch: empirical q95 on M_cal noise draws re-running full matching & phase alignment

Strictly synthetic (CPU, zero OCMR, zero GPU). Separate RNG streams for calibration vs evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


PROTOCOL_PATH = Path("docs/research/B1_NL_RMT_PROTOCOL_RU.md")
OUT_JSON_DEFAULT = Path("docs/research/b1_nl_rmt_synthetic.json")

H_IMG = 40
W_IMG = 40
PATCH_P = 5
M_DIM = PATCH_P * PATCH_P  # 25
K_COLS = 20
N_COILS = 4
ACCEL_R = 4
SENSE_LAM = 0.05
SIGMA_NOISE = 1.0
WINDOW_HALF = 7  # 15x15 search window around reference patch
ALPHA_NOMINAL = 0.05


def protocol_sha256(path: Path = PROTOCOL_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_synthetic_coils(
    h: int = H_IMG,
    w: int = W_IMG,
    n_coils: int = N_COILS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build smooth complex sensitivity maps S [C, H, W] and smooth background phase phi [H, W].

    Returns:
        smaps: complex64 [C, H, W], unit-norm per pixel sum_c |S_c|^2 = 1.
        phi_bg: float32 [H, W], common coil-compatible background phase (S_c carries exp(-i*phi_bg)).
    """
    yy = torch.linspace(-1.0, 1.0, h, dtype=torch.float64)[:, None]
    xx = torch.linspace(-1.0, 1.0, w, dtype=torch.float64)[None, :]
    # Common smooth phase field that gauge transport recovers exactly
    phi_bg = (0.9 * yy + 0.7 * xx + 0.4 * yy * xx).to(torch.float64)

    centers = [(-0.75, -0.55), (-0.75, 0.55), (0.75, -0.55), (0.75, 0.55)]
    coils = []
    for c in range(n_coils):
        cy, cx = centers[c % len(centers)]
        mag = torch.exp(-0.55 * ((yy - cy) ** 2 + (xx - cx) ** 2)) + 0.15
        # Distinct constant coil phase offset + shared spatially varying gauge phase -phi_bg
        c_phase = (0.7 * c) - phi_bg
        coils.append(mag * torch.exp(1j * c_phase))
    smaps = torch.stack(coils, dim=0)  # [C, H, W] complex128
    norm = torch.sqrt(torch.sum(torch.abs(smaps) ** 2, dim=0, keepdim=True)).clamp_min(1e-12)
    smaps = (smaps / norm).to(torch.complex64)
    return smaps, phi_bg.to(torch.float32)


class ExactSenseNoiseModel:
    """Exact block-diagonal 1D Cartesian R=4x multi-coil SENSE linear reconstruction noise model.

    For regular R=4x undersampling along y (period P = H // R = 10), E^H E + lam*I is
    exact block-diagonal with R x R blocks per (y0, x).
    """

    def __init__(
        self,
        smaps: torch.Tensor,
        accel_r: int = ACCEL_R,
        lam: float = SENSE_LAM,
    ):
        assert smaps.ndim == 3
        c_dim, h, w = smaps.shape
        assert h % accel_r == 0
        self.smaps = smaps.to(torch.complex64)
        self.c_dim = c_dim
        self.h = h
        self.w = w
        self.r = accel_r
        self.p = h // accel_r
        self.lam = float(lam)

        # Reshape smaps into aliased blocks A: [P, W, C, R]
        s_blk = smaps.to(torch.complex128).reshape(c_dim, accel_r, self.p, w)
        a_mat = s_blk.permute(2, 3, 0, 1).contiguous() / math.sqrt(accel_r)  # [P, W, C, R]
        aha = torch.matmul(a_mat.conj().transpose(-2, -1), a_mat)  # [P, W, R, R]
        eye = torch.eye(accel_r, dtype=torch.complex128).view(1, 1, accel_r, accel_r)
        h_mat = aha + self.lam * eye
        h_inv = torch.linalg.inv(h_mat)
        # Reconstruction operator W_op = H^{-1} A^H : [P, W, R, C]
        w_op = torch.matmul(h_inv, a_mat.conj().transpose(-2, -1))
        # Exact covariance per aliased block: Sigma = W_op W_op^H = H^{-1} A^H A H^{-1} : [P, W, R, R]
        sigma_blk = torch.matmul(w_op, w_op.conj().transpose(-2, -1))
        # Exact per-pixel marginal variance (diagonal of Sigma): [P, W, R] -> [H, W]
        var_diag = torch.diagonal(sigma_blk, dim1=-2, dim2=-1).real.clamp_min(1e-12)
        g_std = torch.sqrt(var_diag).permute(2, 0, 1).reshape(h, w)  # [H, W]

        self.w_op = w_op.to(torch.complex64)  # [P, W, R, C]
        self.g_std = g_std.to(torch.float32)  # [H, W]
        self.sigma_blk = sigma_blk.to(torch.complex64)  # [P, W, R, R]

    def sample_noise(self, batch_size: int, gen: torch.Generator, sigma: float = SIGMA_NOISE) -> torch.Tensor:
        """Draw batch of exact g-whitened correlated SENSE reconstruction noise [B, H, W] complex64."""
        scale = 1.0 / math.sqrt(2.0)
        re = torch.randn((batch_size, self.p, self.w, self.c_dim), generator=gen, dtype=torch.float32) * scale
        im = torch.randn((batch_size, self.p, self.w, self.c_dim), generator=gen, dtype=torch.float32) * scale
        eta = torch.complex(re, im)  # [B, P, W, C], Var = 1
        # Apply W_op: [1, P, W, R, C] @ [B, P, W, C, 1] -> [B, P, W, R]
        e_blk = torch.matmul(self.w_op.unsqueeze(0), eta.unsqueeze(-1)).squeeze(-1)
        e_raw = e_blk.permute(0, 3, 1, 2).reshape(batch_size, self.h, self.w)
        # Ideal NORDIC g-factor whitening so Var(e[y,x]) == sigma^2 identically at every pixel
        return (e_raw / self.g_std.unsqueeze(0)) * float(sigma)


def sample_white_noise(
    batch_size: int,
    gen: torch.Generator,
    h: int = H_IMG,
    w: int = W_IMG,
    sigma: float = SIGMA_NOISE,
) -> torch.Tensor:
    scale = float(sigma) / math.sqrt(2.0)
    re = torch.randn((batch_size, h, w), generator=gen, dtype=torch.float32) * scale
    im = torch.randn((batch_size, h, w), generator=gen, dtype=torch.float32) * scale
    return torch.complex(re, im)


def build_candidate_coords(overlap: int) -> Tuple[Tuple[int, int], List[Tuple[int, int]]]:
    """Return reference patch top-left (y0, x0) and ordered list of candidate top-left coords.

    Candidate 0 is ALWAYS the reference patch (y0, x0).
    - overlap=0: strictly disjoint stride-5 grid on 40x40 (64 candidates, zero shared pixels).
    - overlap=1: stride-1 15x15 search window centered at reference patch (225 candidates).
    """
    ref = (15, 15)  # strictly interior on 40x40 for p=5 and half-window=7 (min=8, max=22, 22+5=27<=40)
    if overlap == 0:
        coords = [(y, x) for y in range(0, H_IMG - PATCH_P + 1, PATCH_P) for x in range(0, W_IMG - PATCH_P + 1, PATCH_P)]
    elif overlap == 1:
        y0, x0 = ref
        coords = [
            (y, x)
            for y in range(y0 - WINDOW_HALF, y0 + WINDOW_HALF + 1)
            for x in range(x0 - WINDOW_HALF, x0 + WINDOW_HALF + 1)
        ]
    else:
        raise ValueError(f"overlap must be 0 or 1, got {overlap}")
    # Sort by spatial distance from ref so candidate 0 is ref and fixed independent indices are deterministic
    coords.sort(key=lambda c: ((c[0] - ref[0]) ** 2 + (c[1] - ref[1]) ** 2, c[0], c[1]))
    assert coords[0] == ref
    return ref, coords


def extract_candidate_patches(fields: torch.Tensor, coords: List[Tuple[int, int]], p: int = PATCH_P) -> torch.Tensor:
    """Extract patches at coords from fields [B, H, W] -> [B, N_cand, p*p] complex64."""
    # Unfold [B, H, W] -> [B, H-p+1, W-p+1, p, p]
    unfolded = fields.unfold(1, p, 1).unfold(2, p, 1)
    ys = torch.tensor([c[0] for c in coords], dtype=torch.long)
    xs = torch.tensor([c[1] for c in coords], dtype=torch.long)
    patches = unfolded[:, ys, xs, :, :].reshape(fields.shape[0], len(coords), p * p)
    return patches


def precompute_coil_transport(smaps: torch.Tensor, coords: List[Tuple[int, int]], p: int = PATCH_P) -> torch.Tensor:
    """Precompute exact pixel-wise unitary coil-phase transport U_j(delta) = (s_{0+d}^H s_{j+d}) / |...|

    Returns:
        u_trans: complex64 [N_cand, p*p] where u_trans[0] == 1.
        Under pixel-wise gauge x'(r)=e^{i phi(r)} x(r), S'_c(r)=e^{-i phi(r)} S_c(r),
        u'_j(d) * p'_j(d) = e^{i phi(ref+d)} * (u_j(d) * p_j(d)), so singular values and
        Euclidean patch distances are identically invariant.
    """
    # smaps: [C, H, W]
    unfolded = smaps.unfold(1, p, 1).unfold(2, p, 1)  # [C, H-p+1, W-p+1, p, p]
    ys = torch.tensor([c[0] for c in coords], dtype=torch.long)
    xs = torch.tensor([c[1] for c in coords], dtype=torch.long)
    s_cand = unfolded[:, ys, xs, :, :].reshape(smaps.shape[0], len(coords), p * p)  # [C, N_cand, m]
    s_ref = s_cand[:, 0:1, :]  # [C, 1, m]
    inner = torch.sum(s_ref.conj() * s_cand, dim=0)  # [N_cand, m]
    mag = torch.abs(inner)
    u_trans = torch.where(mag >= 1e-8, inner / mag.clamp_min(1e-8), torch.ones_like(inner))
    u_trans[0] = 1.0 + 0.0j
    return u_trans.to(torch.complex64)


def build_patch_groups(
    fields: torch.Tensor,
    coords: List[Tuple[int, int]],
    adaptive: int,
    gauge: str,
    u_coil: torch.Tensor | None = None,
    k_cols: int = K_COLS,
    frozen_indices: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble batch of patch group matrices G [B, m, K] and selected candidate indices [B, K].

    Args:
        fields: [B, H, W] complex64
        coords: candidate coordinates (coords[0] == ref)
        adaptive: 0 (independent fixed first K) or 1 (nearest K-1 to ref on `fields`)
        gauge: "none" | "coil" | "data"
        u_coil: [N_cand, m] complex64 (required if gauge == "coil")
        k_cols: number of columns K
        frozen_indices: optional [B, K] or [K] pre-selected candidate indices (used by MC_Frozen)
    """
    patches = extract_candidate_patches(fields, coords)  # [B, N_cand, m]
    bsz, n_cand, m_dim = patches.shape

    if gauge == "coil":
        assert u_coil is not None
        patches_t = patches * u_coil.unsqueeze(0)
    elif gauge in ("none", "data"):
        patches_t = patches
    else:
        raise ValueError(f"Unknown gauge mode: {gauge}")

    if frozen_indices is not None:
        if frozen_indices.ndim == 1:
            idx = frozen_indices.unsqueeze(0).expand(bsz, -1)
        else:
            idx = frozen_indices
        idx_exp = idx.unsqueeze(-1).expand(bsz, k_cols, m_dim)
        chosen = torch.gather(patches_t, dim=1, index=idx_exp)  # [B, K, m]
        # Note: for MC_Frozen, gauge="data" does NOT re-align phase on the noise draw
        # (frozen linear extraction), whereas gauge="coil" already applied fixed u_coil.
        return chosen.transpose(1, 2).contiguous(), idx

    p0 = patches_t[:, 0:1, :]  # [B, 1, m]
    if gauge == "data":
        # Align each candidate patch's global phase to p0: u_j = <p_j, p0> / |<p_j, p0>|
        # so <u_j p_j, p0> = |<p_j, p0>| >= 0 (with <a,b> = sum conj(a)*b => u_j = conj(sum conj(p0)*p_j)/|.|)
        ip = torch.sum(p0.conj() * patches_t, dim=-1, keepdim=True)  # [B, N_cand, 1]
        ip_mag = torch.abs(ip)
        u_data = torch.where(ip_mag >= 1e-12, ip.conj() / ip_mag.clamp_min(1e-12), torch.ones_like(ip))
        u_data[:, 0:1, :] = 1.0 + 0.0j
        patches_eff = patches_t * u_data
    else:
        patches_eff = patches_t

    if adaptive == 0:
        idx = torch.arange(k_cols, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    elif adaptive == 1:
        diff = patches_eff[:, 1:, :] - p0  # [B, N_cand-1, m]
        dist2 = torch.sum(diff.real ** 2 + diff.imag ** 2, dim=-1)  # [B, N_cand-1]
        _, top_other = torch.topk(dist2, k=k_cols - 1, dim=-1, largest=False, sorted=True)
        top_other = top_other + 1  # shift back because ref is index 0
        zeros = torch.zeros((bsz, 1), dtype=torch.long)
        idx = torch.cat([zeros, top_other], dim=1)  # [B, K]
    else:
        raise ValueError(f"adaptive must be 0 or 1, got {adaptive}")

    idx_exp = idx.unsqueeze(-1).expand(bsz, k_cols, m_dim)
    chosen = torch.gather(patches_eff, dim=1, index=idx_exp)  # [B, K, m]
    return chosen.transpose(1, 2).contiguous(), idx  # [B, m, K], [B, K]


def mp_upper_edge(m: int = M_DIM, k: int = K_COLS, sigma: float = SIGMA_NOISE) -> float:
    return float(sigma * (math.sqrt(m) + math.sqrt(k)))


def gd_optimal_shrink_fro(
    g_mat: torch.Tensor,
    tau_edge: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gavish-Donoho (2017) optimal Frobenius singular value shrinker calibrated to tau_edge.

    Args:
        g_mat: [B, m, K] complex64
        tau_edge: float or [B] float32 upper spectral edge threshold.
    Returns:
        g_hat: [B, m, K] complex64 denoised matrix
        r_hat: [B] int64 estimated rank #{s_i > tau_edge}
    """
    bsz, m, k = g_mat.shape
    u, s, vh = torch.linalg.svd(g_mat, full_matrices=False)  # s: [B, min(m,k)]
    if isinstance(tau_edge, (int, float)):
        tau = torch.full((bsz, 1), float(tau_edge), dtype=s.dtype)
    else:
        tau = tau_edge.to(s.dtype).reshape(bsz, 1)

    sigma_eff = tau / (math.sqrt(m) + math.sqrt(k))  # [B, 1]
    sig2 = sigma_eff ** 2
    # Optimal Frobenius shrinker: eta(s) = (1/s) * sqrt((s^2 - sig2*(m+k))^2 - 4*sig2^2*m*k) for s > tau
    above = s > tau
    term = (s ** 2 - sig2 * (m + k)) ** 2 - 4.0 * (sig2 ** 2) * (m * k)
    eta = torch.where(above, torch.sqrt(term.clamp_min(0.0)) / s.clamp_min(1e-12), torch.zeros_like(s))
    r_hat = torch.sum(above, dim=-1).to(torch.long)
    g_hat = torch.matmul(u * eta.unsqueeze(1).to(u.dtype), vh)
    return g_hat, r_hat


def build_spiked_field(
    rank_r: int,
    snr_mult: float,
    phi_bg: torch.Tensor,
    use_coil_phase: bool,
    coords: List[Tuple[int, int]],
    u_coil: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build deterministic clean complex field X [H, W] whose patch groups have exact rank r.

    Uses r distinct 2D complex exponentials whose 5x5 patch steering vectors are linearly independent.
    Optionally modulated by exp(+i*phi_bg) so coil-phase transport restores exact rank r.
    Scaled so that the smallest non-zero singular value of the reference independent group equals
    snr_mult * tau_MP.
    """
    assert rank_r in (1, 2, 3)
    yy = torch.arange(H_IMG, dtype=torch.float64)[:, None]
    xx = torch.arange(W_IMG, dtype=torch.float64)[None, :]
    # Distinct 2D frequencies (cycles per 40 px) that remain distinct modulo 5x5 patch
    freqs = [(2.0, 1.0), (5.0, -3.0), (-4.0, 6.0)]
    weights = [1.4, 1.15, 1.0]

    x_field = torch.zeros((H_IMG, W_IMG), dtype=torch.complex128)
    for ell in range(rank_r):
        fy, fx = freqs[ell]
        phase = 2.0 * math.pi * (fy * yy / H_IMG + fx * xx / W_IMG)
        x_field = x_field + weights[ell] * torch.exp(1j * phase)

    if use_coil_phase:
        x_field = x_field * torch.exp(1j * phi_bg.to(torch.float64))

    x_f = x_field.to(torch.complex64)
    # Scale so smallest non-zero singular value of the independent reference group equals snr_mult * tau_MP
    g_ref, _ = build_patch_groups(
        x_f.unsqueeze(0),
        coords,
        adaptive=0,
        gauge="coil" if use_coil_phase else "none",
        u_coil=u_coil,
    )
    sv = torch.linalg.svdvals(g_ref)[0]
    s_min_r = float(sv[rank_r - 1].item())
    assert s_min_r > 1e-4, f"Degenerate spiked field for rank={rank_r}: s_min={s_min_r}"
    target = float(snr_mult) * mp_upper_edge()
    return x_f * (target / s_min_r)


def draw_noise(
    corr: int,
    batch_size: int,
    gen: torch.Generator,
    sense_model: ExactSenseNoiseModel,
) -> torch.Tensor:
    if corr == 0:
        return sample_white_noise(batch_size, gen)
    elif corr == 1:
        return sense_model.sample_noise(batch_size, gen)
    raise ValueError(f"corr must be 0 or 1, got {corr}")


def run_series_1_null(
    sense_model: ExactSenseNoiseModel,
    smaps: torch.Tensor,
    m_cal: int = 200,
    m_eval: int = 200,
) -> Dict:
    """Series I: r=0 pure noise across 10 configurations separating A, O, C, G."""
    configs = [
        ("BASE", 0, 0, 0, "none"),
        ("ONLY_A", 1, 0, 0, "none"),
        ("ONLY_O", 0, 1, 0, "none"),
        ("ONLY_C", 0, 0, 1, "none"),
        ("ONLY_G_coil", 0, 0, 0, "coil"),
        ("ONLY_G_data", 0, 0, 0, "data"),
        ("A_O", 1, 1, 0, "none"),
        ("A_C", 1, 0, 1, "none"),
        ("FULL_coil", 1, 1, 1, "coil"),
        ("FULL_data", 1, 1, 1, "data"),
    ]

    tau_mp = mp_upper_edge()
    # Calibrate Indep_MC once on strictly independent white disjoint noise (cal stream)
    gen_indep = torch.Generator().manual_seed(10001)
    _, coords_o0 = build_candidate_coords(overlap=0)
    e_indep = sample_white_noise(m_cal, gen_indep)
    g_indep, _ = build_patch_groups(e_indep, coords_o0, adaptive=0, gauge="none")
    s1_indep = torch.linalg.svdvals(g_indep)[:, 0]
    tau_indep_mc = float(torch.quantile(s1_indep, 1.0 - ALPHA_NOMINAL).item())

    # Precompute coords and coil transport for O=0 and O=1
    coords_map = {o: build_candidate_coords(overlap=o)[1] for o in (0, 1)}
    u_coil_map = {o: precompute_coil_transport(smaps, coords_map[o]) for o in (0, 1)}

    results = {}
    for cfg_idx, (name, adaptive, overlap, corr, gauge) in enumerate(configs):
        coords = coords_map[overlap]
        u_coil = u_coil_map[overlap] if gauge == "coil" else None

        # Strictly separate RNG streams for calibration vs evaluation
        gen_cal = torch.Generator().manual_seed(20000 + 100 * cfg_idx)
        gen_eval = torch.Generator().manual_seed(50000 + 100 * cfg_idx)

        # 1. Evaluation draws (r=0)
        e_eval = draw_noise(corr, m_eval, gen_eval, sense_model)
        g_eval, idx_eval = build_patch_groups(e_eval, coords, adaptive=adaptive, gauge=gauge, u_coil=u_coil)
        s1_eval = torch.linalg.svdvals(g_eval)[:, 0]  # [m_eval]
        q95_emp = float(torch.quantile(s1_eval, 1.0 - ALPHA_NOMINAL).item())
        mean_s1 = float(s1_eval.mean().item())

        # 2. MC_Rematch calibration (independent cal noise, full re-matching + phase alignment)
        e_cal_rematch = draw_noise(corr, m_cal, gen_cal, sense_model)
        g_cal_rematch, _ = build_patch_groups(e_cal_rematch, coords, adaptive=adaptive, gauge=gauge, u_coil=u_coil)
        s1_cal_rematch = torch.linalg.svdvals(g_cal_rematch)[:, 0]
        tau_rematch = float(torch.quantile(s1_cal_rematch, 1.0 - ALPHA_NOMINAL).item())

        # 3. MC_Frozen calibration (independent cal noise draws extracted at frozen idx_eval[i])
        # Use a single independent pool of M_cal noise fields from gen_cal (independent of gen_eval!)
        e_cal_frozen_pool = draw_noise(corr, m_cal, gen_cal, sense_model)
        if adaptive == 0:
            # Indices are identical across all eval draws
            g_f, _ = build_patch_groups(
                e_cal_frozen_pool,
                coords,
                adaptive=0,
                gauge=gauge,
                u_coil=u_coil,
                frozen_indices=idx_eval[0],
            )
            tau_f_scalar = float(torch.quantile(torch.linalg.svdvals(g_f)[:, 0], 1.0 - ALPHA_NOMINAL).item())
            tau_frozen_vec = torch.full((m_eval,), tau_f_scalar, dtype=torch.float32)
        else:
            tau_frozen_list = []
            for i in range(m_eval):
                g_f, _ = build_patch_groups(
                    e_cal_frozen_pool,
                    coords,
                    adaptive=0,
                    gauge=gauge,
                    u_coil=u_coil,
                    frozen_indices=idx_eval[i],
                )
                s1_f = torch.linalg.svdvals(g_f)[:, 0]
                tau_frozen_list.append(float(torch.quantile(s1_f, 1.0 - ALPHA_NOMINAL).item()))
            tau_frozen_vec = torch.tensor(tau_frozen_list, dtype=torch.float32)

        def summarize(tau_val: float | torch.Tensor) -> Dict[str, float]:
            if isinstance(tau_val, torch.Tensor):
                fpr = float((s1_eval > tau_val).to(torch.float32).mean().item())
                tau_mean = float(tau_val.mean().item())
            else:
                fpr = float((s1_eval > tau_val).to(torch.float32).mean().item())
                tau_mean = float(tau_val)
            rel_err = (tau_mean - q95_emp) / q95_emp
            return {
                "tau95": tau_mean,
                "rel_edge_err": rel_err,
                "fpr": fpr,
            }

        results[name] = {
            "factors": {"A": adaptive, "O": overlap, "C": corr, "G": gauge},
            "emp_s1_mean": mean_s1,
            "emp_s1_q95": q95_emp,
            "shift_vs_mp_pct": 100.0 * (q95_emp - tau_mp) / tau_mp,
            "calibrators": {
                "MP_GD": summarize(tau_mp),
                "Indep_MC": summarize(tau_indep_mc),
                "MC_Frozen": summarize(tau_frozen_vec),
                "MC_Rematch": summarize(tau_rematch),
            },
        }
    return {
        "tau_mp": tau_mp,
        "tau_indep_mc": tau_indep_mc,
        "m_cal": m_cal,
        "m_eval": m_eval,
        "configs": results,
    }


def run_series_2_spiked(
    sense_model: ExactSenseNoiseModel,
    smaps: torch.Tensor,
    phi_bg: torch.Tensor,
    m_cal: int = 200,
    m_eval: int = 100,
    snr_mult: float = 1.5,
) -> Dict:
    """Series II: Spiked low-rank recovery r in {1, 2, 3} on ONLY_A, FULL_coil, FULL_data."""
    regimes = [
        ("ONLY_A", 1, 0, 0, "none"),
        ("FULL_coil", 1, 1, 1, "coil"),
        ("FULL_data", 1, 1, 1, "data"),
    ]
    tau_mp = mp_upper_edge()
    coords_map = {o: build_candidate_coords(overlap=o)[1] for o in (0, 1)}
    u_coil_map = {o: precompute_coil_transport(smaps, coords_map[o]) for o in (0, 1)}

    # Indep_MC threshold
    gen_indep = torch.Generator().manual_seed(11001)
    e_indep = sample_white_noise(m_cal, gen_indep)
    g_indep, _ = build_patch_groups(e_indep, coords_map[0], adaptive=0, gauge="none")
    tau_indep_mc = float(torch.quantile(torch.linalg.svdvals(g_indep)[:, 0], 1.0 - ALPHA_NOMINAL).item())

    out = {}
    for reg_idx, (name, adaptive, overlap, corr, gauge) in enumerate(regimes):
        coords = coords_map[overlap]
        u_coil = u_coil_map[overlap] if gauge == "coil" else None
        use_coil_phase = gauge == "coil"

        # Independent calibration pool for MC_Rematch and MC_Frozen
        gen_cal = torch.Generator().manual_seed(70000 + 100 * reg_idx)
        e_cal_rematch = draw_noise(corr, m_cal, gen_cal, sense_model)
        g_cal_rematch, _ = build_patch_groups(e_cal_rematch, coords, adaptive=adaptive, gauge=gauge, u_coil=u_coil)
        tau_rematch = float(torch.quantile(torch.linalg.svdvals(g_cal_rematch)[:, 0], 1.0 - ALPHA_NOMINAL).item())
        e_cal_frozen_pool = draw_noise(corr, m_cal, gen_cal, sense_model)

        rank_results = {}
        for rank_r in (1, 2, 3):
            x_clean = build_spiked_field(
                rank_r=rank_r,
                snr_mult=snr_mult,
                phi_bg=phi_bg,
                use_coil_phase=use_coil_phase,
                coords=coords,
                u_coil=u_coil,
            )
            gen_eval = torch.Generator().manual_seed(80000 + 1000 * reg_idx + 10 * rank_r)
            e_eval = draw_noise(corr, m_eval, gen_eval, sense_model)
            y_eval = x_clean.unsqueeze(0) + e_eval  # [m_eval, H, W]

            # Build observed noisy patch group G_obs and its selected indices
            g_obs, idx_obs = build_patch_groups(y_eval, coords, adaptive=adaptive, gauge=gauge, u_coil=u_coil)

            # Build exact ground-truth patch group G_true at the SAME selected indices (and same phase alignment!)
            x_patches = extract_candidate_patches(x_clean.unsqueeze(0).expand(m_eval, -1, -1), coords)
            if gauge == "coil":
                x_patches = x_patches * u_coil.unsqueeze(0)
            elif gauge == "data":
                # Apply the EXACT phase factors u_data estimated from y_eval to x_clean so G_obs = G_true + G_noise
                y_patches = extract_candidate_patches(y_eval, coords)
                p0_y = y_patches[:, 0:1, :]
                ip = torch.sum(p0_y.conj() * y_patches, dim=-1, keepdim=True)
                ip_mag = torch.abs(ip)
                u_data = torch.where(ip_mag >= 1e-12, ip.conj() / ip_mag.clamp_min(1e-12), torch.ones_like(ip))
                u_data[:, 0:1, :] = 1.0 + 0.0j
                x_patches = x_patches * u_data

            idx_exp = idx_obs.unsqueeze(-1).expand(m_eval, K_COLS, M_DIM)
            g_true = torch.gather(x_patches, dim=1, index=idx_exp).transpose(1, 2).contiguous()  # [m_eval, m, K]
            g_true_norm2 = torch.sum(g_true.real ** 2 + g_true.imag ** 2, dim=(1, 2))  # [m_eval]

            # MC_Frozen thresholds for each eval realization's frozen indices
            tau_frozen_list = []
            for i in range(m_eval):
                g_f, _ = build_patch_groups(
                    e_cal_frozen_pool,
                    coords,
                    adaptive=0,
                    gauge=gauge,
                    u_coil=u_coil,
                    frozen_indices=idx_obs[i],
                )
                tau_frozen_list.append(float(torch.quantile(torch.linalg.svdvals(g_f)[:, 0], 1.0 - ALPHA_NOMINAL).item()))
            tau_frozen_vec = torch.tensor(tau_frozen_list, dtype=torch.float32)

            cal_taus = {
                "MP_GD": tau_mp,
                "Indep_MC": tau_indep_mc,
                "MC_Frozen": tau_frozen_vec,
                "MC_Rematch": tau_rematch,
            }
            cal_metrics = {}
            for cname, ctau in cal_taus.items():
                g_hat, r_hat = gd_optimal_shrink_fro(g_obs, ctau)
                err = g_hat - g_true
                err_norm2 = torch.sum(err.real ** 2 + err.imag ** 2, dim=(1, 2))
                rel_mse = err_norm2 / g_true_norm2.clamp_min(1e-12)
                abs_mse = err_norm2 / float(M_DIM * K_COLS)
                cal_metrics[cname] = {
                    "exact_rank_acc": float((r_hat == rank_r).to(torch.float32).mean().item()),
                    "over_rank_rate": float((r_hat > rank_r).to(torch.float32).mean().item()),
                    "under_rank_rate": float((r_hat < rank_r).to(torch.float32).mean().item()),
                    "mean_r_hat": float(r_hat.to(torch.float32).mean().item()),
                    "rel_mse_mean": float(rel_mse.mean().item()),
                    "abs_mse_mean": float(abs_mse.mean().item()),
                }

            # Also report noisy (un-denoised) baseline MSE
            noisy_err = g_obs - g_true
            noisy_norm2 = torch.sum(noisy_err.real ** 2 + noisy_err.imag ** 2, dim=(1, 2))
            rank_results[f"r{rank_r}"] = {
                "rank_true": rank_r,
                "noisy_rel_mse_mean": float((noisy_norm2 / g_true_norm2.clamp_min(1e-12)).mean().item()),
                "noisy_abs_mse_mean": float((noisy_norm2 / float(M_DIM * K_COLS)).mean().item()),
                "calibrators": cal_metrics,
            }
        out[name] = {
            "tau_rematch": tau_rematch,
            "ranks": rank_results,
        }
    return {
        "snr_mult": snr_mult,
        "m_cal": m_cal,
        "m_eval": m_eval,
        "regimes": out,
    }


def evaluate_go_stop(series1: Dict, series2: Dict) -> Dict:
    """Evaluate pre-registered GO/STOP criteria from B1_NL_RMT_PROTOCOL_RU.md Section 4."""
    cfgs = series1["configs"]
    # Cond 1: on FULL_coil and FULL_data, MP_GD and MC_Frozen both have FPR >= 0.25
    c1_checks = {}
    for k in ("FULL_coil", "FULL_data"):
        mp_fpr = cfgs[k]["calibrators"]["MP_GD"]["fpr"]
        fr_fpr = cfgs[k]["calibrators"]["MC_Frozen"]["fpr"]
        c1_checks[k] = {"MP_GD_fpr": mp_fpr, "MC_Frozen_fpr": fr_fpr, "pass": (mp_fpr >= 0.25 and fr_fpr >= 0.25)}
    cond1 = all(v["pass"] for v in c1_checks.values())

    # Cond 2: MC_Rematch has FPR in [0.02, 0.10] and |rel_edge_err| <= 0.05 on all 10 configs
    c2_fails = []
    for k, v in cfgs.items():
        rm = v["calibrators"]["MC_Rematch"]
        if not (0.02 <= rm["fpr"] <= 0.10 and abs(rm["rel_edge_err"]) <= 0.05):
            c2_fails.append({"config": k, "fpr": rm["fpr"], "rel_edge_err": rm["rel_edge_err"]})
    cond2 = len(c2_fails) == 0

    # Cond 3: on FULL_coil or FULL_data, MC_Rematch beats both MP_GD and MC_Frozen on MSE & exact_rank_acc
    # on >= 2/3 ranks with no MSE degradation on the remaining rank
    c3_regimes = {}
    for reg in ("FULL_coil", "FULL_data"):
        ranks = series2["regimes"][reg]["ranks"]
        wins_both = 0
        no_mse_degrade = True
        for rk in ("r1", "r2", "r3"):
            cm = ranks[rk]["calibrators"]
            rm_mse = cm["MC_Rematch"]["rel_mse_mean"]
            fr_mse = cm["MC_Frozen"]["rel_mse_mean"]
            mp_mse = cm["MP_GD"]["rel_mse_mean"]
            rm_acc = cm["MC_Rematch"]["exact_rank_acc"]
            fr_acc = cm["MC_Frozen"]["exact_rank_acc"]
            mp_acc = cm["MP_GD"]["exact_rank_acc"]
            if rm_mse < min(fr_mse, mp_mse) and rm_acc > max(fr_acc, mp_acc):
                wins_both += 1
            if rm_mse > min(fr_mse, mp_mse):
                no_mse_degrade = False
        c3_regimes[reg] = {
            "wins_both_mse_and_acc": wins_both,
            "no_mse_degrade": no_mse_degrade,
            "pass": (wins_both >= 2 and no_mse_degrade),
        }
    cond3 = any(v["pass"] for v in c3_regimes.values())

    return {
        "cond1_problem_severity": cond1,
        "cond1_detail": c1_checks,
        "cond2_null_calibration": cond2,
        "cond2_fails": c2_fails,
        "cond3_spiked_benefit": cond3,
        "cond3_detail": c3_regimes,
        "passes_b1_1_go": bool(cond1 and cond2 and cond3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B1.1 synthetic 4-factor non-local RMT verification.")
    parser.add_argument("--m-cal", type=int, default=200)
    parser.add_argument("--m-eval-null", type=int, default=200)
    parser.add_argument("--m-eval-spiked", type=int, default=100)
    parser.add_argument("--snr-mult", type=float, default=1.5)
    parser.add_argument("--out", type=Path, default=OUT_JSON_DEFAULT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    smaps, phi_bg = build_synthetic_coils()
    sense_model = ExactSenseNoiseModel(smaps)

    s1 = run_series_1_null(sense_model, smaps, m_cal=args.m_cal, m_eval=args.m_eval_null)
    s2 = run_series_2_spiked(
        sense_model,
        smaps,
        phi_bg,
        m_cal=args.m_cal,
        m_eval=args.m_eval_spiked,
        snr_mult=args.snr_mult,
    )
    decision = evaluate_go_stop(s1, s2)
    elapsed = time.perf_counter() - t0

    payload = {
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_sha256(),
        "geometry": {
            "H": H_IMG,
            "W": W_IMG,
            "p": PATCH_P,
            "m": M_DIM,
            "K": K_COLS,
            "n_coils": N_COILS,
            "accel_R": ACCEL_R,
            "sense_lam": SENSE_LAM,
            "sigma": SIGMA_NOISE,
            "alpha": ALPHA_NOMINAL,
        },
        "series1_null": s1,
        "series2_spiked": s2,
        "decision": decision,
        "elapsed_sec": elapsed,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Saved {args.out} in {elapsed:.2f}s | passes_b1_1_go={decision['passes_b1_1_go']}")
    print("Series I (r=0) FPR summary:")
    for k, v in s1["configs"].items():
        c = v["calibrators"]
        print(
            f"  {k:12s} | q95={v['emp_s1_q95']:.3f} ({v['shift_vs_mp_pct']:+5.1f}% vs MP) | "
            f"FPR: MP={c['MP_GD']['fpr']:.3f} Indep={c['Indep_MC']['fpr']:.3f} "
            f"Frozen={c['MC_Frozen']['fpr']:.3f} Rematch={c['MC_Rematch']['fpr']:.3f}"
        )
    print("Series II (spiked r=1,2,3) RelMSE & ExactRankAcc:")
    for reg, rv in s2["regimes"].items():
        print(f"  [{reg}] tau_rematch={rv['tau_rematch']:.3f}")
        for rk in ("r1", "r2", "r3"):
            cm = rv["ranks"][rk]["calibrators"]
            print(
                f"    {rk}: MP_GD(acc={cm['MP_GD']['exact_rank_acc']:.2f}, mse={cm['MP_GD']['rel_mse_mean']:.4f}) | "
                f"Frozen(acc={cm['MC_Frozen']['exact_rank_acc']:.2f}, mse={cm['MC_Frozen']['rel_mse_mean']:.4f}) | "
                f"Rematch(acc={cm['MC_Rematch']['exact_rank_acc']:.2f}, mse={cm['MC_Rematch']['rel_mse_mean']:.4f})"
            )


if __name__ == "__main__":
    main()
