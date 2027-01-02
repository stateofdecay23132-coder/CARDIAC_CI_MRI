"""AI-assisted: L0.2-L0.7 mathematical and synthetic verification of Spatiotemporal Encoding Graph.

Pre-registered protocol: docs/research/L0_ST_GRAPH_PROTOCOL_RU.md (commit 963b7e9).
Strictly CPU, zero OCMR/CMRxRecon downloads, frozen Phase 3H (src/inr4d/recon/harmonic_sense.py)
and locked results/ untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inr4d.recon import harmonic_sense as h3
from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    fft2c_torch,
    ifft2c_torch,
    make_vd_kt_mask,
    make_vista_kt_mask,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "docs/research/L0_ST_GRAPH_PROTOCOL_RU.md"
EXPECTED_PROTOCOL_SHA256 = "15372a8e9f90094e18396f6f85edb3d60c802c6f60733ba53e0c6989bb7f1b90"
A3_JSON_PATH = ROOT / "docs/research/a3_ocmr_results.json"

LOCAL_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (1, -1, 0),
)
EPS_G = 1e-12


def sha256_text_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


# =============================================================================
# 1. Exact Fourier, PSF, Normal Operator, and Mask Families (L0.2 / L0.3 / L0.5)
# =============================================================================

def tfft_ortho(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fft(x, dim=-1, norm="ortho")


def tifft_ortho(z: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft(z, dim=-1, norm="ortho")


def fft1c_y(x: torch.Tensor, dim: int = -3) -> torch.Tensor:
    return torch.fft.fftshift(
        torch.fft.fft(torch.fft.ifftshift(x, dim=dim), dim=dim, norm="ortho"),
        dim=dim,
    )


def ifft1c_y(k: torch.Tensor, dim: int = -3) -> torch.Tensor:
    return torch.fft.fftshift(
        torch.fft.ifft(torch.fft.ifftshift(k, dim=dim), dim=dim, norm="ortho"),
        dim=dim,
    )


def compute_st_psf(mask_hwt: torch.Tensor) -> torch.Tensor:
    """Exact 3D (y, x, h) PSF P(dy, dx, h) matching centered 2D spatial FFT + ortho temporal FFT.

    For z = F_t x, (A^* A)_{(i,k),(j,l)} = c_{ij} P((i - j) mod (H, W), (l - k) mod T).
    """
    m = mask_hwt.to(torch.float64)
    m_uncent = torch.fft.ifftshift(m, dim=(0, 1))
    return torch.fft.ifftn(m_uncent, dim=(0, 1, 2), norm="backward")


def compute_st_psf_1d(mask_ht: torch.Tensor) -> torch.Tensor:
    """Exact 2D (dy, h) PSF for 1D Cartesian readout-decoupled mask [H, T]."""
    m = mask_ht.to(torch.float64)
    m_uncent = torch.fft.ifftshift(m, dim=0)
    return torch.fft.ifftn(m_uncent, dim=(0, 1), norm="backward")


def normal_harmonic_1d_decoupled(
    z: torch.Tensor,
    smaps: torch.Tensor,
    mask_ht: torch.Tensor,
) -> torch.Tensor:
    """Exact matrix-free A^* A (z) in harmonic space exploiting 1D Cartesian readout decoupling.

    z      : [H, W, T] complex
    smaps  : [C, H, W] complex
    mask_ht: [H, T] bool/float
    """
    x = tifft_ortho(z)                                    # [H, W, T]
    cx = smaps.unsqueeze(-1) * x.unsqueeze(0)             # [C, H, W, T]
    ky = fft1c_y(cx, dim=-3)                              # [C, H, W, T]
    m = mask_ht.to(ky.real.dtype)[None, :, None, :]       # [1, H, 1, T]
    ky = ky * m
    imgs = ifft1c_y(ky, dim=-3)                           # [C, H, W, T]
    out_x = (smaps.conj().unsqueeze(-1) * imgs).sum(dim=0)
    return tfft_ortho(out_x)


def normal_harmonic_general(
    z: torch.Tensor,
    smaps: torch.Tensor,
    mask_hwt: torch.Tensor,
) -> torch.Tensor:
    """Exact matrix-free A^* A (z) in harmonic space for arbitrary 2D/1D Cartesian masks."""
    x = tifft_ortho(z)
    op = MultiCoilKTOperator(smaps, mask_hwt.to(torch.bool))
    return tfft_ortho(op.normal(x))


def dense_normal_from_operator(
    smaps: torch.Tensor,
    mask_hwt: torch.Tensor,
) -> torch.Tensor:
    """Build exact dense [H*W*T, H*W*T] complex128 matrix of A^* A in harmonic z-space."""
    H, W, T = mask_hwt.shape
    N = H * W * T
    s64 = smaps.to(torch.complex128)
    m_bool = mask_hwt.to(torch.bool)
    op = MultiCoilKTOperator(s64, m_bool)
    mat = torch.zeros((N, N), dtype=torch.complex128)
    for col in range(N):
        e = torch.zeros(N, dtype=torch.complex128)
        e[col] = 1.0
        z_e = e.reshape(H, W, T)
        out = tfft_ortho(op.normal(tifft_ortho(z_e)))
        mat[:, col] = out.reshape(-1)
    return mat


def dense_normal_from_formula(
    smaps: torch.Tensor,
    mask_hwt: torch.Tensor,
) -> torch.Tensor:
    """Build [H*W*T, H*W*T] complex128 matrix strictly from (A^*A)_{(i,k),(j,l)} = c_{ij} P(i-j, l-k)."""
    H, W, T = mask_hwt.shape
    s64 = smaps.to(torch.complex128)
    P = compute_st_psf(mask_hwt)  # [H, W, T] complex128
    # Coil inner-product matrix c_{(iy,ix),(jy,jx)} = sum_c conj(S_c(i)) S_c(j)
    S_flat = s64.reshape(s64.shape[0], H * W)
    C_ij = S_flat.conj().T @ S_flat  # [HW, HW]
    C_4d = C_ij.reshape(H, W, H, W)

    iy = torch.arange(H)[:, None]
    jy = torch.arange(H)[None, :]
    dy = (iy - jy) % H  # [H, H]

    ix = torch.arange(W)[:, None]
    jx = torch.arange(W)[None, :]
    dx = (ix - jx) % W  # [W, W]

    k = torch.arange(T)[:, None]
    l = torch.arange(T)[None, :]
    h_idx = (l - k) % T  # [T, T], NOTE l - k!

    P_6d = P[dy[:, None, :, None, None, None], dx[None, :, None, :, None, None], h_idx[None, None, None, None, :, :]]
    # P_6d shape: [H, W, H, W, T, T] -> reorder to [H, W, T, H, W, T]
    N_6d = C_4d[:, :, :, :, None, None] * P_6d
    N_6d = N_6d.permute(0, 1, 4, 2, 3, 5).contiguous()
    return N_6d.reshape(H * W * T, H * W * T)


def make_sheared_kt_mask(h: int, w: int, t: int, accel: int) -> tuple[np.ndarray, float]:
    """Classic UNFOLD/k-t SENSE sheared lattice: k_y = t (mod R)."""
    R = int(round(accel))
    mask_pt = np.zeros((h, t), dtype=bool)
    ky = np.arange(h)
    for f in range(t):
        mask_pt[(ky - f) % R == 0, f] = True
    mask = np.broadcast_to(mask_pt[:, None, :], (h, w, t)).copy()
    return mask, 1.0 / max(float(mask.mean()), 1e-12)


def make_equispaced_staggered_acs_mask(
    h: int,
    w: int,
    t: int,
    accel: float,
    acs_lines: int | None = None,
) -> tuple[np.ndarray, float]:
    """CMRxRecon-style central ACS + temporally staggered equispaced outer k_y lines."""
    mask_pt = np.zeros((h, t), dtype=bool)
    center = h // 2
    target = max(4, int(round(h / float(accel))))
    if acs_lines is None:
        acs_lines = max(4, min(target - 2, int(round(h * min(0.10, 0.36 / float(accel))))))
    lo = max(0, center - acs_lines // 2)
    hi = min(h, lo + acs_lines)
    mask_pt[lo:hi, :] = True

    outer = np.concatenate([np.arange(0, lo), np.arange(hi, h)])
    n_outer = min(max(target - (hi - lo), 0), len(outer))
    if n_outer > 0:
        stride = max(1, int(round(len(outer) / float(n_outer))))
        for f in range(t):
            shift = f % stride
            cand = outer[shift::stride]
            if len(cand) > n_outer:
                cand = cand[:n_outer]
            elif len(cand) < n_outer:
                rem = [idx for idx in outer if idx not in set(cand.tolist())]
                cand = np.concatenate([cand, np.array(rem[: n_outer - len(cand)], dtype=int)])
            mask_pt[cand, f] = True
    mask = np.broadcast_to(mask_pt[:, None, :], (h, w, t)).copy()
    return mask, 1.0 / max(float(mask.mean()), 1e-12)


def make_static_equispaced_acs_mask(
    h: int,
    w: int,
    t: int,
    accel: float,
    acs_lines: int | None = None,
) -> tuple[np.ndarray, float]:
    """Time-invariant equispaced+ACS mask (zero inter-harmonic coupling control)."""
    m0, _ = make_equispaced_staggered_acs_mask(h, w, 1, accel, acs_lines=acs_lines)
    mask = np.broadcast_to(m0[:, :, :1], (h, w, t)).copy()
    return mask, 1.0 / max(float(mask.mean()), 1e-12)


def build_mask_family(family: str, h: int, w: int, t: int, accel: float, seed: int = 0) -> tuple[np.ndarray, float]:
    if family == "VISTA":
        return make_vista_kt_mask(h, w, t, accel=accel)
    if family == "VD_Random":
        return make_vd_kt_mask(h, w, t, accel=accel, seed=seed)
    if family == "Sheared_kt":
        return make_sheared_kt_mask(h, w, t, accel=int(round(accel)))
    if family == "Equispaced_Staggered_ACS":
        return make_equispaced_staggered_acs_mask(h, w, t, accel=accel)
    if family == "Static_Equispaced_ACS":
        return make_static_equispaced_acs_mask(h, w, t, accel=accel)
    raise ValueError(f"Unknown mask family: {family}")


# =============================================================================
# 2. Sparse Spatiotemporal Encoding Graph & Difference Operator D, D^*
# =============================================================================

@dataclass(frozen=True)
class EdgeSpec:
    dy: int
    dx: int
    h: int
    is_alias: bool
    force_unit_psf: bool = False  # used only for h=0 random fallback when nonzero |P| exhausted


def enumerate_1d_alias_classes(
    P_1d: torch.Tensor,
    static_only: bool = False,
) -> list[dict[str, Any]]:
    """Enumerate undirected alias classes {(dy, h), (-dy, -h)} excluding (0,0) and local (+-1, 0)."""
    H, T = P_1d.shape
    mag = P_1d.abs().detach().cpu().numpy()
    visited: set[tuple[int, int]] = set()
    excluded = {(0, 0), (1 % H, 0), ((-1) % H, 0)}
    classes: list[dict[str, Any]] = []
    h_iter = [0] if static_only else list(range(T))
    for dy in range(H):
        for h in h_iter:
            if (dy, h) in excluded or (dy, h) in visited:
                continue
            inv = ((-dy) % H, (-h) % T)
            if inv in excluded:
                continue
            rep = min((dy, h), inv)
            visited.add((dy, h))
            visited.add(inv)
            size = 1 if (dy, h) == inv else 2
            amp = float(mag[rep[0], rep[1]])
            classes.append(
                {
                    "dy": int(rep[0]),
                    "h": int(rep[1]),
                    "inv": (int(inv[0]), int(inv[1])),
                    "size": size,
                    "amp": amp,
                    "score_l1": size * amp,
                    "energy_l2": size * (amp ** 2),
                }
            )
    # Deterministic tie-breaking by flattened index (dy, h)
    classes.sort(key=lambda c: (-c["score_l1"], c["dy"], c["h"]))
    return classes


def select_edges(
    P_1d: torch.Tensor,
    mode: str,
    k_alias: int = 6,
    rng_seed: int = 777,
) -> list[EdgeSpec]:
    """Select local + alias edge specs deterministically from P_1d [H, T]."""
    H, T = P_1d.shape
    edges: list[EdgeSpec] = [EdgeSpec(dy % H, dx, 0, False) for (dy, dx, _) in LOCAL_OFFSETS]
    if mode == "local_only" or k_alias <= 0:
        return edges
    if mode == "static_psf":
        cls_list = enumerate_1d_alias_classes(P_1d, static_only=True)
        for c in cls_list[:k_alias]:
            edges.append(EdgeSpec(c["dy"], 0, 0, True))
        return edges
    if mode == "st_psf":
        cls_list = enumerate_1d_alias_classes(P_1d, static_only=False)
        for c in cls_list[:k_alias]:
            edges.append(EdgeSpec(c["dy"], 0, c["h"], True))
        return edges
    if mode == "random_nonlocal":
        cls_all = enumerate_1d_alias_classes(P_1d, static_only=False)
        top_keys = {(c["dy"], c["h"]) for c in cls_all[:k_alias]}
        nz_non_top = [c for c in cls_all if c["amp"] > 1e-8 and (c["dy"], c["h"]) not in top_keys]
        rng = np.random.default_rng(rng_seed)
        if len(nz_non_top) >= k_alias:
            chosen_idx = rng.choice(len(nz_non_top), size=k_alias, replace=False)
            for idx in sorted(chosen_idx.tolist()):
                c = nz_non_top[idx]
                edges.append(EdgeSpec(c["dy"], 0, c["h"], True))
        else:
            # Active covariant fallback on sparse-comb masks (e.g. pure Sheared_kt where only 3 classes have |P|>0):
            # pick random h=0 spatial non-local edges with unit PSF factor (strictly gauge + time-shift covariant!)
            static_cls = enumerate_1d_alias_classes(P_1d, static_only=True)
            chosen_idx = rng.choice(len(static_cls), size=min(k_alias, len(static_cls)), replace=False)
            for idx in sorted(chosen_idx.tolist()):
                c = static_cls[idx]
                edges.append(EdgeSpec(c["dy"], 0, 0, True, force_unit_psf=True))
        return edges
    raise ValueError(f"Unknown edge selection mode: {mode}")


@dataclass
class PreparedGraph:
    edges: list[EdgeSpec]
    tau: torch.Tensor        # [L, H, W] complex
    kappa: torch.Tensor      # [L, H, W] real
    zeta: torch.Tensor       # [L] real (0 local, 1 alias)
    offset_emb: torch.Tensor # [L, 6] real
    n_local: int
    n_alias_active: int


def prepare_graph(
    smaps: torch.Tensor,
    mask_ht: torch.Tensor,
    mode: str,
    k_alias: int = 6,
    rng_seed: int = 777,
    drop_psf_phase_bug: bool = False,
    wrong_sign_transport: bool = False,
) -> PreparedGraph:
    """Precompute exact complex transports tau_e, confidences kappa_e, and embeddings."""
    C, H, W = smaps.shape
    T = mask_ht.shape[1]
    rdtype = smaps.real.dtype
    cdtype = smaps.dtype
    dev = smaps.device

    P_1d = compute_st_psf_1d(mask_ht.to(dev))  # [H, T] complex128
    rho = float(mask_ht.to(torch.float64).mean().item())
    edges = select_edges(P_1d, mode=mode, k_alias=k_alias, rng_seed=rng_seed)

    r_i = (smaps.abs() ** 2).sum(dim=0)  # [H, W] real
    L = len(edges)
    tau_list = []
    kappa_list = []
    zeta_list = []
    emb_list = []
    n_local = 0
    n_alias_active = 0

    for e in edges:
        dy_m = e.dy % H
        dx_m = e.dx % W
        h_m = e.h % T
        s_j = torch.roll(smaps, shifts=(dy_m, dx_m), dims=(1, 2))
        r_j = torch.roll(r_i, shifts=(dy_m, dx_m), dims=(0, 1))
        c_ij = (smaps.conj() * s_j).sum(dim=0)  # [H, W] complex

        denom_r = torch.sqrt((r_i * r_j).clamp_min(0.0)).clamp_min(EPS_G)
        chi_ij = (c_ij.abs() / denom_r).clamp(max=1.0)

        if not e.is_alias:
            n_local += 1
            q_e = c_ij
            kappa_e = chi_ij
            zeta_val = 0.0
        else:
            zeta_val = 1.0
            if e.force_unit_psf:
                q_e = c_ij
                omega = 1.0
                kappa_e = chi_ij * omega
                n_alias_active += 1
            else:
                p_val = P_1d[dy_m, h_m].to(cdtype)
                p_abs = float(P_1d[dy_m, h_m].abs().item())
                if drop_psf_phase_bug:
                    # Deliberate negative-control bug for L0.4: omit PSF phase on h != 0
                    q_e = c_ij * p_abs
                else:
                    q_e = c_ij * p_val
                omega = min(p_abs / max(rho, EPS_G), 1.0)
                kappa_e = chi_ij * omega
                if p_abs > EPS_G:
                    n_alias_active += 1

        tau_e = q_e / q_e.abs().clamp_min(EPS_G)
        if wrong_sign_transport and e.is_alias:
            tau_e = -tau_e

        tau_list.append(tau_e)
        kappa_list.append(kappa_e.to(rdtype))
        zeta_list.append(zeta_val)

        # Signed cyclic offsets in [-0.5, 0.5] for sinusoidal embedding
        dy_s = dy_m if dy_m <= H // 2 else dy_m - H
        dx_s = dx_m if dx_m <= W // 2 else dx_m - W
        h_s = h_m if h_m <= T // 2 else h_m - T
        emb_list.append(
            [
                math.sin(2.0 * math.pi * dy_s / H),
                math.cos(2.0 * math.pi * dy_s / H),
                math.sin(2.0 * math.pi * dx_s / W),
                math.cos(2.0 * math.pi * dx_s / W),
                math.sin(2.0 * math.pi * h_s / T),
                math.cos(2.0 * math.pi * h_s / T),
            ]
        )

    return PreparedGraph(
        edges=edges,
        tau=torch.stack(tau_list, dim=0),
        kappa=torch.stack(kappa_list, dim=0),
        zeta=torch.tensor(zeta_list, dtype=rdtype, device=dev),
        offset_emb=torch.tensor(emb_list, dtype=rdtype, device=dev),
        n_local=n_local,
        n_alias_active=max(n_alias_active, 1),
    )


def apply_D(z: torch.Tensor, graph: PreparedGraph) -> torch.Tensor:
    """(D z)_e[y, x, k] = z[y, x, k] - tau_e[y, x] * z[y - dy, x - dx, k + h]. Returns [L, H, W, T]."""
    outs = []
    for idx, e in enumerate(graph.edges):
        z_j = torch.roll(z, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))
        outs.append(z - graph.tau[idx].unsqueeze(-1) * z_j)
    return torch.stack(outs, dim=0)


def apply_D_adj(r: torch.Tensor, graph: PreparedGraph) -> torch.Tensor:
    """Exact Hermitian adjoint D^* r: [L, H, W, T] -> [H, W, T]."""
    out = torch.zeros_like(r[0])
    for idx, e in enumerate(graph.edges):
        re = r[idx]
        weighted = graph.tau[idx].conj().unsqueeze(-1) * re
        shifted = torch.roll(weighted, shifts=(-e.dy, -e.dx, e.h), dims=(0, 1, 2))
        out = out + re - shifted
    return out


def diag_DtWD(w: torch.Tensor, graph: PreparedGraph) -> torch.Tensor:
    """Exact diagonal of D^* W D for real nonnegative weights w [L, H, W, T]. Returns [H, W, T] real."""
    diag = torch.zeros_like(w[0])
    for idx, e in enumerate(graph.edges):
        we = w[idx]
        tau2 = (graph.tau[idx].abs() ** 2).unsqueeze(-1)
        shifted = torch.roll(tau2 * we, shifts=(-e.dy, -e.dx, e.h), dims=(0, 1, 2))
        diag = diag + we + shifted
    return diag


# =============================================================================
# 3. Compact Jointly Gauge- & Time-Shift-Covariant Networks (L0.4 / L0.6 / L0.7b)
# =============================================================================

class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 4):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="circular"),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="circular"),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedContextUNet(nn.Module):
    """2-level compact spatial U-Net operating on strictly gauge+time-shift invariant features."""

    def __init__(self, in_ch: int = 11, base_ch: int = 16):
        super().__init__()
        self.enc1 = ConvBlock2D(in_ch, base_ch)
        self.pool = nn.AvgPool2d(2, 2)
        self.bot = ConvBlock2D(base_ch, base_ch * 2)
        self.dec1 = ConvBlock2D(base_ch * 2 + base_ch, base_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, in_ch, H, W]
        h1 = self.enc1(x)
        b = self.bot(self.pool(h1))
        up = F.interpolate(b, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec1(torch.cat([up, h1], dim=1))


def build_invariant_node_features(
    z_t: torch.Tensor,
    z_0: torch.Tensor,
    g_t: torch.Tensor,
    r_hw: torch.Tensor,
    rho: float,
    stage_frac: float,
) -> torch.Tensor:
    """Return [T, 11, H, W] real features strictly invariant to local spatial gauge & cyclic time shift."""
    H, W, T = z_t.shape
    rdtype = z_t.real.dtype
    dev = z_t.device

    az = z_t.abs()
    az0 = z_0.abs()
    ag = g_t.abs()
    zg = z_t.conj() * g_t
    denom = 1.0 + az * ag
    zg_r = zg.real / denom
    zg_i = zg.imag / denom

    log_r = torch.log1p(r_hw).unsqueeze(-1).expand(H, W, T)
    rho_t = torch.full((H, W, T), rho, dtype=rdtype, device=dev)
    k_idx = torch.arange(T, dtype=rdtype, device=dev)
    k_freq = torch.minimum(k_idx, float(T) - k_idx) / max(T / 2.0, 1.0)
    k_feat = k_freq[None, None, :].expand(H, W, T)
    st_feat = torch.full((H, W, T), stage_frac, dtype=rdtype, device=dev)

    # Cross-harmonic pixel summary (strictly invariant to u_i and cyclic t_0!)
    dc_mag = az[..., 0:1].expand(H, W, T)
    if T > 1:
        ac_rms = torch.sqrt((az[..., 1:] ** 2).mean(dim=-1, keepdim=True).clamp_min(1e-12)).expand(H, W, T)
    else:
        ac_rms = torch.zeros_like(dc_mag)

    feats = torch.stack(
        [az, az0, ag, zg_r, zg_i, log_r, rho_t, k_feat, st_feat, dc_mag, ac_rms],
        dim=0,
    )  # [11, H, W, T]
    return feats.permute(3, 0, 1, 2).contiguous()  # [T, 11, H, W]


def solve_pcg_diff(
    matvec,
    rhs: torch.Tensor,
    z_init: torch.Tensor,
    inv_diag: torch.Tensor,
    n_iters: int = 4,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Differentiable Jacobi-preconditioned complex CG (exact covariance under diagonal unitary V)."""
    z = z_init
    r = rhs - matvec(z)
    p_z = inv_diag * r
    p = p_z
    rz_old = (r.real * p_z.real + r.imag * p_z.imag).sum()
    rhs_norm = torch.sqrt((rhs.real ** 2 + rhs.imag ** 2).sum().clamp_min(1e-24))
    for _ in range(n_iters):
        r_norm = torch.sqrt((r.real ** 2 + r.imag ** 2).sum().clamp_min(1e-24))
        if float((r_norm / rhs_norm).detach().item()) <= tol:
            break
        Ap = matvec(p)
        pAp = (p.real * Ap.real + p.imag * Ap.imag).sum().clamp_min(1e-24)
        alpha = rz_old / pAp
        z = z + alpha * p
        r = r - alpha * Ap
        p_z = inv_diag * r
        rz_new = (r.real * p_z.real + r.imag * p_z.imag).sum()
        beta = rz_new / rz_old.clamp_min(1e-24)
        p = p_z + beta * p
        rz_old = rz_new
    return z


class STEADOModel(nn.Module):
    """Spatiotemporal Encoding-Ambiguity Difference Operator (supports all 4 graph modes)."""

    def __init__(
        self,
        graph_mode: str,
        k_alias: int = 6,
        n_stages: int = 3,
        n_pcg: int = 4,
        base_ch: int = 16,
        edge_hidden: int = 24,
        rng_seed: int = 777,
    ):
        super().__init__()
        self.graph_mode = graph_mode
        self.k_alias = k_alias
        self.n_stages = n_stages
        self.n_pcg = n_pcg
        self.rng_seed = rng_seed

        self.unet = SharedContextUNet(in_ch=11, base_ch=base_ch)
        edge_in = 2 * base_ch + 10
        self.edge_head = nn.Sequential(
            nn.Conv2d(edge_in, edge_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(edge_hidden, edge_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(edge_hidden, 13, 1),
        )
        self.raw_lam = nn.Parameter(torch.full((n_stages,), -1.0))
        self.raw_eta = nn.Parameter(torch.full((n_stages,), -2.0))

    def forward(
        self,
        y_k: torch.Tensor,
        smaps: torch.Tensor,
        mask_ht: torch.Tensor,
        drop_psf_phase_bug: bool = False,
        return_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Reconstruct complex harmonic tensor z_hat [H, W, T] from 1D-decoupled k-space y_k [C, H, W, T]."""
        C, H, W, T = y_k.shape
        rdtype = smaps.real.dtype
        dev = smaps.device
        m_bool = mask_ht.to(dev)
        rho = float(m_bool.to(torch.float64).mean().item())
        r_hw = (smaps.abs() ** 2).sum(dim=0)

        # Adjoint A^* y in harmonic space (1D Cartesian exact: y_k is full 2D k-space)
        y_m = y_k * m_bool.to(rdtype)[None, :, None, :]
        x_adj = (smaps.conj().unsqueeze(-1) * ifft2c_torch(y_m, dims=(-3, -2))).sum(dim=0)
        z_adj = tfft_ortho(x_adj)

        # Sensitivity-power-compensated initialization (covariant under V!)
        z_init_raw = z_adj / r_hw.clamp_min(1e-8).unsqueeze(-1)
        scale = torch.sqrt((z_init_raw.abs() ** 2).mean()).clamp_min(1e-6).detach()
        z_t = z_init_raw / scale
        z_0 = z_t
        b = z_adj / scale

        graph = prepare_graph(
            smaps,
            m_bool,
            mode=self.graph_mode,
            k_alias=self.k_alias,
            rng_seed=self.rng_seed,
            drop_psf_phase_bug=drop_psf_phase_bug,
        )
        data_diag = (r_hw * rho).unsqueeze(-1).expand(H, W, T)
        debug_info: dict[str, Any] = {}

        for st in range(self.n_stages):
            Az_norm = normal_harmonic_1d_decoupled(z_t, smaps, m_bool)
            g_t = b - Az_norm
            st_frac = float(st) / float(max(self.n_stages - 1, 1))
            node_in = build_invariant_node_features(z_t, z_0, g_t, r_hw, rho, st_frac)
            feat = self.unet(node_in)  # [T, C_base, H, W]

            d_list = []
            w_list = []
            alpha_dbg = []
            for idx, e in enumerate(graph.edges):
                tau_e = graph.tau[idx].unsqueeze(-1)  # [H, W, 1]
                feat_j = torch.roll(feat, shifts=(-e.h, e.dy, e.dx), dims=(0, 2, 3))

                z_j = torch.roll(z_t, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))
                z0_j = torch.roll(z_0, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))
                g_j = torch.roll(g_t, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))

                tz_j = tau_e * z_j
                tz0_j = tau_e * z0_j
                tg_j = tau_e * g_j

                corr = z_t.conj() * tz_j
                cden = 1.0 + z_t.abs() * tz_j.abs()
                cr = (corr.real / cden).permute(2, 0, 1).unsqueeze(1)  # [T, 1, H, W]
                ci = (corr.imag / cden).permute(2, 0, 1).unsqueeze(1)

                kap = graph.kappa[idx][None, None, :, :].expand(T, 1, H, W)
                zet = graph.zeta[idx].view(1, 1, 1, 1).expand(T, 1, H, W)
                emb = graph.offset_emb[idx].view(1, 6, 1, 1).expand(T, 6, H, W)

                e_in = torch.cat([feat, feat_j, kap, zet, cr, ci, emb], dim=1)  # [T, 2C+10, H, W]
                e_out = self.edge_head(e_in)  # [T, 13, H, W]
                beta_e = e_out[:, 0, :, :].permute(1, 2, 0)  # [H, W, T]
                a_raw = torch.tanh(e_out[:, 1:, :, :]).permute(2, 3, 0, 1)  # [H, W, T, 12]
                a_c = torch.complex(a_raw[..., 0::2], a_raw[..., 1::2])      # [H, W, T, 6]

                carriers = torch.stack([z_t, tz_j, z_0, tz0_j, g_t, tg_j], dim=-1)  # [H, W, T, 6]
                dz_e = z_t - tz_j
                d_e = dz_e + (0.25 / math.sqrt(6.0)) * (a_c * carriers).sum(dim=-1)

                n_e = float(graph.n_local) if not e.is_alias else float(graph.n_alias_active)
                w_e = (graph.kappa[idx].unsqueeze(-1) / n_e) * (0.05 + 1.95 * torch.sigmoid(beta_e))
                d_list.append(d_e)
                w_list.append(w_e)
                if return_debug and st == 0:
                    alpha_dbg.append(a_c.detach())

            d_t = torch.stack(d_list, dim=0)  # [L, H, W, T]
            w_t = torch.stack(w_list, dim=0)  # [L, H, W, T]

            lam = 0.01 + 0.99 * torch.sigmoid(self.raw_lam[st])
            eta = 0.005 + 0.195 * torch.sigmoid(self.raw_eta[st])

            rhs = b + lam * apply_D_adj(w_t * d_t, graph) + eta * z_t
            h_diag = data_diag + lam * diag_DtWD(w_t, graph) + eta
            inv_diag = h_diag.clamp_min(1e-8).reciprocal()

            def matvec(v: torch.Tensor) -> torch.Tensor:
                return (
                    normal_harmonic_1d_decoupled(v, smaps, m_bool)
                    + lam * apply_D_adj(w_t * apply_D(v, graph), graph)
                    + eta * v
                )

            if return_debug and st == 0:
                debug_info["w0"] = w_t.detach()
                debug_info["d0"] = d_t.detach()
                debug_info["alpha0"] = torch.stack(alpha_dbg, dim=0)
                debug_info["diag0"] = h_diag.detach()
                debug_info["edges"] = [(e.dy, e.dx, e.h, e.is_alias) for e in graph.edges]

            z_t = solve_pcg_diff(matvec, rhs, z_t, inv_diag, n_iters=self.n_pcg)

        z_out = z_t * scale
        if return_debug:
            return z_out, debug_info
        return z_out


class PixelMoDLModel(nn.Module):
    """Equal-backbone, equal-param, jointly gauge+time-shift covariant Pixel-Space MoDL control."""

    def __init__(
        self,
        n_stages: int = 3,
        n_pcg: int = 4,
        base_ch: int = 16,
        pix_hidden: int = 32,
    ):
        super().__init__()
        self.n_stages = n_stages
        self.n_pcg = n_pcg
        self.unet = SharedContextUNet(in_ch=11, base_ch=base_ch)
        pix_in = base_ch + 3
        self.pix_head = nn.Sequential(
            nn.Conv2d(pix_in, pix_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(pix_hidden, pix_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(pix_hidden, 7, 1),
        )
        self.raw_lam = nn.Parameter(torch.full((n_stages,), -1.0))
        self.raw_eta = nn.Parameter(torch.full((n_stages,), -2.0))

    def forward(
        self,
        y_k: torch.Tensor,
        smaps: torch.Tensor,
        mask_ht: torch.Tensor,
    ) -> torch.Tensor:
        C, H, W, T = y_k.shape
        rdtype = smaps.real.dtype
        dev = smaps.device
        m_bool = mask_ht.to(dev)
        rho = float(m_bool.to(torch.float64).mean().item())
        r_hw = (smaps.abs() ** 2).sum(dim=0)

        y_m = y_k * m_bool.to(rdtype)[None, :, None, :]
        x_adj = (smaps.conj().unsqueeze(-1) * ifft2c_torch(y_m, dims=(-3, -2))).sum(dim=0)
        z_adj = tfft_ortho(x_adj)

        z_init_raw = z_adj / r_hw.clamp_min(1e-8).unsqueeze(-1)
        scale = torch.sqrt((z_init_raw.abs() ** 2).mean()).clamp_min(1e-6).detach()
        z_t = z_init_raw / scale
        z_0 = z_t
        b = z_adj / scale
        data_diag = (r_hw * rho).unsqueeze(-1).expand(H, W, T)

        k_idx = torch.arange(T, dtype=rdtype, device=dev)
        k_freq = (torch.minimum(k_idx, float(T) - k_idx) / max(T / 2.0, 1.0)).view(T, 1, 1, 1).expand(T, 1, H, W)
        log_r = torch.log1p(r_hw)[None, None, :, :].expand(T, 1, H, W)
        rho_f = torch.full((T, 1, H, W), rho, dtype=rdtype, device=dev)

        for st in range(self.n_stages):
            Az_norm = normal_harmonic_1d_decoupled(z_t, smaps, m_bool)
            g_t = b - Az_norm
            st_frac = float(st) / float(max(self.n_stages - 1, 1))
            node_in = build_invariant_node_features(z_t, z_0, g_t, r_hw, rho, st_frac)
            feat = self.unet(node_in)  # [T, base_ch, H, W]
            p_in = torch.cat([feat, log_r, rho_f, k_freq], dim=1)
            p_out = self.pix_head(p_in)  # [T, 7, H, W]

            beta_i = p_out[:, 0, :, :].permute(1, 2, 0)
            a_raw = torch.tanh(p_out[:, 1:, :, :]).permute(2, 3, 0, 1)  # [H, W, T, 6]
            a_c = torch.complex(a_raw[..., 0::2], a_raw[..., 1::2])     # [H, W, T, 3]
            carriers = torch.stack([z_t, z_0, g_t], dim=-1)             # [H, W, T, 3]

            z_prior = z_t + (0.25 / math.sqrt(3.0)) * (a_c * carriers).sum(dim=-1)
            w_i = 0.05 + 1.95 * torch.sigmoid(beta_i)

            lam = 0.01 + 0.99 * torch.sigmoid(self.raw_lam[st])
            eta = 0.005 + 0.195 * torch.sigmoid(self.raw_eta[st])

            rhs = b + lam * w_i * z_prior + eta * z_t
            inv_diag = (data_diag + lam * w_i + eta).clamp_min(1e-8).reciprocal()

            def matvec(v: torch.Tensor) -> torch.Tensor:
                return normal_harmonic_1d_decoupled(v, smaps, m_bool) + (lam * w_i + eta) * v

            z_t = solve_pcg_diff(matvec, rhs, z_t, inv_diag, n_iters=self.n_pcg)

        return z_t * scale


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 4. Synthetic Complex Multi-Coil Beating-Heart Cine Generator (Zero OCMR)
# =============================================================================

def generate_synthetic_cardiac_phantom(
    seed: int,
    h: int = 48,
    w: int = 32,
    t: int = 12,
    n_coils: int = 4,
    snr_db: float = 22.0,
) -> dict[str, Any]:
    """Generate realistic complex multi-coil beating cardiac cine slice (no inverse crime)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")

    # 1. Heterogeneous static torso + lungs + chest wall + ribs
    cy_t = rng.uniform(-0.08, 0.08)
    cx_t = rng.uniform(-0.08, 0.08)
    ry_t = rng.uniform(0.76, 0.88)
    rx_t = rng.uniform(0.78, 0.90)
    torso = (((yy - cy_t) / ry_t) ** 2 + ((xx - cx_t) / rx_t) ** 2) <= 1.0

    # Two dark lungs inside torso
    lung1 = (((yy - (cy_t - 0.10)) / 0.42) ** 2 + ((xx - (cx_t - 0.36)) / 0.24) ** 2) <= 1.0
    lung2 = (((yy - (cy_t + 0.05)) / 0.40) ** 2 + ((xx - (cx_t + 0.38)) / 0.22) ** 2) <= 1.0

    # Smooth chest wall texture + spine bright spot
    chest_base = rng.uniform(0.32, 0.52) + 0.10 * np.cos(4.0 * yy + rng.uniform(0, 6.28)) * np.sin(3.0 * xx)
    spine = np.exp(-(((yy - 0.52) / 0.14) ** 2 + ((xx - cx_t) / 0.16) ** 2)) * rng.uniform(0.35, 0.55)
    static_mag = np.where(torso, np.clip(chest_base + spine, 0.12, 0.95), 0.0)
    static_mag = np.where(lung1 | lung2, static_mag * rng.uniform(0.10, 0.22), static_mag)

    # 2. Moving heart: LV cavity + myocardium + RV crescent with 1-3 harmonic wall motion
    hc_y = rng.uniform(-0.22, 0.22)
    hc_x = rng.uniform(-0.14, 0.16)
    r_epi_0 = rng.uniform(0.24, 0.31)
    r_endo_0 = r_epi_0 * rng.uniform(0.58, 0.68)
    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    amp1 = rng.uniform(0.18, 0.30)
    amp2 = rng.uniform(0.05, 0.11)
    amp3 = rng.uniform(0.01, 0.04)
    # Mild regional wall-motion asymmetry (theta-dependent contraction)
    theta_hypo = rng.uniform(0.0, 2.0 * np.pi)
    hypo_strength = rng.uniform(0.0, 0.35)

    myo_int = rng.uniform(0.42, 0.58)
    blood_int = rng.uniform(0.92, 1.15)
    rv_int = blood_int * rng.uniform(0.85, 0.98)

    dy_h = yy - hc_y
    dx_h = xx - hc_x
    rad_h = np.sqrt(dy_h ** 2 + dx_h ** 2 + 1e-12)
    ang_h = np.arctan2(dy_h, dx_h)
    ang_mod = 1.0 - hypo_strength * 0.5 * (1.0 + np.cos(ang_h - theta_hypo))

    # RV offset
    rv_cy = hc_y - 0.06
    rv_cx = hc_x - r_epi_0 * 0.95
    rv_rad = np.sqrt((yy - rv_cy) ** 2 + (xx - rv_cx) ** 2 + 1e-12)

    mag_hwt = np.zeros((h, w, t), dtype=np.float32)
    heart_union = np.zeros((h, w), dtype=bool)
    for ti in range(t):
        tau_t = 2.0 * np.pi * ti / float(t)
        # Systolic contraction wave (periodic)
        contr = (
            amp1 * (0.5 - 0.5 * np.cos(tau_t + phi0))
            + amp2 * (0.5 - 0.5 * np.cos(2.0 * tau_t + 2.0 * phi0 + 0.4))
            + amp3 * (0.5 - 0.5 * np.cos(3.0 * tau_t + 3.0 * phi0 - 0.2))
        )
        r_endo_t = r_endo_0 * (1.0 - contr * ang_mod)
        r_epi_t = np.sqrt(np.maximum(r_endo_t ** 2 + (r_epi_0 ** 2 - r_endo_0 ** 2), (r_endo_t + 0.03) ** 2))
        r_rv_t = r_epi_0 * 0.78 * (1.0 - 0.8 * contr)

        # Smooth sub-pixel antialiased edges
        sig_e = 0.022
        p_endo = 1.0 / (1.0 + np.exp((rad_h - r_endo_t) / sig_e))
        p_epi = 1.0 / (1.0 + np.exp((rad_h - r_epi_t) / sig_e))
        p_rv_raw = 1.0 / (1.0 + np.exp((rv_rad - r_rv_t) / sig_e))
        p_rv = p_rv_raw * (1.0 - p_epi)

        frame = static_mag.copy()
        heart_w = np.clip(p_epi + p_rv, 0.0, 1.0)
        heart_sig = myo_int * (p_epi - p_endo) + blood_int * p_endo + rv_int * p_rv
        frame = (1.0 - heart_w) * frame + heart_sig
        mag_hwt[:, :, ti] = frame.astype(np.float32)
        heart_union |= (p_epi > 0.2) | (p_rv > 0.2)

    # Bounding box ROI around heart (+3 px margin)
    ys, xs = np.where(heart_union)
    y0 = max(0, int(ys.min()) - 3)
    y1 = min(h, int(ys.max()) + 4)
    x0 = max(0, int(xs.min()) - 3)
    x1 = min(w, int(xs.max()) + 4)
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True

    # 3. Complex B0 phase + non-separable pulsatile blood-flow phase
    c1, c2, c3 = rng.uniform(-1.6, 1.6, size=3)
    phi_b0 = c1 * xx + c2 * yy + c3 * (xx ** 2 - yy ** 2)
    t_ax = np.arange(t, dtype=np.float32)
    w_cyc = 2.0 * np.pi * t_ax / float(t)
    flow_env = np.exp(-0.5 * ((rad_h / max(r_epi_0, 0.1)) ** 2))
    psi_f = rng.uniform(0.0, 2.0 * np.pi)
    phi_flow = (
        0.75 * flow_env[:, :, None] * np.sin(3.0 * dx_h + 2.0 * dy_h)[:, :, None] * np.sin(w_cyc + psi_f)[None, None, :]
        + 0.45 * flow_env[:, :, None] * np.cos(2.5 * dy_h - 3.5 * dx_h)[:, :, None] * np.cos(2.0 * w_cyc + psi_f)[None, None, :]
    )
    x_gt = (mag_hwt * np.exp(1j * (phi_b0[:, :, None] + phi_flow))).astype(np.complex64)

    # 4. Circular Biot-Savart coil array
    smaps = np.zeros((n_coils, h, w), dtype=np.complex64)
    rot0 = rng.uniform(0.0, 2.0 * np.pi)
    for c in range(n_coils):
        ang = rot0 + 2.0 * np.pi * c / float(n_coils) + rng.uniform(-0.1, 0.1)
        cy_c, cx_c = 1.25 * math.sin(ang), 1.25 * math.cos(ang)
        dist2 = (yy - cy_c) ** 2 + (xx - cx_c) ** 2 + 0.25
        amp = 1.0 / np.sqrt(dist2)
        ph = np.arctan2(yy - cy_c, xx - cx_c) + rng.uniform(-0.5, 0.5)
        smaps[c] = (amp * np.exp(1j * ph)).astype(np.complex64)
    rss = np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
    smaps = smaps / np.maximum(rss, 1e-12)

    # 5. Full noisy multi-coil k-space CN(0, sigma^2)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64)
    x_t = torch.as_tensor(x_gt, dtype=torch.complex64)
    k_clean = fft2c_torch(s_t.unsqueeze(-1) * x_t.unsqueeze(0), dims=(-3, -2)).numpy()

    fg = mag_hwt > np.percentile(mag_hwt, 70)
    sig_rms = float(np.sqrt(np.mean(mag_hwt[fg] ** 2)))
    sigma_w = sig_rms * (10.0 ** (-snr_db / 20.0))
    noise = (
        rng.normal(0.0, 1.0, k_clean.shape).astype(np.float32)
        + 1j * rng.normal(0.0, 1.0, k_clean.shape).astype(np.float32)
    ) * np.float32(sigma_w / math.sqrt(2.0))
    k_full = (k_clean + noise).astype(np.complex64)

    return {
        "seed": seed,
        "k_full": torch.as_tensor(k_full, dtype=torch.complex64),
        "x_gt": torch.as_tensor(x_gt, dtype=torch.complex64),
        "z_gt": tfft_ortho(torch.as_tensor(x_gt, dtype=torch.complex64)),
        "smaps": torch.as_tensor(smaps, dtype=torch.complex64),
        "roi_mask": torch.as_tensor(roi_mask, dtype=torch.bool),
        "sigma_w": float(sigma_w),
    }


def compute_eval_metrics(
    z_hat: torch.Tensor,
    z_gt: torch.Tensor,
    roi_mask: torch.Tensor,
) -> dict[str, float]:
    """Compute complex PSNR (ROI & full), dynamic complex PSNR (k!=0, ROI), mag PSNR (ROI), HFEN."""
    x_hat = tifft_ortho(z_hat).detach()
    x_gt = tifft_ortho(z_gt).detach()
    roi = roi_mask.to(z_hat.device)
    peak_c = float(x_gt.abs().max().clamp_min(1e-8).item())

    def psnr_from_err(err: torch.Tensor, ref_peak: float) -> float:
        mse = float((err.abs() ** 2).mean().item())
        return float(10.0 * math.log10((ref_peak ** 2) / max(mse, 1e-16)))

    c_roi = psnr_from_err((x_hat - x_gt)[roi], peak_c)
    c_full = psnr_from_err(x_hat - x_gt, peak_c)

    # Dynamic complex PSNR: AC harmonics k != 0 in heart ROI
    z_diff_ac = (z_hat - z_gt)[roi, 1:]
    # Normalize by AC peak or full peak? Match standard dynamic_complex_psnr in repo: ref peak = full peak
    dyn_roi = psnr_from_err(z_diff_ac, peak_c)

    # Magnitude PSNR in heart ROI
    mag_err = (x_hat.abs() - x_gt.abs())[roi]
    mag_roi = psnr_from_err(mag_err, peak_c)

    # HFEN (2D Laplacian of Gaussian approximated via 3x3 discrete Laplacian on magnitude)
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=torch.float32,
        device=x_hat.device,
    ).view(1, 1, 3, 3)
    m_hat = x_hat.abs().permute(2, 0, 1).unsqueeze(1)  # [T, 1, H, W]
    m_gt = x_gt.abs().permute(2, 0, 1).unsqueeze(1)
    lh = F.conv2d(m_hat, lap_k, padding=1)
    lg = F.conv2d(m_gt, lap_k, padding=1)
    roi_t = roi[None, None, :, :].expand_as(lh)
    hfen = float(
        torch.linalg.vector_norm((lh - lg)[roi_t])
        / torch.linalg.vector_norm(lg[roi_t]).clamp_min(1e-12)
    )
    return {
        "complex_psnr_roi": c_roi,
        "dyn_complex_psnr_roi": dyn_roi,
        "complex_psnr_full": c_full,
        "mag_psnr_roi": mag_roi,
        "hfen_roi": hfen,
    }


def paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    n_boot: int = 2000,
    seed: int = 20270102,
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": float(diff.mean()),
        "median": float(np.median(diff)),
        "ci95": [float(lo), float(hi)],
        "wins_pos": int(np.sum(diff > 0)),
        "wins_neg": int(np.sum(diff < 0)),
    }


# =============================================================================
# 5. Stage Runners (L0.2, L0.3, L0.4, L0.5, L0.6, L0.7a, L0.7b)
# =============================================================================

def run_l0_2_dense_verification() -> dict[str, Any]:
    """L0.2: Verify (A^*A)_{(i,k),(j,l)} = c_{ij} P(i-j, l-k) against dense complex128 matrix."""
    rng = np.random.default_rng(2027)
    cases = [
        ("even_1d_vista", 8, 6, 4, 3, "VISTA", 4.0, True),
        ("odd_1d_vdrand", 7, 5, 5, 2, "VD_Random", 3.0, True),
        ("even_1d_sheared", 6, 6, 6, 3, "Sheared_kt", 3.0, True),
        ("mixed_2d_random", 6, 5, 4, 2, "2D_Random", 4.0, False),
    ]
    results = []
    max_err_all = 0.0
    max_1d_dx_all = 0.0
    for name, H, W, T, C, fam, acc, is_1d in cases:
        sr = rng.normal(size=(C, H, W))
        si = rng.normal(size=(C, H, W))
        smaps = torch.as_tensor(sr + 1j * si, dtype=torch.complex128)
        smaps = smaps / torch.sqrt((smaps.abs() ** 2).sum(dim=0, keepdim=True))

        if is_1d:
            m_np, r_eff = build_mask_family(fam, H, W, T, acc, seed=11)
        else:
            m_np = rng.random((H, W, T)) < (1.0 / acc)
            m_np[H // 2, W // 2, :] = True
            r_eff = 1.0 / float(m_np.mean())
        mask = torch.as_tensor(m_np, dtype=torch.bool)

        N_op = dense_normal_from_operator(smaps, mask)
        N_form = dense_normal_from_formula(smaps, mask)
        err_formula = float((N_op - N_form).abs().max().item())
        err_herm = float((N_form - N_form.conj().T).abs().max().item())
        max_err_all = max(max_err_all, err_formula, err_herm)

        P = compute_st_psf(mask)
        if is_1d:
            dx_leak = float(P[:, 1:, :].abs().max().item()) if W > 1 else 0.0
            max_1d_dx_all = max(max_1d_dx_all, dx_leak)
            z_rand = torch.as_tensor(
                rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T)),
                dtype=torch.complex128,
            )
            y_gen = normal_harmonic_general(z_rand, smaps, mask)
            y_1d = normal_harmonic_1d_decoupled(z_rand, smaps, mask[:, 0, :])
            err_1d_op = float((y_gen - y_1d).abs().max().item())
            max_err_all = max(max_err_all, err_1d_op)
        else:
            dx_leak = None
            err_1d_op = None

        results.append(
            {
                "case": name,
                "shape": [C, H, W, T],
                "mask_family": fam,
                "r_eff": round(float(r_eff), 4),
                "max_abs_err_dense_vs_formula": err_formula,
                "max_abs_err_hermitian": err_herm,
                "max_abs_psf_dx_nonzero": dx_leak,
                "max_abs_err_1d_decoupled_op": err_1d_op,
                "passed": bool(
                    err_formula < 1e-12
                    and err_herm < 1e-12
                    and (dx_leak is None or dx_leak < 1e-14)
                    and (err_1d_op is None or err_1d_op < 1e-12)
                ),
            }
        )
    return {
        "cases": results,
        "max_error_overall": max_err_all,
        "max_1d_dx_leak": max_1d_dx_all,
        "passed": all(r["passed"] for r in results),
    }


def load_a3_ocmr_shapes() -> list[dict[str, Any]]:
    d = json.loads(A3_JSON_PATH.read_text(encoding="utf-8"))
    recs = d["records"]["R8x_vista"]
    out = []
    for fname, rec in recs.items():
        C, H, W, T = rec["shape"]
        out.append({"file": fname, "C": int(C), "H": int(H), "W": int(W), "T": int(T)})
    return out


def run_l0_3_interharmonic_energy() -> dict[str, Any]:
    """L0.3: Measure exact off-diagonal and inter-harmonic (h!=0) PSF energy on all 15 OCMR shapes."""
    shapes = load_a3_ocmr_shapes()
    families = ["VISTA", "VD_Random", "Sheared_kt", "Equispaced_Staggered_ACS", "Static_Equispaced_ACS"]
    accels = [4, 8, 12]

    summary: dict[str, dict[str, Any]] = {}
    max_parseval_err = 0.0

    for fam in families:
        summary[fam] = {}
        for R in accels:
            fracs = []
            cohs = []
            r_effs = []
            per_scan = []
            for s in shapes:
                H, W, T = s["H"], s["W"], s["T"]
                m_np, r_eff = build_mask_family(fam, H, W, T, float(R), seed=0)
                m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.float64)
                P = compute_st_psf_1d(m_ht)
                rho = float(m_ht.mean().item())
                p_sq = (P.abs() ** 2).numpy()

                e_tot = float(p_sq.sum())
                e_off_emp = float(e_tot - p_sq[0, 0])
                e_off_exact = rho * (1.0 - rho)
                max_parseval_err = max(max_parseval_err, abs(e_off_emp - e_off_exact))

                e_h_nz_emp = float(p_sq[:, 1:].sum())
                m_bar = m_ht.mean(dim=1).numpy()
                e_h_nz_exact = float(np.mean(m_bar * (1.0 - m_bar)))
                max_parseval_err = max(max_parseval_err, abs(e_h_nz_emp - e_h_nz_exact))

                frac_h_nz = e_h_nz_emp / max(e_off_emp, 1e-16)
                p_mag = P.abs().numpy().copy()
                p_mag[0, 0] = 0.0
                coh = float(p_mag.max() / max(rho, 1e-16))

                fracs.append(frac_h_nz)
                cohs.append(coh)
                r_effs.append(r_eff)
                per_scan.append(
                    {
                        "file": s["file"],
                        "H": H,
                        "T": T,
                        "r_eff": round(float(r_eff), 4),
                        "e_off": e_off_exact,
                        "frac_h_nonzero": frac_h_nz,
                        "max_sidelobe_over_rho": coh,
                    }
                )
            summary[fam][f"R{R}x"] = {
                "n_shapes": len(shapes),
                "mean_r_eff": float(np.mean(r_effs)),
                "mean_frac_h_nonzero": float(np.mean(fracs)),
                "min_frac_h_nonzero": float(np.min(fracs)),
                "max_frac_h_nonzero": float(np.max(fracs)),
                "mean_max_sidelobe_over_rho": float(np.mean(cohs)),
                "per_scan": per_scan,
            }

    vista_r8_min = summary["VISTA"]["R8x"]["min_frac_h_nonzero"]
    return {
        "max_parseval_identity_err": max_parseval_err,
        "summary": summary,
        "vista_r8_above_20pct": bool(vista_r8_min >= 0.20),
        "passed": bool(max_parseval_err < 1e-12),
    }


def run_l0_4_symmetry_verification() -> dict[str, Any]:
    """L0.4: End-to-end exact spatial gauge + cyclic time-shift covariance (float64 & float32) + negative tests."""
    # Use H=24, W=12, T=8, R=4x VISTA so n_outer > 0 and top-6 strictly includes active h != 0 edges
    H, W, T, C = 24, 12, 8, 3
    m_np, _ = make_vista_kt_mask(H, W, T, accel=4.0)
    m_ht_base = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
    P_chk = compute_st_psf_1d(m_ht_base)
    top6_hnz = sum(1 for c in enumerate_1d_alias_classes(P_chk)[:6] if c["h"] != 0 and c["amp"] > 1e-8)
    assert top6_hnz >= 1, "L0.4 mask must contain active h != 0 edges in top-6"

    rng = np.random.default_rng(404)
    s_np = rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))
    s_np = s_np / np.sqrt(np.sum(np.abs(s_np) ** 2, axis=0, keepdims=True))
    x_np = rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))
    phi_u = rng.uniform(-np.pi, np.pi, size=(H, W))
    u_np = np.exp(1j * phi_u)

    def run_precision(dtype_r, dtype_c, shifts: list[int]) -> dict[str, Any]:
        torch.manual_seed(404)
        model = STEADOModel("st_psf", k_alias=6, n_stages=3, n_pcg=6, base_ch=8, edge_hidden=12).to(dtype_r)
        model.eval()
        s0 = torch.as_tensor(s_np, dtype=dtype_c)
        x0 = torch.as_tensor(x_np, dtype=dtype_c)
        y0 = fft2c_torch(s0.unsqueeze(-1) * x0.unsqueeze(0), dims=(-3, -2))
        y0 = y0 * m_ht_base.to(dtype_r)[None, :, None, :]

        with torch.no_grad():
            z_base, dbg_base = model(y0, s0, m_ht_base, return_debug=True)
            x_base = tifft_ortho(z_base)
            z_norm = float(torch.linalg.vector_norm(z_base).item())

            per_shift = []
            max_z_rel = 0.0
            max_mag_err = 0.0
            max_w_err = 0.0
            max_diag_err = 0.0
            for t0 in shifts:
                u = torch.as_tensor(u_np, dtype=dtype_c)
                # S'_{c,i} = conj(u_i) S_{c,i}, x'_{i,t} = u_i x_{i,(t+t0) mod T}, M'_t = M_{(t+t0) mod T}
                s_tr = s0 * u.conj().unsqueeze(0)
                m_tr = torch.roll(m_ht_base, shifts=-t0, dims=1)
                y_tr = torch.roll(y0, shifts=-t0, dims=-1)

                z_tr, dbg_tr = model(y_tr, s_tr, m_tr, return_debug=True)
                x_tr = tifft_ortho(z_tr)

                k_arr = torch.arange(T, dtype=dtype_r)
                phase_t = torch.exp(1j * (2.0 * math.pi * k_arr * t0 / float(T))).to(dtype_c)
                V = u.unsqueeze(-1) * phase_t[None, None, :]  # [H, W, T]

                z_rel_err = float(torch.linalg.vector_norm(z_tr - V * z_base).item() / max(z_norm, 1e-12))
                x_exp_mag = torch.roll(x_base.abs(), shifts=-t0, dims=-1)
                mag_err = float((x_tr.abs() - x_exp_mag).abs().max().item())
                w_err = float((dbg_tr["w0"] - dbg_base["w0"]).abs().max().item())
                diag_err = float((dbg_tr["diag0"] - dbg_base["diag0"]).abs().max().item())
                edges_match = dbg_tr["edges"] == dbg_base["edges"]

                max_z_rel = max(max_z_rel, z_rel_err)
                max_mag_err = max(max_mag_err, mag_err)
                max_w_err = max(max_w_err, w_err)
                max_diag_err = max(max_diag_err, diag_err)
                per_shift.append(
                    {
                        "t0": t0,
                        "edges_identical": edges_match,
                        "z_rel_err": z_rel_err,
                        "mag_max_err": mag_err,
                        "weight_max_err": w_err,
                        "jacobi_diag_max_err": diag_err,
                    }
                )

            # Negative control 1: drop PSF phase on h != 0 (breaks cyclic time-shift equivariance!)
            t0_neg = 3
            u = torch.as_tensor(u_np, dtype=dtype_c)
            s_tr = s0 * u.conj().unsqueeze(0)
            m_tr = torch.roll(m_ht_base, shifts=-t0_neg, dims=1)
            y_tr = torch.roll(y0, shifts=-t0_neg, dims=-1)
            z_bug_base = model(y0, s0, m_ht_base, drop_psf_phase_bug=True)
            z_bug_tr = model(y_tr, s_tr, m_tr, drop_psf_phase_bug=True)
            k_arr = torch.arange(T, dtype=dtype_r)
            V_neg = u.unsqueeze(-1) * torch.exp(1j * (2.0 * math.pi * k_arr * t0_neg / float(T))).to(dtype_c)[None, None, :]
            neg_no_psf_phase_err = float(
                torch.linalg.vector_norm(z_bug_tr - V_neg * z_bug_base).item()
                / max(float(torch.linalg.vector_norm(z_bug_base).item()), 1e-12)
            )

            # Negative control 2: time-dependent spatial phase u(i, t) (NOT a symmetry of static S_c(i))
            phi_tv = rng.uniform(-np.pi, np.pi, size=(H, W, T))
            u_tv = torch.as_tensor(np.exp(1j * phi_tv), dtype=dtype_c)
            y_tv = fft2c_torch(s0.unsqueeze(-1) * (u_tv * x0).unsqueeze(0), dims=(-3, -2)) * m_ht_base.to(dtype_r)[None, :, None, :]
            z_tv = model(y_tv, s0, m_ht_base)
            neg_time_varying_phase_err = float(
                torch.linalg.vector_norm(tifft_ortho(z_tv).abs() - x_base.abs()).item()
                / max(float(torch.linalg.vector_norm(x_base.abs()).item()), 1e-12)
            )

        return {
            "per_shift": per_shift,
            "max_z_rel_err": max_z_rel,
            "max_mag_err": max_mag_err,
            "max_weight_err": max_w_err,
            "max_diag_err": max_diag_err,
            "neg_ctrl_drop_psf_phase_err": neg_no_psf_phase_err,
            "neg_ctrl_time_varying_phase_err": neg_time_varying_phase_err,
        }

    # Also test PixelMoDL symmetry in float64
    torch.manual_seed(404)
    pix_model = PixelMoDLModel(n_stages=3, n_pcg=6, base_ch=8, pix_hidden=16).to(torch.float64)
    pix_model.eval()
    with torch.no_grad():
        s0 = torch.as_tensor(s_np, dtype=torch.complex128)
        x0 = torch.as_tensor(x_np, dtype=torch.complex128)
        y0 = fft2c_torch(s0.unsqueeze(-1) * x0.unsqueeze(0), dims=(-3, -2)) * m_ht_base.to(torch.float64)[None, :, None, :]
        zp_base = pix_model(y0, s0, m_ht_base)
        u = torch.as_tensor(u_np, dtype=torch.complex128)
        t0 = 3
        zp_tr = pix_model(torch.roll(y0, -t0, dims=-1), s0 * u.conj().unsqueeze(0), torch.roll(m_ht_base, -t0, dims=1))
        k_arr = torch.arange(T, dtype=torch.float64)
        V = u.unsqueeze(-1) * torch.exp(1j * (2.0 * math.pi * k_arr * t0 / float(T))).to(torch.complex128)[None, None, :]
        pix_sym_err = float(torch.linalg.vector_norm(zp_tr - V * zp_base).item() / max(float(torch.linalg.vector_norm(zp_base).item()), 1e-12))

    res64 = run_precision(torch.float64, torch.complex128, shifts=[1, 3, T - 1])
    res32 = run_precision(torch.float32, torch.complex64, shifts=[1, 3, T - 1])

    passed = bool(
        res64["max_z_rel_err"] < 1e-11
        and res64["max_mag_err"] < 1e-11
        and res32["max_z_rel_err"] < 1e-4
        and pix_sym_err < 1e-11
        and res64["neg_ctrl_drop_psf_phase_err"] > 1e-2
        and res64["neg_ctrl_time_varying_phase_err"] > 1e-2
    )
    return {
        "float64": res64,
        "float32": res32,
        "pixel_modl_float64_z_rel_err": pix_sym_err,
        "passed": passed,
    }


def run_l0_5_sparsity_and_tail_bounds() -> dict[str, Any]:
    """L0.5: Top-K energy concentration, exact ||Q_K||_op vs EADO l1-tail bound, and coil modulation."""
    rep_shapes = [
        ("fs_0146_0_55T", 104, 192, 15),
        ("fs_0045_3T_median", 144, 192, 25),
        ("fs_0095_1_5T_large", 176, 224, 28),
    ]
    families = ["VISTA", "VD_Random", "Sheared_kt", "Equispaced_Staggered_ACS", "Static_Equispaced_ACS"]
    accels = [4, 8, 12]
    ks = [0, 4, 6, 8, 12, 16, 24, 32]

    results: dict[str, Any] = {}
    max_bound_violation = 0.0

    for sname, H, W, T in rep_shapes:
        results[sname] = {}
        for fam in families:
            results[sname][fam] = {}
            for R in accels:
                m_np, r_eff = build_mask_family(fam, H, W, T, float(R), seed=0)
                m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.float64)
                P = compute_st_psf_1d(m_ht)  # [H, T]
                rho = float(m_ht.mean().item())
                e_off = rho * (1.0 - rho)
                st_classes = enumerate_1d_alias_classes(P, static_only=False)
                stat_classes = enumerate_1d_alias_classes(P, static_only=True)

                # Local retained set O_0 = {(0,0), (1,0), (-1,0)}
                base_mask = np.zeros((H, T), dtype=bool)
                base_mask[0, 0] = True
                base_mask[1 % H, 0] = True
                base_mask[(-1) % H, 0] = True

                k_rows = {}
                for K in ks:
                    def eval_set(cls_list: list[dict[str, Any]]) -> dict[str, float]:
                        keep = base_mask.copy()
                        for c in cls_list[:K]:
                            keep[c["dy"], c["h"]] = True
                            keep[c["inv"][0], c["inv"][1]] = True
                        p_np = P.numpy()
                        p_sq = np.abs(p_np) ** 2
                        e_cap = float(p_sq[keep].sum() - p_sq[0, 0])
                        eta_l2 = e_cap / max(e_off, 1e-16)
                        # Discarded kernel q(dy, dk) = P(dy, -dk) * 1_{(dy,-dk) not in O}
                        q_disc = np.where(keep, 0.0 + 0.0j, p_np)
                        l1_tail = float(np.abs(q_disc).sum())
                        # Exact operator norm of circulant Q: max |FFT2(q_disc)| (since q(dy, -dk) flips t-axis only)
                        q_hat = np.fft.fftn(q_disc)
                        op_norm = float(np.abs(q_hat).max())
                        return {
                            "eta_l2": eta_l2,
                            "exact_q_op_norm": op_norm,
                            "eado_l1_tail_bound": l1_tail,
                        }

                    st_m = eval_set(st_classes)
                    sp_m = eval_set(stat_classes)
                    max_bound_violation = max(
                        max_bound_violation,
                        st_m["exact_q_op_norm"] - st_m["eado_l1_tail_bound"],
                        sp_m["exact_q_op_norm"] - sp_m["eado_l1_tail_bound"],
                    )
                    k_rows[f"K{K}"] = {
                        "st_psf": st_m,
                        "static_psf": sp_m,
                    }

                results[sname][fam][f"R{R}x"] = {
                    "r_eff": round(float(r_eff), 4),
                    "total_l1_off_diag": float(np.abs(P.numpy()).sum() - rho),
                    "n_h_nonzero_in_top6": int(sum(1 for c in st_classes[:6] if c["h"] != 0 and c["amp"] > 1e-8)),
                    "n_h_nonzero_in_top12": int(sum(1 for c in st_classes[:12] if c["h"] != 0 and c["amp"] > 1e-8)),
                    "top6_st_offsets": [
                        {"dy": c["dy"], "h": c["h"], "amp": round(c["amp"], 5), "size": c["size"]}
                        for c in st_classes[:6]
                    ],
                    "by_K": k_rows,
                }

    # Coil modulation check on realistic 30-coil 144x192 Biot-Savart array
    H_c, W_c, T_c, C_c = 144, 192, 25, 30
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H_c), np.linspace(-1.0, 1.0, W_c), indexing="ij")
    smaps = np.zeros((C_c, H_c, W_c), dtype=np.complex128)
    for c in range(C_c):
        ang = 2.0 * np.pi * c / float(C_c)
        cy_c, cx_c = 1.25 * math.sin(ang), 1.25 * math.cos(ang)
        dist2 = (yy - cy_c) ** 2 + (xx - cx_c) ** 2 + 0.18
        smaps[c] = (1.0 / np.sqrt(dist2)) * np.exp(1j * np.arctan2(yy - cy_c, xx - cx_c))
    smaps /= np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
    mean_c_dy = np.zeros(H_c, dtype=np.float64)
    for dy in range(H_c):
        c_ij = np.sum(np.conj(smaps) * np.roll(smaps, shift=dy, axis=1), axis=0)
        mean_c_dy[dy] = float(np.mean(np.abs(c_ij)))

    m_v8, _ = make_vista_kt_mask(H_c, W_c, T_c, accel=8.0)
    P_v8 = compute_st_psf_1d(torch.as_tensor(m_v8[:, 0, :], dtype=torch.float64))
    cls_plain = enumerate_1d_alias_classes(P_v8, static_only=False)
    cls_coil = sorted(
        cls_plain,
        key=lambda c: (-(c["score_l1"] * mean_c_dy[c["dy"]]), c["dy"], c["h"]),
    )
    top12_plain = {(c["dy"], c["h"]) for c in cls_plain[:12]}
    top12_coil = {(c["dy"], c["h"]) for c in cls_coil[:12]}

    med_vista_k12 = results["fs_0045_3T_median"]["VISTA"]["R8x"]["by_K"]["K12"]["st_psf"]
    med_sheared_k12 = results["fs_0045_3T_median"]["Sheared_kt"]["R8x"]["by_K"]["K12"]["st_psf"]
    return {
        "by_shape": results,
        "coil_modulation_30c_144x192": {
            "mean_abs_c_dy_0": float(mean_c_dy[0]),
            "mean_abs_c_dy_1": float(mean_c_dy[1]),
            "mean_abs_c_dy_half_fov": float(mean_c_dy[H_c // 2]),
            "min_mean_abs_c_dy": float(mean_c_dy.min()),
            "top12_overlap_plain_vs_coil_weighted": int(len(top12_plain & top12_coil)),
        },
        "max_op_vs_l1_bound_violation": max_bound_violation,
        "vista_median_r8_k12_eta_l2": med_vista_k12["eta_l2"],
        "vista_median_r8_k12_l1_bound": med_vista_k12["eado_l1_tail_bound"],
        "sheared_median_r8_k12_eta_l2": med_sheared_k12["eta_l2"],
        "vista_sparse_concentration_flag": bool(
            med_vista_k12["eta_l2"] < 0.50 or med_vista_k12["eado_l1_tail_bound"] > 1.0
        ),
        "passed": bool(max_bound_violation <= 1e-12),
    }


def _estimate_conv2d_flops(in_ch: int, out_ch: int, k: int, h: int, w: int, batch: int) -> float:
    # 2 FLOPs per MAC (EADO Sec. 9 convention)
    return 2.0 * float(batch) * float(h * w) * float(in_ch * out_ch * k * k)


def _estimate_unet_flops(in_ch: int, base_ch: int, h: int, w: int, t: int) -> float:
    # 2-level U-Net: enc1 (in->B, B->B) @ HxW + bot (B->2B, 2B->2B) @ (H/2)x(W/2) + dec1 (3B->B, B->B) @ HxW
    f = 0.0
    f += _estimate_conv2d_flops(in_ch, base_ch, 3, h, w, t)
    f += _estimate_conv2d_flops(base_ch, base_ch, 3, h, w, t)
    f += _estimate_conv2d_flops(base_ch, 2 * base_ch, 3, h // 2, w // 2, t)
    f += _estimate_conv2d_flops(2 * base_ch, 2 * base_ch, 3, h // 2, w // 2, t)
    f += _estimate_conv2d_flops(3 * base_ch, base_ch, 3, h, w, t)
    f += _estimate_conv2d_flops(base_ch, base_ch, 3, h, w, t)
    return f


def _estimate_edge_head_flops(base_ch: int, hidden: int, L: int, h: int, w: int, t: int) -> float:
    in_ch = 2 * base_ch + 10
    per_edge = (
        _estimate_conv2d_flops(in_ch, hidden, 1, h, w, t)
        + _estimate_conv2d_flops(hidden, hidden, 1, h, w, t)
        + _estimate_conv2d_flops(hidden, 13, 1, h, w, t)
    )
    return float(L) * per_edge


def run_l0_6_compute_and_memory() -> dict[str, Any]:
    """L0.6: Exact FLOPs (EADO convention), parameter counts, peak memory, and CPU timing on median OCMR."""
    C, H, W, T = 30, 144, 192, 25
    N_hw = H * W
    N_vox = H * W * T

    # EADO convention: 5 * N * log2(N) per complex FFT of size N
    fft2d_cost = 5.0 * N_hw * math.log2(N_hw)
    fft1d_y_cost = 5.0 * H * math.log2(H)
    fft1d_t_cost = 5.0 * T * math.log2(T)

    # One A^*A call in harmonic space:
    # General 2D-FFT: 2*H*W temporal 1D FFTs + 2*C*T spatial 2D FFTs + 2*C*N_vox complex mults (6 FLOPs) + C-sum (2 FLOPs)
    aa_2d_flops = 2.0 * N_hw * fft1d_t_cost + 2.0 * C * T * fft2d_cost + 14.0 * C * N_vox
    # 1D readout-decoupled y-FFT: 2*H*W temporal 1D FFTs + 2*C*W*T spatial 1D y-FFTs + coil mult/sum
    aa_1d_flops = 2.0 * N_hw * fft1d_t_cost + 2.0 * C * W * T * fft1d_y_cost + 14.0 * C * N_vox
    # One D^* W D call with L edges: per edge ~ 2 complex mults (12 FLOPs) + 3 complex adds (6 FLOPs) + real mult (2) = ~20 FLOPs/vox
    def dtwd_flops(L: int) -> float:
        return 20.0 * float(L) * float(N_vox)

    # Phase 3H reference: F36 (36 iters * (A^*A + 12x12 patch SVD ~ 25% of FFT)) + H (28 PCG * (A^*A + L=2 D^*WD))
    # Note: 12x12 patch Casorati SVD on (144x25): ~144*25^2*4 flops per patch * (144*192/144) patches
    n_patches = (H // 12) * (W // 12)
    f36_svd_per_iter = float(n_patches) * 144.0 * (T ** 2) * 8.0
    phase3h_f36_gflops = 36.0 * (aa_2d_flops + f36_svd_per_iter) / 1e9
    phase3h_h_gflops = 29.0 * (aa_1d_flops + dtwd_flops(2)) / 1e9
    phase3h_total_gflops = phase3h_f36_gflops + phase3h_h_gflops

    configs = [
        ("ST_EADO_S3_C24_K6", 3, 6, 24, 32, 6),
        ("ST_EADO_S3_C24_K12", 3, 6, 24, 32, 12),
        ("ST_EADO_S4_C32_K6", 4, 6, 32, 48, 6),
        ("ST_EADO_S4_C32_K12", 4, 6, 32, 48, 12),
    ]
    proto_reports = {}
    for name, n_st, n_pcg, b_ch, e_hid, k_al in configs:
        L = 4 + k_al
        m = STEADOModel("st_psf", k_alias=k_al, n_stages=n_st, n_pcg=n_pcg, base_ch=b_ch, edge_hidden=e_hid)
        n_params = count_parameters(m)
        unet_f = _estimate_unet_flops(11, b_ch, H, W, T)
        edge_f = _estimate_edge_head_flops(b_ch, e_hid, L, H, W, T)
        # Per stage: 1 A^*A for g_t + n_pcg * (A^*A + D^*WD) + 1 D^*W d
        pcg_1d_f = (n_pcg + 1) * aa_1d_flops + (n_pcg + 1) * dtwd_flops(L)
        pcg_2d_f = (n_pcg + 1) * aa_2d_flops + (n_pcg + 1) * dtwd_flops(L)

        tot_1d_gflops = (aa_2d_flops + n_st * (unet_f + edge_f + pcg_1d_f)) / 1e9
        tot_2d_gflops = (aa_2d_flops + n_st * (unet_f + edge_f + pcg_2d_f)) / 1e9

        # Activation memory estimate (float32 / complex64)
        # Forward peak (streaming edges): U-Net feats ~ 8*b_ch*N_vox*4B + d_t/w_t [L,H,W,T]*(8+4)B + 1 edge chunk
        fwd_mb = (
            (8 * b_ch * N_vox * 4)
            + (L * N_vox * 12)
            + ((2 * b_ch + 10 + 2 * e_hid) * N_vox * 4)
            + (C * N_vox * 8)
        ) / (1024 ** 2)
        # Training backward peak WITH edge-head activation checkpointing (stores per-stage z_t, g_t, feat, d_t, w_t; recomputes 1 edge at a time)
        train_ckpt_mb = (
            n_st * ((b_ch * N_vox * 4) + (L * N_vox * 12) + (4 * N_vox * 8))
            + 2.0 * ((2 * b_ch + 10 + 2 * e_hid) * N_vox * 4)
            + (2 * C * N_vox * 8)
        ) / (1024 ** 2)
        # Training backward peak WITHOUT edge-head checkpointing (stores all L edges x n_st)
        train_nockpt_mb = (
            n_st * (L * (2 * b_ch + 10 + 2 * e_hid) * N_vox * 4 + b_ch * N_vox * 4)
            + (2 * C * N_vox * 8)
        ) / (1024 ** 2)

        proto_reports[name] = {
            "params": int(n_params),
            "stages": n_st,
            "pcg_per_stage": n_pcg,
            "L_edges": L,
            "gflops_1d_decoupled_total": round(tot_1d_gflops, 2),
            "gflops_2d_fft_total": round(tot_2d_gflops, 2),
            "gflops_breakdown_1d": {
                "unet_all_stages": round(n_st * unet_f / 1e9, 2),
                "edge_head_all_stages": round(n_st * edge_f / 1e9, 2),
                "dc_aa_1d_all_stages": round((aa_2d_flops + n_st * (n_pcg + 1) * aa_1d_flops) / 1e9, 2),
                "graph_dtwd_all_stages": round(n_st * (n_pcg + 1) * dtwd_flops(L) / 1e9, 2),
            },
            "est_peak_fwd_mb": round(fwd_mb, 1),
            "est_peak_train_with_edge_ckpt_mb": round(train_ckpt_mb, 1),
            "est_peak_train_no_ckpt_mb": round(train_nockpt_mb, 1),
        }

    # Empirical CPU micro-benchmark on real median OCMR shape [C=30, H=144, W=192, T=25]
    torch.manual_seed(606)
    s_b = torch.randn(C, H, W, dtype=torch.complex64)
    s_b = s_b / torch.sqrt((s_b.abs() ** 2).sum(dim=0, keepdim=True))
    m_b_np, _ = make_vista_kt_mask(H, W, T, accel=8.0)
    m_b_ht = torch.as_tensor(m_b_np[:, 0, :], dtype=torch.bool)
    m_b_hwt = torch.as_tensor(m_b_np, dtype=torch.bool)
    z_b = torch.randn(H, W, T, dtype=torch.complex64)
    g_b = prepare_graph(s_b, m_b_ht, mode="st_psf", k_alias=6)
    w_b = torch.ones((len(g_b.edges), H, W, T), dtype=torch.float32)

    with torch.no_grad():
        # Warmup
        _ = normal_harmonic_1d_decoupled(z_b, s_b, m_b_ht)
        _ = apply_D_adj(w_b * apply_D(z_b, g_b), g_b)

        t0 = time.perf_counter()
        _ = normal_harmonic_general(z_b, s_b, m_b_hwt)
        dt_aa_2d = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = normal_harmonic_1d_decoupled(z_b, s_b, m_b_ht)
        dt_aa_1d = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = apply_D_adj(w_b * apply_D(z_b, g_b), g_b)
        dt_dtwd_l10 = time.perf_counter() - t0

        # Quick inference timing of S3_C24_K6 on CPU (1 stage x 6 PCG scaled x3 or full 3 stages)
        m_s3 = STEADOModel("st_psf", k_alias=6, n_stages=3, n_pcg=6, base_ch=24, edge_hidden=32).eval()
        y_b = torch.randn(C, H, W, T, dtype=torch.complex64) * m_b_ht.to(torch.float32)[None, :, None, :]
        t0 = time.perf_counter()
        _ = m_s3(y_b, s_b, m_b_ht)
        dt_s3_cpu = time.perf_counter() - t0

    s3_rep = proto_reports["ST_EADO_S3_C24_K6"]
    passed = bool(
        100_000 <= s3_rep["params"] <= 400_000
        and s3_rep["gflops_1d_decoupled_total"] < 250.0
        and s3_rep["est_peak_train_with_edge_ckpt_mb"] < 4096.0
    )
    return {
        "benchmark_shape": [C, H, W, T],
        "reference": {
            "EADO_2D_static_384x384_16c_params": 656621,
            "EADO_2D_static_384x384_16c_gflops": 744.99,
            "LMO_2D_static_384x384_16c_params": 2021844,
            "LMO_2D_static_384x384_16c_gflops": 738.15,
            "Phase3H_median_OCMR_F36_gflops": round(phase3h_f36_gflops, 2),
            "Phase3H_median_OCMR_H_gflops": round(phase3h_h_gflops, 2),
            "Phase3H_median_OCMR_total_gflops": round(phase3h_total_gflops, 2),
        },
        "prototypes": proto_reports,
        "cpu_timings_sec": {
            "single_AA_2d_fft": round(dt_aa_2d, 4),
            "single_AA_1d_decoupled": round(dt_aa_1d, 4),
            "speedup_1d_over_2d_AA": round(dt_aa_2d / max(dt_aa_1d, 1e-9), 2),
            "single_DtWD_L10": round(dt_dtwd_l10, 4),
            "full_ST_EADO_S3_C24_K6_forward": round(dt_s3_cpu, 3),
        },
        "passed": passed,
    }


def _dense_graph_gram(graph: PreparedGraph, H: int, W: int, T: int, use_kappa: bool = True) -> torch.Tensor:
    """Build exact dense [HWT, HWT] complex128 matrix of D^* W D."""
    N = H * W * T
    w = (
        graph.kappa.to(torch.float64).unsqueeze(-1).expand(len(graph.edges), H, W, T)
        if use_kappa
        else torch.ones((len(graph.edges), H, W, T), dtype=torch.float64)
    )
    mat = torch.zeros((N, N), dtype=torch.complex128)
    for col in range(N):
        e = torch.zeros(N, dtype=torch.complex128)
        e[col] = 1.0
        z_e = e.reshape(H, W, T)
        out = apply_D_adj(w * apply_D(z_e, graph), graph)
        mat[:, col] = out.reshape(-1)
    return mat


def run_l0_7a_nullspace_and_zero_target_trap() -> dict[str, Any]:
    """L0.7a: (1) Exact 2x2 orthogonality + small dense nullspace conditioning; (2) d=0 trap on phantoms."""
    # 1. Exact 2x2 analytical verification: A = [1, exp(-i theta)]/sqrt(2), D = [1, -tau], tau = exp(-i theta)
    theta = 0.73
    A2 = np.array([[1.0, np.exp(-1j * theta)]], dtype=np.complex128) / math.sqrt(2.0)
    AA2 = A2.conj().T @ A2
    tau2 = AA2[0, 1] / abs(AA2[0, 1])
    D_good = np.array([[1.0, -tau2]], dtype=np.complex128)
    D_wrong = np.array([[1.0, +tau2]], dtype=np.complex128)
    eigs_good = np.linalg.eigvalsh(AA2 + 0.5 * (D_good.conj().T @ D_good))
    eigs_wrong = np.linalg.eigvalsh(AA2 + 0.5 * (D_wrong.conj().T @ D_wrong))

    # 2. Small dense multi-coil operator nullspace conditioning: H=12, W=4, T=6, C=2
    H, W, T, C = 12, 4, 6, 2
    rng = np.random.default_rng(707)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    smaps = np.zeros((C, H, W), dtype=np.complex128)
    for c in range(C):
        ang = 2.0 * np.pi * c / float(C)
        dist2 = (yy - 1.2 * math.sin(ang)) ** 2 + (xx - 1.2 * math.cos(ang)) ** 2 + 0.3
        smaps[c] = (1.0 / np.sqrt(dist2)) * np.exp(1j * np.arctan2(yy - 1.2 * math.sin(ang), xx - 1.2 * math.cos(ang)))
    smaps /= np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
    s_t = torch.as_tensor(smaps, dtype=torch.complex128)

    cond_results = {}
    for reg_name, fam, acc, k_al in [
        ("Sheared_kt_R6", "Sheared_kt", 6.0, 3),
        ("VISTA_R3_acs2", "VISTA", 3.0, 4),
    ]:
        if fam == "VISTA":
            m_np, r_eff = make_vista_kt_mask(H, W, T, accel=acc, acs_lines=2)
        else:
            m_np, r_eff = build_mask_family(fam, H, W, T, acc, seed=0)
        m_hwt = torch.as_tensor(m_np, dtype=torch.bool)
        m_ht = m_hwt[:, 0, :]
        AA = dense_normal_from_formula(s_t, m_hwt)
        evals_A, evecs_A = torch.linalg.eigh(AA)
        n_weak = max(1, AA.shape[0] // 4)
        V_weak = evecs_A[:, :n_weak]  # lowest 25% eigenmodes of A^*A (near-nullspace!)

        arms_cond = {}
        lam = 0.5
        for arm_name, mode, wrong_sign in [
            ("Local_only", "local_only", False),
            ("Static_PSF", "static_psf", False),
            ("ST_PSF", "st_psf", False),
            ("ST_PSF_wrong_sign", "st_psf", True),
            ("Random_Nonlocal", "random_nonlocal", False),
        ]:
            g = prepare_graph(s_t, m_ht, mode=mode, k_alias=k_al, wrong_sign_transport=wrong_sign)
            DtWD = _dense_graph_gram(g, H, W, T, use_kappa=True)
            H_mat = AA + lam * DtWD
            ev = torch.linalg.eigvalsh(H_mat)
            # Nullspace lifting: Rayleigh quotient of DtWD restricted to weakest 25% modes of A^*A
            weak_lift = torch.linalg.eigvalsh(V_weak.conj().T @ H_mat @ V_weak)
            arms_cond[arm_name] = {
                "n_edges": len(g.edges),
                "sigma_min_B": float(math.sqrt(max(float(ev[0].item()), 0.0))),
                "lambda_min_H": float(ev[0].item()),
                "mean_weak25_eig": float(weak_lift.mean().item()),
                "median_weak25_eig": float(weak_lift.median().item()),
                "min_weak25_eig": float(weak_lift[0].item()),
            }
        cond_results[reg_name] = {
            "r_eff": round(float(r_eff), 4),
            "A_lambda_min": float(evals_A[0].item()),
            "A_weak25_mean_eig": float(evals_A[:n_weak].mean().item()),
            "arms": arms_cond,
        }

    # 3. Zero-target (d = 0) trap test on 12 test synthetic cardiac phantoms (H=48, W=32, T=12, C=4)
    test_phantoms = [generate_synthetic_cardiac_phantom(3000 + i) for i in range(12)]
    trap_results = {}
    for reg_name, fam, acc in [("Sheared_kt_R6", "Sheared_kt", 6.0), ("VISTA_R6", "VISTA", 6.0)]:
        m_np, _ = build_mask_family(fam, 48, 32, 12, acc)
        m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
        lam = 0.08
        psnr_loc = []
        psnr_st = []
        dyn_loc = []
        dyn_st = []
        with torch.no_grad():
            for ph in test_phantoms:
                smaps_p = ph["smaps"]
                y_m = ph["k_full"] * m_ht.to(torch.float32)[None, :, None, :]
                x_adj = (smaps_p.conj().unsqueeze(-1) * ifft2c_torch(y_m, dims=(-3, -2))).sum(dim=0)
                b = tfft_ortho(x_adj)
                r_hw = (smaps_p.abs() ** 2).sum(dim=0)
                rho = float(m_ht.to(torch.float64).mean().item())
                data_diag = (r_hw * rho).unsqueeze(-1).expand(48, 32, 12)
                for mode, p_list, d_list in [("local_only", psnr_loc, dyn_loc), ("st_psf", psnr_st, dyn_st)]:
                    g = prepare_graph(smaps_p, m_ht, mode=mode, k_alias=6)
                    w = torch.stack(
                        [
                            g.kappa[i].unsqueeze(-1).expand(48, 32, 12) / (float(g.n_local) if not e.is_alias else float(g.n_alias_active))
                            for i, e in enumerate(g.edges)
                        ],
                        dim=0,
                    )
                    inv_d = (data_diag + lam * diag_DtWD(w, g) + 1e-4).reciprocal()
                    z_hat = solve_pcg_diff(
                        lambda v: normal_harmonic_1d_decoupled(v, smaps_p, m_ht) + lam * apply_D_adj(w * apply_D(v, g), g) + 1e-4 * v,
                        b,
                        b / r_hw.clamp_min(1e-8).unsqueeze(-1),
                        inv_d,
                        n_iters=20,
                    )
                    met = compute_eval_metrics(z_hat, ph["z_gt"], ph["roi_mask"])
                    p_list.append(met["complex_psnr_roi"])
                    d_list.append(met["dyn_complex_psnr_roi"])
        trap_results[reg_name] = {
            "local_only_d0_complex_psnr_roi": float(np.mean(psnr_loc)),
            "st_psf_d0_complex_psnr_roi": float(np.mean(psnr_st)),
            "delta_st_minus_local_d0_roi": paired_bootstrap_ci(psnr_st, psnr_loc),
            "local_only_d0_dyn_psnr_roi": float(np.mean(dyn_loc)),
            "st_psf_d0_dyn_psnr_roi": float(np.mean(dyn_st)),
            "delta_st_minus_local_d0_dyn": paired_bootstrap_ci(dyn_st, dyn_loc),
        }

    return {
        "exact_2x2_orthogonality": {
            "AD_good_norm": float(np.linalg.norm(A2 @ D_good.conj().T)),
            "AD_wrong_norm": float(np.linalg.norm(A2 @ D_wrong.conj().T)),
            "eigs_good_sign": [float(eigs_good[0]), float(eigs_good[1])],
            "eigs_wrong_sign": [float(eigs_wrong[0]), float(eigs_wrong[1])],
        },
        "dense_nullspace_conditioning": cond_results,
        "zero_target_d0_trap": trap_results,
    }


def _build_arm_model(arm_name: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if arm_name == "Pixel_MoDL":
        # Match graph model param count (~19,900 params) within +-3%
        return PixelMoDLModel(n_stages=3, n_pcg=4, base_ch=16, pix_hidden=36)
    if arm_name == "Local_Graph":
        return STEADOModel("local_only", k_alias=0, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24)
    if arm_name == "Static_PSF_Graph":
        return STEADOModel("static_psf", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24)
    if arm_name == "ST_PSF_Graph":
        return STEADOModel("st_psf", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24)
    if arm_name == "Random_Nonlocal_Graph":
        return STEADOModel("random_nonlocal", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24, rng_seed=777)
    raise ValueError(f"Unknown arm: {arm_name}")


def _charbonnier_complex_and_mag_loss(z_hat: torch.Tensor, z_gt: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    x_hat = tifft_ortho(z_hat)
    x_gt = tifft_ortho(z_gt)
    diff_c = x_hat - x_gt
    loss_c = torch.sqrt(diff_c.real ** 2 + diff_c.imag ** 2 + eps ** 2).mean()
    diff_m = x_hat.abs() - x_gt.abs()
    loss_m = torch.sqrt(diff_m ** 2 + eps ** 2).mean()
    return 0.7 * loss_c + 0.3 * loss_m


def _eval_model_on_phantoms(
    model: nn.Module,
    phantoms: list[dict[str, Any]],
    mask_ht: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    rows = []
    with torch.no_grad():
        for ph in phantoms:
            z_hat = model(ph["k_full"], ph["smaps"], mask_ht)
            rows.append(compute_eval_metrics(z_hat, ph["z_gt"], ph["roi_mask"]))
    keys = list(rows[0].keys())
    return {
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "per_phantom": {k: [float(r[k]) for r in rows] for k in keys},
    }


def _eval_zero_train_baselines(
    phantoms: list[dict[str, Any]],
    mask_ht: torch.Tensor,
    mask_hwt: np.ndarray,
) -> dict[str, Any]:
    zf_rows = []
    h3_rows = []
    with torch.no_grad():
        for ph in phantoms:
            smaps = ph["smaps"]
            y_m = ph["k_full"] * mask_ht.to(torch.float32)[None, :, None, :]
            x_adj = (smaps.conj().unsqueeze(-1) * ifft2c_torch(y_m, dims=(-3, -2))).sum(dim=0)
            r_hw = (smaps.abs() ** 2).sum(dim=0)
            rho = float(mask_ht.to(torch.float64).mean().item())
            x_zf = x_adj / (r_hw * rho).clamp_min(1e-8).unsqueeze(-1)
            zf_rows.append(compute_eval_metrics(tfft_ortho(x_zf), ph["z_gt"], ph["roi_mask"]))

            # Reference: frozen Phase 3H harmonic_sense initialized from x_zf (no GD-FISTA)
            h_res = h3.harmonic_sense(
                ph["k_full"].numpy(),
                mask_hwt,
                smaps.numpy(),
                x_zf.numpy(),
                float(ph["sigma_w"] ** 2),
                device="cpu",
            )
            z_h3 = tfft_ortho(torch.as_tensor(h_res["reconstructed"], dtype=torch.complex64))
            h3_rows.append(compute_eval_metrics(z_h3, ph["z_gt"], ph["roi_mask"]))
    keys = list(zf_rows[0].keys())
    return {
        "ZF_SENSE": {"mean": {k: float(np.mean([r[k] for r in zf_rows])) for k in keys}},
        "Harmonic_3H_from_ZF": {"mean": {k: float(np.mean([r[k] for r in h3_rows])) for k in keys}},
    }


def run_l0_7b_equal_budget_benchmark(
    n_epochs: int = 25,
    n_train: int = 24,
    n_val: int = 6,
    n_test: int = 12,
    verbose: bool = True,
) -> dict[str, Any]:
    """L0.7b: Equal-parameter, equal-PCG controlled learning benchmark across 5 arms & 2 mask regimes."""
    H, W, T, C = 48, 32, 12, 4
    train_ph = [generate_synthetic_cardiac_phantom(1000 + i, H, W, T, C) for i in range(n_train)]
    val_ph = [generate_synthetic_cardiac_phantom(2000 + i, H, W, T, C) for i in range(n_val)]
    test_ph = [generate_synthetic_cardiac_phantom(3000 + i, H, W, T, C) for i in range(n_test)]

    arms = ["Pixel_MoDL", "Local_Graph", "Static_PSF_Graph", "ST_PSF_Graph", "Random_Nonlocal_Graph"]
    param_counts = {a: count_parameters(_build_arm_model(a, seed=0)) for a in arms}

    # Build evaluation masks
    m_sh6, _ = build_mask_family("Sheared_kt", H, W, T, 6.0)
    m_vi6, _ = build_mask_family("VISTA", H, W, T, 6.0)
    m_sh4, _ = build_mask_family("Sheared_kt", H, W, T, 4.0)
    m_vi4, _ = build_mask_family("VISTA", H, W, T, 4.0)
    m_vi8, _ = build_mask_family("VISTA", H, W, T, 8.0)
    m_eq8, _ = build_mask_family("Equispaced_Staggered_ACS", H, W, T, 8.0)
    m_vd6, _ = build_mask_family("VD_Random", H, W, T, 6.0, seed=99)

    regimes = [
        (
            "Sheared_kt_R6",
            m_sh6,
            [
                ("InDist_Sheared_R6", m_sh6),
                ("Unseen_Sheared_R4", m_sh4),
                ("Unseen_EqStag_R8", m_eq8),
                ("Unseen_VDRand_R6", m_vd6),
                ("CrossFam_VISTA_R6", m_vi6),
            ],
        ),
        (
            "VISTA_R6",
            m_vi6,
            [
                ("InDist_VISTA_R6", m_vi6),
                ("Unseen_VISTA_R4", m_vi4),
                ("Unseen_VISTA_R8", m_vi8),
                ("Unseen_VDRand_R6", m_vd6),
                ("CrossFam_Sheared_R6", m_sh6),
            ],
        ),
    ]

    regime_out: dict[str, Any] = {}
    for reg_name, m_train_np, eval_specs in regimes:
        m_train_ht = torch.as_tensor(m_train_np[:, 0, :], dtype=torch.bool)
        if verbose:
            print(f"[L0.7b] === Regime {reg_name} | epochs={n_epochs} | train/val/test={n_train}/{n_val}/{n_test} ===", flush=True)

        baselines = {}
        for ev_name, ev_np in eval_specs:
            ev_ht = torch.as_tensor(ev_np[:, 0, :], dtype=torch.bool)
            baselines[ev_name] = _eval_zero_train_baselines(test_ph, ev_ht, ev_np)

        arm_results: dict[str, Any] = {}
        for arm_name in arms:
            t_start = time.perf_counter()
            model = _build_arm_model(arm_name, seed=2027)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)

            best_val_psnr = -1e9
            best_epoch = -1
            best_state = None
            rng_ord = np.random.default_rng(12345)

            for ep in range(n_epochs):
                model.train()
                order = rng_ord.permutation(n_train)
                ep_loss = 0.0
                for idx in order:
                    ph = train_ph[int(idx)]
                    opt.zero_grad(set_to_none=True)
                    z_hat = model(ph["k_full"], ph["smaps"], m_train_ht)
                    loss = _charbonnier_complex_and_mag_loss(z_hat, ph["z_gt"])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    ep_loss += float(loss.item())
                sched.step()

                val_eval = _eval_model_on_phantoms(model, val_ph, m_train_ht)
                val_psnr = val_eval["mean"]["complex_psnr_roi"]
                if val_psnr > best_val_psnr:
                    best_val_psnr = val_psnr
                    best_epoch = ep + 1
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            assert best_state is not None
            model.load_state_dict(best_state)
            train_sec = time.perf_counter() - t_start

            eval_out = {}
            for ev_name, ev_np in eval_specs:
                ev_ht = torch.as_tensor(ev_np[:, 0, :], dtype=torch.bool)
                eval_out[ev_name] = _eval_model_on_phantoms(model, test_ph, ev_ht)

            arm_results[arm_name] = {
                "params": param_counts[arm_name],
                "best_val_epoch": int(best_epoch),
                "best_val_complex_psnr_roi": float(best_val_psnr),
                "train_wall_sec": round(train_sec, 2),
                "test_eval": eval_out,
            }
            in_ev_name = eval_specs[0][0]
            in_m = eval_out[in_ev_name]["mean"]
            if verbose:
                print(
                    f"  [{reg_name}] {arm_name:22s} | params={param_counts[arm_name]:5d} "
                    f"| val_ep={best_epoch:2d} ({best_val_psnr:.2f}) | test_cROI={in_m['complex_psnr_roi']:.3f} dB "
                    f"| dyn={in_m['dyn_complex_psnr_roi']:.3f} dB | {train_sec:.1f}s",
                    flush=True,
                )

        # Paired comparisons: ST_PSF_Graph minus every other arm across every eval setting
        paired: dict[str, Any] = {}
        for ev_name, _ in eval_specs:
            paired[ev_name] = {}
            st_vec = arm_results["ST_PSF_Graph"]["test_eval"][ev_name]["per_phantom"]
            for cmp_arm in ["Pixel_MoDL", "Local_Graph", "Static_PSF_Graph", "Random_Nonlocal_Graph"]:
                cmp_vec = arm_results[cmp_arm]["test_eval"][ev_name]["per_phantom"]
                paired[ev_name][f"ST_minus_{cmp_arm}"] = {
                    k: paired_bootstrap_ci(st_vec[k], cmp_vec[k])
                    for k in ["complex_psnr_roi", "dyn_complex_psnr_roi", "complex_psnr_full", "mag_psnr_roi", "hfen_roi"]
                }

        # Evaluate pre-registered per-regime gate
        in_ev = eval_specs[0][0]
        p_in = paired[in_ev]
        d_vs_stat = p_in["ST_minus_Static_PSF_Graph"]["complex_psnr_roi"]
        d_vs_rand = p_in["ST_minus_Random_Nonlocal_Graph"]["complex_psnr_roi"]
        d_vs_pix_in = p_in["ST_minus_Pixel_MoDL"]["complex_psnr_roi"]
        d_vs_pix_all = [paired[ev_n]["ST_minus_Pixel_MoDL"]["complex_psnr_roi"]["mean"] for ev_n, _ in eval_specs]

        beats_stat = d_vs_stat["mean"] >= 0.30 and d_vs_stat["ci95"][0] > 0.0
        beats_rand = d_vs_rand["mean"] >= 0.30 and d_vs_rand["ci95"][0] > 0.0
        no_loss_pix = d_vs_pix_in["mean"] >= -0.05
        beats_pix_any = max(d_vs_pix_all) >= 0.20
        regime_passes = bool(beats_stat and beats_rand and no_loss_pix and beats_pix_any)

        regime_out[reg_name] = {
            "zero_train_baselines": baselines,
            "arms": arm_results,
            "paired_ST_minus_others": paired,
            "gate_checks": {
                "beats_static_psf_ge_030_ci_pos": beats_stat,
                "beats_random_nonlocal_ge_030_ci_pos": beats_rand,
                "in_dist_not_worse_than_pixel_modl_by_005": no_loss_pix,
                "beats_pixel_modl_ge_020_in_any_eval": beats_pix_any,
                "max_ST_minus_Pixel_MoDL_across_evals": float(max(d_vs_pix_all)),
                "regime_passes_gate": regime_passes,
            },
        }

    sh_pass = regime_out["Sheared_kt_R6"]["gate_checks"]["regime_passes_gate"]
    vi_pass = regime_out["VISTA_R6"]["gate_checks"]["regime_passes_gate"]
    if sh_pass and vi_pass:
        verdict = "GO"
    elif sh_pass and not vi_pass:
        verdict = "CONDITIONAL_GO_STRUCTURED_ONLY"
    else:
        verdict = "STOP"

    return {
        "config": {
            "shape": [C, H, W, T],
            "snr_db": 22.0,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "n_epochs": n_epochs,
            "n_stages": 3,
            "n_pcg": 4,
            "base_ch": 16,
            "edge_hidden": 24,
            "pix_hidden": 36,
        },
        "param_counts": param_counts,
        "param_parity_max_rel_diff": float(
            (max(param_counts.values()) - min(param_counts.values())) / max(param_counts.values())
        ),
        "regimes": regime_out,
        "verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run L0.2-L0.7 verification for Spatiotemporal Encoding Graph.")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/research/l0_st_graph_results.json")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--skip-l07b", action="store_true")
    args = parser.parse_args()

    proto_sha = sha256_text_lf(PROTOCOL_PATH)
    if proto_sha != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError(
            f"Protocol SHA-256 mismatch! Expected {EXPECTED_PROTOCOL_SHA256}, got {proto_sha}"
        )

    t0_all = time.perf_counter()
    print(f"[L0] Protocol verified: {proto_sha[:16]}... | git={git_head_sha()}", flush=True)

    l02 = run_l0_2_dense_verification()
    print(f"[L0.2] passed={l02['passed']} | max_err={l02['max_error_overall']:.3e} | dx_leak={l02['max_1d_dx_leak']:.3e}", flush=True)

    l03 = run_l0_3_interharmonic_energy()
    print(
        f"[L0.3] passed={l03['passed']} | parseval_err={l03['max_parseval_identity_err']:.3e} "
        f"| VISTA R8x h!=0={l03['summary']['VISTA']['R8x']['mean_frac_h_nonzero']:.3f} "
        f"| Sheared R8x h!=0={l03['summary']['Sheared_kt']['R8x']['mean_frac_h_nonzero']:.3f}",
        flush=True,
    )

    l04 = run_l0_4_symmetry_verification()
    print(
        f"[L0.4] passed={l04['passed']} | f64_rel={l04['float64']['max_z_rel_err']:.3e} "
        f"| f32_rel={l04['float32']['max_z_rel_err']:.3e} "
        f"| neg_no_P={l04['float64']['neg_ctrl_drop_psf_phase_err']:.3e}",
        flush=True,
    )

    l05 = run_l0_5_sparsity_and_tail_bounds()
    print(
        f"[L0.5] passed={l05['passed']} | VISTA_R8_K12 eta={l05['vista_median_r8_k12_eta_l2']:.3f} "
        f"l1={l05['vista_median_r8_k12_l1_bound']:.3f} | Sheared_R8_K12 eta={l05['sheared_median_r8_k12_eta_l2']:.3f}",
        flush=True,
    )

    l06 = run_l0_6_compute_and_memory()
    s3 = l06["prototypes"]["ST_EADO_S3_C24_K6"]
    print(
        f"[L0.6] passed={l06['passed']} | S3_C24_K6 params={s3['params']} "
        f"| GFLOPs_1d={s3['gflops_1d_decoupled_total']} (Phase3H={l06['reference']['Phase3H_median_OCMR_total_gflops']}) "
        f"| train_ckpt_MB={s3['est_peak_train_with_edge_ckpt_mb']} | cpu_fwd={l06['cpu_timings_sec']['full_ST_EADO_S3_C24_K6_forward']}s",
        flush=True,
    )

    l07a = run_l0_7a_nullspace_and_zero_target_trap()
    print(
        f"[L0.7a] 2x2 AD_good={l07a['exact_2x2_orthogonality']['AD_good_norm']:.2e} "
        f"| d=0 Sheared ST-Loc={l07a['zero_target_d0_trap']['Sheared_kt_R6']['delta_st_minus_local_d0_roi']['mean']:+.3f} dB "
        f"| d=0 VISTA ST-Loc={l07a['zero_target_d0_trap']['VISTA_R6']['delta_st_minus_local_d0_roi']['mean']:+.3f} dB",
        flush=True,
    )

    l07b = None if args.skip_l07b else run_l0_7b_equal_budget_benchmark(n_epochs=args.epochs, verbose=True)
    if l07b is not None:
        print(f"[L0.7b] VERDICT = {l07b['verdict']}", flush=True)

    payload = {
        "meta": {
            "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)).replace("\\", "/"),
            "protocol_sha256": proto_sha,
            "git_head": git_head_sha(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "wall_sec_total": round(time.perf_counter() - t0_all, 2),
        },
        "L0_2_dense_verification": l02,
        "L0_3_interharmonic_energy": l03,
        "L0_4_symmetry": l04,
        "L0_5_sparsity_tail": l05,
        "L0_6_compute_memory": l06,
        "L0_7a_nullspace_and_d0_trap": l07a,
        "L0_7b_equal_budget_benchmark": l07b,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[L0] Saved exact results to {args.out} in {payload['meta']['wall_sec_total']}s", flush=True)


if __name__ == "__main__":
    main()
