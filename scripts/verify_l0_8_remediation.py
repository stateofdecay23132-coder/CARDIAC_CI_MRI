"""AI-assisted: L0.8a-L0.8c mathematical & computational audit remediation (ZERO training epochs).

Pre-registered protocol: docs/research/L0_8_AUDIT_REMEDIATION_PROTOCOL_RU.md (commit 2bbf6b4).
Strictly CPU, zero training epochs, zero OCMR/CMRxRecon image downloads.
Frozen Phase 3H, locked results/, and archived L0 files remain untouched.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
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
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from inr4d.recon.multicoil import ifft2c_torch, make_vista_kt_mask
from scripts import verify_l0_st_graph as l0

ROOT = Path(__file__).resolve().parents[1]
L08_PROTOCOL_PATH = ROOT / "docs/research/L0_8_AUDIT_REMEDIATION_PROTOCOL_RU.md"
EXPECTED_L08_PROTOCOL_SHA256 = "16774f7d3dff69d309e1a2541c513c4684b5f8c9b09b757f1ccd56761834963f"
L0_RESULTS_JSON = ROOT / "docs/research/l0_st_graph_results.json"


def sha256_text_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def get_process_rss_mb() -> float:
    """Measure current process RSS in MiB (Windows native ctypes, zero extra deps)."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(pmc), pmc.cb
        )
        if ok:
            return float(pmc.WorkingSetSize) / (1024.0 ** 2)
    return 0.0


# =============================================================================
# L0.8a: Numerically Stable Tie-Clustered Top-K & Independent (K_0, K_nz) Quotas
# =============================================================================

def enumerate_1d_alias_classes_stable(
    P_1d: torch.Tensor,
    static_only: bool = False,
    interharmonic_only: bool = False,
    active_only: bool = False,
    tie_tol: float = 1e-11,
) -> list[dict[str, Any]]:
    """Shift-invariant tie-clustered enumeration of undirected alias classes {(dy, h), (-dy, -h)}.

    Uses single-linkage gap clustering on descending `score_l1` with tolerance
    `tie_tol * max(1.0, rho)`, followed by strict lexicographic sorting `(dy, h)` inside each
    equivalence cluster. Immune to ~1e-16 FFT roundoff swaps under cyclic time shifts.
    """
    if static_only and interharmonic_only:
        raise ValueError("static_only and interharmonic_only are mutually exclusive")
    H, T = P_1d.shape
    mag = P_1d.abs().detach().cpu().numpy()
    rho = float(mag[0, 0])
    tol = float(tie_tol) * max(1.0, rho)

    visited: set[tuple[int, int]] = set()
    excluded = {(0, 0), (1 % H, 0), ((-1) % H, 0)}
    if static_only:
        h_iter = [0]
    elif interharmonic_only:
        h_iter = list(range(1, T))
    else:
        h_iter = list(range(T))

    classes: list[dict[str, Any]] = []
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
            if active_only and amp <= 1e-12:
                continue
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

    if not classes:
        return []

    classes.sort(key=lambda c: (-c["score_l1"], c["dy"], c["h"]))
    # Single-linkage gap clustering: group tied scores within `tol`, sort each cluster by (dy, h)
    clustered: list[dict[str, Any]] = []
    cluster = [classes[0]]
    for c in classes[1:]:
        if (cluster[-1]["score_l1"] - c["score_l1"]) <= tol:
            cluster.append(c)
        else:
            cluster.sort(key=lambda x: (x["dy"], x["h"]))
            clustered.extend(cluster)
            cluster = [c]
    cluster.sort(key=lambda x: (x["dy"], x["h"]))
    clustered.extend(cluster)
    return clustered


def select_edges_stable(
    P_1d: torch.Tensor,
    mode: str,
    k_alias: int = 6,
    k_static: int = 3,
    k_interharmonic: int = 3,
    active_only: bool = True,
) -> list[l0.EdgeSpec]:
    """Stable edge selector supporting global top-K, independent quotas (K_0, K_nz), and active spatial."""
    H, T = P_1d.shape
    edges: list[l0.EdgeSpec] = [l0.EdgeSpec(dy % H, dx, 0, False) for (dy, dx, _) in l0.LOCAL_OFFSETS]
    if mode == "local_only":
        return edges
    if mode == "st_psf_stable":
        cls_list = enumerate_1d_alias_classes_stable(P_1d, active_only=active_only)
        for c in cls_list[:k_alias]:
            edges.append(l0.EdgeSpec(c["dy"], 0, c["h"], True))
        return edges
    if mode == "quota_psf":
        c0 = enumerate_1d_alias_classes_stable(P_1d, static_only=True, active_only=active_only)
        cnz = enumerate_1d_alias_classes_stable(P_1d, interharmonic_only=True, active_only=active_only)
        for c in c0[:k_static]:
            edges.append(l0.EdgeSpec(c["dy"], 0, 0, True))
        for c in cnz[:k_interharmonic]:
            edges.append(l0.EdgeSpec(c["dy"], 0, c["h"], True))
        return edges
    if mode == "active_spatial_nonlocal":
        # Non-degenerate spatial control (h=0, unit PSF factor): evenly spaced non-local y shifts
        # Avoids Static_PSF degeneracy on pure Sheared_kt where P(dy, 0) == 0 for all dy != 0.
        cands = [dy for dy in range(2, H // 2 + 1)]
        if len(cands) <= k_alias:
            chosen = cands
        else:
            idx = np.linspace(0, len(cands) - 1, k_alias, dtype=int)
            chosen = [cands[int(i)] for i in idx]
        for dy in chosen:
            edges.append(l0.EdgeSpec(dy, 0, 0, True, force_unit_psf=True))
        return edges
    raise ValueError(f"Unknown stable mode: {mode}")


def prepare_graph_stable(
    smaps: torch.Tensor,
    mask_ht: torch.Tensor,
    mode: str,
    k_alias: int = 6,
    k_static: int = 3,
    k_interharmonic: int = 3,
    active_only: bool = True,
) -> l0.PreparedGraph:
    """Build PreparedGraph using numerically stable tie-clustered selection."""
    C, H, W = smaps.shape
    T = mask_ht.shape[1]
    rdtype = smaps.real.dtype
    cdtype = smaps.dtype
    dev = smaps.device

    P_1d = l0.compute_st_psf_1d(mask_ht.to(dev))
    rho = float(mask_ht.to(torch.float64).mean().item())
    edges = select_edges_stable(
        P_1d,
        mode=mode,
        k_alias=k_alias,
        k_static=k_static,
        k_interharmonic=k_interharmonic,
        active_only=active_only,
    )

    r_i = (smaps.abs() ** 2).sum(dim=0)
    tau_list, kappa_list, zeta_list, emb_list = [], [], [], []
    n_local = 0
    n_alias_active = 0

    for e in edges:
        dy_m, dx_m, h_m = e.dy % H, e.dx % W, e.h % T
        s_j = torch.roll(smaps, shifts=(dy_m, dx_m), dims=(1, 2))
        r_j = torch.roll(r_i, shifts=(dy_m, dx_m), dims=(0, 1))
        c_ij = (smaps.conj() * s_j).sum(dim=0)
        denom_r = torch.sqrt((r_i * r_j).clamp_min(0.0)).clamp_min(l0.EPS_G)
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
                kappa_e = chi_ij
                n_alias_active += 1
            else:
                p_val = P_1d[dy_m, h_m].to(cdtype)
                p_abs = float(P_1d[dy_m, h_m].abs().item())
                q_e = c_ij * p_val
                omega = min(p_abs / max(rho, l0.EPS_G), 1.0)
                kappa_e = chi_ij * omega
                if p_abs > l0.EPS_G:
                    n_alias_active += 1

        tau_e = q_e / q_e.abs().clamp_min(l0.EPS_G)
        tau_list.append(tau_e)
        kappa_list.append(kappa_e.to(rdtype))
        zeta_list.append(zeta_val)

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

    return l0.PreparedGraph(
        edges=edges,
        tau=torch.stack(tau_list, dim=0),
        kappa=torch.stack(kappa_list, dim=0),
        zeta=torch.tensor(zeta_list, dtype=rdtype, device=dev),
        offset_emb=torch.tensor(emb_list, dtype=rdtype, device=dev),
        n_local=n_local,
        n_alias_active=max(n_alias_active, 1),
    )


def build_dc_protection_mask(graph: l0.PreparedGraph, T: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return [L, 1, 1, T] real mask = 0 on any edge with h != 0 that touches DC (k=0 or (k+h)%T=0).

    Strictly invariant to local spatial gauge AND cyclic temporal shift (since k is unchanged under t->t+t0).
    """
    L = len(graph.edges)
    mask = torch.ones((L, 1, 1, T), dtype=dtype, device=device)
    for idx, e in enumerate(graph.edges):
        h_m = e.h % T
        if h_m != 0:
            mask[idx, 0, 0, 0] = 0.0
            mask[idx, 0, 0, (-h_m) % T] = 0.0
    return mask


# =============================================================================
# L0.8b: Exact Algebraic Layer-1 Factorization, Residual Reuse & Checkpointing
# =============================================================================

class FactorizedEdgeHead(nn.Module):
    """Exact algebraic factorization of Edge Head Layer 1:
        W [f_i, f_j, e_{ij}] + b == W_i f_i + roll(W_j f_j) + W_e e_{ij} + b.
    Computes W_i f_i and W_j f_j ONCE per stage instead of L times.
    """

    def __init__(self, base_ch: int = 16, edge_hidden: int = 24):
        super().__init__()
        self.base_ch = base_ch
        self.edge_hidden = edge_hidden
        self.proj_i = nn.Conv2d(base_ch, edge_hidden, 1, bias=True)
        self.proj_j = nn.Conv2d(base_ch, edge_hidden, 1, bias=False)
        self.proj_e = nn.Conv2d(10, edge_hidden, 1, bias=False)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv2d(edge_hidden, edge_hidden, 1, bias=True)
        self.act2 = nn.SiLU()
        self.conv3 = nn.Conv2d(edge_hidden, 13, 1, bias=True)

    @torch.no_grad()
    def load_from_original(self, orig_edge_head: nn.Sequential) -> None:
        """Copy exact parameter slices from STEADOModel.edge_head for bit-exact equivalence."""
        c1: nn.Conv2d = orig_edge_head[0]  # type: ignore[assignment]
        c2: nn.Conv2d = orig_edge_head[2]  # type: ignore[assignment]
        c3: nn.Conv2d = orig_edge_head[4]  # type: ignore[assignment]
        C = self.base_ch
        self.proj_i.weight.copy_(c1.weight[:, :C])
        self.proj_i.bias.copy_(c1.bias)  # type: ignore[arg-type]
        self.proj_j.weight.copy_(c1.weight[:, C : 2 * C])
        self.proj_e.weight.copy_(c1.weight[:, 2 * C :])
        self.conv2.weight.copy_(c2.weight)
        self.conv2.bias.copy_(c2.bias)  # type: ignore[arg-type]
        self.conv3.weight.copy_(c3.weight)
        self.conv3.bias.copy_(c3.bias)  # type: ignore[arg-type]

    def precompute_node_projections(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj_i(feat), self.proj_j(feat)

    def forward_edge(
        self,
        p_i: torch.Tensor,
        p_j_shifted: torch.Tensor,
        edge_scalars_10: torch.Tensor,
    ) -> torch.Tensor:
        h1 = self.act1(p_i + p_j_shifted + self.proj_e(edge_scalars_10))
        h2 = self.act2(self.conv2(h1))
        return self.conv3(h2)


def solve_pcg_residual_reuse(
    matvec,
    r0: torch.Tensor,
    z_init: torch.Tensor,
    inv_diag: torch.Tensor,
    n_iters: int = 6,
    ref_norm: float | None = None,
    tol: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Differentiable Jacobi-PCG starting directly from precomputed r0 = rhs - H_t z_init.

    Eliminates 1 redundant A^*A call and 1 redundant D^*WD call per stage.
    """
    z = z_init
    r = r0
    p_z = inv_diag * r
    p = p_z
    rz_old = (r.real * p_z.real + r.imag * p_z.imag).sum()
    denom_norm = ref_norm if ref_norm is not None else float(
        torch.sqrt((r0.real ** 2 + r0.imag ** 2).sum().clamp_min(1e-24)).detach().item()
    )
    executed = 0
    for _ in range(n_iters):
        if tol > 0.0:
            r_norm = float(torch.sqrt((r.real ** 2 + r.imag ** 2).sum().clamp_min(1e-24)).detach().item())
            if r_norm / max(denom_norm, 1e-24) <= tol:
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
        executed += 1
    return z, executed


class FactorizedSTEADOModel(nn.Module):
    """L0.8b remediated ST-EADO: stable tie-breaking, exact Layer-1 factorization, residual reuse,
    optional DC protection, and real torch.utils.checkpoint ('none' | 'edge' | 'stage').
    """

    def __init__(
        self,
        graph_mode: str = "st_psf_stable",
        k_alias: int = 6,
        k_static: int = 3,
        k_interharmonic: int = 3,
        n_stages: int = 3,
        n_pcg: int = 6,
        base_ch: int = 24,
        edge_hidden: int = 32,
        dc_protect: bool = False,
        checkpoint_mode: str = "none",
    ):
        super().__init__()
        self.graph_mode = graph_mode
        self.k_alias = k_alias
        self.k_static = k_static
        self.k_interharmonic = k_interharmonic
        self.n_stages = n_stages
        self.n_pcg = n_pcg
        self.dc_protect = dc_protect
        self.checkpoint_mode = checkpoint_mode

        self.unet = l0.SharedContextUNet(in_ch=11, base_ch=base_ch)
        self.edge_head = FactorizedEdgeHead(base_ch=base_ch, edge_hidden=edge_hidden)
        self.raw_lam = nn.Parameter(torch.full((n_stages,), -1.0))
        self.raw_eta = nn.Parameter(torch.full((n_stages,), -2.0))

    @torch.no_grad()
    def load_from_steado(self, orig: l0.STEADOModel) -> None:
        self.unet.load_state_dict(orig.unet.state_dict())
        self.edge_head.load_from_original(orig.edge_head)
        self.raw_lam.copy_(orig.raw_lam)
        self.raw_eta.copy_(orig.raw_eta)

    def _run_one_stage(
        self,
        st: int,
        z_t: torch.Tensor,
        z_0: torch.Tensor,
        b: torch.Tensor,
        smaps: torch.Tensor,
        m_bool: torch.Tensor,
        r_hw: torch.Tensor,
        rho: float,
        data_diag: torch.Tensor,
        graph: l0.PreparedGraph,
        dc_mask: torch.Tensor | None,
        counters: dict[str, int],
        pcg_tol: float,
    ) -> torch.Tensor:
        H, W, T = z_t.shape
        counters["aa_calls"] += 1
        Az_norm = l0.normal_harmonic_1d_decoupled(z_t, smaps, m_bool)
        g_t = b - Az_norm
        st_frac = float(st) / float(max(self.n_stages - 1, 1))
        node_in = l0.build_invariant_node_features(z_t, z_0, g_t, r_hw, rho, st_frac)
        feat = self.unet(node_in)  # [T, C_base, H, W]

        # Exact algebraic Layer-1 node projections ONCE per stage
        p_i_all, p_j_all = self.edge_head.precompute_node_projections(feat)

        delta_d_list = []
        w_list = []
        for idx, e in enumerate(graph.edges):
            tau_e = graph.tau[idx].unsqueeze(-1)
            z_j = torch.roll(z_t, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))
            z0_j = torch.roll(z_0, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))
            g_j = torch.roll(g_t, shifts=(e.dy, e.dx, -e.h), dims=(0, 1, 2))
            tz_j = tau_e * z_j
            tz0_j = tau_e * z0_j
            tg_j = tau_e * g_j

            corr = z_t.conj() * tz_j
            cden = 1.0 + z_t.abs() * tz_j.abs()
            cr = (corr.real / cden).permute(2, 0, 1).unsqueeze(1)
            ci = (corr.imag / cden).permute(2, 0, 1).unsqueeze(1)
            kap = graph.kappa[idx][None, None, :, :].expand(T, 1, H, W)
            zet = graph.zeta[idx].view(1, 1, 1, 1).expand(T, 1, H, W)
            emb = graph.offset_emb[idx].view(1, 6, 1, 1).expand(T, 6, H, W)
            e_scalars = torch.cat([kap, zet, cr, ci, emb], dim=1)  # [T, 10, H, W]

            p_j_sh = torch.roll(p_j_all, shifts=(-e.h, e.dy, e.dx), dims=(0, 2, 3))
            if self.checkpoint_mode == "edge" and torch.is_grad_enabled():
                e_out = torch_checkpoint(
                    self.edge_head.forward_edge,
                    p_i_all,
                    p_j_sh,
                    e_scalars,
                    use_reentrant=False,
                )
            else:
                e_out = self.edge_head.forward_edge(p_i_all, p_j_sh, e_scalars)

            beta_e = e_out[:, 0, :, :].permute(1, 2, 0)
            a_raw = torch.tanh(e_out[:, 1:, :, :]).permute(2, 3, 0, 1)
            a_c = torch.complex(a_raw[..., 0::2], a_raw[..., 1::2])
            carriers = torch.stack([z_t, tz_j, z_0, tz0_j, g_t, tg_j], dim=-1)
            delta_d_e = (0.25 / math.sqrt(6.0)) * (a_c * carriers).sum(dim=-1)

            n_e = float(graph.n_local) if not e.is_alias else float(graph.n_alias_active)
            w_e = (graph.kappa[idx].unsqueeze(-1) / n_e) * (0.05 + 1.95 * torch.sigmoid(beta_e))
            if dc_mask is not None:
                w_e = w_e * dc_mask[idx]
            delta_d_list.append(delta_d_e)
            w_list.append(w_e)

        delta_d_t = torch.stack(delta_d_list, dim=0)
        w_t = torch.stack(w_list, dim=0)

        lam = 0.01 + 0.99 * torch.sigmoid(self.raw_lam[st])
        eta = 0.005 + 0.195 * torch.sigmoid(self.raw_eta[st])

        # Exact residual reuse: r0 = rhs - H_t z_t = g_t + lam * D^* (w_t * delta_d_t)
        counters["dadj_calls"] += 1
        r0 = g_t + lam * l0.apply_D_adj(w_t * delta_d_t, graph)
        inv_diag = (data_diag + lam * l0.diag_DtWD(w_t, graph) + eta).clamp_min(1e-8).reciprocal()

        def matvec(v: torch.Tensor) -> torch.Tensor:
            counters["aa_calls"] += 1
            counters["dtwd_calls"] += 1
            return (
                l0.normal_harmonic_1d_decoupled(v, smaps, m_bool)
                + lam * l0.apply_D_adj(w_t * l0.apply_D(v, graph), graph)
                + eta * v
            )

        z_next, iters = solve_pcg_residual_reuse(
            matvec, r0, z_t, inv_diag, n_iters=self.n_pcg, tol=pcg_tol
        )
        counters["pcg_iters"] += iters
        return z_next

    def forward(
        self,
        y_k: torch.Tensor,
        smaps: torch.Tensor,
        mask_ht: torch.Tensor,
        pcg_tol: float = 0.0,
        return_counters: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, int]]:
        C, H, W, T = y_k.shape
        rdtype = smaps.real.dtype
        dev = smaps.device
        m_bool = mask_ht.to(dev)
        rho = float(m_bool.to(torch.float64).mean().item())
        r_hw = (smaps.abs() ** 2).sum(dim=0)

        y_m = y_k * m_bool.to(rdtype)[None, :, None, :]
        x_adj = (smaps.conj().unsqueeze(-1) * ifft2c_torch(y_m, dims=(-3, -2))).sum(dim=0)
        z_adj = l0.tfft_ortho(x_adj)

        z_init_raw = z_adj / r_hw.clamp_min(1e-8).unsqueeze(-1)
        scale = torch.sqrt((z_init_raw.abs() ** 2).mean()).clamp_min(1e-6).detach()
        z_t = z_init_raw / scale
        z_0 = z_t
        b = z_adj / scale

        graph = prepare_graph_stable(
            smaps,
            m_bool,
            mode=self.graph_mode,
            k_alias=self.k_alias,
            k_static=self.k_static,
            k_interharmonic=self.k_interharmonic,
        )
        dc_mask = build_dc_protection_mask(graph, T, rdtype, dev) if self.dc_protect else None
        data_diag = (r_hw * rho).unsqueeze(-1).expand(H, W, T)
        counters = {"aa_calls": 0, "dtwd_calls": 0, "dadj_calls": 0, "pcg_iters": 0}

        for st in range(self.n_stages):
            if self.checkpoint_mode == "stage" and torch.is_grad_enabled():
                # Checkpoint entire stage (takes only tensor args)
                def _stage_fn(zt, z0, bb, sm, _st=st):
                    return self._run_one_stage(
                        _st, zt, z0, bb, sm, m_bool, r_hw, rho, data_diag, graph, dc_mask, counters, pcg_tol
                    )

                z_t = torch_checkpoint(_stage_fn, z_t, z_0, b, smaps, use_reentrant=False)
            else:
                z_t = self._run_one_stage(
                    st, z_t, z_0, b, smaps, m_bool, r_hw, rho, data_diag, graph, dc_mask, counters, pcg_tol
                )

        z_out = z_t * scale
        if return_counters:
            return z_out, counters
        return z_out


# =============================================================================
# Hook-Based Exact Conv FLOPs & Autograd Saved-Tensor Memory Profilers
# =============================================================================

def measure_conv_flops_with_hooks(model: nn.Module, *args, **kwargs) -> dict[str, Any]:
    """Measure exact Conv2d FLOPs (2 FLOPs/MAC) via PyTorch forward hooks (zero manual formulas)."""
    totals = {"total": 0.0, "unet": 0.0, "head": 0.0, "by_module": {}}
    handles = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            def _hook(m: nn.Conv2d, inp, out, _name=name):
                B, C_out, H_o, W_o = out.shape
                C_in = m.in_channels
                k_h, k_w = m.kernel_size
                # 2 FLOPs per MAC (EADO Sec. 9)
                flops = 2.0 * float(B) * float(H_o * W_o) * float(C_out) * float(C_in // m.groups) * float(k_h * k_w)
                totals["total"] += flops
                if _name.startswith("unet"):
                    totals["unet"] += flops
                else:
                    totals["head"] += flops
                totals["by_module"][_name] = totals["by_module"].get(_name, 0.0) + flops

            handles.append(mod.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            _ = model(*args, **kwargs)
    finally:
        for h in handles:
            h.remove()
    return {
        "conv_total_gflops": totals["total"] / 1e9,
        "unet_gflops": totals["unet"] / 1e9,
        "head_gflops": totals["head"] / 1e9,
        "by_module_gflops": {k: round(v / 1e9, 4) for k, v in totals["by_module"].items()},
    }


def profile_backward_saved_tensors(model: nn.Module, y_k: torch.Tensor, smaps: torch.Tensor, mask_ht: torch.Tensor) -> dict[str, Any]:
    """Run real forward + backward pass and measure exact autograd saved-tensor storage & RSS."""
    gc.collect()
    rss_before = get_process_rss_mb()
    saved_storages: dict[int, int] = {}
    total_non_dedup_bytes = 0
    n_saved_tensors = 0

    def pack_hook(t: torch.Tensor):
        nonlocal total_non_dedup_bytes, n_saved_tensors
        n_saved_tensors += 1
        total_non_dedup_bytes += int(t.numel() * t.element_size())
        st = t.untyped_storage()
        saved_storages[int(st.data_ptr())] = max(saved_storages.get(int(st.data_ptr()), 0), int(st.nbytes()))
        return t

    def unpack_hook(t: torch.Tensor):
        return t

    model.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        z_out = model(y_k, smaps, mask_ht)
        loss = (z_out.real ** 2 + z_out.imag ** 2).mean()
        rss_post_fwd = get_process_rss_mb()
        loss.backward()
    dt = time.perf_counter() - t0
    rss_post_bwd = get_process_rss_mb()
    dedup_mb = sum(saved_storages.values()) / (1024.0 ** 2)
    non_dedup_mb = total_non_dedup_bytes / (1024.0 ** 2)
    model.zero_grad(set_to_none=True)
    gc.collect()
    return {
        "n_saved_tensors": int(n_saved_tensors),
        "saved_tensors_dedup_mb": round(dedup_mb, 2),
        "saved_tensors_raw_mb": round(non_dedup_mb, 2),
        "rss_before_mb": round(rss_before, 1),
        "rss_post_fwd_mb": round(rss_post_fwd, 1),
        "rss_post_bwd_mb": round(rss_post_bwd, 1),
        "rss_delta_mb": round(max(rss_post_fwd, rss_post_bwd) - rss_before, 1),
        "fwd_bwd_wall_sec": round(dt, 3),
    }


# =============================================================================
# Stage Runners: L0.8a, L0.8b, L0.8c
# =============================================================================

def run_l0_8a_geometry_quotas_kernel_dcac() -> dict[str, Any]:
    """L0.8a: (A1) tie stability; (A2) independent quotas on 15 OCMR shapes;
    (A3) trace-matched exact-kernel nullspace lifting + DC protection; (A4) L0.7b DC/AC audit.
    """
    # --- A1: Tie stability on Agent 2's counterexample (all 28 shifts) & 15 OCMR x 4 fams x 3 R ---
    m_ce, _ = l0.make_sheared_kt_mask(176, 4, 28, 6)
    m_ce_ht = torch.as_tensor(m_ce[:, 0, :], dtype=torch.bool)
    base_old = [(c["dy"], c["h"]) for c in l0.enumerate_1d_alias_classes(l0.compute_st_psf_1d(m_ce_ht))[:6]]
    base_new = [(c["dy"], c["h"]) for c in enumerate_1d_alias_classes_stable(l0.compute_st_psf_1d(m_ce_ht))[:6]]
    old_mismatches_ce = 0
    new_mismatches_ce = 0
    for t0 in range(28):
        ms = torch.roll(m_ce_ht, shifts=-t0, dims=1)
        P_s = l0.compute_st_psf_1d(ms)
        e_old = [(c["dy"], c["h"]) for c in l0.enumerate_1d_alias_classes(P_s)[:6]]
        e_new = [(c["dy"], c["h"]) for c in enumerate_1d_alias_classes_stable(P_s)[:6]]
        if e_old != base_old:
            old_mismatches_ce += 1
        if e_new != base_new:
            new_mismatches_ce += 1

    shapes = l0.load_a3_ocmr_shapes()
    fams = ["VISTA", "VD_Random", "Sheared_kt", "Equispaced_Staggered_ACS"]
    total_grid_checks = 0
    old_grid_mismatches = 0
    new_grid_mismatches = 0
    max_op_drift_new = 0.0
    for s in shapes:
        H, T = s["H"], s["T"]
        for fam in fams:
            for R in [4, 8, 12]:
                m_np, _ = l0.build_mask_family(fam, H, 4, T, float(R), seed=0)
                m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
                P0 = l0.compute_st_psf_1d(m_ht)
                ref_old = [(c["dy"], c["h"]) for c in l0.enumerate_1d_alias_classes(P0)[:12]]
                ref_new = [(c["dy"], c["h"]) for c in enumerate_1d_alias_classes_stable(P0)[:12]]
                # Compute ref truncated operator norm
                keep0 = np.zeros((H, T), dtype=bool)
                keep0[0, 0] = keep0[1 % H, 0] = keep0[(-1) % H, 0] = True
                for dy, h in ref_new:
                    keep0[dy, h] = keep0[(-dy) % H, (-h) % T] = True
                op0 = float(np.abs(np.fft.fftn(np.where(keep0, 0.0 + 0.0j, P0.numpy()))).max())

                for t0 in [1, 3, T // 2, T - 1]:
                    total_grid_checks += 1
                    ms = torch.roll(m_ht, shifts=-t0, dims=1)
                    Ps = l0.compute_st_psf_1d(ms)
                    e_old = [(c["dy"], c["h"]) for c in l0.enumerate_1d_alias_classes(Ps)[:12]]
                    e_new = [(c["dy"], c["h"]) for c in enumerate_1d_alias_classes_stable(Ps)[:12]]
                    if e_old != ref_old:
                        old_grid_mismatches += 1
                    if e_new != ref_new:
                        new_grid_mismatches += 1
                    keep_s = np.zeros((H, T), dtype=bool)
                    keep_s[0, 0] = keep_s[1 % H, 0] = keep_s[(-1) % H, 0] = True
                    for dy, h in e_new:
                        keep_s[dy, h] = keep_s[(-dy) % H, (-h) % T] = True
                    ops = float(np.abs(np.fft.fftn(np.where(keep_s, 0.0 + 0.0j, Ps.numpy()))).max())
                    max_op_drift_new = max(max_op_drift_new, abs(ops - op0))

    # Full 3-stage float64 symmetry check on BOTH normal VISTA (24x12x8) AND tied Sheared (24x12x12 R=6) + DC-protected
    sym_checks = {}
    for sname, H_s, W_s, T_s, fam_s, R_s, dc_prot in [
        ("VISTA_24x12x8_stable", 24, 12, 8, "VISTA", 4.0, False),
        ("Sheared_24x12x12_tied_stable", 24, 12, 12, "Sheared_kt", 6.0, False),
        ("Sheared_24x12x12_dc_protected", 24, 12, 12, "Sheared_kt", 6.0, True),
        ("VISTA_24x12x8_quota_dc_prot", 24, 12, 8, "VISTA", 4.0, True),
    ]:
        rng = np.random.default_rng(808)
        C_s = 3
        s_np = rng.normal(size=(C_s, H_s, W_s)) + 1j * rng.normal(size=(C_s, H_s, W_s))
        s_np /= np.sqrt(np.sum(np.abs(s_np) ** 2, axis=0, keepdims=True))
        x_np = rng.normal(size=(H_s, W_s, T_s)) + 1j * rng.normal(size=(H_s, W_s, T_s))
        u_np = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(H_s, W_s)))
        m_np, _ = l0.build_mask_family(fam_s, H_s, W_s, T_s, R_s)
        m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
        gmode = "quota_psf" if "quota" in sname else "st_psf_stable"

        torch.manual_seed(808)
        mod = FactorizedSTEADOModel(
            graph_mode=gmode, k_alias=6, k_static=3, k_interharmonic=3,
            n_stages=3, n_pcg=6, base_ch=8, edge_hidden=12, dc_protect=dc_prot,
        ).to(torch.float64).eval()
        s0 = torch.as_tensor(s_np, dtype=torch.complex128)
        x0 = torch.as_tensor(x_np, dtype=torch.complex128)
        y0 = l0.fft2c_torch(s0.unsqueeze(-1) * x0.unsqueeze(0), dims=(-3, -2)) * m_ht.to(torch.float64)[None, :, None, :]
        u = torch.as_tensor(u_np, dtype=torch.complex128)
        with torch.no_grad():
            zb = mod(y0, s0, m_ht)
            zbn = float(torch.linalg.vector_norm(zb).item())
            max_rel = 0.0
            for t0 in [1, 3, T_s - 1]:
                zt = mod(torch.roll(y0, -t0, dims=-1), s0 * u.conj().unsqueeze(0), torch.roll(m_ht, -t0, dims=1))
                k_arr = torch.arange(T_s, dtype=torch.float64)
                V = u.unsqueeze(-1) * torch.exp(1j * (2.0 * math.pi * k_arr * t0 / float(T_s))).to(torch.complex128)[None, None, :]
                max_rel = max(max_rel, float(torch.linalg.vector_norm(zt - V * zb).item() / max(zbn, 1e-12)))
        sym_checks[sname] = {"max_z_rel_err_f64": max_rel, "passed": bool(max_rel < 1e-11)}

    # --- A2: Global top-K vs independent quotas (K_0, K_nz) across all 15 OCMR shapes ---
    quota_summary: dict[str, Any] = {}
    for fam in fams:
        quota_summary[fam] = {}
        for R in [4, 8, 12]:
            zero_hnz_global_k6 = 0
            zero_hnz_quota_3_3 = 0
            eta_g6, eta_q33, eta_g12, eta_q66 = [], [], [], []
            n_act_g6, n_act_q33 = [], []
            for s in shapes:
                H, T = s["H"], s["T"]
                m_np, _ = l0.build_mask_family(fam, H, 4, T, float(R), seed=0)
                m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
                P = l0.compute_st_psf_1d(m_ht)
                rho = float(m_ht.to(torch.float64).mean().item())
                e_off = rho * (1.0 - rho)
                p_sq = (P.abs() ** 2).numpy()

                def _eval_cls(cl: list[dict[str, Any]]) -> tuple[float, int, int]:
                    keep = np.zeros((H, T), dtype=bool)
                    keep[0, 0] = keep[1 % H, 0] = keep[(-1) % H, 0] = True
                    n_hnz = 0
                    for c in cl:
                        keep[c["dy"], c["h"]] = keep[c["inv"][0], c["inv"][1]] = True
                        if c["h"] != 0:
                            n_hnz += 1
                    eta = float((p_sq[keep].sum() - p_sq[0, 0]) / max(e_off, 1e-16))
                    return eta, len(cl), n_hnz

                cg = enumerate_1d_alias_classes_stable(P, active_only=True)
                c0 = enumerate_1d_alias_classes_stable(P, static_only=True, active_only=True)
                cnz = enumerate_1d_alias_classes_stable(P, interharmonic_only=True, active_only=True)

                e_g6, a_g6, h_g6 = _eval_cls(cg[:6])
                e_q33, a_q33, h_q33 = _eval_cls(c0[:3] + cnz[:3])
                e_g12, _, _ = _eval_cls(cg[:12])
                e_q66, _, _ = _eval_cls(c0[:6] + cnz[:6])

                if h_g6 == 0:
                    zero_hnz_global_k6 += 1
                if h_q33 == 0:
                    zero_hnz_quota_3_3 += 1
                eta_g6.append(e_g6); eta_q33.append(e_q33)
                eta_g12.append(e_g12); eta_q66.append(e_q66)
                n_act_g6.append(a_g6); n_act_q33.append(a_q33)

            quota_summary[fam][f"R{R}x"] = {
                "zero_hnz_in_top6_global": f"{zero_hnz_global_k6}/15",
                "zero_hnz_in_quota_3_3": f"{zero_hnz_quota_3_3}/15",
                "mean_eta_global_K6": round(float(np.mean(eta_g6)), 4),
                "mean_eta_quota_3_3": round(float(np.mean(eta_q33)), 4),
                "mean_eta_global_K12": round(float(np.mean(eta_g12)), 4),
                "mean_eta_quota_6_6": round(float(np.mean(eta_q66)), 4),
                "mean_active_global_K6": round(float(np.mean(n_act_g6)), 2),
                "mean_active_quota_3_3": round(float(np.mean(n_act_q33)), 2),
            }

    # --- A3: Trace-matched exact-kernel nullspace lifting + DC protection ---
    H_k, W_k, T_k, C_k = 12, 4, 6, 2
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H_k), np.linspace(-1.0, 1.0, W_k), indexing="ij")
    smaps_k = np.zeros((C_k, H_k, W_k), dtype=np.complex128)
    for c in range(C_k):
        ang = 2.0 * np.pi * c / float(C_k)
        d2 = (yy - 1.2 * math.sin(ang)) ** 2 + (xx - 1.2 * math.cos(ang)) ** 2 + 0.3
        smaps_k[c] = (1.0 / np.sqrt(d2)) * np.exp(1j * np.arctan2(yy - 1.2 * math.sin(ang), xx - 1.2 * math.cos(ang)))
    smaps_k /= np.sqrt(np.sum(np.abs(smaps_k) ** 2, axis=0, keepdims=True))
    s_kt = torch.as_tensor(smaps_k, dtype=torch.complex128)

    # DC vs AC indicator on flattened [H*W*T]
    k_flat = torch.arange(T_k).repeat(H_k * W_k)
    is_dc = (k_flat == 0)
    is_ac = ~is_dc

    kernel_lifting = {}
    for rname, fam_k, acc_k, k_al in [
        ("Sheared_kt_R6", "Sheared_kt", 6.0, 3),
        ("VISTA_R3_acs2", "VISTA", 3.0, 4),
        ("EqStag_R3_acs2", "Equispaced_Staggered_ACS", 3.0, 4),
    ]:
        if fam_k == "VISTA":
            m_np, r_eff = make_vista_kt_mask(H_k, W_k, T_k, accel=acc_k, acs_lines=2)
        elif fam_k == "Equispaced_Staggered_ACS":
            m_np, r_eff = l0.make_equispaced_staggered_acs_mask(H_k, W_k, T_k, accel=acc_k, acs_lines=2)
        else:
            m_np, r_eff = l0.build_mask_family(fam_k, H_k, W_k, T_k, acc_k)
        m_hwt = torch.as_tensor(m_np, dtype=torch.bool)
        m_ht = m_hwt[:, 0, :]
        AA = l0.dense_normal_from_formula(s_kt, m_hwt)
        evA, vecA = torch.linalg.eigh(AA)
        ker_mask = evA <= 1e-10
        dim_ker = int(ker_mask.sum().item())
        V_ker = vecA[:, ker_mask]  # exact canonical orthonormal basis of ker(A)
        # DC and AC energy fractions of ker(A)
        P_ker = V_ker @ V_ker.conj().T
        dc_ker_dim = float(torch.real(torch.diag(P_ker)[is_dc].sum()).item())
        ac_ker_dim = float(torch.real(torch.diag(P_ker)[is_ac].sum()).item())

        # Target trace: match Local_only normalized trace (tr_0)
        N_tot = H_k * W_k * T_k
        tr_target = float(N_tot)  # canonical trace = N_tot (mean diagonal = 1.0 across ALL comparators!)

        arms_k = {}
        for aname, mode_a, dc_prot in [
            ("Local_only", "local_only", False),
            ("Active_Spatial_Nonlocal", "active_spatial_nonlocal", False),
            ("ST_PSF_global", "st_psf_stable", False),
            ("ST_PSF_quota", "quota_psf", False),
            ("ST_PSF_DC_protected", "st_psf_stable", True),
        ]:
            g = prepare_graph_stable(
                s_kt, m_ht, mode=mode_a, k_alias=k_al,
                k_static=k_al // 2, k_interharmonic=k_al - k_al // 2, active_only=True,
            )
            # Match forward normalization: kappa_e / n_e (with optional DC protection)
            w_list = []
            dc_m = build_dc_protection_mask(g, T_k, torch.float64, s_kt.device) if dc_prot else None
            for i_e, e in enumerate(g.edges):
                ne = float(g.n_local) if not e.is_alias else float(g.n_alias_active)
                we = (g.kappa[i_e].to(torch.float64) / ne).unsqueeze(-1).expand(H_k, W_k, T_k)
                if dc_m is not None:
                    we = we * dc_m[i_e]
                w_list.append(we)
            w_t = torch.stack(w_list, dim=0)
            # Build dense D^* W D
            DtWD = torch.zeros((N_tot, N_tot), dtype=torch.complex128)
            for col in range(N_tot):
                eb = torch.zeros(N_tot, dtype=torch.complex128)
                eb[col] = 1.0
                DtWD[:, col] = l0.apply_D_adj(w_t * l0.apply_D(eb.reshape(H_k, W_k, T_k), g), g).reshape(-1)
            raw_tr = float(torch.real(torch.trace(DtWD)).item())
            # Exact trace normalization: tr(Q_norm) == tr_target == N_tot!
            Q_norm = DtWD * (tr_target / max(raw_tr, 1e-12))
            H_mat = AA + 0.5 * Q_norm
            ev_full = torch.linalg.eigvalsh(H_mat)
            if dim_ker > 0:
                K_proj = V_ker.conj().T @ Q_norm @ V_ker
                ev_ker = torch.linalg.eigvalsh(K_proj)
                ker_min = float(ev_ker[0].item())
                ker_mean = float(ev_ker.mean().item())
            else:
                ker_min = float("nan")
                ker_mean = float("nan")
            # Separate DC vs AC trace of Q_norm inside ker(A)
            dc_proj_tr = float(torch.real(torch.trace((P_ker * is_dc[:, None]) @ Q_norm)).item()) / max(dc_ker_dim, 1e-9)
            ac_proj_tr = float(torch.real(torch.trace((P_ker * is_ac[:, None]) @ Q_norm)).item()) / max(ac_ker_dim, 1e-9)
            n_act_nonloc = sum(1 for e in g.edges if e.is_alias)
            n_act_hnz = sum(1 for e in g.edges if e.is_alias and e.h != 0)
            arms_k[aname] = {
                "n_active_nonlocal": int(n_act_nonloc),
                "n_active_hnz": int(n_act_hnz),
                "raw_trace_before_norm": round(raw_tr, 3),
                "normalized_trace": round(float(torch.real(torch.trace(Q_norm)).item()), 3),
                "global_lambda_min_H": round(float(ev_full[0].item()), 5),
                "ker_lambda_min_Q": round(ker_min, 5),
                "ker_mean_eig_Q": round(ker_mean, 5),
                "ker_dc_mean_Q": round(dc_proj_tr, 5),
                "ker_ac_mean_Q": round(ac_proj_tr, 5),
            }
        kernel_lifting[rname] = {
            "r_eff": round(float(r_eff), 4),
            "N_total": N_tot,
            "dim_ker_A": dim_ker,
            "dc_ker_dim": round(dc_ker_dim, 2),
            "ac_ker_dim": round(ac_ker_dim, 2),
            "arms": arms_k,
        }

    # --- A3b: Check d=0 DC-protection effect on 12 synthetic phantoms (Sheared_kt_R6 & VISTA_R6) ---
    test_ph = [l0.generate_synthetic_cardiac_phantom(3000 + i) for i in range(12)]
    d0_dc_prot = {}
    for rname, fam, acc in [("Sheared_kt_R6", "Sheared_kt", 6.0), ("VISTA_R6", "VISTA", 6.0)]:
        m_np, _ = l0.build_mask_family(fam, 48, 32, 12, acc)
        m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
        lam = 0.08
        out_m: dict[str, dict[str, list[float]]] = {
            k: {"cROI": [], "dc": [], "ac": []} for k in ["Local", "ST_unprot", "ST_dc_prot"]
        }
        with torch.no_grad():
            for ph in test_ph:
                smaps_p = ph["smaps"]
                y_m = ph["k_full"] * m_ht.to(torch.float32)[None, :, None, :]
                b = l0.tfft_ortho((smaps_p.conj().unsqueeze(-1) * ifft2c_torch(y_m, dims=(-3, -2))).sum(dim=0))
                r_hw = (smaps_p.abs() ** 2).sum(dim=0)
                rho = float(m_ht.to(torch.float64).mean().item())
                data_diag = (r_hw * rho).unsqueeze(-1).expand(48, 32, 12)
                for lbl, mode_m, dcp in [
                    ("Local", "local_only", False),
                    ("ST_unprot", "st_psf_stable", False),
                    ("ST_dc_prot", "st_psf_stable", True),
                ]:
                    g = prepare_graph_stable(smaps_p, m_ht, mode=mode_m, k_alias=6, active_only=True)
                    dm = build_dc_protection_mask(g, 12, torch.float32, smaps_p.device) if dcp else None
                    w = torch.stack(
                        [
                            (g.kappa[i].unsqueeze(-1).expand(48, 32, 12) / (float(g.n_local) if not e.is_alias else float(g.n_alias_active)))
                            * (dm[i] if dm is not None else 1.0)
                            for i, e in enumerate(g.edges)
                        ],
                        dim=0,
                    )
                    inv_d = (data_diag + lam * l0.diag_DtWD(w, g) + 1e-4).reciprocal()
                    z_hat = l0.solve_pcg_diff(
                        lambda v: l0.normal_harmonic_1d_decoupled(v, smaps_p, m_ht) + lam * l0.apply_D_adj(w * l0.apply_D(v, g), g) + 1e-4 * v,
                        b, b / r_hw.clamp_min(1e-8).unsqueeze(-1), inv_d, n_iters=20,
                    )
                    met = l0.compute_eval_metrics(z_hat, ph["z_gt"], ph["roi_mask"])
                    m_full = 10.0 ** (-met["complex_psnr_roi"] / 10.0)
                    m_ac = 10.0 ** (-met["dyn_complex_psnr_roi"] / 10.0)
                    dc_psnr = -10.0 * math.log10(max(12.0 * m_full - 11.0 * m_ac, 1e-16))
                    out_m[lbl]["cROI"].append(met["complex_psnr_roi"])
                    out_m[lbl]["dc"].append(dc_psnr)
                    out_m[lbl]["ac"].append(met["dyn_complex_psnr_roi"])
        d0_dc_prot[rname] = {
            "means": {k: {m: round(float(np.mean(v)), 3) for m, v in d_.items()} for k, d_ in out_m.items()},
            "dc_prot_minus_unprot": {
                m: l0.paired_bootstrap_ci(out_m["ST_dc_prot"][m], out_m["ST_unprot"][m]) for m in ["cROI", "dc", "ac"]
            },
            "dc_prot_minus_local": {
                m: l0.paired_bootstrap_ci(out_m["ST_dc_prot"][m], out_m["Local"][m]) for m in ["cROI", "dc", "ac"]
            },
        }

    # --- A4: Exact Parseval DC/AC audit of saved L0.7b JSON ---
    d_l0 = json.loads(L0_RESULTS_JSON.read_text(encoding="utf-8"))
    reg_l0 = d_l0["L0_7b_equal_budget_benchmark"]["regimes"]
    dc_ac_audit: dict[str, Any] = {}
    for reg, rv in reg_l0.items():
        dc_ac_audit[reg] = {}
        for ev_name in rv["zero_train_baselines"]:
            def _extract_dc(arm_n: str) -> list[float]:
                pp = rv["arms"][arm_n]["test_eval"][ev_name]["per_phantom"]
                res = []
                for c_p, a_p in zip(pp["complex_psnr_roi"], pp["dyn_complex_psnr_roi"]):
                    m_f = 10.0 ** (-c_p / 10.0)
                    m_a = 10.0 ** (-a_p / 10.0)
                    res.append(-10.0 * math.log10(max(12.0 * m_f - 11.0 * m_a, 1e-16)))
                return res

            dc_vecs = {a: _extract_dc(a) for a in ["Pixel_MoDL", "Local_Graph", "Static_PSF_Graph", "ST_PSF_Graph", "Random_Nonlocal_Graph"]}
            ac_vecs = {a: rv["arms"][a]["test_eval"][ev_name]["per_phantom"]["dyn_complex_psnr_roi"] for a in dc_vecs}
            c_vecs = {a: rv["arms"][a]["test_eval"][ev_name]["per_phantom"]["complex_psnr_roi"] for a in dc_vecs}
            dc_ac_audit[reg][ev_name] = {
                "ST_minus_Pixel_DC": l0.paired_bootstrap_ci(dc_vecs["ST_PSF_Graph"], dc_vecs["Pixel_MoDL"]),
                "ST_minus_Pixel_AC": l0.paired_bootstrap_ci(ac_vecs["ST_PSF_Graph"], ac_vecs["Pixel_MoDL"]),
                "Static_minus_Pixel_cROI": l0.paired_bootstrap_ci(c_vecs["Static_PSF_Graph"], c_vecs["Pixel_MoDL"]),
                "Static_minus_Pixel_DC": l0.paired_bootstrap_ci(dc_vecs["Static_PSF_Graph"], dc_vecs["Pixel_MoDL"]),
                "Static_minus_Pixel_AC": l0.paired_bootstrap_ci(ac_vecs["Static_PSF_Graph"], ac_vecs["Pixel_MoDL"]),
            }

    a1_pass = bool(
        old_mismatches_ce > 0
        and new_mismatches_ce == 0
        and new_grid_mismatches == 0
        and max_op_drift_new < 1e-13
        and all(v["passed"] for v in sym_checks.values())
    )
    return {
        "A1_tie_stability": {
            "counterexample_176x28_sheared_R6_K6": {
                "old_mismatches_of_28_shifts": old_mismatches_ce,
                "new_stable_mismatches_of_28_shifts": new_mismatches_ce,
            },
            "ocmr15_x_4fams_x_3R_x_4shifts": {
                "total_checks": total_grid_checks,
                "old_mismatches": old_grid_mismatches,
                "new_stable_mismatches": new_grid_mismatches,
                "max_op_norm_drift_stable": max_op_drift_new,
            },
            "end_to_end_symmetry_f64": sym_checks,
            "passed": a1_pass,
        },
        "A2_quotas_15_ocmr_shapes": quota_summary,
        "A3_trace_matched_exact_kernel": kernel_lifting,
        "A3b_d0_dc_protection_phantoms": d0_dc_prot,
        "A4_l07b_parseval_dc_ac_audit": dc_ac_audit,
    }


def run_l0_8b_factorization_flops_memory() -> dict[str, Any]:
    """L0.8b: Exact Layer-1 factorization, residual reuse, hook-measured FLOPs, real checkpointing & memory."""
    # --- B1: Exact forward & backward equivalence of FactorizedEdgeHead vs Original (float64 & float32) ---
    b1_res = {}
    for dtype_name, rd, cd in [("float64", torch.float64, torch.complex128), ("float32", torch.float32, torch.complex64)]:
        torch.manual_seed(808)
        H, W, T, C_base, E_hid = 12, 8, 6, 16, 24
        m_np, _ = make_vista_kt_mask(H, W, T, accel=3.0, acs_lines=2)
        m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
        smaps = torch.randn(3, H, W, dtype=cd)
        smaps /= torch.sqrt((smaps.abs() ** 2).sum(dim=0, keepdim=True))
        graph = prepare_graph_stable(smaps, m_ht, mode="st_psf_stable", k_alias=6)

        orig_m = l0.STEADOModel("st_psf", k_alias=6, n_stages=1, n_pcg=2, base_ch=C_base, edge_hidden=E_hid).to(rd)
        fact_h = FactorizedEdgeHead(base_ch=C_base, edge_hidden=E_hid).to(rd)
        fact_h.load_from_original(orig_m.edge_head)

        feat_o = torch.randn(T, C_base, H, W, dtype=rd, requires_grad=True)
        feat_f = feat_o.detach().clone().requires_grad_(True)
        e_scal_list = [torch.randn(T, 10, H, W, dtype=rd) for _ in graph.edges]

        # Original forward
        outs_o = []
        for idx, e in enumerate(graph.edges):
            fj = torch.roll(feat_o, shifts=(-e.h, e.dy, e.dx), dims=(0, 2, 3))
            outs_o.append(orig_m.edge_head(torch.cat([feat_o, fj, e_scal_list[idx]], dim=1)))
        y_o = torch.stack(outs_o, dim=0)
        y_o.pow(2).mean().backward()

        # Factorized forward
        pi, pj = fact_h.precompute_node_projections(feat_f)
        outs_f = []
        for idx, e in enumerate(graph.edges):
            pj_sh = torch.roll(pj, shifts=(-e.h, e.dy, e.dx), dims=(0, 2, 3))
            outs_f.append(fact_h.forward_edge(pi, pj_sh, e_scal_list[idx]))
        y_f = torch.stack(outs_f, dim=0)
        y_f.pow(2).mean().backward()

        fwd_err = float((y_o - y_f).abs().max().item())
        grad_feat_err = float((feat_o.grad - feat_f.grad).abs().max().item())
        # Compare parameter gradients (concatenating W_i, W_j, W_e grads against c1.weight.grad)
        g_c1_fact = torch.cat([fact_h.proj_i.weight.grad, fact_h.proj_j.weight.grad, fact_h.proj_e.weight.grad], dim=1)
        grad_w1_err = float((orig_m.edge_head[0].weight.grad - g_c1_fact).abs().max().item())
        grad_b1_err = float((orig_m.edge_head[0].bias.grad - fact_h.proj_i.bias.grad).abs().max().item())
        grad_w2_err = float((orig_m.edge_head[2].weight.grad - fact_h.conv2.weight.grad).abs().max().item())
        grad_w3_err = float((orig_m.edge_head[4].weight.grad - fact_h.conv3.weight.grad).abs().max().item())
        max_grad_err = max(grad_feat_err, grad_w1_err, grad_b1_err, grad_w2_err, grad_w3_err)

        b1_res[dtype_name] = {
            "param_count_orig": l0.count_parameters(orig_m.edge_head),
            "param_count_fact": l0.count_parameters(fact_h),
            "max_fwd_abs_err": fwd_err,
            "max_grad_abs_err": max_grad_err,
            "passed": bool(
                l0.count_parameters(orig_m.edge_head) == l0.count_parameters(fact_h)
                and fwd_err < (1e-13 if dtype_name == "float64" else 1e-5)
                and max_grad_err < (1e-12 if dtype_name == "float64" else 1e-5)
            ),
        }

    # --- B2: Exact PCG residual reuse equivalence & exact A^*A call count ---
    torch.manual_seed(808)
    H2, W2, T2, C2 = 12, 8, 6, 3
    m2_np, _ = make_vista_kt_mask(H2, W2, T2, accel=3.0, acs_lines=2)
    m2_ht = torch.as_tensor(m2_np[:, 0, :], dtype=torch.bool)
    s2 = torch.randn(C2, H2, W2, dtype=torch.complex128)
    s2 /= torch.sqrt((s2.abs() ** 2).sum(dim=0, keepdim=True))
    x2 = torch.randn(H2, W2, T2, dtype=torch.complex128)
    y2 = l0.fft2c_torch(s2.unsqueeze(-1) * x2.unsqueeze(0), dims=(-3, -2)) * m2_ht.to(torch.float64)[None, :, None, :]

    orig_full = l0.STEADOModel("st_psf", k_alias=6, n_stages=3, n_pcg=6, base_ch=8, edge_hidden=12).to(torch.float64).eval()
    fact_full = FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=6, base_ch=8, edge_hidden=12).to(torch.float64).eval()
    fact_full.load_from_steado(orig_full)

    # Compare full 3-stage output with identical tol=0 (exact 6 PCG iters)
    with torch.no_grad():
        # Count A^*A calls on original model via monkey-patch wrapper
        orig_aa = [0]
        _orig_fn = l0.normal_harmonic_1d_decoupled

        def _counted_normal(*a, **kw):
            orig_aa[0] += 1
            return _orig_fn(*a, **kw)

        l0.normal_harmonic_1d_decoupled = _counted_normal  # type: ignore[assignment]
        try:
            # Force tol=0 in orig_full? Default tol=1e-6 won't trigger in 6 iters on random noise
            z_orig = orig_full(y2, s2, m2_ht)
        finally:
            l0.normal_harmonic_1d_decoupled = _orig_fn  # type: ignore[assignment]

        z_fact, ctrs = fact_full(y2, s2, m2_ht, pcg_tol=0.0, return_counters=True)
        z_diff = float((z_orig - z_fact).abs().max().item())

    b2_res = {
        "n_stages": 3,
        "n_pcg": 6,
        "orig_aa_calls_measured": int(orig_aa[0]),
        "expected_orig_aa_calls_n_st_x_npcg_plus_2": 3 * (6 + 2),
        "fact_residual_reuse_aa_calls_measured": int(ctrs["aa_calls"]),
        "expected_fact_aa_calls_n_st_x_npcg_plus_1": 3 * (6 + 1),
        "max_z_abs_err_f64": z_diff,
        "passed": bool(orig_aa[0] == 24 and ctrs["aa_calls"] == 21 and z_diff < 1e-12),
    }

    # --- B3: Hook-verified FLOPs on L0.7b (48x32x12) & Median OCMR (30x144x192x25) ---
    # L0.7b exact hook conv FLOPs
    H7, W7, T7, C7 = 48, 32, 12, 4
    m7_np, _ = make_vista_kt_mask(H7, W7, T7, accel=6.0)
    m7_ht = torch.as_tensor(m7_np[:, 0, :], dtype=torch.bool)
    s7 = torch.randn(C7, H7, W7, dtype=torch.complex64)
    s7 /= torch.sqrt((s7.abs() ** 2).sum(dim=0, keepdim=True))
    y7 = torch.randn(C7, H7, W7, T7, dtype=torch.complex64) * m7_ht.to(torch.float32)[None, :, None, :]

    l07b_hooks = {}
    for name, mod in [
        ("Pixel_MoDL", l0._build_arm_model("Pixel_MoDL", 0).eval()),
        ("Local_Graph_orig", l0._build_arm_model("Local_Graph", 0).eval()),
        ("ST_PSF_L10_orig", l0._build_arm_model("ST_PSF_Graph", 0).eval()),
        ("ST_PSF_L10_factorized", FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24).eval()),
    ]:
        h_m = measure_conv_flops_with_hooks(mod, y7, s7, m7_ht)
        l07b_hooks[name] = {
            "params": l0.count_parameters(mod),
            "conv_total_gflops": round(h_m["conv_total_gflops"], 4),
            "unet_gflops": round(h_m["unet_gflops"], 4),
            "head_gflops": round(h_m["head_gflops"], 4),
        }

    # Median OCMR [30, 144, 192, 25] exact hook conv FLOPs + complete corrected analytic non-conv FLOPs
    C_o, H_o, W_o, T_o = 30, 144, 192, 25
    N_hw = H_o * W_o
    N_vox = H_o * W_o * T_o
    fft2d_c = 5.0 * N_hw * math.log2(N_hw)
    fft1d_y = 5.0 * H_o * math.log2(H_o)
    fft1d_t = 5.0 * T_o * math.log2(T_o)
    # Initial adjoint A^*y: 1*C*T 2D IFFT + C*N_vox complex mult/sum (8 FLOPs) + N_hw temporal 1D FFT
    adj_init_flops = C_o * T_o * fft2d_c + 8.0 * C_o * N_vox + N_hw * fft1d_t
    aa_1d_flops = 2.0 * N_hw * fft1d_t + 2.0 * C_o * W_o * T_o * fft1d_y + 14.0 * C_o * N_vox
    # PCG vector ops per iter (dot x2 = 8N, axpy x3 = 12N, precond = 2N) -> ~22 FLOPs/complex vox
    pcg_vec_per_iter = 22.0 * N_vox
    # Carrier mixing per edge (6 complex mults + 5 adds = 46 FLOPs/vox) + corr (10 FLOPs/vox) = 56 FLOPs/vox
    carrier_per_edge = 56.0 * N_vox

    m_o_np, _ = make_vista_kt_mask(H_o, W_o, T_o, accel=8.0)
    m_o_ht = torch.as_tensor(m_o_np[:, 0, :], dtype=torch.bool)
    s_o = torch.randn(C_o, H_o, W_o, dtype=torch.complex64)
    s_o /= torch.sqrt((s_o.abs() ** 2).sum(dim=0, keepdim=True))
    y_o_in = torch.randn(C_o, H_o, W_o, T_o, dtype=torch.complex64) * m_o_ht.to(torch.float32)[None, :, None, :]

    ocmr_flops = {}
    for cname, n_st, n_pcg, b_ch, e_hid, k_al in [
        ("ST_EADO_S3_C24_K6", 3, 6, 24, 32, 6),
        ("ST_EADO_S3_C24_K12", 3, 6, 24, 32, 12),
        ("ST_EADO_S4_C32_K6", 4, 6, 32, 48, 6),
        ("ST_EADO_S4_C32_K12", 4, 6, 32, 48, 12),
    ]:
        L = 4 + k_al
        # Measure conv FLOPs on 1 stage (linear in n_stages; avoids redundant 3x wait on CPU) via hooks!
        # Use 1-stage dummy with n_pcg=0 (just hooks on unet + edge_head) and multiply by n_stages!
        m_orig_1 = l0.STEADOModel("st_psf", k_alias=k_al, n_stages=1, n_pcg=0, base_ch=b_ch, edge_hidden=e_hid).eval()
        m_fact_1 = FactorizedSTEADOModel("st_psf_stable", k_alias=k_al, n_stages=1, n_pcg=0, base_ch=b_ch, edge_hidden=e_hid).eval()
        h_orig_1 = measure_conv_flops_with_hooks(m_orig_1, y_o_in, s_o, m_o_ht)
        h_fact_1 = measure_conv_flops_with_hooks(m_fact_1, y_o_in, s_o, m_o_ht)

        unet_g = n_st * h_orig_1["unet_gflops"]
        head_orig_g = n_st * h_orig_1["head_gflops"]
        head_fact_g = n_st * h_fact_1["head_gflops"]
        layer1_orig_g = n_st * h_orig_1["by_module_gflops"].get("edge_head.0", 0.0)
        layer1_fact_g = n_st * sum(
            h_fact_1["by_module_gflops"].get(k, 0.0)
            for k in ["edge_head.proj_i", "edge_head.proj_j", "edge_head.proj_e"]
        )

        # Complete non-conv FLOPs:
        # Unoptimized: adj_init + n_st * (n_pcg + 2) * aa_1d + n_st * (n_pcg + 2) * dtwd + pcg_vec + carriers
        dtwd_1 = 20.0 * L * N_vox
        nonconv_orig_g = (
            adj_init_flops
            + n_st * (n_pcg + 2) * aa_1d_flops
            + n_st * (n_pcg + 2) * dtwd_1
            + n_st * n_pcg * pcg_vec_per_iter
            + n_st * L * carrier_per_edge
        ) / 1e9
        # Optimized (residual reuse): n_st * (n_pcg + 1) * aa_1d + n_st * (n_pcg + 0.5) * dtwd + pcg_vec + carriers
        nonconv_opt_g = (
            adj_init_flops
            + n_st * (n_pcg + 1) * aa_1d_flops
            + n_st * (n_pcg + 0.5) * dtwd_1
            + n_st * n_pcg * pcg_vec_per_iter
            + n_st * L * carrier_per_edge
        ) / 1e9

        tot_orig_g = unet_g + head_orig_g + nonconv_orig_g
        tot_opt_g = unet_g + head_fact_g + nonconv_opt_g
        ocmr_flops[cname] = {
            "params": l0.count_parameters(
                FactorizedSTEADOModel("st_psf_stable", k_alias=k_al, n_stages=n_st, n_pcg=n_pcg, base_ch=b_ch, edge_hidden=e_hid)
            ),
            "L_edges": L,
            "hook_unet_gflops": round(unet_g, 2),
            "hook_edge_head_orig_gflops": round(head_orig_g, 2),
            "hook_edge_head_fact_gflops": round(head_fact_g, 2),
            "layer1_orig_gflops": round(layer1_orig_g, 2),
            "layer1_fact_gflops": round(layer1_fact_g, 2),
            "layer1_savings_pct": round(100.0 * (1.0 - layer1_fact_g / max(layer1_orig_g, 1e-9)), 2),
            "nonconv_orig_corrected_gflops": round(nonconv_orig_g, 2),
            "nonconv_res_reuse_gflops": round(nonconv_opt_g, 2),
            "total_orig_corrected_gflops": round(tot_orig_g, 2),
            "total_factorized_res_reuse_gflops": round(tot_opt_g, 2),
            "total_savings_gflops": round(tot_orig_g - tot_opt_g, 2),
            "total_savings_pct": round(100.0 * (1.0 - tot_opt_g / max(tot_orig_g, 1e-9)), 2),
        }

    # --- B4: Real torch.utils.checkpoint gradient equivalence & empirical saved-tensor memory ---
    # 1. Gradient check: checkpoint_mode="none" vs "edge" vs "stage" (float64)
    grad_ckpt_err = {}
    for ck_mode in ["edge", "stage"]:
        torch.manual_seed(808)
        m_ref = FactorizedSTEADOModel("st_psf_stable", k_alias=4, n_stages=2, n_pcg=3, base_ch=8, edge_hidden=12, checkpoint_mode="none").to(torch.float64)
        m_ck = FactorizedSTEADOModel("st_psf_stable", k_alias=4, n_stages=2, n_pcg=3, base_ch=8, edge_hidden=12, checkpoint_mode=ck_mode).to(torch.float64)
        m_ck.load_state_dict(m_ref.state_dict())

        z_ref = m_ref(y2, s2, m2_ht, pcg_tol=0.0)
        (z_ref.real ** 2 + z_ref.imag ** 2).mean().backward()
        z_ck = m_ck(y2, s2, m2_ht, pcg_tol=0.0)
        (z_ck.real ** 2 + z_ck.imag ** 2).mean().backward()

        max_g = 0.0
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ck.named_parameters()):
            assert n1 == n2 and p1.grad is not None and p2.grad is not None
            max_g = max(max_g, float((p1.grad - p2.grad).abs().max().item()))
        grad_ckpt_err[ck_mode] = {"max_param_grad_abs_err_f64": max_g, "passed": bool(max_g < 1e-12)}

    # 2. Real autograd saved-tensor + RSS profiling across 3 realistic scales
    mem_profiles: dict[str, Any] = {}
    # Scale 1: L0.7b [4, 48, 32, 12] (S3_C16_K6, all 4 modes)
    mem_profiles["L07b_4x48x32x12_S3_C16_K6"] = {
        "orig_no_ckpt": profile_backward_saved_tensors(
            l0.STEADOModel("st_psf", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24), y7, s7, m7_ht
        ),
        "fact_no_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24, checkpoint_mode="none"), y7, s7, m7_ht
        ),
        "fact_edge_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24, checkpoint_mode="edge"), y7, s7, m7_ht
        ),
        "fact_stage_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=4, base_ch=16, edge_hidden=24, checkpoint_mode="stage"), y7, s7, m7_ht
        ),
    }

    # Scale 2: Half-OCMR [30, 72, 96, 25] (S3_C24_K6, exact 1/4 spatial area of median OCMR -> safe for no-ckpt on CPU!)
    H_h, W_h, T_h, C_h = 72, 96, 25, 30
    m_h_np, _ = make_vista_kt_mask(H_h, W_h, T_h, accel=8.0)
    m_h_ht = torch.as_tensor(m_h_np[:, 0, :], dtype=torch.bool)
    s_h = torch.randn(C_h, H_h, W_h, dtype=torch.complex64)
    s_h /= torch.sqrt((s_h.abs() ** 2).sum(dim=0, keepdim=True))
    y_h = torch.randn(C_h, H_h, W_h, T_h, dtype=torch.complex64) * m_h_ht.to(torch.float32)[None, :, None, :]

    mem_profiles["HalfOCMR_30x72x96x25_S3_C24_K6"] = {
        "orig_no_ckpt": profile_backward_saved_tensors(
            l0.STEADOModel("st_psf", k_alias=6, n_stages=3, n_pcg=6, base_ch=24, edge_hidden=32), y_h, s_h, m_h_ht
        ),
        "fact_no_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=6, base_ch=24, edge_hidden=32, checkpoint_mode="none"), y_h, s_h, m_h_ht
        ),
        "fact_edge_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=6, base_ch=24, edge_hidden=32, checkpoint_mode="edge"), y_h, s_h, m_h_ht
        ),
        "fact_stage_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=6, base_ch=24, edge_hidden=32, checkpoint_mode="stage"), y_h, s_h, m_h_ht
        ),
    }

    # Scale 3: Full Median OCMR [30, 144, 192, 25] with real stage_ckpt (safe & exact on CPU!)
    # Note: edge_ckpt alone still saves all 6 PCG iterations x 3 stages of 30-coil FFT intermediates!
    # Testing BOTH edge_ckpt and stage_ckpt on full 144x192x25 exposes that exact reality!
    mem_profiles["FullOCMR_30x144x192x25_S3_C24_K6"] = {
        "fact_stage_ckpt": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=3, n_pcg=6, base_ch=24, edge_hidden=32, checkpoint_mode="stage"), y_o_in, s_o, m_o_ht
        ),
        "fact_edge_ckpt_1stage_exact": profile_backward_saved_tensors(
            FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=1, n_pcg=6, base_ch=24, edge_hidden=32, checkpoint_mode="edge"), y_o_in, s_o, m_o_ht
        ),
    }

    passed = bool(
        all(v["passed"] for v in b1_res.values())
        and b2_res["passed"]
        and all(v["passed"] for v in grad_ckpt_err.values())
    )
    return {
        "B1_layer1_factorization_equivalence": b1_res,
        "B2_pcg_residual_reuse": b2_res,
        "B3_hook_verified_flops": {
            "L07b_48x32x12_conv_hooks": l07b_hooks,
            "MedianOCMR_30x144x192x25": ocmr_flops,
            "note": "Phase 3H ~180 GFLOPs from L0.6 is an engineering estimate (approximate SVD cost), not hook-measured.",
        },
        "B4_real_checkpointing_and_memory": {
            "gradient_equivalence_f64": grad_ckpt_err,
            "empirical_saved_tensors_and_rss": mem_profiles,
        },
        "passed": passed,
    }


def analyze_binary_mask_array(
    mask_arr: np.ndarray,
    name: str = "mask",
    ks: tuple[int, ...] = (6, 12, 16),
) -> dict[str, Any]:
    """L0.8c core analyzer: evaluate any binary [H, T] or [H, W, T] k-t mask on CPU (<1s)."""
    m = np.asarray(mask_arr)
    if m.ndim == 2:
        H, T = m.shape
        m_ht = (m != 0)
        is_1d_decoupled = True
    elif m.ndim == 3:
        H, W, T = m.shape
        m_bool = (m != 0)
        is_1d_decoupled = bool(np.array_equal(m_bool, np.broadcast_to(m_bool[:, :1, :], m_bool.shape)))
        m_ht = m_bool[:, 0, :] if is_1d_decoupled else m_bool.mean(axis=1) > 0.5
    else:
        raise ValueError(f"Expected 2D [H, T] or 3D [H, W, T] mask, got shape {m.shape}")

    m_ht_t = torch.as_tensor(m_ht, dtype=torch.float64)
    rho = float(m_ht_t.mean().item())
    r_eff = 1.0 / max(rho, 1e-12)
    P = l0.compute_st_psf_1d(m_ht_t)
    p_np = P.numpy()
    p_sq = np.abs(p_np) ** 2
    e_off = rho * (1.0 - rho)
    e_hnz = float(p_sq[:, 1:].sum())
    frac_hnz = e_hnz / max(e_off, 1e-16)
    p_mag = np.abs(p_np).copy()
    p_mag[0, 0] = 0.0
    max_sl_over_rho = float(p_mag.max() / max(rho, 1e-16))

    cg = enumerate_1d_alias_classes_stable(P, active_only=True)
    c0 = enumerate_1d_alias_classes_stable(P, static_only=True, active_only=True)
    cnz = enumerate_1d_alias_classes_stable(P, interharmonic_only=True, active_only=True)

    by_k = {}
    for K in ks:
        for tag, cl in [
            ("global_st", cg[:K]),
            ("quota_half", c0[: K // 2] + cnz[: K - K // 2]),
            ("static_only", c0[:K]),
        ]:
            keep = np.zeros((H, T), dtype=bool)
            keep[0, 0] = keep[1 % H, 0] = keep[(-1) % H, 0] = True
            n_hnz = 0
            for c in cl:
                keep[c["dy"], c["h"]] = keep[c["inv"][0], c["inv"][1]] = True
                if c["h"] != 0:
                    n_hnz += 1
            eta = float((p_sq[keep].sum() - p_sq[0, 0]) / max(e_off, 1e-16))
            q_disc = np.where(keep, 0.0 + 0.0j, p_np)
            op_norm = float(np.abs(np.fft.fftn(q_disc)).max())
            l1_tail = float(np.abs(q_disc).sum())
            by_k.setdefault(f"K{K}", {})[tag] = {
                "n_active": len(cl),
                "n_active_hnz": n_hnz,
                "eta_l2": round(eta, 4),
                "exact_q_op_norm": round(op_norm, 4),
                "eado_l1_tail_bound": round(l1_tail, 4),
            }

    k12_g = by_k["K12"]["global_st"]
    structural_st_ready = bool(
        k12_g["eta_l2"] >= 0.50
        and k12_g["n_active_hnz"] >= 4
        and k12_g["exact_q_op_norm"] <= 0.85
    )
    return {
        "name": name,
        "shape_HT": [int(H), int(T)],
        "is_1d_readout_decoupled": is_1d_decoupled,
        "r_eff": round(r_eff, 4),
        "e_off": round(e_off, 6),
        "frac_h_nonzero": round(frac_hnz, 4),
        "max_sidelobe_over_rho": round(max_sl_over_rho, 4),
        "by_K": by_k,
        "top6_global": [{"dy": c["dy"], "h": c["h"], "amp": round(c["amp"], 5)} for c in cg[:6]],
        "structural_st_ready": structural_st_ready,
    }


def run_l0_8c_scale_gap_and_mask_readiness() -> dict[str, Any]:
    """L0.8c: Document synthetic 48x12 vs OCMR 144x25 scale gap on EqStag_R8 and readiness table."""
    cases = []
    for name, fam, H, T, R in [
        ("Synth_48x12_EqStag_R8", "Equispaced_Staggered_ACS", 48, 12, 8.0),
        ("OCMR_104x15_EqStag_R8", "Equispaced_Staggered_ACS", 104, 15, 8.0),
        ("OCMR_144x25_EqStag_R8", "Equispaced_Staggered_ACS", 144, 25, 8.0),
        ("OCMR_176x28_EqStag_R8", "Equispaced_Staggered_ACS", 176, 28, 8.0),
        ("OCMR_144x25_VISTA_R8", "VISTA", 144, 25, 8.0),
        ("OCMR_144x25_Sheared_R8", "Sheared_kt", 144, 25, 8.0),
    ]:
        m_np, _ = l0.build_mask_family(fam, H, 4, T, R)
        cases.append(analyze_binary_mask_array(m_np[:, 0, :], name=name))
    return {"reference_mask_cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run L0.8a-c audit remediation (zero training epochs).")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/research/l0_8_remediation_results.json")
    args = parser.parse_args()

    proto_sha = sha256_text_lf(L08_PROTOCOL_PATH)
    if proto_sha != EXPECTED_L08_PROTOCOL_SHA256:
        raise RuntimeError(f"L0.8 protocol SHA mismatch: expected {EXPECTED_L08_PROTOCOL_SHA256}, got {proto_sha}")

    t0 = time.perf_counter()
    print(f"[L0.8] Protocol verified: {proto_sha[:16]}... | git={git_head_sha()}", flush=True)

    l08a = run_l0_8a_geometry_quotas_kernel_dcac()
    a1 = l08a["A1_tie_stability"]
    print(
        f"[L0.8a] A1 passed={a1['passed']} | CE old/new={a1['counterexample_176x28_sheared_R6_K6']['old_mismatches_of_28_shifts']}/"
        f"{a1['counterexample_176x28_sheared_R6_K6']['new_stable_mismatches_of_28_shifts']} "
        f"| OCMR15 grid old/new={a1['ocmr15_x_4fams_x_3R_x_4shifts']['old_mismatches']}/"
        f"{a1['ocmr15_x_4fams_x_3R_x_4shifts']['new_stable_mismatches']}",
        flush=True,
    )

    l08b = run_l0_8b_factorization_flops_memory()
    s3k6 = l08b["B3_hook_verified_flops"]["MedianOCMR_30x144x192x25"]["ST_EADO_S3_C24_K6"]
    print(
        f"[L0.8b] passed={l08b['passed']} | S3_C24_K6 L1 savings={s3k6['layer1_savings_pct']}% "
        f"| total {s3k6['total_orig_corrected_gflops']} -> {s3k6['total_factorized_res_reuse_gflops']} GFLOPs "
        f"(-{s3k6['total_savings_gflops']} GFLOPs, -{s3k6['total_savings_pct']}%)",
        flush=True,
    )

    l08c = run_l0_8c_scale_gap_and_mask_readiness()
    print(f"[L0.8c] analyzed {len(l08c['reference_mask_cases'])} reference masks", flush=True)

    payload = {
        "meta": {
            "protocol_path": str(L08_PROTOCOL_PATH.relative_to(ROOT)).replace("\\", "/"),
            "protocol_sha256": proto_sha,
            "git_head": git_head_sha(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "training_epochs": 0,
            "wall_sec_total": round(time.perf_counter() - t0, 2),
        },
        "L0_8a_geometry_quotas_kernel_dcac": l08a,
        "L0_8b_factorization_flops_memory": l08b,
        "L0_8c_mask_readiness": l08c,
        "overall_passed": bool(a1["passed"] and l08b["passed"]),
        "L1_gpu_status": "STOP_FROZEN_PENDING_OFFICIAL_CMRXRECON_MASKS",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[L0.8] Saved {args.out} in {payload['meta']['wall_sec_total']}s | overall_passed={payload['overall_passed']}", flush=True)


if __name__ == "__main__":
    main()
