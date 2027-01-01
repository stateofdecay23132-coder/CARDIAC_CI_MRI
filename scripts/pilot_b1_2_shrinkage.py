#!/usr/bin/env python3
"""B1.2 Synthetic Verification: Decoupling Rank Detection, Optimal Spectral Shrinkage (D-transform),
and Split-Guide Matching.

Compares 5 spectral shrinkers on the same noisy SVD Y = sum s_i u_i v_i^H:
  1. MP_GD:                tau = tau_MP,  shrinker = GD(sigma=1.0)
  2. MC_Tau_Orig_GD:       tau = tau_MC,  shrinker = GD(sigma=1.0)       [isolates threshold only]
  3. MC_Tau_Scaled_GD:     tau = tau_MC,  shrinker = GD(sigma_eff)       [B1.1 conflated baseline]
  4. MC_DTrans:            tau = tau_MC,  shrinker = -2 D(s) / D'(s)     [pole-free mean MC spectrum]
  5. MC_Tau_Oracle_Shrink: tau = tau_MC,  shrinker = max(0, Re(u^H G v)) [exact spectral ceiling]

Across 4 regimes:
  - ONLY_C_Fixed:          A=0, O=0, C=1, G=none  (pure SENSE correlation, MC_Frozen)
  - Split_Guide_FULL_coil: O=1, C=1, G=coil, indices from independent noisy guide Y_guide (MC_Frozen)
  - Adaptive_FULL_coil:    A=1, O=1, C=1, G=coil  (MC_Rematch)
  - Adaptive_FULL_data:    A=1, O=1, C=1, G=data  (MC_Rematch)

And 2 SNR levels: low_snr (1.25 * tau_MP), mod_snr (1.75 * tau_MP), ranks r in {1, 2, 3}.
Strictly synthetic (CPU, zero OCMR, zero GPU). Separate RNG streams for cal vs eval vs guide.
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

from scripts.pilot_b1_nonlocal_rmt import (
    ALPHA_NOMINAL,
    H_IMG,
    K_COLS,
    M_DIM,
    N_COILS,
    PATCH_P,
    SENSE_LAM,
    SIGMA_NOISE,
    W_IMG,
    ExactSenseNoiseModel,
    build_candidate_coords,
    build_patch_groups,
    build_spiked_field,
    build_synthetic_coils,
    draw_noise,
    extract_candidate_patches,
    mp_upper_edge,
    precompute_coil_transport,
)


PROTOCOL_PATH = Path("docs/research/B1_2_SHRINKAGE_PROTOCOL_RU.md")
OUT_JSON_DEFAULT = Path("docs/research/b1_2_shrinkage_synthetic.json")


def protocol_sha256(path: Path = PROTOCOL_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gd_shrink_curve(
    s: torch.Tensor,
    tau_thresh: torch.Tensor,
    sigma_shrink: torch.Tensor,
    m: int = M_DIM,
    k: int = K_COLS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Gavish-Donoho Frobenius shrinkage with decoupled threshold and noise scale.

    Args:
        s: [B, q] singular values
        tau_thresh: [B, 1] rank detection threshold
        sigma_shrink: [B, 1] noise scale for the GD shrinkage curve
    Returns:
        eta: [B, q] shrunk singular values
        r_hat: [B] int64 detected rank #{s > tau_thresh}
    """
    sig2 = sigma_shrink ** 2
    above = s > tau_thresh
    term = (s ** 2 - sig2 * (m + k)) ** 2 - 4.0 * (sig2 ** 2) * (m * k)
    eta = torch.where(above, torch.sqrt(term.clamp_min(0.0)) / s.clamp_min(1e-12), torch.zeros_like(s))
    r_hat = torch.sum(above, dim=-1).to(torch.long)
    return eta, r_hat


def d_transform_shrink_curve(
    s: torch.Tensor,
    tau_thresh: torch.Tensor,
    mean_noise_sv: torch.Tensor,
    m: int = M_DIM,
    k: int = K_COLS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pole-free Empirical Monte Carlo D-transform optimal Frobenius shrinker.

    Uses mean order statistics mean_noise_sv [B, q] (or [1, q]) of independent MC noise spectra.
    For s > tau_thresh > mean_noise_sv[:, 0], D(s) = phi1(s) * phi2(s) has no poles, and
    eta(s) = -2 * D(s) / D'(s).
    """
    bsz, q = s.shape
    s64 = s.to(torch.float64)
    tau64 = tau_thresh.to(torch.float64).reshape(bsz, 1)
    sv_n = mean_noise_sv.to(torch.float64)
    if sv_n.ndim == 1:
        sv_n = sv_n.unsqueeze(0).expand(bsz, q)

    above = s64 > tau64
    # Enforce strict margin above max mean noise sv for numerical safety even if s is below tau
    s_safe = torch.maximum(s64, sv_n[:, 0:1] + 1e-4)  # [B, q]

    # Pairwise terms: s_safe[:, :, None] vs sv_n[:, None, :] -> [B, q_sig, q_noise]
    z = s_safe.unsqueeze(-1)  # [B, q, 1]
    sig_n = sv_n.unsqueeze(1)  # [B, 1, q]
    z2 = z * z
    a2 = sig_n * sig_n
    denom = (z2 - a2).clamp_min(1e-12)

    sum_val = torch.sum(z / denom, dim=-1)  # [B, q]
    sum_der = torch.sum((z2 + a2) / (denom * denom), dim=-1)  # [B, q]

    phi1 = (sum_val + (m - q) / s_safe) / float(m)
    phi2 = (sum_val + (k - q) / s_safe) / float(k)
    dphi1 = -(sum_der + (m - q) / (s_safe * s_safe)) / float(m)
    dphi2 = -(sum_der + (k - q) / (s_safe * s_safe)) / float(k)

    d_val = phi1 * phi2
    d_der = dphi1 * phi2 + phi1 * dphi2  # strictly negative
    eta_raw = (-2.0 * d_val / d_der.clamp_max(-1e-15)).clamp_min(0.0)
    eta = torch.where(above, eta_raw, torch.zeros_like(eta_raw)).to(s.dtype)
    r_hat = torch.sum(above, dim=-1).to(torch.long)
    return eta, r_hat


def oracle_shrink_curve(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    g_true: torch.Tensor,
    tau_thresh: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact MSE-optimal singular value shrinker fixing noisy SVD vectors (u, vh) and threshold tau."""
    # eta_i* = max(0, Re(u_i^H G_true v_i)) for s_i > tau, else 0
    # Compute diag(U^H G_true V) = sum_{a,b} conj(u_{a,i}) G_{a,b} conj(vh_{i,b})
    # = sum_a conj(u_{a,i}) * (G_true @ vh^H)_{a,i}
    gv = torch.matmul(g_true, vh.conj().transpose(-2, -1))  # [B, m, q]
    proj = torch.sum(u.conj() * gv, dim=1).real  # [B, q]
    above = s > tau_thresh
    eta = torch.where(above, proj.clamp_min(0.0), torch.zeros_like(proj))
    r_hat = torch.sum(above, dim=-1).to(torch.long)
    return eta, r_hat


def evaluate_all_shrinkers(
    g_obs: torch.Tensor,
    g_true: torch.Tensor,
    tau_mc: torch.Tensor,
    mean_noise_sv: torch.Tensor,
    rank_true: int,
) -> Dict[str, Dict[str, float]]:
    """Apply all 5 shrinkers to the SAME noisy SVD of g_obs and return exact metrics."""
    bsz, m, k = g_obs.shape
    u, s, vh = torch.linalg.svd(g_obs, full_matrices=False)
    tau_mp_val = mp_upper_edge(m, k, SIGMA_NOISE)
    tau_mp_vec = torch.full((bsz, 1), tau_mp_val, dtype=s.dtype)
    tau_mc_vec = tau_mc.to(s.dtype).reshape(bsz, 1)
    sig_one = torch.full((bsz, 1), SIGMA_NOISE, dtype=s.dtype)
    sig_eff = tau_mc_vec / (math.sqrt(m) + math.sqrt(k))

    curves = {
        "MP_GD": gd_shrink_curve(s, tau_mp_vec, sig_one, m, k),
        "MC_Tau_Orig_GD": gd_shrink_curve(s, tau_mc_vec, sig_one, m, k),
        "MC_Tau_Scaled_GD": gd_shrink_curve(s, tau_mc_vec, sig_eff, m, k),
        "MC_DTrans": d_transform_shrink_curve(s, tau_mc_vec, mean_noise_sv, m, k),
        "MC_Tau_Oracle_Shrink": oracle_shrink_curve(u, s, vh, g_true, tau_mc_vec),
    }

    g_true_norm2 = torch.sum(g_true.real ** 2 + g_true.imag ** 2, dim=(1, 2)).clamp_min(1e-12)
    out = {}
    for name, (eta, r_hat) in curves.items():
        g_hat = torch.matmul(u * eta.unsqueeze(1).to(u.dtype), vh)
        err = g_hat - g_true
        err_norm2 = torch.sum(err.real ** 2 + err.imag ** 2, dim=(1, 2))
        rel_mse = err_norm2 / g_true_norm2
        abs_mse = err_norm2 / float(m * k)
        out[name] = {
            "exact_rank_acc": float((r_hat == rank_true).to(torch.float32).mean().item()),
            "over_rank_rate": float((r_hat > rank_true).to(torch.float32).mean().item()),
            "under_rank_rate": float((r_hat < rank_true).to(torch.float32).mean().item()),
            "mean_r_hat": float(r_hat.to(torch.float32).mean().item()),
            "rel_mse_mean": float(rel_mse.mean().item()),
            "abs_mse_mean": float(abs_mse.mean().item()),
        }
    return out


def calibrate_frozen_per_eval(
    e_cal_pool: torch.Tensor,
    coords: List[Tuple[int, int]],
    gauge: str,
    u_coil: torch.Tensor | None,
    idx_obs: torch.Tensor,
    same_indices: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-eval (tau_95 [M_eval], mean_noise_sv [M_eval, q]) via MC_Frozen."""
    m_eval = idx_obs.shape[0]
    if same_indices:
        g_f, _ = build_patch_groups(
            e_cal_pool, coords, adaptive=0, gauge=gauge, u_coil=u_coil, frozen_indices=idx_obs[0]
        )
        sv_f = torch.linalg.svdvals(g_f)  # [M_cal, q]
        tau = float(torch.quantile(sv_f[:, 0], 1.0 - ALPHA_NOMINAL).item())
        mean_sv = sv_f.mean(dim=0)  # [q]
        return torch.full((m_eval,), tau, dtype=torch.float32), mean_sv.unsqueeze(0).expand(m_eval, -1).contiguous()

    taus = []
    mean_svs = []
    for i in range(m_eval):
        g_f, _ = build_patch_groups(
            e_cal_pool, coords, adaptive=0, gauge=gauge, u_coil=u_coil, frozen_indices=idx_obs[i]
        )
        sv_f = torch.linalg.svdvals(g_f)
        taus.append(float(torch.quantile(sv_f[:, 0], 1.0 - ALPHA_NOMINAL).item()))
        mean_svs.append(sv_f.mean(dim=0))
    return torch.tensor(taus, dtype=torch.float32), torch.stack(mean_svs, dim=0)


def run_b1_2(
    m_cal: int = 200,
    m_eval_null: int = 200,
    m_eval_spiked: int = 100,
) -> Dict:
    smaps, phi_bg = build_synthetic_coils()
    sense_model = ExactSenseNoiseModel(smaps)
    tau_mp = mp_upper_edge()

    coords_map = {o: build_candidate_coords(overlap=o)[1] for o in (0, 1)}
    u_coil_map = {o: precompute_coil_transport(smaps, coords_map[o]) for o in (0, 1)}

    # 1. Null verification for Split_Guide_FULL_coil (r=0, M_eval=200)
    gen_null_guide = torch.Generator().manual_seed(91001)
    gen_null_eval = torch.Generator().manual_seed(92001)
    gen_null_cal = torch.Generator().manual_seed(93001)
    e_guide_null = draw_noise(1, m_eval_null, gen_null_guide, sense_model)
    e_eval_null = draw_noise(1, m_eval_null, gen_null_eval, sense_model)
    e_cal_null = draw_noise(1, m_cal, gen_null_cal, sense_model)

    _, idx_guide_null = build_patch_groups(
        e_guide_null, coords_map[1], adaptive=1, gauge="coil", u_coil=u_coil_map[1]
    )
    g_eval_null, _ = build_patch_groups(
        e_eval_null, coords_map[1], adaptive=0, gauge="coil", u_coil=u_coil_map[1], frozen_indices=idx_guide_null
    )
    s1_eval_null = torch.linalg.svdvals(g_eval_null)[:, 0]
    tau_frozen_null, _ = calibrate_frozen_per_eval(
        e_cal_null, coords_map[1], gauge="coil", u_coil=u_coil_map[1], idx_obs=idx_guide_null, same_indices=False
    )
    split_guide_null = {
        "emp_s1_q95": float(torch.quantile(s1_eval_null, 1.0 - ALPHA_NOMINAL).item()),
        "mp_gd_fpr": float((s1_eval_null > tau_mp).to(torch.float32).mean().item()),
        "mc_frozen_tau95_mean": float(tau_frozen_null.mean().item()),
        "mc_frozen_fpr": float((s1_eval_null > tau_frozen_null).to(torch.float32).mean().item()),
    }

    # 2. Spiked regimes across 2 SNR levels and ranks r in {1, 2, 3}
    regimes = [
        # (name, mode, overlap, gauge)
        ("ONLY_C_Fixed", "fixed", 0, "none"),
        ("Split_Guide_FULL_coil", "split_guide", 1, "coil"),
        ("Adaptive_FULL_coil", "adaptive", 1, "coil"),
        ("Adaptive_FULL_data", "adaptive", 1, "data"),
    ]
    snr_levels = [("low_snr", 1.25), ("mod_snr", 1.75)]

    spiked_results = {}
    for reg_idx, (reg_name, mode, overlap, gauge) in enumerate(regimes):
        coords = coords_map[overlap]
        u_coil = u_coil_map[overlap] if gauge == "coil" else None
        use_coil_phase = gauge == "coil"

        # Independent calibration pool for this regime
        gen_cal = torch.Generator().manual_seed(30000 + 1000 * reg_idx)
        e_cal_pool = draw_noise(1, m_cal, gen_cal, sense_model)

        # Precompute MC_Rematch spectrum if adaptive
        tau_rematch_val = None
        mean_sv_rematch = None
        if mode == "adaptive":
            e_cal_rm = draw_noise(1, m_cal, gen_cal, sense_model)
            g_cal_rm, _ = build_patch_groups(e_cal_rm, coords, adaptive=1, gauge=gauge, u_coil=u_coil)
            sv_cal_rm = torch.linalg.svdvals(g_cal_rm)
            tau_rematch_val = float(torch.quantile(sv_cal_rm[:, 0], 1.0 - ALPHA_NOMINAL).item())
            mean_sv_rematch = sv_cal_rm.mean(dim=0)  # [q]

        snr_dict = {}
        for snr_idx, (snr_name, snr_mult) in enumerate(snr_levels):
            rank_dict = {}
            for rank_r in (1, 2, 3):
                x_clean = build_spiked_field(
                    rank_r=rank_r,
                    snr_mult=snr_mult,
                    phi_bg=phi_bg,
                    use_coil_phase=use_coil_phase,
                    coords=coords,
                    u_coil=u_coil,
                )
                gen_eval = torch.Generator().manual_seed(60000 + 1000 * reg_idx + 100 * snr_idx + rank_r)
                e_eval = draw_noise(1, m_eval_spiked, gen_eval, sense_model)
                y_eval = x_clean.unsqueeze(0) + e_eval

                if mode == "fixed":
                    g_obs, idx_obs = build_patch_groups(y_eval, coords, adaptive=0, gauge=gauge, u_coil=u_coil)
                    tau_mc, mean_noise_sv = calibrate_frozen_per_eval(
                        e_cal_pool, coords, gauge=gauge, u_coil=u_coil, idx_obs=idx_obs, same_indices=True
                    )
                elif mode == "split_guide":
                    gen_guide = torch.Generator().manual_seed(80000 + 1000 * reg_idx + 100 * snr_idx + rank_r)
                    e_guide = draw_noise(1, m_eval_spiked, gen_guide, sense_model)
                    y_guide = x_clean.unsqueeze(0) + e_guide
                    _, idx_obs = build_patch_groups(y_guide, coords, adaptive=1, gauge=gauge, u_coil=u_coil)
                    g_obs, _ = build_patch_groups(
                        y_eval, coords, adaptive=0, gauge=gauge, u_coil=u_coil, frozen_indices=idx_obs
                    )
                    tau_mc, mean_noise_sv = calibrate_frozen_per_eval(
                        e_cal_pool, coords, gauge=gauge, u_coil=u_coil, idx_obs=idx_obs, same_indices=False
                    )
                elif mode == "adaptive":
                    g_obs, idx_obs = build_patch_groups(y_eval, coords, adaptive=1, gauge=gauge, u_coil=u_coil)
                    assert tau_rematch_val is not None and mean_sv_rematch is not None
                    tau_mc = torch.full((m_eval_spiked,), tau_rematch_val, dtype=torch.float32)
                    mean_noise_sv = mean_sv_rematch.unsqueeze(0).expand(m_eval_spiked, -1).contiguous()
                else:
                    raise ValueError(mode)

                # Build exact G_true at idx_obs
                x_patches = extract_candidate_patches(x_clean.unsqueeze(0).expand(m_eval_spiked, -1, -1), coords)
                if gauge == "coil":
                    assert u_coil is not None
                    x_patches = x_patches * u_coil.unsqueeze(0)
                elif gauge == "data":
                    y_patches = extract_candidate_patches(y_eval, coords)
                    p0_y = y_patches[:, 0:1, :]
                    ip = torch.sum(p0_y.conj() * y_patches, dim=-1, keepdim=True)
                    ip_mag = torch.abs(ip)
                    u_data = torch.where(ip_mag >= 1e-12, ip.conj() / ip_mag.clamp_min(1e-12), torch.ones_like(ip))
                    u_data[:, 0:1, :] = 1.0 + 0.0j
                    x_patches = x_patches * u_data
                idx_exp = idx_obs.unsqueeze(-1).expand(m_eval_spiked, K_COLS, M_DIM)
                g_true = torch.gather(x_patches, dim=1, index=idx_exp).transpose(1, 2).contiguous()

                # Log actual post-selection signal singular values (addresses Audit MED #2)
                sv_true = torch.linalg.svdvals(g_true)[:, :rank_r]  # [M_eval, r]
                actual_sv_mean = [float(sv_true[:, j].mean().item()) for j in range(rank_r)]
                actual_min_sv_ratio_mp = float((sv_true[:, rank_r - 1] / tau_mp).mean().item())
                actual_min_sv_p10_ratio_mp = float(torch.quantile(sv_true[:, rank_r - 1] / tau_mp, 0.10).item())

                shrinker_metrics = evaluate_all_shrinkers(g_obs, g_true, tau_mc, mean_noise_sv, rank_r)
                mp_mse = shrinker_metrics["MP_GD"]["rel_mse_mean"]
                or_mse = shrinker_metrics["MC_Tau_Oracle_Shrink"]["rel_mse_mean"]
                dt_mse = shrinker_metrics["MC_DTrans"]["rel_mse_mean"]
                oracle_gap_rel_pct = 100.0 * (mp_mse - or_mse) / max(mp_mse, 1e-12)
                dtrans_gain_vs_mp_pct = 100.0 * (mp_mse - dt_mse) / max(mp_mse, 1e-12)

                rank_dict[f"r{rank_r}"] = {
                    "rank_true": rank_r,
                    "tau_mc_mean": float(tau_mc.mean().item()),
                    "actual_true_sv_mean": actual_sv_mean,
                    "actual_min_sv_ratio_mp_mean": actual_min_sv_ratio_mp,
                    "actual_min_sv_ratio_mp_p10": actual_min_sv_p10_ratio_mp,
                    "oracle_gap_vs_mp_pct": oracle_gap_rel_pct,
                    "dtrans_gain_vs_mp_pct": dtrans_gain_vs_mp_pct,
                    "shrinkers": shrinker_metrics,
                }
            snr_dict[snr_name] = rank_dict
        spiked_results[reg_name] = snr_dict

    return {
        "tau_mp": tau_mp,
        "split_guide_null": split_guide_null,
        "spiked": spiked_results,
    }


def evaluate_b1_2_go_stop(res: Dict) -> Dict:
    """Evaluate pre-registered GO/STOP criteria from B1_2_SHRINKAGE_PROTOCOL_RU.md Section 3."""
    sg_fpr = res["split_guide_null"]["mc_frozen_fpr"]
    cond1 = bool(0.02 <= sg_fpr <= 0.10)

    cond2_detail = {}
    cond3_detail = {}
    for reg in ("ONLY_C_Fixed", "Split_Guide_FULL_coil"):
        low = res["spiked"][reg]["low_snr"]
        wins_3pct = 0
        wins_all_three = 0
        no_degrade_1pct = True
        for rk in ("r1", "r2", "r3"):
            sh = low[rk]["shrinkers"]
            mp = sh["MP_GD"]["rel_mse_mean"]
            orig = sh["MC_Tau_Orig_GD"]["rel_mse_mean"]
            scaled = sh["MC_Tau_Scaled_GD"]["rel_mse_mean"]
            dt = sh["MC_DTrans"]["rel_mse_mean"]
            if (mp - dt) / max(mp, 1e-12) >= 0.03:
                wins_3pct += 1
            best_other = min(mp, orig, scaled)
            if dt < best_other:
                wins_all_three += 1
            if (dt - best_other) / max(best_other, 1e-12) > 0.01:
                no_degrade_1pct = False
        cond2_detail[reg] = {"wins_ge_3pct_vs_mp": wins_3pct, "pass": wins_3pct >= 2}
        cond3_detail[reg] = {
            "wins_vs_all_3": wins_all_three,
            "no_degrade_gt_1pct": no_degrade_1pct,
            "pass": (wins_all_three >= 2 and no_degrade_1pct),
        }

    cond2 = all(v["pass"] for v in cond2_detail.values())
    cond3 = all(v["pass"] for v in cond3_detail.values())
    return {
        "cond1_split_guide_null": cond1,
        "cond1_split_guide_fpr": sg_fpr,
        "cond2_practical_gain_3pct": cond2,
        "cond2_detail": cond2_detail,
        "cond3_dtrans_beats_all_3": cond3,
        "cond3_detail": cond3_detail,
        "passes_b1_2_go": bool(cond1 and cond2 and cond3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B1.2 synthetic spectral shrinkage & split-guide benchmark.")
    parser.add_argument("--m-cal", type=int, default=200)
    parser.add_argument("--m-eval-null", type=int, default=200)
    parser.add_argument("--m-eval-spiked", type=int, default=100)
    parser.add_argument("--out", type=Path, default=OUT_JSON_DEFAULT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    res = run_b1_2(m_cal=args.m_cal, m_eval_null=args.m_eval_null, m_eval_spiked=args.m_eval_spiked)
    decision = evaluate_b1_2_go_stop(res)
    elapsed = time.perf_counter() - t0

    payload = {
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_sha256(),
        "m_cal": args.m_cal,
        "m_eval_null": args.m_eval_null,
        "m_eval_spiked": args.m_eval_spiked,
        "results": res,
        "decision": decision,
        "elapsed_sec": elapsed,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    sg = res["split_guide_null"]
    print(f"Saved {args.out} in {elapsed:.2f}s | passes_b1_2_go={decision['passes_b1_2_go']}")
    print(
        f"Split_Guide_FULL_coil NULL (r=0): q95={sg['emp_s1_q95']:.3f} | "
        f"MP_GD FPR={sg['mp_gd_fpr']:.3f} | MC_Frozen FPR={sg['mc_frozen_fpr']:.3f}"
    )
    for reg, snrs in res["spiked"].items():
        print(f"\n=== {reg} ===")
        for snr_name, ranks in snrs.items():
            print(f"  [{snr_name}]")
            for rk in ("r1", "r2", "r3"):
                d = ranks[rk]
                sh = d["shrinkers"]
                print(
                    f"    {rk} (sv_min/MP={d['actual_min_sv_ratio_mp_mean']:.2f}, or_gap={d['oracle_gap_vs_mp_pct']:+5.1f}%): "
                    f"MP={sh['MP_GD']['rel_mse_mean']:.4f} | "
                    f"OrigGD={sh['MC_Tau_Orig_GD']['rel_mse_mean']:.4f} | "
                    f"ScaledGD={sh['MC_Tau_Scaled_GD']['rel_mse_mean']:.4f} | "
                    f"DTrans={sh['MC_DTrans']['rel_mse_mean']:.4f} | "
                    f"Oracle={sh['MC_Tau_Oracle_Shrink']['rel_mse_mean']:.4f}"
                )


if __name__ == "__main__":
    main()
