"""AI-assisted: Track C pilot — non-diagonal cross-harmonic Hermitian graph prior on 2 OCMR pilots.

See docs/research/TRACK_C_COUPLED_PROTOCOL_RU.md.
Completely separated from Track E. Frozen Phase 3H (harmonic_sense.py) is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

from inr4d.data.ocmr import load_ocmr_h5
from inr4d.recon import harmonic_sense as h
from inr4d.recon.multicoil import MultiCoilKTOperator, make_vista_kt_mask
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts import audit_harmonic_mechanism as mech
from scripts import run_phase3h as bench
from scripts.run_phase3a_ocmr_downstream import _compute_dc_residual

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/research/TRACK_C_COUPLED_PROTOCOL_RU.md"
PILOTS = mech.PILOTS
CPU = torch.device("cpu")
ARMS = ("H", "C_AC3", "C_AC3_s25", "C_DC_AC3_s25", "C_AC_full_s25")
CANDIDATES = ("C_AC3", "C_AC3_s25", "C_DC_AC3_s25", "C_AC_full_s25")


def digest_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def select_harmonic_indices(T: int, mode: str) -> list[int]:
    """Return sorted unique temporal DFT indices in 0..T-1 for the coupled block."""
    if mode == "ac3":
        idx = set()
        for m in range(1, min(4, T)):
            idx.add(m % T)
            idx.add((-m) % T)
        idx.discard(0)
        return sorted(idx)
    if mode == "dc_ac3":
        return [0] + select_harmonic_indices(T, "ac3")
    if mode == "ac_full":
        return list(range(1, T))
    raise ValueError(f"Unknown harmonic block mode: {mode}")


@torch.no_grad()
def build_coupled_harmonic_precision(
    pilot_t: torch.Tensor,
    smaps_t: torch.Tensor,
    variance: float,
    k_indices: list[int],
    *,
    shrinkage: float = 0.0,
    pair_avg_diag: bool = False,
) -> dict:
    """Build strictly Hermitian PSD cross-harmonic spatial graph weights W_e = D_n^{-1/2} (vI + Sigma_e)^{-1} D_n^{-1/2}.

    Frequencies outside k_indices keep exact Phase 3H diagonal spatial weights.
    Temporal term b_{ik} is identical to Phase 3H.
    """
    diag_h, links_h = h._precision(pilot_t, smaps_t, float(variance))
    z = h._tfft(pilot_t)
    H, W, T = z.shape
    v = float(variance)
    M = len(k_indices)
    k_idx_t = torch.tensor(k_indices, dtype=torch.long, device=z.device)

    # Remove Phase 3H spatial weights on coupled indices so we replace them cleanly
    diag_base = diag_h.clone()
    links_uncoupled = [lk.clone() for lk in links_h]
    for axis in (0, 1):
        w_h_c = links_h[axis][:, :, k_idx_t].abs()
        diag_base[:, :, k_idx_t] = diag_base[:, :, k_idx_t] - w_h_c - torch.roll(w_h_c, 1, dims=axis)
        links_uncoupled[axis][:, :, k_idx_t] = 0.0

    # Normalization vector n_k (n_0=2, n_{k!=0}=3)
    inv_sqrt_n = torch.tensor(
        [1.0 / math.sqrt(2.0 if ki == 0 else 3.0) for ki in k_indices],
        dtype=torch.float32,
        device=z.device,
    )
    dn_mat = inv_sqrt_n[:, None] * inv_sqrt_n[None, :]  # [M, M]
    eye_m = torch.eye(M, dtype=torch.complex64, device=z.device)

    w_mats = []
    transports = []
    coherence_ratios = []
    for axis in (0, 1):
        ov = (smaps_t.conj() * torch.roll(smaps_t, -1, dims=axis + 1)).sum(0)  # [H, W]
        active = (ov.abs() >= 1e-8).to(torch.float32)  # [H, W]
        u_e = ov / ov.abs().clamp_min(1e-8)  # [H, W]
        transports.append(u_e)

        zk = z[:, :, k_idx_t]  # [H, W, M]
        diff = zk - u_e[..., None] * torch.roll(zk, -1, dims=axis)  # [H, W, M]
        # Outer product [H, W, M, M]
        cov_raw = diff[..., :, None] * diff[..., None, :].conj()
        cov_re = h._pool(cov_raw.real.reshape(H, W, M * M)).reshape(H, W, M, M)
        cov_im = h._pool(cov_raw.imag.reshape(H, W, M * M)).reshape(H, W, M, M)
        sigma = torch.complex(cov_re, cov_im)
        # Exact Hermitian symmetrization
        sigma = 0.5 * (sigma + sigma.conj().transpose(-1, -2))

        if pair_avg_diag:
            # Optional exact diagonal pair-averaging for reduction-to-H verification
            d_diag = sigma.diagonal(dim1=-2, dim2=-1).real
            k_pos = {ki: idx for idx, ki in enumerate(k_indices)}
            d_sym = d_diag.clone()
            for idx, ki in enumerate(k_indices):
                neg = (-ki) % T
                if neg in k_pos:
                    d_sym[..., idx] = 0.5 * (d_diag[..., idx] + d_diag[..., k_pos[neg]])
            sigma = sigma - torch.diag_embed(sigma.diagonal(dim1=-2, dim2=-1)) + torch.diag_embed(d_sym.to(torch.complex64))

        # Diagonal shrinkage toward diag(sigma)
        g = float(shrinkage)
        diag_only = torch.diag_embed(sigma.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0).to(torch.complex64))
        sigma_reg = (1.0 - g) * sigma + g * diag_only

        # Measure top-eigenvalue coherence ratio lambda_1 / tr(Sigma) on active edges
        eigs = torch.linalg.eigvalsh(sigma_reg).clamp_min(0.0)  # [H, W, M]
        tr = eigs.sum(-1).clamp_min(1e-12)
        coh = (eigs[..., -1] / tr) * active
        coherence_ratios.append(float(coh.sum().item() / max(float(active.sum().item()), 1.0)))

        # Strictly HPD matrix inverse W_e = active * v * D_n^{-1/2} (v I + Sigma_reg)^{-1} D_n^{-1/2}
        a_mat = v * eye_m + sigma_reg  # [H, W, M, M]
        w_inv = v * torch.linalg.inv(a_mat)
        w_inv = 0.5 * (w_inv + w_inv.conj().transpose(-1, -2))
        w_e = w_inv * dn_mat * active[..., None, None]  # [H, W, M, M]
        w_mats.append(w_e)

        # Add exact diagonal contribution to preconditioner diag_base
        w_diag = w_e.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)  # [H, W, M]
        diag_base[:, :, k_idx_t] = diag_base[:, :, k_idx_t] + w_diag + torch.roll(w_diag, 1, dims=axis)

    return {
        "diag_pre": diag_base.clamp_min(0.0),
        "diag_uncoupled": diag_h,  # keep temporal + uncoupled diag cleanly below
        "links_uncoupled": links_uncoupled,
        "w_mats": w_mats,
        "transports": transports,
        "k_indices": k_indices,
        "k_idx_t": k_idx_t,
        "mean_coherence_ratio": float(np.mean(coherence_ratios)),
        "diag_time_and_uncoupled": diag_h - (
            sum(
                (
                    links_h[ax].abs() + torch.roll(links_h[ax].abs(), 1, dims=ax)
                )
                for ax in (0, 1)
            )
            - sum(
                (
                    links_uncoupled[ax].abs() + torch.roll(links_uncoupled[ax].abs(), 1, dims=ax)
                )
                for ax in (0, 1)
            )
        ),
    }


@torch.no_grad()
def apply_coupled_graph(z_freq: torch.Tensor, spec: dict) -> torch.Tensor:
    """Apply Q_coupled(z_freq) = Q_time + Q_spatial_uncoupled + Q_spatial_coupled."""
    # Temporal + uncoupled spatial frequencies via h._graph
    out = h._graph(z_freq, spec["diag_time_and_uncoupled"], spec["links_uncoupled"])
    k_idx_t = spec["k_idx_t"]
    zk = z_freq[:, :, k_idx_t]  # [H, W, M]
    add_k = torch.zeros_like(zk)
    for axis in (0, 1):
        u_e = spec["transports"][axis][..., None]  # [H, W, 1]
        diff = zk - u_e * torch.roll(zk, -1, dims=axis)  # [H, W, M]
        wd = torch.einsum("hwab,hwb->hwa", spec["w_mats"][axis], diff)
        add_k = add_k + wd - torch.roll(u_e.conj() * wd, 1, dims=axis)
    out = out.clone()
    out[:, :, k_idx_t] = out[:, :, k_idx_t] + add_k
    return out


@torch.no_grad()
def solve_track_c_arms(
    k: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    pilot: np.ndarray,
    variance: float,
    *,
    device: torch.device = CPU,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Run H, C_AC3, C_AC3_s25, C_DC_AC3_s25, C_AC_full_s25 from the same F36 pilot."""
    y, m, s_t, x0 = h._inputs(k, mask, smaps, pilot, device)
    op = MultiCoilKTOperator(s_t, m)
    normal_fn = h._cartesian_normal(op)
    rhs = h._tfft(op.adjoint(y))
    z0 = h._tfft(x0)
    data_diag = s_t.abs().square().sum(0)[..., None] * m.float().mean()
    T = x0.shape[-1]

    out: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}

    # Reference H
    t0 = time.perf_counter()
    d_h, l_h = h._precision(x0, s_t, float(variance))

    def lhs_h(z_f):
        return h._tfft(normal_fn(h._tifft(z_f))) + h._graph(z_f, d_h, l_h)

    pre_h = (data_diag + d_h).clamp_min(1e-10).reciprocal()
    z_h, st_h, res_h = h._pcg(lhs_h, rhs, z0, pre_h)
    out["H"] = h._tifft(z_h).cpu().numpy().astype(np.complex64)
    info["H"] = {"steps": int(st_h), "residual": float(res_h), "sec": float(time.perf_counter() - t0)}

    configs = (
        ("C_AC3", "ac3", 0.0),
        ("C_AC3_s25", "ac3", 0.25),
        ("C_DC_AC3_s25", "dc_ac3", 0.25),
        ("C_AC_full_s25", "ac_full", 0.25),
    )
    for arm, mode, gamma in configs:
        t0 = time.perf_counter()
        k_idx = select_harmonic_indices(T, mode)
        spec = build_coupled_harmonic_precision(x0, s_t, float(variance), k_idx, shrinkage=gamma)

        def lhs_c(z_f, _spec=spec):
            return h._tfft(normal_fn(h._tifft(z_f))) + apply_coupled_graph(z_f, _spec)

        pre_c = (data_diag + spec["diag_pre"]).clamp_min(1e-10).reciprocal()
        z_sol, st_c, res_c = h._pcg(lhs_c, rhs, z0, pre_c)
        out[arm] = h._tifft(z_sol).cpu().numpy().astype(np.complex64)
        info[arm] = {
            "steps": int(st_c),
            "residual": float(res_c),
            "sec": float(time.perf_counter() - t0),
            "block_size": len(k_idx),
            "mean_coherence_ratio": spec["mean_coherence_ratio"],
        }

    return out, info


def evaluate_pilot(h5_path: Path) -> dict:
    sl = load_ocmr_h5(str(h5_path))
    mask, r_eff = make_vista_kt_mask(*sl.kspace.shape[1:], accel=8, pe_axis=0)
    k_obs, w_obs, smaps_obs, var_obs = bench.measure(sl.kspace, sl.noise_samples, mask, CPU)
    pilot_obs = llr_gd_fista_step_recon(
        k_obs, mask, smaps_obs, noise_var=var_obs, step_size=0.50, patch_size=12, max_iter=36, use_g_map=True, device=CPU, seed=0
    )["reconstructed"]
    imgs_obs, info_obs = solve_track_c_arms(k_obs, mask, smaps_obs, pilot_obs, var_obs, device=CPU)

    # Full valK recalibration
    train_mask, val_mask = bench.val_split(mask)
    k_tr, w_tr, smaps_tr, var_tr = bench.measure(sl.kspace, sl.noise_samples, train_mask, CPU)
    pilot_tr = llr_gd_fista_step_recon(
        k_tr, train_mask, smaps_tr, noise_var=var_tr, step_size=0.50, patch_size=12, max_iter=36, use_g_map=True, device=CPU, seed=0
    )["reconstructed"]
    imgs_tr, _ = solve_track_c_arms(k_tr, train_mask, smaps_tr, pilot_tr, var_tr, device=CPU)
    target_val = bench.whiten_with(w_tr, np.where(val_mask[None], sl.kspace, 0))
    valk = {arm: float(_compute_dc_residual(x_tr, target_val, val_mask, smaps_tr, CPU)) for arm, x_tr in imgs_tr.items()}

    # Open reference ONLY after all reconstructions
    full_w = bench.whiten_with(w_obs, sl.kspace)
    _, proj_ref, sense_ref, roi = bench.reference(full_w, smaps_obs, CPU)

    scores = {}
    for arm, x_hat in imgs_obs.items():
        sc = bench.signal_scores(x_hat, sense_ref, proj_ref, roi)
        sc["valK"] = valk[arm]
        scores[arm] = sc

    deltas = {}
    passes = {}
    for arm in CANDIDATES:
        d = {k: float(scores[arm][k] - scores["H"][k]) for k in scores["H"]}
        deltas[arm] = d
        passes[arm] = bool(
            d["sense_psnr_roi"] >= 0.30
            and d["dynamic_complex_psnr"] > 0.0
            and d["sense_hfen_roi"] <= 0.0
            and d["valK"] <= 0.0
        )

    return {
        "file": h5_path.name,
        "r_eff": float(r_eff),
        "scores": scores,
        "deltas_vs_H": deltas,
        "passes_vs_H": passes,
        "info": info_obs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ocmr"))
    parser.add_argument("--out", type=Path, default=Path("docs/research/track_c_coupled_pilots.json"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    out = {
        "protocol_sha256": digest_text(PROTOCOL),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "pilots": {},
    }
    for name in PILOTS:
        res = evaluate_pilot(args.data / name)
        out["pilots"][name] = res
        print(
            f"[Track C {name}] H={res['scores']['H']['sense_psnr_roi']:.3f} | "
            + " | ".join(
                f"{a}={res['deltas_vs_H'][a]['sense_psnr_roi']:+.3f}dB(valK={res['deltas_vs_H'][a]['valK']:+.4f},coh={res['info'][a]['mean_coherence_ratio']:.2f})"
                for a in CANDIDATES
            )
        )

    out["passes_track_c_go"] = any(
        all(out["pilots"][n]["passes_vs_H"][arm] for n in PILOTS) for arm in CANDIDATES
    )
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"=== Track C done | passes_track_c_go={out['passes_track_c_go']} ===")


if __name__ == "__main__":
    main()
