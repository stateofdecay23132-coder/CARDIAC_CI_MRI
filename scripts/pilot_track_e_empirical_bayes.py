"""AI-assisted: Track E pilot — iterative IRLS and Hutchinson Empirical Bayes on 2 OCMR pilots.

See docs/research/TRACK_E_EB_PROTOCOL_RU.md.
Completely separated from Track C. Frozen Phase 3H (harmonic_sense.py) is never modified.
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
PROTOCOL = ROOT / "docs/research/TRACK_E_EB_PROTOCOL_RU.md"
PILOTS = mech.PILOTS
CPU = torch.device("cpu")
ARMS = ("H", "IRLS2", "IRLS3", "EB2", "EB3")
CANDIDATES = ("IRLS2", "IRLS3", "EB2", "EB3")


def digest_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@torch.no_grad()
def _hutchinson_posterior_variances(
    lhs_fn,
    pre: torch.Tensor,
    smaps_t: torch.Tensor,
    variance: float,
    shape_hwt: tuple[int, int, int],
    n_probes: int = 4,
    seed: int = 0,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Estimate Var_post(B_e z_k) and Var_post(z_{ik}) via complex Rademacher probes.

    For (A^* A + Q) u_m = xi_m with E[xi_m xi_m^*] = I:
      Var_post(z_{ik}) = v * E[Re(conj(xi_m) * u_m)]
      Var_post(B_e z_k) = v * E[Re(conj(B_e xi_m) * (B_e u_m))]
    """
    dev = smaps_t.device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    H, W, T = shape_hwt

    # Precompute transports u_e matching harmonic_sense.py
    transports = []
    for axis in (0, 1):
        ov = (smaps_t.conj() * torch.roll(smaps_t, -1, dims=axis + 1)).sum(0)
        u_e = ov / ov.abs().clamp_min(1e-8)
        transports.append(u_e[..., None])

    edge_acc = [torch.zeros((H, W, T), dtype=torch.float32, device=dev) for _ in (0, 1)]
    pix_acc = torch.zeros((H, W, T), dtype=torch.float32, device=dev)
    z_zero = torch.zeros((H, W, T), dtype=torch.complex64, device=dev)

    for _ in range(int(n_probes)):
        r_re = torch.randint(0, 2, (H, W, T), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        r_im = torch.randint(0, 2, (H, W, T), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        xi = ((r_re + 1j * r_im) / math.sqrt(2.0)).to(device=dev, dtype=torch.complex64)
        u_m, _, _ = h._pcg(lhs_fn, xi, z_zero, pre)

        pix_acc = pix_acc + (xi.conj() * u_m).real
        for axis in (0, 1):
            u_e = transports[axis]
            b_xi = xi - u_e * torch.roll(xi, -1, dims=axis)
            b_u = u_m - u_e * torch.roll(u_m, -1, dims=axis)
            edge_acc[axis] = edge_acc[axis] + (b_xi.conj() * b_u).real

    scale = float(variance) / float(max(n_probes, 1))
    edge_var = [(acc * scale).clamp_min(0.0) for acc in edge_acc]
    pix_var = (pix_acc * scale).clamp_min(0.0)
    return edge_var, pix_var


@torch.no_grad()
def build_eb_precision(
    x_hat: torch.Tensor,
    smaps_t: torch.Tensor,
    variance: float,
    edge_var: list[torch.Tensor] | None = None,
    pix_var: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Build Phase 3H precision, optionally adding Hutchinson posterior variances (MacKay/EM)."""
    if edge_var is None and pix_var is None:
        return h._precision(x_hat, smaps_t, float(variance))

    z = h._tfft(x_hat)
    T = z.shape[-1]
    k = torch.arange(T, device=z.device)
    n_k = torch.where(k == 0, 2.0, 3.0)
    v = float(variance)

    # Temporal dynamic power + posterior variance (Parseval-exact in frequency domain)
    dyn_power_k = z[..., 1:].abs().square()
    if pix_var is not None:
        dyn_power_k = dyn_power_k + pix_var[..., 1:]
    p_dyn = h._pool((dyn_power_k.sum(-1) / float(T))[..., None])[..., 0]
    lam_t = 4.0 * torch.sin(math.pi * k / float(T)).square()
    beta = (v * (T * T - 1.0) / (12.0 * T)) / (p_dyn + v / float(T))
    diag = (beta[..., None] / n_k) * lam_t

    links = []
    for axis in (0, 1):
        ov = (smaps_t.conj() * torch.roll(smaps_t, -1, dims=axis + 1)).sum(0)[..., None]
        active = (ov.abs() >= 1e-8).to(torch.float32)
        u_e = ov / ov.abs().clamp_min(1e-8)
        diff2 = (z - u_e * torch.roll(z, -1, dims=axis)).abs().square()
        if edge_var is not None:
            diff2 = diff2 + edge_var[axis]
        sym = 0.5 * (diff2 + diff2[..., (-k) % T])
        local = h._pool(sym)
        w_e = active * (v / (v + local)) / n_k
        diag = diag + w_e + torch.roll(w_e, 1, dims=axis)
        links.append(w_e * u_e)

    return diag, links


@torch.no_grad()
def solve_track_e_arms(
    k: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    pilot: np.ndarray,
    variance: float,
    *,
    n_probes: int = 4,
    device: torch.device = CPU,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Run H, IRLS2, IRLS3, EB2, EB3 from the same F36 pilot."""
    y, m, s_t, x0 = h._inputs(k, mask, smaps, pilot, device)
    op = MultiCoilKTOperator(s_t, m)
    normal_fn = h._cartesian_normal(op)
    rhs = h._tfft(op.adjoint(y))
    z0 = h._tfft(x0)
    data_diag = s_t.abs().square().sum(0)[..., None] * m.float().mean()

    def _run_pcg(diag, links, z_init):
        def lhs(z_f):
            return h._tfft(normal_fn(h._tifft(z_f))) + h._graph(z_f, diag, links)

        pre = (data_diag + diag).clamp_min(1e-10).reciprocal()
        t0 = time.perf_counter()
        z_sol, steps, res = h._pcg(lhs, rhs, z_init, pre)
        dt = time.perf_counter() - t0
        return z_sol, h._tifft(z_sol), lhs, pre, {"steps": int(steps), "residual": float(res), "sec": float(dt)}

    out: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}

    # Pass 1 = exact frozen H
    d1, l1 = h._precision(x0, s_t, float(variance))
    z1, x1, lhs1, pre1, c1 = _run_pcg(d1, l1, z0)
    out["H"] = x1.cpu().numpy().astype(np.complex64)
    info["H"] = c1

    # IRLS2 -> IRLS3 (no posterior variance)
    d_i2, l_i2 = build_eb_precision(x1, s_t, float(variance))
    z_i2, x_i2, _, _, c_i2 = _run_pcg(d_i2, l_i2, z1)
    out["IRLS2"] = x_i2.cpu().numpy().astype(np.complex64)
    info["IRLS2"] = c_i2

    d_i3, l_i3 = build_eb_precision(x_i2, s_t, float(variance))
    z_i3, x_i3, _, _, c_i3 = _run_pcg(d_i3, l_i3, z_i2)
    out["IRLS3"] = x_i3.cpu().numpy().astype(np.complex64)
    info["IRLS3"] = c_i3

    # EB2 -> EB3 (with Hutchinson posterior variance)
    t_p1 = time.perf_counter()
    ev1, pv1 = _hutchinson_posterior_variances(lhs1, pre1, s_t, float(variance), tuple(x0.shape), n_probes=n_probes, seed=0)
    dt_p1 = time.perf_counter() - t_p1
    d_e2, l_e2 = build_eb_precision(x1, s_t, float(variance), edge_var=ev1, pix_var=pv1)
    z_e2, x_e2, lhs_e2, pre_e2, c_e2 = _run_pcg(d_e2, l_e2, z1)
    c_e2["probe_sec"] = float(dt_p1)
    c_e2["mean_pix_post_var"] = float(pv1.mean().item())
    out["EB2"] = x_e2.cpu().numpy().astype(np.complex64)
    info["EB2"] = c_e2

    t_p2 = time.perf_counter()
    ev2, pv2 = _hutchinson_posterior_variances(lhs_e2, pre_e2, s_t, float(variance), tuple(x0.shape), n_probes=n_probes, seed=1)
    dt_p2 = time.perf_counter() - t_p2
    d_e3, l_e3 = build_eb_precision(x_e2, s_t, float(variance), edge_var=ev2, pix_var=pv2)
    z_e3, x_e3, _, _, c_e3 = _run_pcg(d_e3, l_e3, z_e2)
    c_e3["probe_sec"] = float(dt_p2)
    c_e3["mean_pix_post_var"] = float(pv2.mean().item())
    out["EB3"] = x_e3.cpu().numpy().astype(np.complex64)
    info["EB3"] = c_e3

    return out, info


def evaluate_pilot(h5_path: Path, n_probes: int = 4) -> dict:
    sl = load_ocmr_h5(str(h5_path))
    mask, r_eff = make_vista_kt_mask(*sl.kspace.shape[1:], accel=8, pe_axis=0)
    k_obs, w_obs, smaps_obs, var_obs = bench.measure(sl.kspace, sl.noise_samples, mask, CPU)
    pilot_obs = llr_gd_fista_step_recon(
        k_obs, mask, smaps_obs, noise_var=var_obs, step_size=0.50, patch_size=12, max_iter=36, use_g_map=True, device=CPU, seed=0
    )["reconstructed"]
    imgs_obs, info_obs = solve_track_e_arms(k_obs, mask, smaps_obs, pilot_obs, var_obs, n_probes=n_probes, device=CPU)

    # Full valK recalibration
    train_mask, val_mask = bench.val_split(mask)
    k_tr, w_tr, smaps_tr, var_tr = bench.measure(sl.kspace, sl.noise_samples, train_mask, CPU)
    pilot_tr = llr_gd_fista_step_recon(
        k_tr, train_mask, smaps_tr, noise_var=var_tr, step_size=0.50, patch_size=12, max_iter=36, use_g_map=True, device=CPU, seed=0
    )["reconstructed"]
    imgs_tr, _ = solve_track_e_arms(k_tr, train_mask, smaps_tr, pilot_tr, var_tr, n_probes=n_probes, device=CPU)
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
    parser.add_argument("--out", type=Path, default=Path("docs/research/track_e_eb_pilots.json"))
    parser.add_argument("--n-probes", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(4)
    out = {
        "protocol_sha256": digest_text(PROTOCOL),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "n_probes": int(args.n_probes),
        "pilots": {},
    }
    for name in PILOTS:
        res = evaluate_pilot(args.data / name, n_probes=args.n_probes)
        out["pilots"][name] = res
        print(
            f"[Track E {name}] H={res['scores']['H']['sense_psnr_roi']:.3f} | "
            + " | ".join(
                f"{a}={res['deltas_vs_H'][a]['sense_psnr_roi']:+.3f}dB(valK={res['deltas_vs_H'][a]['valK']:+.4f})"
                for a in CANDIDATES
            )
        )

    out["passes_track_e_go"] = any(
        all(out["pilots"][n]["passes_vs_H"][arm] for n in PILOTS) for arm in CANDIDATES
    )
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"=== Track E done | passes_track_e_go={out['passes_track_e_go']} ===")


if __name__ == "__main__":
    main()
