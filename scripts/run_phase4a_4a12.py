"""Phase 4A.1 (2D+t physics ceiling ablations) and Phase 4A.2 (Leave-50%-Phases-Out synthesis)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from inr4d.data.ocmr import load_ocmr_h5
from inr4d.recon.harmonic_ext import harmonic_pnp_hqs, harmonic_sense_ext
from inr4d.recon.harmonic_sense import harmonic_sense
from inr4d.recon.multicoil import ifft2c_torch, make_vista_kt_mask
from inr4d.recon.phase4a_temporal import (
    is_uniform_periodic_grid,
    split_leave50_temporal,
    synthesize_cubic_periodic,
    synthesize_fourier_ls,
    synthesize_fourier_sym_nyquist,
    synthesize_linear_periodic,
)
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts.run_phase2_ocmr_benchmark import find_dynamic_heart_roi
from scripts.run_phase3a_ocmr_downstream import _compute_dc_residual, _rss_from_xhat
from scripts.run_phase3d_promptmr_and_prospective import (
    _atomic_write_json,
    _compute_metrics_rss_from_rss as rss_scores,
)
from scripts.run_phase3h import (
    crop,
    digest,
    measure,
    reference,
    signal_scores,
    tick,
    val_split,
    whiten_with,
)


DEV_SCANS = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5", "fs_0038_3T.h5")
REGIMES_4A1 = (("R8x_vista", 8.0), ("R12x_vista", 12.0))
REGIMES_4A2 = (("R1x", None), ("R4x_vista", 4.0), ("R8x_vista", 8.0))
METHODS_4A1 = (
    "baseline_3h",
    "ab1_static_phase",
    "ab2_per_harmonic",
    "ab3_8nbr_per_k",
    "ab4_8nbr_vec",
    "ab5_irls_2pass",
    "ab6_pnp_hqs",
)


def _pilot(k, mask, s, v, dev):
    return llr_gd_fista_step_recon(
        k,
        mask,
        s,
        noise_var=v,
        step_size=0.50,
        patch_size=12,
        max_iter=36,
        use_g_map=True,
        device=dev,
        seed=0,
    )["reconstructed"]


def _solve_method(name, k, mask, s, pilot, v, dev):
    if name == "baseline_3h":
        return harmonic_sense(k, mask, s, pilot, v, device=dev)
    if name == "ab1_static_phase":
        return harmonic_sense_ext(
            k, mask, s, pilot, v, use_static_phase=True, device=dev
        )
    if name == "ab2_per_harmonic":
        return harmonic_sense_ext(
            k, mask, s, pilot, v, per_harmonic_temporal=True, device=dev
        )
    if name == "ab3_8nbr_per_k":
        return harmonic_sense_ext(
            k, mask, s, pilot, v, use_8_neighbors=True, device=dev
        )
    if name == "ab4_8nbr_vec":
        return harmonic_sense_ext(
            k,
            mask,
            s,
            pilot,
            v,
            use_8_neighbors=True,
            vectorial_edges=True,
            device=dev,
        )
    if name == "ab5_irls_2pass":
        return harmonic_sense_ext(
            k, mask, s, pilot, v, irls_passes=2, device=dev
        )
    if name == "ab6_pnp_hqs":
        return harmonic_pnp_hqs(
            k,
            mask,
            s,
            pilot,
            v,
            outer_iters=2,
            rho_scale=0.15,
            device=dev,
        )
    raise ValueError(f"Unknown 4A.1 method: {name}")


def _timed_method(name, k, mask, s, pilot, v, dev):
    start = tick(dev)
    res = _solve_method(name, k, mask, s, pilot, v, dev)
    elapsed = tick(dev) - start
    x = res["reconstructed"]
    if not np.isfinite(x).all():
        raise FloatingPointError(f"Nonfinite reconstruction for {name}")
    return x, float(elapsed)


def _check_finite_metrics(row):
    for vals in row["methods"].values():
        for value in vals.values():
            if not math.isfinite(float(value)):
                raise FloatingPointError("Nonfinite metric in Phase 4A row")
    return row


def evaluate_4a1(sl, regime, accel, dev):
    mask, actual = make_vista_kt_mask(*sl.kspace.shape[1:], accel=accel, pe_axis=0)
    k, w, s, v = measure(sl.kspace, sl.noise_samples, mask, dev)
    pilot = _pilot(k, mask, s, v, dev)
    xs, runtimes = {}, {}
    for name in METHODS_4A1:
        xs[name], runtimes[name] = _timed_method(
            name, k, mask, s, pilot, v, dev
        )

    train, val = val_split(mask)
    k_tr, w_tr, s_tr, v_tr = measure(sl.kspace, sl.noise_samples, train, dev)
    pilot_tr = _pilot(k_tr, train, s_tr, v_tr, dev)
    target = whiten_with(w_tr, np.where(val[None], sl.kspace, 0))
    if not np.linalg.norm(target):
        raise ValueError("Empty validation target")
    val_k = {}
    for name in METHODS_4A1:
        res = _solve_method(name, k_tr, train, s_tr, pilot_tr, v_tr, dev)
        x_tr = res["reconstructed"]
        if not np.isfinite(x_tr).all():
            raise FloatingPointError(f"Nonfinite validation reconstruction for {name}")
        val_k[name] = _compute_dc_residual(x_tr, target, val, s_tr, dev)

    gt, proj, sense, roi = reference(whiten_with(w, sl.kspace), s, dev)
    methods = {}
    for name in METHODS_4A1:
        x = xs[name]
        sig = signal_scores(x, sense, proj, roi)
        rssm = rss_scores(_rss_from_xhat(x, s), gt, roi)
        methods[name] = {
            "sense_psnr_roi": float(sig["sense_psnr_roi"]),
            "complex_psnr_roi": float(sig["complex_psnr"]),
            "rss_psnr_roi": float(rssm["psnr_roi"]),
            "ssim_roi": float(rssm["ssim_roi"]),
            "hfen_roi": float(rssm["hfen_roi"]),
            "val_k": float(val_k[name]),
            "runtime_s": float(runtimes[name]),
        }
    row = {
        "regime": regime,
        "r_eff": float(actual),
        "mask_sha256": digest(mask),
        "noise_var": float(v),
        "roi": list(map(int, roi)),
        "methods": methods,
    }
    return _check_finite_metrics(row)


def _complex_psnr_roi(x, proj, roi):
    peak = float(np.percentile(np.abs(proj), 99.5))
    err = (x - proj)[crop(roi)].astype(np.complex128)
    return float(
        10.0 * np.log10(peak ** 2 / max(float(np.mean(np.abs(err) ** 2)), 1e-20))
    )


def evaluate_4a2(sl, regime, accel, dev):
    k_obs, k_hid, tau_obs, tau_hid = split_leave50_temporal(sl.kspace)
    H, W, T_obs = k_obs.shape[1:]
    if accel is None:
        mask_obs = np.ones((H, W, T_obs), dtype=bool)
        r_eff = 1.0
    else:
        mask_obs, r_eff = make_vista_kt_mask(
            H, W, T_obs, accel=accel, pe_axis=0
        )
    k_w, w_mat, s_obs, v = measure(k_obs, sl.noise_samples, mask_obs, dev)
    if regime == "R1x":
        k_t = torch.as_tensor(k_w, dtype=torch.complex64, device=dev)
        s_t = torch.as_tensor(s_obs, dtype=torch.complex64, device=dev)
        x_obs = (
            (s_t.conj().unsqueeze(-1) * ifft2c_torch(k_t, dims=(-3, -2)))
            .sum(0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.complex64)
        )
    else:
        pilot = _pilot(k_w, mask_obs, s_obs, v, dev)
        x_obs = harmonic_sense(
            k_w, mask_obs, s_obs, pilot, v, device=dev
        )["reconstructed"]
    if not np.isfinite(x_obs).all():
        raise FloatingPointError("Nonfinite observed-phase reconstruction")

    uniform = is_uniform_periodic_grid(tau_obs)
    synthesized = {
        "linear_periodic": synthesize_linear_periodic(x_obs, tau_obs, tau_hid),
        "cubic_periodic": synthesize_cubic_periodic(x_obs, tau_obs, tau_hid),
        "fourier_ls": synthesize_fourier_ls(x_obs, tau_obs, tau_hid, reg_lambda=0.0),
    }
    if uniform:
        synthesized["fourier_sym_nyquist"] = synthesize_fourier_sym_nyquist(
            x_obs, tau_hid, tau_obs=tau_obs
        )
    k_hid_w = whiten_with(w_mat, k_hid)
    imgs_hid = (
        ifft2c_torch(
            torch.as_tensor(k_hid_w, dtype=torch.complex64, device=dev),
            dims=(-3, -2),
        )
        .detach()
        .cpu()
        .numpy()
    )
    gt_rss_hid = np.sqrt(np.sum(np.abs(imgs_hid) ** 2, axis=0)).astype(np.float64)
    gt_proj_hid = (s_obs.conj()[..., None] * imgs_hid).sum(0)
    roi = find_dynamic_heart_roi(gt_rss_hid)
    sense_ref = np.abs(gt_proj_hid).astype(np.float64)

    methods = {}
    for name, x_hid in synthesized.items():
        if not np.isfinite(x_hid).all():
            raise FloatingPointError(f"Nonfinite synthesized hidden frames for {name}")
        sense_m = rss_scores(np.abs(x_hid), sense_ref, roi)
        rssm = rss_scores(_rss_from_xhat(x_hid, s_obs), gt_rss_hid, roi)
        methods[name] = {
            "sense_psnr_roi": float(sense_m["psnr_roi"]),
            "complex_psnr_roi": _complex_psnr_roi(x_hid, gt_proj_hid, roi),
            "rss_psnr_roi": float(rssm["psnr_roi"]),
            "hfen_roi": float(rssm["hfen_roi"]),
        }
    row = {
        "regime": regime,
        "r_eff": float(r_eff),
        "noise_var": float(v),
        "n_obs": int(T_obs),
        "n_hid": int(tau_hid.size),
        "uniform_periodic_grid": bool(uniform),
        "roi": list(map(int, roi)),
        "methods": methods,
    }
    if not uniform:
        row["fourier_sym_nyquist_skipped"] = "non_uniform_odd_T"
    return _check_finite_metrics(row)


def _summarize(records):
    acc = {}
    counts = {}
    for rec in records:
        reg = acc.setdefault(rec["regime"], {})
        reg_counts = counts.setdefault(rec["regime"], {})
        for name, vals in rec["methods"].items():
            entry = reg.setdefault(name, {})
            reg_counts[name] = reg_counts.get(name, 0) + 1
            for key, value in vals.items():
                entry.setdefault(key, []).append(float(value))
    out = {}
    for reg, methods in acc.items():
        out[reg] = {}
        for name, vals in methods.items():
            row = {key: float(np.mean(values)) for key, values in vals.items()}
            row["n_scans"] = int(counts[reg][name])
            out[reg][name] = row
    return out


def _markdown(payload):
    lines = ["# Phase 4A.1 & 4A.2 Development Report", ""]
    if "stage_4a1" in payload:
        s1 = payload["stage_4a1"]
        lines += [
            "## Stage 4A.1 — 2D+t physics ceiling ablations (mean over scans)",
            "",
            "| Regime | Method | sense_psnr_roi | complex_psnr_roi | rss_psnr_roi | ssim_roi | hfen_roi | val_k | runtime_s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for reg in s1["regimes"]:
            for name in s1["methods"]:
                m = s1["summary"].get(reg, {}).get(name)
                if m is None:
                    continue
                lines.append(
                    f"| {reg} | {name} | {m['sense_psnr_roi']:.4f} | "
                    f"{m['complex_psnr_roi']:.4f} | {m['rss_psnr_roi']:.4f} | "
                    f"{m['ssim_roi']:.4f} | {m['hfen_roi']:.4f} | "
                    f"{m['val_k']:.6f} | {m['runtime_s']:.3f} |"
                )
        lines.append("")
    if "stage_4a2" in payload:
        s2 = payload["stage_4a2"]

        def _append_4a2_table(summary_block):
            lines.extend([
                "| Regime | Method | n_scans | sense_psnr_roi | "
                "complex_psnr_roi | rss_psnr_roi | hfen_roi |",
                "|---|---|---:|---:|---:|---:|---:|",
            ])
            for reg in s2["regimes"]:
                for name in s2["methods"]:
                    m = summary_block.get(reg, {}).get(name)
                    if m is None:
                        continue
                    lines.append(
                        f"| {reg} | {name} | {int(m.get('n_scans', 0))} | "
                        f"{m['sense_psnr_roi']:.4f} | "
                        f"{m['complex_psnr_roi']:.4f} | "
                        f"{m['rss_psnr_roi']:.4f} | "
                        f"{m['hfen_roi']:.4f} |"
                    )
            lines.append("")

        lines += [
            "## Stage 4A.2 — Leave-50%-Phases-Out continuous synthesis (mean over scans)",
            "",
        ]
        _append_4a2_table(s2["summary"])
        lines += [
            "### Matched uniform-grid cohort (even T)",
            "",
        ]
        _append_4a2_table(s2.get("summary_matched_uniform", {}))
    return "\n".join(lines) + "\n"


def run(args):
    dev = torch.device(args.device)
    ocmr_dir = Path(args.ocmr_dir)
    if not ocmr_dir.is_absolute():
        ocmr_dir = ROOT / ocmr_dir
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    rec4a1, rec4a2 = [], []
    if not (args.skip_4a1 and args.skip_4a2):
        for fn in DEV_SCANS:
            sl = load_ocmr_h5(str(ocmr_dir / fn))
            if not args.skip_4a1:
                for regime, accel in REGIMES_4A1:
                    print(f"[4A.1] {fn} {regime}", flush=True)
                    row = evaluate_4a1(sl, regime, accel, dev)
                    row["file"] = fn
                    rec4a1.append(row)
            if not args.skip_4a2:
                for regime, accel in REGIMES_4A2:
                    print(f"[4A.2] {fn} {regime}", flush=True)
                    row = evaluate_4a2(sl, regime, accel, dev)
                    row["file"] = fn
                    rec4a2.append(row)

    payload = {}
    if not args.skip_4a1:
        payload["stage_4a1"] = {
            "scans": list(DEV_SCANS),
            "regimes": [reg for reg, _ in REGIMES_4A1],
            "methods": list(METHODS_4A1),
            "records": rec4a1,
            "summary": _summarize(rec4a1),
        }
    if not args.skip_4a2:
        payload["stage_4a2"] = {
            "scans": list(DEV_SCANS),
            "regimes": [reg for reg, _ in REGIMES_4A2],
            "methods": [
                "linear_periodic",
                "cubic_periodic",
                "fourier_sym_nyquist",
                "fourier_ls",
            ],
            "records": rec4a2,
            "summary": _summarize(rec4a2),
            "summary_matched_uniform": _summarize([
                rec for rec in rec4a2
                if rec.get("uniform_periodic_grid") is True
                and "fourier_sym_nyquist" in rec.get("methods", {})
                and "fourier_sym_nyquist_skipped" not in rec
            ]),
        }
    _atomic_write_json(str(out / "phase4a_12_dev.json"), payload)
    (out / "PHASE4A_12_DEV_REPORT.md").write_text(
        _markdown(payload), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocmr-dir", type=Path, default=Path("data/ocmr"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase4a_dev"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--skip-4a1", action="store_true")
    parser.add_argument("--skip-4a2", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
