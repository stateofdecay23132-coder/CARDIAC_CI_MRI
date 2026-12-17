"""Phase 4A.3. Benchmark physical 4D volume synthesis on local ACDC patients.

Modes:
  * magnitude      : magnitude 4D cine holdouts (temporal / spatial / joint)
  * multicoil_R8x  : zero-leakage multi-coil R=8x simulated observations,
                     LLR-GD-FISTA + frozen harmonic_sense reconstruction,
                     followed by physical z synthesis.

Strict separation: labels and heart ROI are used ONLY inside metric computation
after synthesis; S.Normaliser is fit ONLY on observed data; patient051 is
forbidden by hard assertion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim_fn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from inr4d.data import sampling as S
from inr4d.data.acdc import Volume4D, load_acdc_patient
from inr4d.recon.harmonic_sense import harmonic_sense
from inr4d.recon.metamorphosis4d import (
    simulate_observed_slices_zero_leakage,
    synthesize_volume_4d,
)
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.phase4a_temporal import (
    synthesize_cubic_periodic,
    synthesize_fourier_ls,
    synthesize_linear_periodic,
)
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts.run_phase2_ocmr_benchmark import find_dynamic_heart_roi

FORBIDDEN_PATIENT = "patient051"
DEFAULT_PATIENTS = "patient015,patient016,patient017,patient018,patient019"
DEFAULT_MODES = "magnitude,multicoil_R8x"
DEFAULT_HOLDOUTS = "temporal_only,spatial_only,joint_spatiotemporal"


def validate_patients(patients) -> list[str]:
    if isinstance(patients, str):
        patients = [p.strip() for p in patients.split(",") if p.strip()]
    out = [str(p).strip() for p in patients]
    for p in out:
        if FORBIDDEN_PATIENT in p.lower():
            raise ValueError(
                f"Patient {FORBIDDEN_PATIENT} is strictly forbidden in Phase 4A.3"
            )
    if not out:
        raise ValueError("No patients provided")
    return out


def parse_patients(text: str) -> list[str]:
    return validate_patients(text)


def _atomic_write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, str(path))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _normalise_observed(vol_obs: np.ndarray, spacing, affine):
    """Fit S.Normaliser strictly on the observed 4D array only."""
    tmp = Volume4D(
        data=np.asarray(vol_obs, dtype=np.float32),
        spacing=tuple(float(s) for s in spacing),
        affine=np.asarray(affine),
    )
    norm = S.Normaliser.from_volume(tmp)
    return norm.intensity(vol_obs).astype(np.float32), norm


def _eval_roi(patient_dir: Path, gt_vol: np.ndarray) -> tuple[int, int, int, int]:
    """Metric-time heart ROI; never passed to synthesis or reconstruction.

    Uses expert ED/ES GT label bbox if present, otherwise the dynamic cardiac
    bbox computed from the evaluation volume at metric time.
    """
    H, W = gt_vol.shape[0], gt_vol.shape[1]
    masks = []
    for frame in ("01", "10"):
        for ext in (".nii.gz", ".nii"):
            p = patient_dir / f"{patient_dir.name}_frame{frame}_gt{ext}"
            if p.exists():
                masks.append(np.asarray(nib.load(str(p)).get_fdata()) > 0)
                break
    if masks:
        union = np.any(np.stack(masks, axis=0), axis=0)
        proj = union.any(axis=2) if union.ndim == 3 else union
        ys, xs = np.nonzero(proj)
        if ys.size and xs.size:
            return (
                max(0, int(ys.min())),
                min(H, int(ys.max()) + 1),
                max(0, int(xs.min())),
                min(W, int(xs.max()) + 1),
            )
    # Metric-time fallback documented above: use dynamic cardiac ROI from GT.
    gt_rss = np.abs(gt_vol).mean(axis=3) if gt_vol.ndim == 4 else np.abs(gt_vol)
    r0, r1, c0, c1, _, _ = find_dynamic_heart_roi(gt_rss)
    return r0, r1, c0, c1


def _metrics_dict(pred: np.ndarray, gt: np.ndarray, roi) -> dict:
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"Metric shape mismatch {p.shape} vs {g.shape}")
    p = p.reshape(p.shape[0], p.shape[1], -1)
    g = g.reshape(g.shape[0], g.shape[1], -1)
    peak = max(float(np.percentile(np.abs(g), 99.5)), 1e-8)
    pn = p / peak
    gn = g / peak
    r0, r1, c0, c1 = roi

    def _block(a: np.ndarray, b: np.ndarray):
        mse = float(np.mean((a - b) ** 2))
        psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
        dr = max(float(np.max(np.abs(b))), float(np.max(np.abs(a))), 1.0)
        sh, sw = a.shape[0], a.shape[1]
        win = min(7, sh, sw)
        if win % 2 == 0:
            win -= 1
        ssims = []
        for n in range(a.shape[2]):
            if win >= 3:
                s = ssim_fn(
                    b[:, :, n], a[:, :, n], data_range=dr, win_size=win
                )
            else:
                s = ssim_fn(b[:, :, n], a[:, :, n], data_range=dr)
            ssims.append(float(s))
        num = 0.0
        den = 0.0
        for n in range(a.shape[2]):
            lg_b = ndimage.gaussian_laplace(b[:, :, n], sigma=1.5)
            lg_a = ndimage.gaussian_laplace(a[:, :, n], sigma=1.5)
            num += float(np.sum((lg_a - lg_b) ** 2))
            den += float(np.sum(lg_b ** 2))
        hfen = float(np.sqrt(num / max(den, 1e-12)))
        return psnr, float(np.mean(ssims)), hfen

    psnr_f, ssim_f, hfen_f = _block(pn, gn)
    psnr_r, ssim_r, hfen_r = _block(
        pn[r0:r1, c0:c1, :], gn[r0:r1, c0:c1, :]
    )
    return {
        "psnr_full": psnr_f,
        "psnr_roi": psnr_r,
        "ssim_full": ssim_f,
        "ssim_roi": ssim_r,
        "hfen_full": hfen_f,
        "hfen_roi": hfen_r,
    }


def _diag_block(res: dict) -> dict:
    s = res["summary"]
    return {
        "transport_energy": float(s["mean_transport_energy"]),
        "source_energy": float(s["mean_source_energy"]),
        "transport_explained_frac": float(s["mean_transport_explained_frac"]),
        "source_ratio": float(s["mean_source_ratio"]),
        "min_det_j": float(s["min_det_j"]),
        "std_det_j": float(s["std_det_j"]),
        "folding_frac": float(s["max_folding_frac"]),
        "pair_diagnostics": res["pair_diagnostics"],
    }


SPATIAL_METHODS = (
    ("linear_z", "linear_z", False),
    ("cubic_bspline_z", "cubic_bspline_z", False),
    ("gauge_svf_4d", "gauge_svf_4d", False),
    ("gauge_metamorphosis_4d", "gauge_metamorphosis_4d", False),
    ("gauge_svf_4d_aligned", "gauge_svf_4d", True),
    ("gauge_metamorphosis_4d_aligned", "gauge_metamorphosis_4d", True),
)
JOINT_METHODS = (
    ("linear_z", "linear_z", False),
    ("cubic_bspline_z", "cubic_bspline_z", False),
    ("gauge_svf_4d", "gauge_svf_4d", False),
    ("gauge_metamorphosis_4d", "gauge_metamorphosis_4d", False),
)


def _spatial_split(D: int) -> tuple[np.ndarray, np.ndarray]:
    z_obs = np.arange(0, D, 2)
    if z_obs.size < 2:
        raise ValueError("Need at least two observed even slices")
    z_hid = np.arange(1, int(z_obs[-1]), 2)
    if z_hid.size == 0:
        raise ValueError("No interior odd hidden slices")
    return z_obs, z_hid


def _synthesize_spatial_methods(
    vol_obs: np.ndarray,
    z_obs_idx: np.ndarray,
    z_hid_idx: np.ndarray,
    spacing,
    *,
    roi,
    gt_hidden: np.ndarray,
    methods,
    steps,
    device,
    complex_input: bool,
) -> dict:
    sx, sy, sz = spacing
    z_obs_mm = z_obs_idx.astype(np.float64) * float(sz)
    z_hid_mm = z_hid_idx.astype(np.float64) * float(sz)
    out = {}
    for name, method, align in methods:
        res = synthesize_volume_4d(
            vol_obs,
            z_obs_mm,
            z_hid_mm,
            (float(sx), float(sy)),
            method=method,
            align_stack=bool(align),
            steps=tuple(steps),
            device=device,
        )
        synth = np.asarray(res["synthesized"])
        if not np.isfinite(synth).all():
            raise FloatingPointError(f"Nonfinite synthesis for {name}")
        pred = np.abs(synth).astype(np.float32) if complex_input else np.real(synth)
        metrics = _metrics_dict(pred, gt_hidden, roi)
        entry = dict(metrics)
        entry.update(_diag_block(res))
        out[name] = entry
    return out


def evaluate_magnitude(
    patient: str,
    patient_dir: Path,
    vol: np.ndarray,
    spacing,
    affine,
    *,
    holdouts: list[str],
    steps: tuple[int, ...],
    device: str,
    roi: tuple[int, int, int, int],
) -> list[dict]:
    H, W, D, T = vol.shape
    sz = float(spacing[2])
    t_all = np.arange(T)
    tau_all = t_all.astype(np.float64) / float(T)
    records = []
    for holdout in holdouts:
        row = {"patient": patient, "mode": "magnitude", "holdout": holdout,
               "roi": list(roi), "methods": {}}
        if holdout == "temporal_only":
            t_obs_idx = np.arange(0, T, 2)
            t_hid_idx = np.arange(1, T, 2)
            if t_hid_idx.size == 0:
                raise ValueError("Need at least one hidden odd frame")
            vol_obs_raw = vol[:, :, :, t_obs_idx]
            vol_obs, norm = _normalise_observed(vol_obs_raw, spacing, affine)
            tau_obs = t_obs_idx.astype(np.float64) / float(T)
            tau_hid = t_hid_idx.astype(np.float64) / float(T)
            synth = {
                "linear_periodic": synthesize_linear_periodic(
                    vol_obs, tau_obs, tau_hid
                ),
                "cubic_periodic": synthesize_cubic_periodic(
                    vol_obs, tau_obs, tau_hid
                ),
                "fourier_ls": synthesize_fourier_ls(
                    vol_obs, tau_obs, tau_hid, reg_lambda=0.0
                ),
            }
            gt_hid = norm.intensity(vol[:, :, :, t_hid_idx])
            for name, s in synth.items():
                if not np.isfinite(s).all():
                    raise FloatingPointError(f"Nonfinite synthesis for {name}")
                row["methods"][name] = _metrics_dict(
                    np.real(s), gt_hid, roi
                )
        elif holdout == "spatial_only":
            z_obs_idx, z_hid_idx = _spatial_split(D)
            vol_obs_raw = vol[:, :, z_obs_idx, :]
            vol_obs, norm = _normalise_observed(vol_obs_raw, spacing, affine)
            gt_hidden = norm.intensity(vol[:, :, z_hid_idx, :])
            row["methods"] = _synthesize_spatial_methods(
                vol_obs, z_obs_idx, z_hid_idx, spacing,
                roi=roi, gt_hidden=gt_hidden, methods=SPATIAL_METHODS,
                steps=steps, device=device, complex_input=False,
            )
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
        elif holdout == "joint_spatiotemporal":
            z_obs_idx, z_hid_idx = _spatial_split(D)
            t_obs_idx = np.arange(0, T, 2)
            t_hid_idx = np.arange(1, T, 2)
            if t_hid_idx.size == 0:
                raise ValueError("Need at least one hidden odd frame")
            vol_obs_raw = vol[:, :, z_obs_idx, :][:, :, :, t_obs_idx]
            vol_obs, norm = _normalise_observed(vol_obs_raw, spacing, affine)
            tau_obs = t_obs_idx.astype(np.float64) / float(T)
            vol_obs_t = np.real(
                synthesize_cubic_periodic(vol_obs, tau_obs, tau_all)
            ).astype(np.float32)
            z_obs_mm = z_obs_idx.astype(np.float64) * sz
            z_hid_mm = z_hid_idx.astype(np.float64) * sz
            gt_hidden = norm.intensity(
                vol[:, :, z_hid_idx, :][:, :, :, t_hid_idx]
            )
            for name, method, align in JOINT_METHODS:
                res = synthesize_volume_4d(
                    vol_obs_t, z_obs_mm, z_hid_mm,
                    (float(spacing[0]), float(spacing[1])),
                    method=method, align_stack=bool(align),
                    steps=tuple(steps), device=device,
                )
                synth = np.real(np.asarray(res["synthesized"]))[:, :, :, t_hid_idx]
                if not np.isfinite(synth).all():
                    raise FloatingPointError(f"Nonfinite synthesis for {name}")
                entry = _metrics_dict(synth, gt_hidden, roi)
                entry.update(_diag_block(res))
                row["methods"][name] = entry
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
            row["t_hid_idx"] = t_hid_idx.tolist()
        else:
            raise ValueError(f"Unknown holdout {holdout!r}")
        records.append(row)
    return records


def _reconstruct_multicoil_observed(
    sim_slices: list[dict], device: str
) -> np.ndarray:
    """Reconstruct each observed slice with frozen physics/LLR stack."""
    xs = []
    for item in sorted(sim_slices, key=lambda d: d["z_idx"]):
        k_under = item["k_under"]
        mask = item["mask"]
        k_w, w_mat, sigma = prewhiten_multicoil_kspace(k_under, noise_samples=None)
        if not np.isfinite(sigma) or float(sigma) <= 0.0:
            raise ValueError("No positive thermal noise estimate after prewhitening")
        smaps = estimate_coil_maps_walsh(
            k_w, is_kspace=True, kernel_size=9, device=device
        )
        noise_var = float(sigma) ** 2
        pilot = llr_gd_fista_step_recon(
            k_w,
            mask,
            smaps,
            noise_var=noise_var,
            step_size=0.50,
            patch_size=12,
            max_iter=36,
            use_g_map=True,
            device=device,
            seed=0,
        )["reconstructed"]
        x_hat = harmonic_sense(
            k_w, mask, smaps, pilot, noise_var, device=device
        )["reconstructed"]
        c_dim, h_dim, w_dim = smaps.shape
        s_unw = np.linalg.solve(
            w_mat.astype(np.complex128),
            smaps.reshape(c_dim, -1).astype(np.complex128),
        ).reshape(c_dim, h_dim, w_dim)
        gain = np.sqrt(np.sum(np.abs(s_unw) ** 2, axis=0)).astype(np.float32)
        x_hat = (np.asarray(x_hat) * gain[..., None]).astype(np.complex64)
        if not np.isfinite(x_hat).all():
            raise FloatingPointError("Nonfinite multicoil reconstruction")
        xs.append(x_hat)
    return np.stack(xs, axis=2).astype(np.complex64)


def evaluate_multicoil(
    patient: str,
    vol: np.ndarray,
    spacing,
    *,
    holdouts: list[str],
    steps: tuple[int, ...],
    device: str,
    roi: tuple[int, int, int, int],
) -> list[dict]:
    H, W, D, T = vol.shape
    sz = float(spacing[2])
    tau_all = np.arange(T).astype(np.float64) / float(T)
    records = []
    for holdout in holdouts:
        row = {"patient": patient, "mode": "multicoil_R8x",
               "holdout": holdout, "roi": list(roi), "methods": {}}
        if holdout == "temporal_only":
            row["skipped"] = (
                "temporal_only is not part of the multicoil_R8x spatial "
                "leave-slices-out protocol"
            )
            records.append(row)
            continue
        if holdout == "spatial_only":
            z_obs_idx, z_hid_idx = _spatial_split(D)
            t_obs_idx = np.arange(0, T)
            vol_obs_raw = vol[:, :, z_obs_idx, :][:, :, :, t_obs_idx]
            sim = simulate_observed_slices_zero_leakage(
                vol_obs_raw,
                z_obs_idx,
                accel=8.0,
                snr_db=20.0,
                n_coils=8,
                coil_corr=0.30,
                base_seed=1000,
                device=device,
            )
            x_obs = _reconstruct_multicoil_observed(sim, device)
            gt_hidden = np.abs(vol[:, :, z_hid_idx, :]).astype(np.float32)
            row["methods"] = _synthesize_spatial_methods(
                x_obs, z_obs_idx, z_hid_idx, spacing,
                roi=roi, gt_hidden=gt_hidden, methods=SPATIAL_METHODS,
                steps=steps, device=device, complex_input=True,
            )
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
        elif holdout == "joint_spatiotemporal":
            z_obs_idx, z_hid_idx = _spatial_split(D)
            t_obs_idx = np.arange(0, T, 2)
            t_hid_idx = np.arange(1, T, 2)
            if t_hid_idx.size == 0:
                raise ValueError("Need at least one hidden odd frame")
            vol_obs_raw = vol[:, :, z_obs_idx, :][:, :, :, t_obs_idx]
            sim = simulate_observed_slices_zero_leakage(
                vol_obs_raw,
                z_obs_idx,
                accel=8.0,
                snr_db=20.0,
                n_coils=8,
                coil_corr=0.30,
                base_seed=1000,
                device=device,
            )
            x_obs = _reconstruct_multicoil_observed(sim, device)
            tau_obs = t_obs_idx.astype(np.float64) / float(T)
            x_full = synthesize_cubic_periodic(x_obs, tau_obs, tau_all)
            z_obs_mm = z_obs_idx.astype(np.float64) * sz
            z_hid_mm = z_hid_idx.astype(np.float64) * sz
            gt_hidden = np.abs(
                vol[:, :, z_hid_idx, :][:, :, :, t_hid_idx]
            ).astype(np.float32)
            for name, method, align in JOINT_METHODS:
                res = synthesize_volume_4d(
                    x_full, z_obs_mm, z_hid_mm,
                    (float(spacing[0]), float(spacing[1])),
                    method=method, align_stack=bool(align),
                    steps=tuple(steps), device=device,
                )
                synth = np.asarray(res["synthesized"])[:, :, :, t_hid_idx]
                if not np.isfinite(synth).all():
                    raise FloatingPointError(f"Nonfinite synthesis for {name}")
                entry = _metrics_dict(np.abs(synth), gt_hidden, roi)
                entry.update(_diag_block(res))
                row["methods"][name] = entry
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
            row["t_hid_idx"] = t_hid_idx.tolist()
        else:
            raise ValueError(f"Unknown holdout {holdout!r}")
        records.append(row)
    return records


def _summarise(records: list[dict]) -> dict:
    acc: dict = {}
    for rec in records:
        key = (rec["mode"], rec["holdout"])
        for name, vals in rec["methods"].items():
            entry = acc.setdefault(key, {}).setdefault(name, {})
            for k, v in vals.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    entry.setdefault(k, []).append(float(v))
    out = {}
    for (mode, holdout), methods in acc.items():
        out.setdefault(mode, {}).setdefault(holdout, {})
        for name, vals in methods.items():
            out[mode][holdout][name] = {
                k: float(np.mean(v)) for k, v in vals.items()
            }
    return out


def _markdown(payload: dict) -> str:
    lines = ["# Phase 4A.3 Development Report — Physical 4D Volume Synthesis", ""]
    summary = payload["summary"]
    for mode in payload["modes"]:
        lines += [f"## Mode: {mode}", ""]
        for holdout in payload["holdouts"]:
            table = summary.get(mode, {}).get(holdout)
            if not table:
                continue
            lines += [
                f"### {holdout} (mean over patients)",
                "",
                "| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for name, m in table.items():
                def g(k):
                    return m.get(k, float("nan"))
                lines.append(
                    f"| {name} | {g('psnr_full'):.4f} | {g('psnr_roi'):.4f} | "
                    f"{g('ssim_roi'):.4f} | {g('hfen_roi'):.4f} | "
                    f"{g('transport_energy'):.6f} | {g('source_energy'):.6f} | "
                    f"{g('transport_explained_frac'):.4f} | "
                    f"{g('source_ratio'):.4f} | {g('min_det_j'):.4f} | "
                    f"{g('std_det_j'):.4f} | {g('folding_frac'):.4f} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def run(args) -> dict:
    patients = validate_patients(args.patients)
    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    for m in modes:
        if m not in ("magnitude", "multicoil_R8x"):
            raise ValueError(f"Unknown mode {m!r}")
    holdouts = [h.strip() for h in str(args.holdouts).split(",") if h.strip()]
    for h in holdouts:
        if h not in ("temporal_only", "spatial_only", "joint_spatiotemporal"):
            raise ValueError(f"Unknown holdout {h!r}")
    steps = tuple(int(x) for x in str(args.steps).split(","))
    if len(steps) != 2 or any(s <= 0 for s in steps):
        raise ValueError("--steps must be two positive integers, e.g. 30,30")

    acdc_dir = Path(args.acdc_dir)
    if not acdc_dir.is_absolute():
        acdc_dir = ROOT / acdc_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = str(args.device)

    records: list[dict] = []
    for patient in patients:
        patient_dir = acdc_dir / patient
        if not patient_dir.exists():
            raise FileNotFoundError(f"Missing patient directory {patient_dir}")
        t0 = time.time()
        vol4d = load_acdc_patient(str(patient_dir))
        vol = np.asarray(vol4d.data, dtype=np.float32)
        spacing = tuple(float(s) for s in vol4d.spacing)
        affine = np.asarray(vol4d.affine)
        roi = _eval_roi(patient_dir, vol)
        print(
            f"[4A.3] {patient} shape={vol.shape} spacing={spacing} "
            f"elapsed={time.time()-t0:.2f}s",
            flush=True,
        )
        if "magnitude" in modes:
            records += evaluate_magnitude(
                patient, patient_dir, vol, spacing, affine,
                holdouts=holdouts, steps=steps, device=device, roi=roi,
            )
        if "multicoil_R8x" in modes:
            records += evaluate_multicoil(
                patient, vol, spacing,
                holdouts=holdouts, steps=steps, device=device, roi=roi,
            )

    payload = {
        "stage": "4A.3",
        "patients": patients,
        "modes": modes,
        "holdouts": holdouts,
        "steps": list(steps),
        "records": records,
        "summary": _summarise(records),
    }
    _atomic_write_json(out_dir / "phase4a_4a3_dev.json", payload)
    (out_dir / "PHASE4A_4A3_DEV_REPORT.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acdc-dir", type=Path, default=Path("data/acdc"))
    parser.add_argument("--patients", default=DEFAULT_PATIENTS)
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase4a_dev_4a3"))
    parser.add_argument("--modes", default=DEFAULT_MODES)
    parser.add_argument("--holdouts", default=DEFAULT_HOLDOUTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", default="30,30")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
