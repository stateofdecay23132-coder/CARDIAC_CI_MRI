"""Phase 4C.1 (R20). Honest 4D volumetry benchmark after independent audit 1383aca.

See docs/research/PHASE4C1_PROTOCOL_RU.md.
Fixes all 4 confirmed bugs from 4C:
  1. Clean phantom with hard GT identity self-check (abs EDV err < 0.05 mL, Dice > 0.999)
  2. Exact bilinear cell-Jacobian check (all 4 corners per 1x1 cell) + n_steps=8, gamma_h=2.0, sigma=5.0 mm
  3. Strict spatial_only protocol so 10/10 real ACDC patients have both ED and ES observed
  4. Class-permutation-invariant 2D Signed Distance Field (SDF) mask transport for all 6 methods

Run from repo root:
    PYTHONPATH=src:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
        python -u -m scripts.run_phase4c1_honest_volumetry \
        --acdc-dir data/acdc \
        --out-phantom docs/research/phase4c1_phantom.json \
        --out-acdc docs/research/phase4c1_acdc10.json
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
import scipy
import torch

from inr4d.data.acdc import load_acdc_patient
from inr4d.recon import spline_diffeo4d as sd
from inr4d.recon.metamorphosis4d import (
    synthesize_cubic_bspline_z,
    synthesize_linear_z,
)
from scripts.run_phase4c_spline4d import (
    ACDC_COHORT,
    FORBIDDEN_PATIENT,
    _dice_3d,
    _evaluate_label_volumetry,
    _heart_roi_from_gt,
    _load_acdc_gt_ed_es,
    _paired_bootstrap,
    _vol_ml,
    evaluate_image_metrics,
    require,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/research/PHASE4C1_PROTOCOL_RU.md"
PROTOCOL_SHA = "b9b6befd8c9365adfa193ad25a13c64733e501c24938b81a8e46e408746fdde5"

METHODS_4C1 = (
    "linear_sdf_z",
    "cubic_sdf_z",
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "svf_harmonic_cubic",
)

# Pre-registered Phase 4C.1 hyperparameters (zero GT tuning)
N_SVF_STEPS = 8
GAMMA_H = 2.0
RKHS_SIGMA_MM = 5.0
LAM_V = 0.02


def verify_protocol() -> None:
    raw = PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
    got = hashlib.sha256(raw).hexdigest()
    require(got == PROTOCOL_SHA, f"Protocol SHA mismatch: {got} != {PROTOCOL_SHA}")


def run_6_methods_spatial_only(
    vol_gt: np.ndarray,
    spacing: tuple[float, float, float],
    z_obs: list[int],
    *,
    svf_steps: tuple[int, ...] = (30, 30),
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, dict]]:
    """Run all 6 geometric methods strictly from observed slices z_obs (all z_hid masked with NaN)."""
    H, W, D, T = vol_gt.shape
    spacing_xy = (float(spacing[0]), float(spacing[1]))
    z_all_mm = np.arange(D, dtype=np.float64) * float(spacing[2])
    z_obs_mm = z_all_mm[z_obs]
    tau_all = np.arange(T, dtype=np.float64) / float(T)

    # Hard zero-leakage isolation: corrupt unseen slices with NaN before slicing z_obs
    vol_masked = np.full_like(vol_gt, np.nan, dtype=np.float32)
    for zi in z_obs:
        vol_masked[:, :, zi, :] = vol_gt[:, :, zi, :]
    vol_obs = vol_masked[:, :, z_obs, :].copy()
    require(np.isfinite(vol_obs).all(), "Observed slices contain nonfinite values")

    preds: dict[str, np.ndarray] = {}
    diags: dict[str, dict] = {}
    models: dict[str, dict] = {}

    t0 = time.perf_counter()
    preds["linear_sdf_z"] = synthesize_linear_z(vol_obs, z_obs_mm, z_all_mm)
    diags["linear_sdf_z"] = {
        "total_seconds": float(time.perf_counter() - t0),
        "synth_min_det_j": 1.0,
        "synth_folding_frac": 0.0,
        "synth_min_cell_det_j": 1.0,
        "synth_cell_folding_frac": 0.0,
    }

    t0 = time.perf_counter()
    preds["cubic_sdf_z"] = synthesize_cubic_bspline_z(vol_obs, z_obs_mm, z_all_mm)
    diags["cubic_sdf_z"] = {
        "total_seconds": float(time.perf_counter() - t0),
        "synth_min_det_j": 1.0,
        "synth_folding_frac": 0.0,
        "synth_min_cell_det_j": 1.0,
        "synth_cell_folding_frac": 0.0,
    }

    # Shared static SVF (K_h=0)
    m_stat = sd.fit_stack_spline_4d(
        vol_obs,
        z_obs_mm,
        spacing_xy,
        tau_obs=tau_all,
        n_harmonics=0,
        use_cubic_z=False,
        lam_v=LAM_V,
        gamma_h=GAMMA_H,
        rkhs_sigma_mm=RKHS_SIGMA_MM,
        scales=(2, 1),
        steps=svf_steps,
        n_steps=N_SVF_STEPS,
        device="cpu",
    )
    preds["svf_static"], diags["svf_static"] = sd.synthesize_stack_spline_4d(
        m_stat, vol_obs, z_all_mm, tau_query=tau_all
    )
    models["svf_static"] = m_stat

    m_stat_cub = dict(m_stat)
    m_stat_cub["tangents"] = sd.solve_natural_cubic_tangents(m_stat["v_stack"], z_obs_mm)
    m_stat_cub["use_cubic_z"] = True
    preds["svf_cubic_static"], diags["svf_cubic_static"] = sd.synthesize_stack_spline_4d(
        m_stat_cub, vol_obs, z_all_mm, tau_query=tau_all
    )
    models["svf_cubic_static"] = m_stat_cub

    # Shared harmonic SVF (K_h=2, gamma_h=2.0, sigma=5.0 mm, n_steps=8)
    m_harm = sd.fit_stack_spline_4d(
        vol_obs,
        z_obs_mm,
        spacing_xy,
        tau_obs=tau_all,
        n_harmonics=2,
        use_cubic_z=False,
        lam_v=LAM_V,
        gamma_h=GAMMA_H,
        rkhs_sigma_mm=RKHS_SIGMA_MM,
        scales=(2, 1),
        steps=svf_steps,
        n_steps=N_SVF_STEPS,
        device="cpu",
    )
    preds["svf_harmonic"], diags["svf_harmonic"] = sd.synthesize_stack_spline_4d(
        m_harm, vol_obs, z_all_mm, tau_query=tau_all
    )
    models["svf_harmonic"] = m_harm

    m_harm_cub = dict(m_harm)
    m_harm_cub["tangents"] = sd.solve_natural_cubic_tangents(m_harm["v_stack"], z_obs_mm)
    m_harm_cub["use_cubic_z"] = True
    preds["svf_harmonic_cubic"], diags["svf_harmonic_cubic"] = sd.synthesize_stack_spline_4d(
        m_harm_cub, vol_obs, z_all_mm, tau_query=tau_all
    )
    models["svf_harmonic_cubic"] = m_harm_cub

    return preds, diags, models


# ---------------------------------------------------------------------------
# Tier 1: Clean analytical 4D beating-ellipsoid phantom (0.0 mL GT self-check)
# ---------------------------------------------------------------------------
def build_clean_beating_ellipsoid_phantom() -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build analytical 4D phantom where background chest is strictly outside epicardium.

    Guarantees exact midpoint intensity 0.675 at rr == r_endo with zero GT thresholding bias.
    """
    H, W, D, T = 96, 96, 11, 16
    spacing = (1.5, 1.5, 10.0)
    yy, xx = np.meshgrid(
        (np.arange(H) - H / 2.0) * spacing[1],
        (np.arange(W) - W / 2.0) * spacing[0],
        indexing="ij",
    )
    z_mm = np.arange(D, dtype=np.float64) * spacing[2]
    tau = np.arange(T, dtype=np.float64) / float(T)

    z_c = 25.0
    L = 78.0
    vol = np.empty((H, W, D, T), dtype=np.float32)
    lv_gt = np.zeros((H, W, D, T), dtype=bool)

    for zi, zv in enumerate(z_mm):
        cy = 0.08 * (zv - z_c)
        cx = -0.06 * (zv - z_c)
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        dome = math.sqrt(max(1.0 - ((zv - z_c) / L) ** 2, 0.04))
        for ti, tv in enumerate(tau):
            r_endo = (20.5 + 5.5 * math.cos(2.0 * math.pi * tv)) * dome
            wall = (10.0 - 2.0 * math.cos(2.0 * math.pi * tv)) * (0.75 + 0.25 * dome)
            r_epi = r_endo + wall

            p_endo = 1.0 / (1.0 + np.exp((rr - r_endo) / 0.8))
            p_epi = 1.0 / (1.0 + np.exp((rr - r_epi) / 0.8))
            chest = 0.12 * np.exp(-0.5 * ((yy / 58.0) ** 2 + (xx / 52.0) ** 2)) * (1.0 - p_epi)
            img = chest + 0.35 * (p_epi - p_endo) + 1.0 * p_endo
            vol[:, :, zi, ti] = img.astype(np.float32)
            lv_gt[:, :, zi, ti] = rr < r_endo

    return vol, lv_gt, spacing


def run_tier1_clean_phantom() -> dict:
    vol, lv_gt, spacing = build_clean_beating_ellipsoid_phantom()
    H, W, D, T = vol.shape
    z_obs = list(range(0, D, 2))
    z_hid = [i for i in range(D) if i not in z_obs]
    t_all = list(range(T))
    roi = (16, 80, 16, 80)

    ed_idx, es_idx = 0, T // 2
    edv_gt = _vol_ml(lv_gt[:, :, :, ed_idx], spacing)
    esv_gt = _vol_ml(lv_gt[:, :, :, es_idx], spacing)
    ef_gt = 100.0 * (edv_gt - esv_gt) / edv_gt

    # Mandatory GT identity sanity check BEFORE running any solver
    thr = 0.675
    gt_ed_bin = vol[:, :, :, ed_idx] > thr
    gt_es_bin = vol[:, :, :, es_idx] > thr
    gt_self_edv_err = float(_vol_ml(gt_ed_bin, spacing) - edv_gt)
    gt_self_esv_err = float(_vol_ml(gt_es_bin, spacing) - esv_gt)
    gt_self_dice = 0.5 * (
        _dice_3d(gt_ed_bin, lv_gt[:, :, :, ed_idx]) + _dice_3d(gt_es_bin, lv_gt[:, :, :, es_idx])
    )
    require(abs(gt_self_edv_err) < 0.05, f"GT phantom EDV self-check failed: {gt_self_edv_err}")
    require(abs(gt_self_esv_err) < 0.05, f"GT phantom ESV self-check failed: {gt_self_esv_err}")
    require(gt_self_dice > 0.999, f"GT phantom Dice self-check failed: {gt_self_dice}")

    preds, diags, _ = run_6_methods_spatial_only(vol, spacing, z_obs, svf_steps=(30, 30))

    methods_out = {}
    for name in METHODS_4C1:
        pr = preds[name]
        img_m = evaluate_image_metrics(pr, vol, z_hid, t_all, roi)
        pr_ed = pr[:, :, :, ed_idx] > thr
        pr_es = pr[:, :, :, es_idx] > thr
        d_ed = _dice_3d(pr_ed[:, :, z_hid], lv_gt[:, :, z_hid, ed_idx])
        d_es = _dice_3d(pr_es[:, :, z_hid], lv_gt[:, :, z_hid, es_idx])
        edv_pr = _vol_ml(pr_ed, spacing)
        esv_pr = _vol_ml(pr_es, spacing)
        ef_pr = 100.0 * (edv_pr - esv_pr) / max(edv_pr, 1e-6)
        methods_out[name] = {
            **img_m,
            "hidden_lv_dice_3d": 0.5 * (d_ed + d_es),
            "signed_lv_edv_err_ml": float(edv_pr - edv_gt),
            "abs_lv_edv_err_ml": float(abs(edv_pr - edv_gt)),
            "signed_lv_esv_err_ml": float(esv_pr - esv_gt),
            "abs_lv_esv_err_ml": float(abs(esv_pr - esv_gt)),
            "signed_lv_ef_err_pp": float(ef_pr - ef_gt),
            "abs_lv_ef_err_pp": float(abs(ef_pr - ef_gt)),
            "diagnostics": diags[name],
        }

    hc = methods_out["svf_harmonic_cubic"]
    st = methods_out["svf_static"]
    edv_red = 1.0 - hc["abs_lv_edv_err_ml"] / max(st["abs_lv_edv_err_ml"], 1e-9)
    ef_red = 1.0 - hc["abs_lv_ef_err_pp"] / max(st["abs_lv_ef_err_pp"], 1e-9)
    passes_tier1 = bool(
        hc["diagnostics"]["synth_min_cell_det_j"] > 0.0
        and hc["diagnostics"]["synth_cell_folding_frac"] == 0.0
        and edv_red >= 0.50
        and ef_red >= 0.50
        and all(
            hc["psnr_full"] > methods_out[b]["psnr_full"]
            and hc["hidden_lv_dice_3d"] > methods_out[b]["hidden_lv_dice_3d"]
            for b in ("linear_sdf_z", "cubic_sdf_z", "svf_static")
        )
    )
    return {
        "protocol_sha256": PROTOCOL_SHA,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gt_self_check": {
            "edv_err_ml": gt_self_edv_err,
            "esv_err_ml": gt_self_esv_err,
            "dice": gt_self_dice,
        },
        "gt_lv_edv_ml": edv_gt,
        "gt_lv_esv_ml": esv_gt,
        "gt_lv_ef_pct": ef_gt,
        "methods": methods_out,
        "edv_err_reduction_vs_static": float(edv_red),
        "ef_err_reduction_vs_static": float(ef_red),
        "passes_tier1": passes_tier1,
    }


# ---------------------------------------------------------------------------
# Tier 2: 10 real ACDC patients, strict spatial_only + SDF mask transport
# ---------------------------------------------------------------------------
def run_tier2_acdc_honest(acdc_dir: Path) -> dict:
    for p in ACDC_COHORT:
        require(FORBIDDEN_PATIENT not in p.lower(), f"Forbidden patient {p}")

    records = []
    for pid in ACDC_COHORT:
        pdir = acdc_dir / pid
        vol4d = load_acdc_patient(str(pdir))
        ed_idx, es_idx, gt_ed, gt_es, group = _load_acdc_gt_ed_es(pdir, pid)
        vol = vol4d.data.astype(np.float32)
        spacing = tuple(float(s) for s in vol4d.spacing)
        spacing_xy = (spacing[0], spacing[1])
        H, W, D, T = vol.shape
        require(D >= 8, f"{pid} has too few slices: {D}")

        z_obs = sorted(set(range(0, D, 2)) | {D - 1})
        z_hid = [i for i in range(D) if i not in z_obs]
        t_all = list(range(T))
        z_all_mm = np.arange(D, dtype=np.float64) * spacing[2]
        z_obs_mm = z_all_mm[z_obs]
        tau_ed = float(ed_idx) / float(T)
        tau_es = float(es_idx) / float(T)
        roi = _heart_roi_from_gt(gt_ed, gt_es, H, W)

        # Verify SDF identity on observed slices BEFORE running any method
        sdf_ed_obs = sd.masks_to_sdf_2d_stack(gt_ed[:, :, z_obs], spacing_xy, n_classes=4)
        sdf_es_obs = sd.masks_to_sdf_2d_stack(gt_es[:, :, z_obs], spacing_xy, n_classes=4)
        require(np.array_equal(sd.sdf_to_masks_3d(sdf_ed_obs), gt_ed[:, :, z_obs]), "SDF ED identity failed")
        require(np.array_equal(sd.sdf_to_masks_3d(sdf_es_obs), gt_es[:, :, z_obs]), "SDF ES identity failed")

        preds, diags, models = run_6_methods_spatial_only(vol, spacing, z_obs, svf_steps=(30, 30))

        rec_methods = {}
        for name in METHODS_4C1:
            img_m = evaluate_image_metrics(preds[name], vol, z_hid, t_all, roi)
            if name == "linear_sdf_z":
                p_ed = sd.interpolate_sdf_masks_baseline(sdf_ed_obs, z_obs_mm, z_all_mm, "linear")
                p_es = sd.interpolate_sdf_masks_baseline(sdf_es_obs, z_obs_mm, z_all_mm, "linear")
            elif name == "cubic_sdf_z":
                p_ed = sd.interpolate_sdf_masks_baseline(sdf_ed_obs, z_obs_mm, z_all_mm, "cubic")
                p_es = sd.interpolate_sdf_masks_baseline(sdf_es_obs, z_obs_mm, z_all_mm, "cubic")
            else:
                p_ed = sd.transport_sdf_masks_3d(models[name], sdf_ed_obs, z_all_mm, tau_ed)
                p_es = sd.transport_sdf_masks_3d(models[name], sdf_es_obs, z_all_mm, tau_es)
            m_ed = sd.sdf_to_masks_3d(p_ed)
            m_es = sd.sdf_to_masks_3d(p_es)
            geom_m = _evaluate_label_volumetry(m_ed, m_es, gt_ed, gt_es, z_hid, spacing)
            rec_methods[name] = {
                "image": img_m,
                "geom": geom_m,
                "diagnostics": diags[name],
            }

        print(
            f"[4C.1 {pid} | {group}] "
            f"EDV(mL): linSDF={rec_methods['linear_sdf_z']['geom']['signed_lv_edv_err_ml']:+.1f} "
            f"cubSDF={rec_methods['cubic_sdf_z']['geom']['signed_lv_edv_err_ml']:+.1f} "
            f"svf0={rec_methods['svf_static']['geom']['signed_lv_edv_err_ml']:+.1f} "
            f"hc={rec_methods['svf_harmonic_cubic']['geom']['signed_lv_edv_err_ml']:+.1f} | "
            f"EF: svf0={rec_methods['svf_static']['geom']['abs_lv_ef_err_pp']:.2f} "
            f"hc={rec_methods['svf_harmonic_cubic']['geom']['abs_lv_ef_err_pp']:.2f} | "
            f"minCellJ(hc)={rec_methods['svf_harmonic_cubic']['diagnostics']['synth_min_cell_det_j']:+.3f}"
        )
        records.append(
            {
                "patient": pid,
                "group": group,
                "shape": [H, W, D, T],
                "spacing_mm": list(spacing),
                "z_obs": z_obs,
                "z_hid": z_hid,
                "ed_idx": ed_idx,
                "es_idx": es_idx,
                "roi": list(roi),
                "methods": rec_methods,
            }
        )

    summary = {}
    for name in METHODS_4C1:
        img_keys = ("psnr_full", "psnr_roi", "ssim_roi", "hfen_roi")
        g_keys = (
            "hidden_mean_dice_3d",
            "hidden_myo_dice_3d",
            "hidden_lv_dice_3d",
            "signed_lv_edv_err_ml",
            "abs_lv_edv_err_ml",
            "abs_lv_esv_err_ml",
            "signed_lv_ef_err_pp",
            "abs_lv_ef_err_pp",
        )
        summary[name] = {
            "image": {k: float(np.mean([r["methods"][name]["image"][k] for r in records])) for k in img_keys},
            "geom": {k: float(np.mean([r["methods"][name]["geom"][k] for r in records])) for k in g_keys},
            "mean_total_seconds": float(np.mean([r["methods"][name]["diagnostics"]["total_seconds"] for r in records])),
            "min_det_j": float(min(r["methods"][name]["diagnostics"]["synth_min_det_j"] for r in records)),
            "max_folding_frac": float(max(r["methods"][name]["diagnostics"]["synth_folding_frac"] for r in records)),
            "min_cell_det_j": float(min(r["methods"][name]["diagnostics"]["synth_min_cell_det_j"] for r in records)),
            "max_cell_folding_frac": float(
                max(r["methods"][name]["diagnostics"]["synth_cell_folding_frac"] for r in records)
            ),
        }

    paired = {}
    for comp in ("svf_static", "svf_harmonic", "svf_cubic_static", "linear_sdf_z", "cubic_sdf_z"):
        p_entry = {}
        for k in ("psnr_full", "psnr_roi", "ssim_roi", "hfen_roi"):
            deltas = np.array(
                [r["methods"]["svf_harmonic_cubic"]["image"][k] - r["methods"][comp]["image"][k] for r in records]
            )
            p_entry[k] = _paired_bootstrap(deltas)
        for k in ("hidden_mean_dice_3d", "hidden_myo_dice_3d", "abs_lv_edv_err_ml", "abs_lv_esv_err_ml", "abs_lv_ef_err_pp"):
            deltas = np.array(
                [r["methods"]["svf_harmonic_cubic"]["geom"][k] - r["methods"][comp]["geom"][k] for r in records]
            )
            p_entry[k] = _paired_bootstrap(deltas)
        paired[f"svf_harmonic_cubic_minus_{comp}"] = p_entry

    hc = summary["svf_harmonic_cubic"]
    st = summary["svf_static"]
    p_st = paired["svf_harmonic_cubic_minus_svf_static"]
    passes_tier2 = bool(
        hc["min_cell_det_j"] > 0.0
        and hc["max_cell_folding_frac"] == 0.0
        and p_st["abs_lv_edv_err_ml"]["wins_neg"] >= 8
        and p_st["abs_lv_edv_err_ml"]["ci95"][1] < 0.0
        and hc["geom"]["abs_lv_edv_err_ml"] < summary["linear_sdf_z"]["geom"]["abs_lv_edv_err_ml"]
        and hc["geom"]["abs_lv_edv_err_ml"] < summary["cubic_sdf_z"]["geom"]["abs_lv_edv_err_ml"]
        and hc["geom"]["hidden_myo_dice_3d"] > summary["linear_sdf_z"]["geom"]["hidden_myo_dice_3d"]
        and hc["geom"]["hidden_myo_dice_3d"] > summary["cubic_sdf_z"]["geom"]["hidden_myo_dice_3d"]
        and hc["geom"]["abs_lv_ef_err_pp"] < st["geom"]["abs_lv_ef_err_pp"]
        and p_st["abs_lv_ef_err_pp"]["wins_neg"] >= 7
        and (hc["image"]["psnr_roi"] - st["image"]["psnr_roi"]) >= -0.05
    )

    return {
        "protocol_sha256": PROTOCOL_SHA,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cohort": list(ACDC_COHORT),
        "records": records,
        "summary": summary,
        "paired": paired,
        "passes_tier2": passes_tier2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acdc-dir", type=Path, default=ROOT / "data/acdc")
    parser.add_argument("--out-phantom", type=Path, required=True)
    parser.add_argument("--out-acdc", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    verify_protocol()

    print("=== Tier 1 (4C.1): Clean 4D Beating-Ellipsoid Phantom ===")
    t1 = run_tier1_clean_phantom()
    args.out_phantom.write_text(json.dumps(t1, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Tier 1 done | passes_tier1={t1['passes_tier1']} | "
        f"GT self EDV err={t1['gt_self_check']['edv_err_ml']:+.4f} mL | "
        f"EDV red={t1['edv_err_reduction_vs_static']*100:.1f}% | "
        f"EF red={t1['ef_err_reduction_vs_static']*100:.1f}%"
    )

    print("=== Tier 2 (4C.1): 10 Real ACDC Patients (spatial_only + SDF + cell-Jacobian) ===")
    t2 = run_tier2_acdc_honest(args.acdc_dir)
    args.out_acdc.write_text(json.dumps(t2, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Tier 2 done | passes_tier2={t2['passes_tier2']}")


if __name__ == "__main__":
    main()
