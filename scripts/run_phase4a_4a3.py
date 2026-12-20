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
import gc
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity as ssim_fn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from inr4d.clinical.biomarkers import compute_cycle_volumes
from inr4d.clinical.cine_qc import STRUCTURES, lv_error_components, profile_qc, slice_counts
from inr4d.data import sampling as S
from inr4d.data.acdc import Volume4D, load_acdc_patient
from inr4d.data.mnms import (
    find_mnms_cases,
    load_mnms_case,
    select_stratified_cases,
)
from inr4d.evaluation.geometry import compare as geom_compare, dice as mask_dice
from inr4d.models.nnunet2d import (
    ensure_nnunet_acdc_2d_checkpoint,
    load_nnunet_acdc_2d,
    predict_volume_4d_nnunet,
)
from inr4d.recon.harmonic_grid import harmonic_sense_at_phases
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


def _current_git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if res.returncode != 0:
        return "unknown"
    sha = res.stdout.strip()
    return sha if re.fullmatch(r"[0-9a-fA-F]{40}", sha) else "unknown"


SOURCE_SHA_FILES = (
    "src/inr4d/clinical/biomarkers.py",
    "src/inr4d/clinical/cine_qc.py",
    "src/inr4d/models/nnunet2d.py",
    "src/inr4d/data/mnms.py",
    "src/inr4d/evaluation/geometry.py",
    "src/inr4d/recon/stein_gd.py",
    "src/inr4d/recon/metamorphosis4d.py",
    "src/inr4d/recon/cell_geometry.py",
    "src/inr4d/recon/phase4a_temporal.py",
    "src/inr4d/recon/harmonic_sense.py",
    "src/inr4d/recon/harmonic_grid.py",
    "src/inr4d/recon/multicoil.py",
    "src/inr4d/recon/vamp.py",
    "scripts/run_phase4a_4a3.py",
)


def compute_source_sha256() -> str:
    digest = hashlib.sha256()
    for rel_path in SOURCE_SHA_FILES:
        path = ROOT / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Missing provenance source file: {path}")
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _cohort_sha256(signature) -> str:
    rows = [[str(x) for x in row] for row in signature]
    text = json.dumps(rows, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _acdc_patient_number(patient: str) -> int | None:
    match = re.fullmatch(r"patient(\d+)", str(patient).strip().lower())
    return int(match.group(1)) if match is not None else None


def _guard_acdc_train_overlap(patients: list[str], allow_overlap: bool) -> None:
    if allow_overlap:
        return
    overlap = [
        p for p in patients
        if (num := _acdc_patient_number(p)) is not None and num <= 100
    ]
    if overlap:
        raise ValueError(
            "ACDC patients <= 100 overlap with nnU-Net Task027_ACDC training "
            "folds; use independent ACDC testing cohort (patient101..150), "
            "M&Ms (--dataset mnms), or pass --allow-acdc-train-overlap for "
            "dev smoke checks"
        )


def _discover_acdc_all_test(acdc_dir: Path) -> list[str]:
    found = []
    for i in range(101, 151):
        name = f"patient{i:03d}"
        if (acdc_dir / name).exists():
            found.append(name)
    if not found:
        raise FileNotFoundError(
            "No independent test ACDC patient directories patient101..patient150 "
            f"found under {acdc_dir}"
        )
    return validate_patients(found)


def _atomic_npz(target: Path, **arrays):
    target.parent.mkdir(exist_ok=True)
    # Hash the compressed payload in memory so Drive need not re-read it.
    with io.BytesIO() as f:
        np.savez_compressed(f, **arrays)
        payload = f.getvalue()
    target.with_suffix(".part").write_bytes(payload)
    os.replace(target.with_suffix(".part"), target)
    return hashlib.sha256(payload).hexdigest()


def _saved_outputs_match(out_dir, patient, records):
    if len(records) != 1 or records[0].get("patient") != patient or not records[0].get("methods"):
        return False
    hashes = records[0].get("artifact_sha256", {})
    for folder in ("masks", "profiles"):
        path = out_dir / folder / (patient + ".npz")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(folder):
            return False
    return True


def _atomic_write_json(path: Path, payload: dict) -> None:
    def portable(v):
        # Surface distances can be undefined. JSON null survives a resume.
        if isinstance(v, float) and math.isnan(v):
            return None
        if isinstance(v, dict):
            return {key: portable(value) for key, value in v.items()}
        if isinstance(v, (list, tuple)):
            return [portable(value) for value in v]
        return v

    text = json.dumps(portable(payload), indent=2, allow_nan=False)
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


def _eval_roi(
    gt_vol: np.ndarray,
    gt_ed: np.ndarray | None = None,
    gt_es: np.ndarray | None = None,
    pad: int = 8,
) -> tuple[int, int, int, int]:
    """Metric-time heart ROI; never passed to synthesis or reconstruction.

    Uses expert ED/ES GT label bbox if present, otherwise the dynamic cardiac
    bbox computed from the evaluation volume at metric time.
    """
    H, W = gt_vol.shape[0], gt_vol.shape[1]
    masks = []
    if gt_ed is not None:
        masks.append(np.asarray(gt_ed) > 0)
    if gt_es is not None:
        masks.append(np.asarray(gt_es) > 0)
    if masks:
        union = np.any(np.stack(masks, axis=0), axis=0)
        proj = union.any(axis=2) if union.ndim == 3 else union
        ys, xs = np.nonzero(proj)
        if ys.size and xs.size:
            return (
                max(0, int(ys.min()) - int(pad)),
                min(H, int(ys.max()) + 1 + int(pad)),
                max(0, int(xs.min()) - int(pad)),
                min(W, int(xs.max()) + 1 + int(pad)),
            )
    # Metric-time fallback: 2D dynamic heart activity from temporal std summed
    # over slices. Never pass the [H, W, D] spatial stack to the ROI finder.
    dyn = np.std(np.abs(gt_vol), axis=3).sum(axis=2)
    proxy = np.stack([np.zeros_like(dyn), dyn], axis=-1)
    r0, r1, c0, c1, _, _ = find_dynamic_heart_roi(proxy)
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
        dr = max(float(np.max(b) - np.min(b)), 1.0)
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
        "log_det_j_mean_abs": float(s["mean_log_det_j_mean_abs"]),
        "log_det_j_std": float(s["mean_log_det_j_std"]),
        "log_det_j_p99_abs": float(s["max_log_det_j_p99_abs"]),
        "max_det_j": float(s["max_det_j"]),
        "extreme_deform_frac": float(s["mean_extreme_deform_frac"]),
        "inv_cons_mean_mm": float(s["mean_inv_cons_mean_mm"]),
        "inv_cons_max_mm": float(s["max_inv_cons_max_mm"]),
        "pair_diagnostics": res["pair_diagnostics"],
        **({"query_geometry": res["query_geometry"], "query_diagnostics": res["query_diagnostics"]}
           if res.get("query_geometry") else {}),
    }


BASE_METHODS_MAGNITUDE = (
    "linear_z",
    "cubic_bspline_z",
    "gauge_svf_4d",
    "gauge_metamorphosis_4d",
)
BASE_METHODS_MULTICOIL = (
    "linear_z",
    "cubic_bspline_z",
    "linear_z_mag",
    "cubic_bspline_z_mag",
    "gauge_linear_z",
    "gauge_cubic_z",
    "svf_magnitude",
    "metamorphosis_magnitude",
    "gauge_svf_4d",
    "gauge_metamorphosis_4d",
)


def _method_specs(
    complex_mode: bool, include_aligned: bool = False
) -> tuple[tuple[str, str, bool], ...]:
    base = BASE_METHODS_MULTICOIL if complex_mode else BASE_METHODS_MAGNITUDE
    specs = [(m, m, False) for m in base]
    if include_aligned:
        specs += [(f"{m}_aligned", m, True) for m in base]
    return tuple(specs)


SPATIAL_METHODS = _method_specs(True, False)
JOINT_METHODS = SPATIAL_METHODS


def _assemble_full_volume(
    obs_slices: np.ndarray,
    z_obs_idx: np.ndarray,
    hid_slices: np.ndarray,
    z_hid_idx: np.ndarray,
    D: int,
) -> np.ndarray:
    """Assemble a real float32 [H, W, D, T] volume from observed and hidden z slices."""
    obs = np.asarray(obs_slices, dtype=np.float32)
    hid = np.asarray(hid_slices, dtype=np.float32)
    z_obs = np.asarray(z_obs_idx, dtype=int).reshape(-1)
    z_hid = np.asarray(z_hid_idx, dtype=int).reshape(-1)
    H, W, _, T = obs.shape
    if obs.shape[2] != z_obs.size or hid.shape[2] != z_hid.size:
        raise ValueError("Slice count mismatch while assembling full 4D volume")
    if (
        np.unique(z_obs).size != z_obs.size
        or np.unique(z_hid).size != z_hid.size
        or np.intersect1d(z_obs, z_hid).size != 0
        or z_obs.size + z_hid.size != int(D)
        or np.any(z_obs < 0)
        or np.any(z_obs >= int(D))
        or np.any(z_hid < 0)
        or np.any(z_hid >= int(D))
    ):
        raise ValueError(
            "Incomplete or overlapping slice partition in _assemble_full_volume"
        )
    out = np.zeros((H, W, int(D), T), dtype=np.float32)
    filled = np.zeros(int(D), dtype=bool)
    for pos, d in enumerate(z_obs):
        out[:, :, int(d), :] = obs[:, :, pos, :]
        filled[int(d)] = True
    for pos, d in enumerate(z_hid):
        out[:, :, int(d), :] = hid[:, :, pos, :]
        filled[int(d)] = True
    if not filled.all():
        raise ValueError(
            "Incomplete or overlapping slice partition in _assemble_full_volume"
        )
    return out


def _geometry_scores(
    pred_4d: np.ndarray,
    gt_ed: np.ndarray,
    gt_es: np.ndarray,
    ed_idx: int,
    es_idx: int,
    spacing,
    slice_idx: np.ndarray | None = None,
) -> dict:
    """Exact 3D Dice/HD95 for RV/MYO/LV averaged over expert ED and ES frames."""
    sp = tuple(float(s) for s in spacing)
    if (pred_4d.ndim != 4 or pred_4d.shape[:3] != gt_ed.shape or gt_ed.shape != gt_es.shape
            or len(sp) != 3 or not all(math.isfinite(s) and s > 0 for s in sp)):
        raise ValueError("Expected matching 3D clinical grids and positive physical spacing")
    if (ed_idx == es_idx or any(not isinstance(t, (int, np.integer)) or not 0 <= t < pred_4d.shape[3]
                                for t in (ed_idx, es_idx))):
        raise ValueError("Expected distinct, in-range ED and ES indices")
    sl = None
    spacing_eval = sp
    irregular = False
    if slice_idx is not None:
        sl = np.asarray(slice_idx)
        if (sl.ndim != 1 or not np.issubdtype(sl.dtype, np.integer)
                or np.any(sl < 0) or np.any(sl >= pred_4d.shape[2])):
            raise ValueError("Expected in-range integer slice indices")
        sl = sl.astype(int)
        if np.any(np.diff(sl) <= 0):
            raise ValueError("Hidden slices must be strictly increasing")
        if sl.size == 0:
            raise ValueError("slice_idx must be non-empty when provided")
        if sl.size >= 2:
            diffs = np.diff(sl)
            if np.all(diffs == diffs[0]) and int(diffs[0]) != 0:
                spacing_eval = (sp[0], sp[1], sp[2] * float(diffs[0]))
            else:
                irregular = True
        else:
            irregular = True

    def _compare_frame(p_mask: np.ndarray, g_mask: np.ndarray) -> dict:
        if not irregular:
            cmp = geom_compare(p_mask, g_mask, spacing_eval)
            return {"dice": float(cmp["dice"]), "hd95": float(cmp["hd95"])}
        # Same sampled-stack boundary convention as geometry.compare.
        # Preserve original physical z coordinates even for gaps 1,2,1,2,...
        def surface(mask):
            boundary = mask & ~ndimage.binary_erosion(mask, border_value=0)
            points = np.argwhere(boundary)
            points[:, 2] = sl[points[:, 2]]
            return points * np.asarray(sp)

        hd95 = float("nan")
        if p_mask.any() and g_mask.any():
            x, y = surface(p_mask), surface(g_mask)
            distances = np.concatenate([cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]])
            hd95 = float(np.percentile(distances, 95))
        return {"dice": mask_dice(p_mask, g_mask), "hd95": hd95}

    scores: dict[str, dict] = {}
    missing_seg_count = 0
    extra_seg_count = 0
    gt_nonempty_count = 0
    for name, code in (("rv", 1), ("myo", 2), ("lv", 3)):
        dices, hd95s = [], []
        gt_nonempty_any = False
        undefined_distance = False
        for fr, gt3 in ((int(ed_idx), gt_ed), (int(es_idx), gt_es)):
            if sl is None:
                p_mask = np.asarray(pred_4d[..., fr] == code, dtype=bool)
                g_mask = np.asarray(gt3 == code, dtype=bool)
            else:
                p_mask = np.asarray(pred_4d[:, :, sl, fr] == code, dtype=bool)
                g_mask = np.asarray(gt3[:, :, sl] == code, dtype=bool)
            g_nonempty = bool(g_mask.any())
            p_nonempty = bool(p_mask.any())
            gt_nonempty_any = gt_nonempty_any or g_nonempty
            if g_nonempty:
                gt_nonempty_count += 1
            if g_nonempty != p_nonempty:
                # A surface has no distance to the empty set. Never report
                # the other frame alone as a complete ED/ES distance.
                missing_seg_count += int(g_nonempty)
                extra_seg_count += int(p_nonempty)
                undefined_distance = True
                dices.append(0.0)
                hd95s.append(float("nan"))
                continue
            cmp = _compare_frame(p_mask, g_mask)
            dices.append(float(cmp["dice"]))
            hval = float(cmp["hd95"])
            if g_nonempty and not np.isfinite(hval):
                undefined_distance = True
            hd95s.append(hval)
        if undefined_distance:
            hd95 = float("nan")
        else:
            valid_h = [h for h in hd95s if np.isfinite(h)]
            hd95 = float(np.mean(valid_h)) if valid_h else float("nan")
        scores[name] = {
            "dice": float(np.mean(dices)) if dices else float("nan"),
            "hd95": hd95,
            "gt_nonempty": bool(gt_nonempty_any),
            "undefined_distance": bool(undefined_distance),
        }
    scores["missing_seg_count"] = int(missing_seg_count)
    scores["extra_seg_count"] = int(extra_seg_count)
    scores["gt_nonempty_count"] = int(gt_nonempty_count)
    scores["missing_seg_frac"] = missing_seg_count / gt_nonempty_count if gt_nonempty_count else float("nan")
    scores["hd95_all_detected"] = bool(gt_nonempty_count and not any(
        scores[k]["undefined_distance"] for k in ("rv", "myo", "lv")))
    return scores


def _clinical_eval_from_pred(
    pred_4d: np.ndarray, ctx: dict, z_hid_idx: np.ndarray, *, profile_key: str | None = None,
) -> dict:
    """Clinical biomarker and 3D geometry metrics against expert radiologist GT."""
    spacing = ctx["spacing"]
    counts = slice_counts(pred_4d)
    qc = profile_qc(counts, spacing, z_hid_idx if len(z_hid_idx) < len(counts) else ())
    if profile_key is not None:
        ctx["profile_cache"][profile_key] = counts
    info = ctx["info"]
    ed_idx = int(ctx["ed_idx"])
    es_idx = int(ctx["es_idx"])
    gt_ed = ctx["gt_ed"]
    gt_es = ctx["gt_es"]
    bm_auto = compute_cycle_volumes(pred_4d, spacing, info=info)
    bm_ora = compute_cycle_volumes(
        pred_4d, spacing, info=info, ed_idx=ed_idx, es_idx=es_idx
    )
    full = _geometry_scores(pred_4d, gt_ed, gt_es, ed_idx, es_idx, spacing)
    hidden = _geometry_scores(
        pred_4d, gt_ed, gt_es, ed_idx, es_idx, spacing,
        slice_idx=np.asarray(z_hid_idx, dtype=int),
    )

    def _mean_hd95(block: dict) -> float:
        if not block["hd95_all_detected"]:
            return float("nan")
        valid = []
        for k in ("rv", "myo", "lv"):
            hval = float(block[k]["hd95"])
            if not np.isfinite(hval) and bool(block[k].get("gt_nonempty", True)):
                return float("nan")
            if np.isfinite(hval):
                valid.append(hval)
        return float(np.mean(valid)) if valid else float("nan")

    gt_lv_ef = float(ctx["gt_lv_ef"])
    gt_rv_ef = float(ctx["gt_rv_ef"])
    lv_ef_auto = float(bm_auto["lv_ef_pct"])
    lv_ef_ora = float(bm_ora["lv_ef_pct"])
    rv_ef_auto = float(bm_auto["rv_ef_pct"])
    rv_ef_ora = float(bm_ora["rv_ef_pct"])
    full_dices = [full[k]["dice"] for k in ("rv", "myo", "lv")]
    hidden_dices = [hidden[k]["dice"] for k in ("rv", "myo", "lv")]
    return {
        "prediction_qc": qc,
        "lv_error_components": lv_error_components(
            counts[:, [ed_idx, es_idx], 2],
            np.stack([np.count_nonzero(g == 3, axis=(0, 1)) for g in (gt_ed, gt_es)], axis=1),
            z_hid_idx, float(np.prod(spacing)) / 1000, lv_ef_auto,
        ),
        "gt_lv_ef": gt_lv_ef,
        "gt_rv_ef": gt_rv_ef,
        "gt_lv_edv": float(ctx["gt_lv_edv"]),
        "gt_lv_esv": float(ctx["gt_lv_esv"]),
        "gt_rv_edv": float(ctx["gt_rv_edv"]),
        "gt_rv_esv": float(ctx["gt_rv_esv"]),
        "gt_myo_mass_ed_g": float(ctx["gt_myo_mass_ed_g"]),
        "rv_dice_3d": float(full["rv"]["dice"]),
        "myo_dice_3d": float(full["myo"]["dice"]),
        "lv_dice_3d": float(full["lv"]["dice"]),
        "mean_dice_3d": float(np.mean(full_dices)),
        "rv_hd95_mm": float(full["rv"]["hd95"]),
        "myo_hd95_mm": float(full["myo"]["hd95"]),
        "lv_hd95_mm": float(full["lv"]["hd95"]),
        "mean_hd95_mm": _mean_hd95(full),
        "missing_seg_count": int(full["missing_seg_count"]),
        "extra_seg_count": int(full["extra_seg_count"]),
        "gt_nonempty_count": int(full["gt_nonempty_count"]),
        "missing_seg_frac": float(full["missing_seg_frac"]),
        "hd95_all_detected": bool(full["hd95_all_detected"]),
        "hidden_rv_dice_3d": float(hidden["rv"]["dice"]),
        "hidden_myo_dice_3d": float(hidden["myo"]["dice"]),
        "hidden_lv_dice_3d": float(hidden["lv"]["dice"]),
        "hidden_mean_dice_3d": float(np.mean(hidden_dices)),
        "hidden_mean_hd95_mm": _mean_hd95(hidden),
        "hidden_missing_seg_count": int(hidden["missing_seg_count"]),
        "hidden_extra_seg_count": int(hidden["extra_seg_count"]),
        "hidden_gt_nonempty_count": int(hidden["gt_nonempty_count"]),
        "hidden_missing_seg_frac": float(hidden["missing_seg_frac"]),
        "hidden_hd95_all_detected": bool(hidden["hd95_all_detected"]),
        "ed_gt": ed_idx, "es_gt": es_idx,
        "ed_auto": int(bm_auto["ed_frame"]), "es_auto": int(bm_auto["es_frame"]),
        **{f"signed_{ch}_ef_err_{label}_pp": float(bm[ch + "_ef_pct"] - ctx["gt_" + ch + "_ef"])
           for ch in ("lv", "rv") for label, bm in (("auto", bm_auto), ("oracle", bm_ora))},
        **{f"signed_{key}_err_ml": float(bm_auto[key + "_ml"] - ctx["gt_" + key])
           for key in ("lv_edv", "lv_esv", "rv_edv", "rv_esv")},
        "signed_myo_mass_ed_err_g": float(bm_auto["myo_mass_ed_g"] - ctx["gt_myo_mass_ed_g"]),
        "abs_lv_ef_err_auto_pp": float(abs(lv_ef_auto - gt_lv_ef)),
        "abs_lv_ef_err_oracle_pp": float(abs(lv_ef_ora - gt_lv_ef)),
        "abs_rv_ef_err_auto_pp": float(abs(rv_ef_auto - gt_rv_ef)),
        "abs_rv_ef_err_oracle_pp": float(abs(rv_ef_ora - gt_rv_ef)),
        "abs_lv_edv_err_ml": float(
            abs(float(bm_auto["lv_edv_ml"]) - float(ctx["gt_lv_edv"]))
        ),
        "abs_lv_esv_err_ml": float(
            abs(float(bm_auto["lv_esv_ml"]) - float(ctx["gt_lv_esv"]))
        ),
        "abs_rv_edv_err_ml": float(
            abs(float(bm_auto["rv_edv_ml"]) - float(ctx["gt_rv_edv"]))
        ),
        "abs_rv_esv_err_ml": float(
            abs(float(bm_auto["rv_esv_ml"]) - float(ctx["gt_rv_esv"]))
        ),
        "abs_myo_mass_ed_err_g": float(
            abs(float(bm_auto["myo_mass_ed_g"]) - float(ctx["gt_myo_mass_ed_g"]))
        ),
        "myo_mass_cv_pct": float(bm_auto["myo_mass_cv_pct"]),
    }


def _segmentation_context(ctx, observed):
    """Freeze one intensity scale per input stack before synthesizing z or t."""
    if ctx is None or ctx.get("seg_normalization", "volume") == "volume":
        return ctx
    anchor = np.abs(observed) if np.iscomplexobj(observed) else np.asarray(observed)
    stats = (float(anchor.mean(dtype=np.float64)), max(float(anchor.std(dtype=np.float64)), 1e-8))
    return dict(ctx, normalization_stats=stats)


def _clinical_eval_volume(
    vol_full_hat: np.ndarray,
    z_obs_idx: np.ndarray,
    z_hid_idx: np.ndarray,
    ctx: dict,
) -> dict:
    """Run frozen nnU-Net 2D 4D inference and clinical 3D evaluation."""
    arr = np.asarray(vol_full_hat, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise FloatingPointError("Nonfinite reconstructed 4D volume for clinical evaluation")
    seg = predict_volume_4d_nnunet(
        ctx["model"], arr, ctx["spacing"], device=ctx["device"],
        normalization_stats=ctx.get("normalization_stats"),
    )
    if "mask_cache" in ctx:
        ctx["mask_cache"][ctx["mask_key"]] = seg["pred"][..., [ctx["ed_idx"], ctx["es_idx"]]].astype(np.uint8)
    metrics = _clinical_eval_from_pred(
        seg["pred"], ctx, z_hid_idx,
        profile_key=ctx["mask_key"] if "mask_cache" in ctx else None,
    )
    if "normalization_stats" in ctx:
        metrics["observed_zscore"] = list(ctx["normalization_stats"])
    return metrics


def _make_clinical_ctx(
    model,
    device,
    spacing,
    info: dict,
    gt_ed: np.ndarray,
    gt_es: np.ndarray,
    ed_idx: int,
    es_idx: int,
    raw_vol4d: np.ndarray | None = None,
    z_hid_idx: np.ndarray | None = None,
) -> dict:
    """Build patient clinical context including expert GT biomarkers and ceiling."""
    stack_gt = np.stack([np.asarray(gt_ed), np.asarray(gt_es)], axis=-1)
    gt_bm = compute_cycle_volumes(
        stack_gt, spacing, info=info, ed_idx=0, es_idx=1
    )
    ctx = {
        "model": model,
        "profile_cache": {},
        "device": device,
        "spacing": tuple(float(s) for s in spacing),
        "info": info or {},
        "gt_ed": np.asarray(gt_ed, dtype=np.int16),
        "gt_es": np.asarray(gt_es, dtype=np.int16),
        "ed_idx": int(ed_idx),
        "es_idx": int(es_idx),
        "gt_lv_ef": float(gt_bm["lv_ef_pct"]),
        "gt_rv_ef": float(gt_bm["rv_ef_pct"]),
        "gt_lv_edv": float(gt_bm["lv_edv_ml"]),
        "gt_lv_esv": float(gt_bm["lv_esv_ml"]),
        "gt_rv_edv": float(gt_bm["rv_edv_ml"]),
        "gt_rv_esv": float(gt_bm["rv_esv_ml"]),
        "gt_myo_mass_ed_g": float(gt_bm["myo_mass_ed_g"]),
    }
    if raw_vol4d is not None:
        raw = np.asarray(raw_vol4d, dtype=np.float32)
        if z_hid_idx is None:
            try:
                _, z_hid_idx = _spatial_split(raw.shape[2])
            except ValueError:
                z_hid_idx = np.arange(raw.shape[2])
        seg = predict_volume_4d_nnunet(
            model, raw, ctx["spacing"], device=device
        )
        ctx["control_pred"] = seg["pred"]
        ctx["full_1x_gt_img"] = _clinical_eval_from_pred(
            seg["pred"], ctx, np.asarray(z_hid_idx, dtype=int), profile_key="control"
        )
    return ctx


def _load_acdc_clinical_gt(
    patient_dir: Path, patient_name: str
) -> tuple[np.ndarray, np.ndarray, int, int, dict]:
    """Read ACDC Info.cfg and expert radiologist 3D ED/ES GT labels."""
    info = S.read_info(str(patient_dir))
    if "ED" not in info or "ES" not in info:
        raise ValueError(f"Missing ED/ES fields in Info.cfg for {patient_name}")
    ed_1based = int(info["ED"])
    es_1based = int(info["ES"])
    ed_idx = ed_1based - 1
    es_idx = es_1based - 1

    def _load_frame(frame_1based: int) -> np.ndarray:
        for ext in (".nii.gz", ".nii"):
            path = patient_dir / f"{patient_name}_frame{frame_1based:02d}_gt{ext}"
            if path.exists():
                return np.asarray(nib.load(str(path)).dataobj).astype(np.int16)
        raise FileNotFoundError(
            f"Missing expert GT frame {frame_1based:02d} for {patient_name}"
        )

    lab_ed = _load_frame(ed_1based)
    lab_es = _load_frame(es_1based)
    return lab_ed, lab_es, ed_idx, es_idx, info


def _bootstrap_ci(deltas: list[float], seed: int = 0, n_boot: int = 1000):
    if len(deltas) < 5:
        return None
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


IMAGE_PAIR_METRICS = ("psnr_full", "psnr_roi", "ssim_roi", "hfen_roi")
CLINICAL_PAIR_METRICS = (
    "mean_dice_3d",
    "hidden_mean_dice_3d",
    "myo_dice_3d",
    "hidden_myo_dice_3d",
    "lv_dice_3d",
    "hidden_lv_dice_3d",
    "mean_hd95_mm",
    "hidden_mean_hd95_mm",
    "abs_lv_ef_err_auto_pp",
    "abs_lv_ef_err_oracle_pp",
    "abs_rv_ef_err_auto_pp",
    "abs_rv_ef_err_oracle_pp",
    "abs_lv_edv_err_ml",
    "abs_lv_esv_err_ml",
    "abs_myo_mass_ed_err_g",
    "missing_seg_frac",
    "hidden_missing_seg_frac",
    "extra_seg_count",
    "hidden_extra_seg_count",
)
ALL_PAIR_METRICS = IMAGE_PAIR_METRICS + CLINICAL_PAIR_METRICS

LOWER_IS_BETTER_METRICS = frozenset({
    "hfen_full",
    "hfen_roi",
    "rv_hd95_mm",
    "myo_hd95_mm",
    "lv_hd95_mm",
    "mean_hd95_mm",
    "hidden_mean_hd95_mm",
    "abs_lv_ef_err_auto_pp",
    "abs_lv_ef_err_oracle_pp",
    "abs_rv_ef_err_auto_pp",
    "abs_rv_ef_err_oracle_pp",
    "abs_lv_edv_err_ml",
    "abs_lv_esv_err_ml",
    "abs_rv_edv_err_ml",
    "abs_rv_esv_err_ml",
    "abs_myo_mass_ed_err_g",
    "myo_mass_cv_pct",
    "missing_seg_frac",
    "hidden_missing_seg_frac",
    "extra_seg_count",
    "hidden_extra_seg_count",
})


def _paired_stats(
    first_vals, second_vals, *, lower_is_better: bool = False
) -> dict:
    a = np.asarray(first_vals, dtype=np.float64).reshape(-1)
    b = np.asarray(second_vals, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError("Paired metric arrays must have equal length")
    finite = np.isfinite(a) & np.isfinite(b)
    valid = a[finite] - b[finite]
    if lower_is_better:
        wins = int(np.sum(valid < -1e-12))
    else:
        wins = int(np.sum(valid > 1e-12))
    ties = int(np.sum(np.abs(valid) <= 1e-12))
    return {
        "n": int(a.size),
        "n_valid": int(valid.size),
        "n_missing": int(a.size - valid.size),
        "mean_delta": float(np.mean(valid)) if valid.size else float("nan"),
        "median_delta": (
            float(np.median(valid)) if valid.size else float("nan")
        ),
        "wins": wins,
        "ties": ties,
        "direction": (
            "lower_is_better" if lower_is_better else "higher_is_better"
        ),
        "ci95": _bootstrap_ci(valid.tolist(), seed=0),
    }


def _paired_comparisons(records: list[dict]) -> dict:
    """Per-patient paired comparisons for pre-declared method pairs and metrics."""
    by_key: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        key = (str(rec.get("mode", "")), str(rec.get("holdout", "")))
        by_key.setdefault(key, []).append(rec)
    out: dict[str, dict] = {}
    for (mode, holdout), recs in by_key.items():
        if mode == "multicoil_R8x" and "metamorphosis_magnitude_index" in recs[0]["methods"]:
            pairs = (("metamorphosis_magnitude_physical", "metamorphosis_magnitude_index"),)
        elif mode == "multicoil_R8x":
            pairs = (
                ("gauge_metamorphosis_4d", "linear_z_mag"),
                ("gauge_svf_4d", "linear_z_mag"),
                ("metamorphosis_magnitude", "linear_z_mag"),
                ("svf_magnitude", "linear_z_mag"),
                ("gauge_metamorphosis_4d", "gauge_svf_4d"),
                ("gauge_metamorphosis_4d", "svf_magnitude"),
                ("metamorphosis_magnitude", "svf_magnitude"),
                ("gauge_metamorphosis_4d", "metamorphosis_magnitude"),
            )
        else:
            pairs = (
                ("gauge_metamorphosis_4d", "linear_z"),
                ("gauge_svf_4d", "linear_z"),
                ("gauge_metamorphosis_4d", "gauge_svf_4d"),
            )
        mode_out = out.setdefault(mode, {}).setdefault(holdout, {})
        n_total = len(recs)
        for a, b in pairs:
            for metric in ALL_PAIR_METRICS:
                first_vals: list[float] = []
                second_vals: list[float] = []
                for rec in recs:
                    methods = rec.get("methods", {})
                    ma = methods.get(a)
                    mb = methods.get(b)
                    if not ma or not mb:
                        continue
                    va = ma.get(metric)
                    vb = mb.get(metric)
                    if va is None or vb is None:
                        continue
                    va, vb = float(va), float(vb)
                    if np.isfinite(va) and np.isfinite(vb):
                        first_vals.append(va)
                        second_vals.append(vb)
                stats = _paired_stats(
                    first_vals,
                    second_vals,
                    lower_is_better=metric in LOWER_IS_BETTER_METRICS,
                )
                stats["n"] = int(n_total)
                stats["n_missing"] = int(n_total - len(first_vals))
                mode_out.setdefault(metric, {})[f"{a} - {b}"] = stats
    return out


def _spatial_split(D: int) -> tuple[np.ndarray, np.ndarray]:
    if int(D) < 3:
        raise ValueError("Need D >= 3 to split observed and hidden slices")
    D = int(D)
    if D % 2 == 1:
        z_obs = np.arange(0, D, 2, dtype=int)
        z_hid = np.arange(1, D - 1, 2, dtype=int)
    else:
        z_hid = np.arange(1, D - 1, 2, dtype=int)
        hid_set = set(z_hid.tolist())
        z_obs = np.array([d for d in range(D) if d not in hid_set], dtype=int)
    if z_obs.size < 2:
        raise ValueError("Need at least two observed slices")
    if z_hid.size == 0:
        raise ValueError("No interior odd hidden slices")
    return z_obs, z_hid


def _spatial_split_2of3(D: int) -> tuple[np.ndarray, np.ndarray]:
    D = int(D)
    if D < 4:
        raise ValueError("Need D >= 4 for leave_2of3_slices split")
    z_obs = np.array(
        sorted(set(range(0, D, 3)) | {0, D - 1}), dtype=int
    )
    obs_set = set(z_obs.tolist())
    z_hid = np.array([d for d in range(D) if d not in obs_set], dtype=int)
    if z_obs.size < 2:
        raise ValueError("Need at least two observed slices")
    if z_hid.size == 0:
        raise ValueError("No hidden slices in leave_2of3_slices split")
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
    t_hid_idx: np.ndarray | None = None,
    full_D: int | None = None,
    cell_policy: str = "repair",
    clinical_ctx: dict | None = None,
) -> dict:
    clinical_ctx = _segmentation_context(clinical_ctx, vol_obs)
    sy, sx, sz = spacing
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
            align_stack=bool(align), cell_policy=cell_policy,
            steps=tuple(steps),
            device=device,
        )
        synth = np.asarray(res["synthesized"])
        if not np.isfinite(synth).all():
            raise FloatingPointError(f"Nonfinite synthesis for {name}")
        pred = (
            np.abs(synth).astype(np.float32)
            if complex_input
            else np.real(synth).astype(np.float32)
        )
        metrics = _metrics_dict(pred, gt_hidden, roi)
        entry = dict(metrics)
        if t_hid_idx is not None and np.asarray(t_hid_idx).size > 0:
            th = np.asarray(t_hid_idx, dtype=int)
            entry["on_zhid_thid"] = _metrics_dict(
                pred[:, :, :, th], gt_hidden[:, :, :, th], roi
            )
        entry.update(_diag_block(res))
        if (
            clinical_ctx is not None
            and full_D is not None
        ):
            obs_pred = (
                np.abs(np.asarray(vol_obs)).astype(np.float32)
                if complex_input
                else np.real(np.asarray(vol_obs)).astype(np.float32)
            )
            vol_hat = _assemble_full_volume(
                obs_pred, z_obs_idx, pred, z_hid_idx, int(full_D)
            )
            clinical_ctx["mask_key"] = name
            entry.update(
                _clinical_eval_volume(vol_hat, z_obs_idx, z_hid_idx, clinical_ctx)
            )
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
    pathology: str = "-",
    include_aligned: bool = False,
    cell_policy: str = "repair",
    clinical_ctx: dict | None = None,
    vendor: str = "Siemens",
    centre: str = "Dijon",
    dataset: str = "acdc",
) -> list[dict]:
    H, W, D, T = vol.shape
    sz = float(spacing[2])
    t_all = np.arange(T)
    tau_all = t_all.astype(np.float64) / float(T)
    methods = _method_specs(False, include_aligned)
    records = []
    for holdout in holdouts:
        row = {"patient": patient, "mode": "magnitude", "holdout": holdout,
               "pathology": pathology, "vendor": vendor, "centre": centre,
               "dataset": dataset, "roi": list(roi), "methods": {}}
        obs_slice_frac = 1.0
        obs_phase_frac = 1.0
        mean_kspace_r_eff = 1.0
        if holdout == "temporal_only":
            t_obs_idx = np.arange(0, T, 2)
            t_hid_idx = np.arange(1, T, 2)
            if t_hid_idx.size == 0:
                raise ValueError("Need at least one hidden odd frame")
            obs_phase_frac = float(t_obs_idx.size / T)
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
        elif holdout in ("spatial_only", "leave_2of3_slices"):
            if holdout == "spatial_only":
                z_obs_idx, z_hid_idx = _spatial_split(D)
            else:
                z_obs_idx, z_hid_idx = _spatial_split_2of3(D)
            t_obs_idx = np.arange(T)
            t_hid_idx = np.arange(1, T, 2)
            obs_slice_frac = float(len(z_obs_idx) / D)
            obs_phase_frac = float(len(t_obs_idx) / T)
            vol_obs_raw = vol[:, :, z_obs_idx, :]
            vol_obs, norm = _normalise_observed(vol_obs_raw, spacing, affine)
            gt_hidden = norm.intensity(vol[:, :, z_hid_idx, :])
            row["methods"] = _synthesize_spatial_methods(
                vol_obs, z_obs_idx, z_hid_idx, spacing,
                roi=roi, gt_hidden=gt_hidden, methods=methods,
                steps=steps, device=device, complex_input=False,
                t_hid_idx=t_hid_idx, full_D=D, clinical_ctx=clinical_ctx, cell_policy=cell_policy,
            )
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
            row["t_hid_idx"] = t_hid_idx.tolist()
        elif holdout == "joint_spatiotemporal":
            z_obs_idx, z_hid_idx = _spatial_split(D)
            t_obs_idx = np.arange(0, T, 2)
            t_hid_idx = np.arange(1, T, 2)
            if t_hid_idx.size == 0:
                raise ValueError("Need at least one hidden odd frame")
            obs_slice_frac = float(len(z_obs_idx) / D)
            obs_phase_frac = float(len(t_obs_idx) / T)
            vol_obs_raw = vol[:, :, z_obs_idx, :][:, :, :, t_obs_idx]
            vol_obs, norm = _normalise_observed(vol_obs_raw, spacing, affine)
            tau_obs = t_obs_idx.astype(np.float64) / float(T)
            obs_hidden = np.real(
                synthesize_cubic_periodic(vol_obs, tau_obs, tau_all[t_hid_idx])
            ).astype(np.float32)
            vol_obs_t = np.empty((H, W, z_obs_idx.size, T), dtype=np.float32)
            vol_obs_t[:, :, :, t_obs_idx] = np.real(vol_obs).astype(np.float32)
            vol_obs_t[:, :, :, t_hid_idx] = obs_hidden
            z_obs_mm = z_obs_idx.astype(np.float64) * sz
            z_hid_mm = z_hid_idx.astype(np.float64) * sz
            gt_full = norm.intensity(vol).astype(np.float32)
            gt_zobs = gt_full[:, :, z_obs_idx, :]
            gt_zhid = gt_full[:, :, z_hid_idx, :]
            joint_ctx = _segmentation_context(clinical_ctx, vol_obs)
            for name, method, align in methods:
                res = synthesize_volume_4d(
                    vol_obs_t, z_obs_mm, z_hid_mm,
                    (float(spacing[1]), float(spacing[0])),
                    method=method, align_stack=bool(align), cell_policy=cell_policy,
                    steps=tuple(steps), device=device,
                )
                synth_full = np.real(
                    np.asarray(res["synthesized"])
                ).astype(np.float32)
                if not np.isfinite(synth_full).all():
                    raise FloatingPointError(f"Nonfinite synthesis for {name}")
                q_zobs_tobs = _metrics_dict(
                    vol_obs_t[:, :, :, t_obs_idx],
                    gt_zobs[:, :, :, t_obs_idx],
                    roi,
                )
                q_zobs_thid = _metrics_dict(
                    vol_obs_t[:, :, :, t_hid_idx],
                    gt_zobs[:, :, :, t_hid_idx],
                    roi,
                )
                q_zhid_tobs = _metrics_dict(
                    synth_full[:, :, :, t_obs_idx],
                    gt_zhid[:, :, :, t_obs_idx],
                    roi,
                )
                q_zhid_thid = _metrics_dict(
                    synth_full[:, :, :, t_hid_idx],
                    gt_zhid[:, :, :, t_hid_idx],
                    roi,
                )
                entry = dict(q_zhid_thid)
                entry["quad_zobs_tobs"] = q_zobs_tobs
                entry["quad_zobs_thid"] = q_zobs_thid
                entry["quad_zhid_tobs"] = q_zhid_tobs
                entry["quad_zhid_thid"] = q_zhid_thid
                entry.update(_diag_block(res))
                if joint_ctx is not None:
                    vol_hat = _assemble_full_volume(
                        vol_obs_t, z_obs_idx, synth_full, z_hid_idx, D
                    )
                    joint_ctx["mask_key"] = name
                    entry.update(
                        _clinical_eval_volume(
                            vol_hat, z_obs_idx, z_hid_idx, joint_ctx
                        )
                    )
                row["methods"][name] = entry
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
            row["t_hid_idx"] = t_hid_idx.tolist()
        else:
            raise ValueError(f"Unknown holdout {holdout!r}")
        row["obs_slice_frac"] = float(obs_slice_frac)
        row["obs_phase_frac"] = float(obs_phase_frac)
        row["mean_kspace_r_eff"] = float(mean_kspace_r_eff)
        row["r_total"] = float(
            mean_kspace_r_eff
            / max(obs_slice_frac * obs_phase_frac, 1e-12)
        )
        records.append(row)
    spatial_row = next(
        (r for r in records if r["holdout"] == "spatial_only"), None
    )
    joint_row = next(
        (r for r in records if r["holdout"] == "joint_spatiotemporal"), None
    )
    if spatial_row is not None and joint_row is not None:
        for name, entry in joint_row["methods"].items():
            sp = spatial_row["methods"].get(name)
            if sp is not None and "on_zhid_thid" in sp:
                entry["delta_vs_spatial_on_zhid_thid"] = float(
                    entry["quad_zhid_thid"]["psnr_full"]
                    - sp["on_zhid_thid"]["psnr_full"]
                )
    return records


def _reconstruct_multicoil_observed(
    sim_slices: list[dict], device: str, *, tau_obs=None,
) -> np.ndarray:
    """Reconstruct each observed slice with frozen physics/LLR stack."""
    return _reconstruct_grids(sim_slices, device, {"single": tau_obs})["single"]


def _reconstruct_grids(sim_slices, device, grids, *, diagnostics=None):
    """Share exactly the same calibration, pilot and sampled data across clocks."""
    xs = {key: [] for key in grids}
    for item in sorted(sim_slices, key=lambda d: d["z_idx"]):
        k_under = item["k_under"]
        mask = item["mask"]
        k_w, w_mat, sigma = prewhiten_multicoil_kspace(k_under, noise_samples=None, mask=mask)
        if not np.isfinite(sigma) or float(sigma) <= 0.0:
            raise ValueError("No positive thermal noise estimate after prewhitening")
        smaps = estimate_coil_maps_walsh(
            k_w, is_kspace=True, kernel_size=9, device=device, mask=mask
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
        args = (k_w, mask, smaps, pilot, noise_var)
        c_dim, h_dim, w_dim = smaps.shape
        s_unw = np.linalg.solve(
            w_mat.astype(np.complex128),
            smaps.reshape(c_dim, -1).astype(np.complex128),
        ).reshape(c_dim, h_dim, w_dim)
        gain = np.sqrt(np.sum(np.abs(s_unw) ** 2, axis=0)).astype(np.float32)
        for key, tau_obs in grids.items():
            if tau_obs is None:
                solution = harmonic_sense(*args, device=device)
            else:
                solution = harmonic_sense_at_phases(*args, tau_obs=tau_obs, device=device)
            if diagnostics is not None:
                diagnostics.setdefault(key, []).append({
                    "z_idx": int(item["z_idx"]),
                    "iterations": solution["iterations"],
                    "relative_normal_residual": solution["relative_residual"],
                })
            x_hat = (np.asarray(solution["reconstructed"]) * gain[..., None]).astype(np.complex64)
            if not np.isfinite(x_hat).all():
                raise FloatingPointError("Nonfinite multicoil reconstruction")
            xs[key].append(x_hat)
    return {key: np.stack(values, axis=2) for key, values in xs.items()}


def _joint_methods(x_obs, vol, spacing, z_obs_idx, z_hid_idx, t_obs_idx, t_hid_idx,
                   methods, steps, device, roi, clinical_ctx, *, cell_policy="repair"):
    """Evaluate one reconstruction against the same four coordinate subsets."""
    D, T = vol.shape[2:]
    sz = float(spacing[2])
    tau_all = np.arange(T, dtype=np.float64) / T
    tau_obs = tau_all[t_obs_idx]
    entries = {}
    x_full = synthesize_cubic_periodic(x_obs, tau_obs, tau_all)
    z_obs_mm = z_obs_idx.astype(np.float64) * sz
    z_hid_mm = z_hid_idx.astype(np.float64) * sz
    gt_full = np.abs(vol).astype(np.float32)
    gt_zobs = gt_full[:, :, z_obs_idx, :]
    gt_zhid = gt_full[:, :, z_hid_idx, :]
    pred_zobs_full = np.abs(x_full).astype(np.float32)
    joint_ctx = _segmentation_context(clinical_ctx, x_obs)
    q_zobs_tobs = _metrics_dict(
        pred_zobs_full[:, :, :, t_obs_idx],
        gt_zobs[:, :, :, t_obs_idx],
        roi,
    )
    q_zobs_thid = _metrics_dict(
        pred_zobs_full[:, :, :, t_hid_idx],
        gt_zobs[:, :, :, t_hid_idx],
        roi,
    )
    for name, method, align in methods:
        res = synthesize_volume_4d(
            x_full, z_obs_mm, z_hid_mm,
            (float(spacing[1]), float(spacing[0])),
            method=method, align_stack=bool(align), cell_policy=cell_policy,
            steps=tuple(steps), device=device,
        )
        synth_full = np.asarray(res["synthesized"])
        if not np.isfinite(synth_full).all():
            raise FloatingPointError(f"Nonfinite synthesis for {name}")
        pred_zhid = np.abs(synth_full).astype(np.float32)
        q_zhid_tobs = _metrics_dict(
            pred_zhid[:, :, :, t_obs_idx],
            gt_zhid[:, :, :, t_obs_idx],
            roi,
        )
        q_zhid_thid = _metrics_dict(
            pred_zhid[:, :, :, t_hid_idx],
            gt_zhid[:, :, :, t_hid_idx],
            roi,
        )
        entry = dict(q_zhid_thid)
        entry["quad_zobs_tobs"] = q_zobs_tobs
        entry["quad_zobs_thid"] = q_zobs_thid
        entry["quad_zhid_tobs"] = q_zhid_tobs
        entry["quad_zhid_thid"] = q_zhid_thid
        entry.update(_diag_block(res))
        if joint_ctx is not None:
            vol_hat = _assemble_full_volume(
                pred_zobs_full, z_obs_idx, pred_zhid, z_hid_idx, D
            )
            joint_ctx["mask_key"] = name
            entry.update(
                _clinical_eval_volume(
                    vol_hat, z_obs_idx, z_hid_idx, joint_ctx
                )
            )
        entries[name] = entry
    return entries


def evaluate_multicoil(
    patient: str,
    vol: np.ndarray,
    spacing,
    *,
    holdouts: list[str],
    steps: tuple[int, ...],
    device: str,
    roi: tuple[int, int, int, int],
    pathology: str = "-",
    include_aligned: bool = False,
    cell_policy: str = "repair",
    clinical_ctx: dict | None = None,
    vendor: str = "Siemens",
    centre: str = "Dijon",
    dataset: str = "acdc",
    phase_grid: str = "physical",
) -> list[dict]:
    if phase_grid not in ("index", "physical", "paired"):
        raise ValueError("Unknown harmonic phase grid")
    H, W, D, T = vol.shape
    if phase_grid == "paired" and (holdouts != ["joint_spatiotemporal"] or T % 2 == 0):
        raise ValueError("Paired clock pilot requires joint holdout and an odd frame count")
    methods = _method_specs(True, include_aligned)
    if clinical_ctx and clinical_ctx.get("core"):
        methods = tuple(spec for spec in methods if spec[0] in CORE_METHODS)
    records = []
    for holdout in holdouts:
        row = {"patient": patient, "mode": "multicoil_R8x",
               "holdout": holdout, "pathology": pathology,
               "vendor": vendor, "centre": centre, "dataset": dataset,
               "roi": list(roi), "methods": {}}
        obs_slice_frac = 1.0
        obs_phase_frac = 1.0
        mean_kspace_r_eff = 1.0
        if holdout == "temporal_only":
            t_obs_idx = np.arange(0, T, 2)
            obs_phase_frac = float(t_obs_idx.size / T)
            row["skipped"] = (
                "temporal_only is not part of the multicoil_R8x spatial "
                "leave-slices-out protocol"
            )
            row["obs_slice_frac"] = float(obs_slice_frac)
            row["obs_phase_frac"] = float(obs_phase_frac)
            row["mean_kspace_r_eff"] = float(mean_kspace_r_eff)
            row["r_total"] = float(
                mean_kspace_r_eff
                / max(obs_slice_frac * obs_phase_frac, 1e-12)
            )
            records.append(row)
            continue
        if holdout in ("spatial_only", "leave_2of3_slices"):
            if holdout == "spatial_only":
                z_obs_idx, z_hid_idx = _spatial_split(D)
            else:
                z_obs_idx, z_hid_idx = _spatial_split_2of3(D)
            t_obs_idx = np.arange(0, T)
            t_hid_idx = np.arange(1, T, 2)
            t_shared = np.arange(0, T, 2)
            calib_vol = vol[:, :, z_obs_idx, :][:, :, :, t_shared]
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
                t_obs_idx=t_obs_idx,
                T_full=T,
                calib_vol=calib_vol,
            )
            x_obs = _reconstruct_multicoil_observed(sim, device)
            gt_hidden = np.abs(vol[:, :, z_hid_idx, :]).astype(np.float32)
            row["methods"] = _synthesize_spatial_methods(
                x_obs, z_obs_idx, z_hid_idx, spacing,
                roi=roi, gt_hidden=gt_hidden, methods=methods,
                steps=steps, device=device, complex_input=True,
                t_hid_idx=t_hid_idx, full_D=D, clinical_ctx=clinical_ctx, cell_policy=cell_policy,
            )
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
            row["t_hid_idx"] = t_hid_idx.tolist()
            obs_slice_frac = float(len(z_obs_idx) / D)
            obs_phase_frac = float(len(t_obs_idx) / T)
            mean_kspace_r_eff = float(np.mean([s["r_eff"] for s in sim]))
        elif holdout == "joint_spatiotemporal":
            z_obs_idx, z_hid_idx = _spatial_split(D)
            t_obs_idx = np.arange(0, T, 2)
            t_hid_idx = np.arange(1, T, 2)
            if t_hid_idx.size == 0:
                raise ValueError("Need at least one hidden odd frame")
            t_shared = np.arange(0, T, 2)
            calib_vol = vol[:, :, z_obs_idx, :][:, :, :, t_shared]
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
                t_obs_idx=t_obs_idx,
                T_full=T,
                calib_vol=calib_vol,
            )
            tau_obs = t_obs_idx.astype(np.float64) / float(T)
            # On the even-index split, only an odd cycle length shortens the wrap gap.
            nonuniform = phase_grid == "physical" and T % 2 == 1
            row["harmonic_grid"] = "nonuniform" if nonuniform else "fft"
            row["tau_obs"] = tau_obs.tolist()
            if phase_grid == "paired":
                row["harmonic_grid"] = "paired"
                row["solver_diagnostics"] = {}
                grids = _reconstruct_grids(
                    sim, device, {"index": None, "physical": tau_obs},
                    diagnostics=row["solver_diagnostics"],
                )
            elif nonuniform:
                grids = {"": _reconstruct_multicoil_observed(sim, device, tau_obs=tau_obs)}
            else:
                grids = {"": _reconstruct_multicoil_observed(sim, device)}
            mean_kspace_r_eff = float(np.mean([s["r_eff"] for s in sim]))
            del sim
            for clock, observed in grids.items():
                specs = methods
                if clock:
                    specs = ((f"metamorphosis_magnitude_{clock}", "metamorphosis_magnitude", False),)
                row["methods"].update(_joint_methods(
                    observed, vol, spacing, z_obs_idx, z_hid_idx, t_obs_idx, t_hid_idx,
                    specs, steps, device, roi, clinical_ctx, cell_policy=cell_policy,
                ))
            row["z_obs_idx"] = z_obs_idx.tolist()
            row["z_hid_idx"] = z_hid_idx.tolist()
            row["t_hid_idx"] = t_hid_idx.tolist()
            obs_slice_frac = float(len(z_obs_idx) / D)
            obs_phase_frac = float(len(t_obs_idx) / T)
        else:
            raise ValueError(f"Unknown holdout {holdout!r}")
        row["obs_slice_frac"] = float(obs_slice_frac)
        row["obs_phase_frac"] = float(obs_phase_frac)
        row["mean_kspace_r_eff"] = float(mean_kspace_r_eff)
        row["r_total"] = float(
            mean_kspace_r_eff
            / max(obs_slice_frac * obs_phase_frac, 1e-12)
        )
        records.append(row)
    spatial_row = next(
        (r for r in records if r["holdout"] == "spatial_only"), None
    )
    joint_row = next(
        (r for r in records if r["holdout"] == "joint_spatiotemporal"), None
    )
    if spatial_row is not None and joint_row is not None:
        for name, entry in joint_row["methods"].items():
            sp = spatial_row["methods"].get(name)
            if sp is not None and "on_zhid_thid" in sp:
                entry["delta_vs_spatial_on_zhid_thid"] = float(
                    entry["quad_zhid_thid"]["psnr_full"]
                    - sp["on_zhid_thid"]["psnr_full"]
                )
    return records


def _summarise(records: list[dict]) -> dict:
    totals = {}
    review = {}
    acc: dict = {}
    nested: dict = {}
    for rec in records:
        key = (rec["mode"], rec["holdout"])
        for name, vals in rec["methods"].items():
            entry = acc.setdefault(key, {}).setdefault(name, {})
            ident = (key, name)
            totals[ident] = totals.get(ident, 0) + 1
            if "prediction_qc" in vals:
                qc = vals["prediction_qc"]
                counts = review.setdefault(ident, {"review": 0, "has_internal_gap": 0})
                for event in counts:
                    counts[event] += int(qc[event])
            for k, v in vals.items():
                if v is None:
                    entry.setdefault(k, [])
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    entry.setdefault(k, []).append(float(v))
                elif isinstance(v, dict):
                    dest = (
                        nested.setdefault(key, {})
                        .setdefault(name, {})
                        .setdefault(k, {})
                    )
                    for mk, mv in v.items():
                        if mv is None:
                            dest.setdefault(mk, [])
                        elif isinstance(mv, (int, float)) and not isinstance(
                            mv, bool
                        ):
                            bucket = dest.setdefault(mk, [])
                            if math.isfinite(mv):
                                bucket.append(float(mv))
    out: dict = {}
    for (mode, holdout), methods in acc.items():
        out.setdefault(mode, {}).setdefault(holdout, {})
        for name, vals in methods.items():
            key = ((mode, holdout), name)
            row = {"n": totals[key], "n_valid": {}}
            if key in review:
                row["qc_counts"] = review[key]
            for k, values in vals.items():
                valid = [v for v in values if math.isfinite(v)]
                row["n_valid"][k] = len(valid)
                row[k] = float(np.mean(valid)) if valid else None
            out[mode][holdout][name] = row
    for (mode, holdout), methods in nested.items():
        for name, blocks in methods.items():
            for bkey, metric_vals in blocks.items():
                if bkey == "query_geometry":
                    # Counts pool over patients. Preserve worst cases for the bounds.
                    geom = {}
                    for mk, mv in metric_vals.items():
                        if len(mv) != totals[((mode, holdout), name)]:
                            raise ValueError("Missing geometry diagnostics")
                        if mk in ("query_min_det_before", "query_min_det_after"):
                            geom[mk] = min(mv)
                        elif mk == "query_max_shift_mm":
                            geom[mk] = max(mv)
                        else:
                            geom[mk] = int(sum(mv))
                    out[mode][holdout][name][bkey] = geom
                    continue
                out[mode][holdout][name][bkey] = {
                    mk: float(np.mean(mv)) if mv else None
                    for mk, mv in metric_vals.items()
                }
                for mk, mv in metric_vals.items():
                    out[mode][holdout][name]["n_valid"][f"{bkey}.{mk}"] = len(mv)
    out["paired_comparisons"] = _paired_comparisons(records)
    pathologies = {}
    for rec in records:
        pid = str(rec.get("patient", ""))
        if pid:
            pathologies[pid] = str(rec.get("pathology", "-"))
    out["pathologies"] = {k: pathologies[k] for k in sorted(pathologies)}
    ceiling_by_patient: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        c = rec.get("full_1x_gt_img")
        if not isinstance(c, dict):
            continue
        pid = str(rec.get("patient", ""))
        dest = ceiling_by_patient.setdefault(pid, {})
        for k, v in c.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if np.isfinite(fv):
                    dest.setdefault(k, []).append(fv)
    if ceiling_by_patient:
        out["full_1x_gt_img"] = {
            pid: {k: float(np.mean(vals)) for k, vals in vals_by_k.items()}
            for pid, vals_by_k in ceiling_by_patient.items()
        }
    return out


def _markdown(payload: dict) -> str:
    prov = payload.get("provenance", {})
    lines = [
        f"# Phase {payload.get('stage', '4A.3.2')} Development Report — Physical 4D Volume Synthesis", "",
        (
            f"Harmonic grid: {prov.get('phase_grid', 'index')}. "
            f"Segmentation normalization: {prov.get('seg_normalization', 'volume')}. "
            f"Cell policy: {prov.get('cell_policy', 'legacy')}."
        ), "",
    ]
    summary = payload["summary"]

    def _paired_table(metric: str, comps: dict, title: str) -> None:
        lines.extend(
            [
                title,
                "",
                "| Comparison | n | n_valid | n_missing | mean_delta | "
                "median_delta | wins | ties | ci95 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for cname, st in comps.items():
            ci = st.get("ci95")
            ci_txt = (
                "None" if ci is None
                else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
            )
            mean = f"{st['mean_delta']:.4f}" if st["n_valid"] else "NA"
            median = f"{st['median_delta']:.4f}" if st["n_valid"] else "NA"
            lines.append(
                f"| {cname} | {st['n']} | {st['n_valid']} | "
                f"{st['n_missing']} | {mean} | "
                f"{median} | {st['wins']} | "
                f"{st['ties']} | {ci_txt} |"
            )
        lines.append("")

    for mode in payload["modes"]:
        lines += [f"## Mode: {mode}", ""]
        for holdout in payload["holdouts"]:
            table = summary.get(mode, {}).get(holdout)
            if not table:
                continue
            lines += [
                f"### {holdout} (mean over patients)",
                "",
                "| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | midpoint min_det_j | std_det_j | midpoint folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for name, m in table.items():
                def g(k):
                    return float("nan") if m.get(k) is None else m[k]
                lines.append(
                    f"| {name} | {g('psnr_full'):.4f} | {g('psnr_roi'):.4f} | "
                    f"{g('ssim_roi'):.4f} | {g('hfen_roi'):.4f} | "
                    f"{g('transport_energy'):.6f} | {g('source_energy'):.6f} | "
                    f"{g('transport_explained_frac'):.4f} | "
                    f"{g('source_ratio'):.4f} | {g('min_det_j'):.4f} | "
                    f"{g('std_det_j'):.4f} | {g('folding_frac'):.4f} | "
                    f"{g('log_det_j_mean_abs'):.4f} | "
                    f"{g('log_det_j_p99_abs'):.4f} | "
                    f"{g('extreme_deform_frac'):.4f} | "
                    f"{g('inv_cons_mean_mm'):.4f} | "
                    f"{g('inv_cons_max_mm'):.4f} |"
                )
            lines.append("")

            if any("query_geometry" in m for m in table.values()):
                lines += [
                    (
                        "Local orientation of sampled pullbacks before image border extension. "
                        "Counts pool both maps at every requested slice. Bounds are worst cases. "
                        "The fit diagnostics above refer to the original half-way maps."
                    ),
                    "",
                    (
                        "| Method | Cells | Nonpositive before | Nonpositive after | "
                        "Min det before | Min det after | Changed nodes | Max shift mm | "
                        "Queries with reduced velocity |"
                    ),
                    "|---|" + "---:|" * 8,
                ]
                for name, m in table.items():
                    geo = m.get("query_geometry")
                    if geo:
                        lines.append(
                            f"| {name} | {geo['query_cells']} | {geo['query_nonpositive_before']} | "
                            f"{geo['query_nonpositive_after']} | {geo['query_min_det_before']:.7g} | "
                            f"{geo['query_min_det_after']:.7g} | {geo['query_changed_nodes']} | "
                            f"{geo['query_max_shift_mm']:.5g} | {geo['query_velocity_backtracks']} |"
                        )
                lines.append("")

            has_clinical = any(
                "mean_dice_3d" in m for m in table.values()
            )
            if has_clinical:
                lines += [
                    "Clinical summary (available cases). Brackets give finite / total patients. "
                    "No exclusions based on prediction QC. RV uses LV-selected frames.",
                    "",
                    "| Method | mean_dice_3d | hidden_mean_dice_3d | "
                    "myo_dice_3d | hidden_myo_dice_3d | lv_dice_3d | "
                    "hidden_lv_dice_3d | mean_hd95_mm | hidden_mean_hd95_mm | "
                    "abs_lv_ef_err_auto_pp | abs_lv_ef_err_oracle_pp | "
                    "abs_rv_ef_err_auto_pp | abs_rv_ef_err_oracle_pp | abs_lv_edv_err_ml | "
                    "abs_lv_esv_err_ml | abs_myo_mass_ed_err_g | "
                    "missing_seg_frac | hidden_missing_seg_frac | extra_seg_count | "
                    "hidden_extra_seg_count | QC review (n) | internal gap (n) |",
                    "|---|" + "---:|" * 21,
                ]
                for name, m in table.items():
                    def gc(k):
                        value = m.get(k)
                        n = m["n"]
                        valid = m["n_valid"].get(k, 0)
                        suffix = f" [{valid}/{n}]" if valid < n or "hd95" in k else ""
                        return ("NA" if value is None else f"{value:.4f}") + suffix
                    qc = m.get("qc_counts", {})
                    lines.append(
                        f"| {name} | {gc('mean_dice_3d')} | "
                        f"{gc('hidden_mean_dice_3d')} | "
                        f"{gc('myo_dice_3d')} | "
                        f"{gc('hidden_myo_dice_3d')} | "
                        f"{gc('lv_dice_3d')} | "
                        f"{gc('hidden_lv_dice_3d')} | "
                        f"{gc('mean_hd95_mm')} | "
                        f"{gc('hidden_mean_hd95_mm')} | "
                        f"{gc('abs_lv_ef_err_auto_pp')} | "
                        f"{gc('abs_lv_ef_err_oracle_pp')} | "
                        f"{gc('abs_rv_ef_err_auto_pp')} | "
                        f"{gc('abs_rv_ef_err_oracle_pp')} | "
                        f"{gc('abs_lv_edv_err_ml')} | "
                        f"{gc('abs_lv_esv_err_ml')} | "
                        f"{gc('abs_myo_mass_ed_err_g')} | "
                        f"{gc('missing_seg_frac')} | {gc('hidden_missing_seg_frac')} | "
                        f"{gc('extra_seg_count')} | {gc('hidden_extra_seg_count')} | "
                        f"{qc.get('review', 'NA')} | "
                        f"{qc.get('has_internal_gap', 'NA')} |"
                    )
                lines.append("")

            if any("lv_error_components" in m for m in table.values()):
                keys = [f"{part}_{phase}_{unit}" for unit in ("ml", "pp")
                        for phase in ("ed", "es") for part in ("observed", "hidden")]
                keys.append("frame_selection_pp")
                lines += [
                    "Signed LV errors at expert frames. Spatial groups refer to z only. "
                    "The five pp terms sum per patient to the signed automatic EF error. "
                    "Means with different valid counts must not be added.",
                    "",
                    "| Method | " + " | ".join(keys) + " |",
                    "|---|" + "---:|" * len(keys),
                ]
                for name, m in table.items():
                    cells = []
                    for k in keys:
                        value = m.get("lv_error_components", {}).get(k)
                        count = m["n_valid"].get("lv_error_components." + k, 0)
                        cells.append("NA" if value is None else f"{value:.3f} [{count}/{m['n']}]")
                    lines.append(f"| {name} | " + " | ".join(cells) + " |")
                lines.append("")

            paired = (
                summary.get("paired_comparisons", {})
                .get(mode, {})
                .get(holdout)
            )
            if paired:
                for metric in IMAGE_PAIR_METRICS:
                    comps = paired.get(metric)
                    if not comps:
                        continue
                    title = (
                        "Paired PSNR comparisons:"
                        if metric == "psnr_full"
                        else f"Paired {metric} comparisons:"
                    )
                    _paired_table(metric, comps, title)
                if has_clinical:
                    clinical_metrics = [
                        metric for metric in CLINICAL_PAIR_METRICS
                        if paired.get(metric)
                    ]
                    if clinical_metrics:
                        lines += ["Paired clinical comparisons:", ""]
                        for metric in clinical_metrics:
                            lines += [f"### {metric}", ""]
                            _paired_table(
                                metric,
                                paired[metric],
                                f"Paired clinical {metric} comparisons:",
                            )
    return "\n".join(lines) + "\n"


CORE_METHODS = ("linear_z_mag", "svf_magnitude", "metamorphosis_magnitude",
                "gauge_svf_4d", "gauge_metamorphosis_4d")


def run(args) -> dict:
    cell_policy = getattr(args, "cell_policy", "repair")
    if cell_policy not in ("repair", "audit"):
        raise ValueError("Unknown cell policy")
    seg_norm = getattr(args, "seg_normalization", "observed")
    if seg_norm not in ("observed", "volume"):
        raise ValueError("Unknown segmentation normalization")
    phase_grid = getattr(args, "phase_grid", "physical")
    if phase_grid not in ("physical", "index", "paired"):
        raise ValueError("Unknown harmonic phase grid")
    core = bool(getattr(args, "core", False))
    save_masks = bool(getattr(args, "save_masks", False))
    dataset = str(getattr(args, "dataset", "acdc"))
    if dataset not in ("acdc", "mnms"):
        raise ValueError(f"Unknown dataset {dataset!r}")
    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    for m in modes:
        if m not in ("magnitude", "multicoil_R8x"):
            raise ValueError(f"Unknown mode {m!r}")
    holdouts = [h.strip() for h in str(args.holdouts).split(",") if h.strip()]
    for h in holdouts:
        if h not in (
            "temporal_only",
            "spatial_only",
            "joint_spatiotemporal",
            "leave_2of3_slices",
        ):
            raise ValueError(f"Unknown holdout {h!r}")
    steps = tuple(int(x) for x in str(args.steps).split(","))
    if len(steps) != 2 or any(s <= 0 for s in steps):
        raise ValueError("--steps must be two positive integers, e.g. 30,30")
    include_aligned = bool(getattr(args, "include_aligned", False))
    clinical = bool(getattr(args, "clinical", False))
    resume = bool(getattr(args, "resume", False))
    allow_sha_mismatch = bool(getattr(args, "allow_sha_mismatch", False))
    allow_acdc_train_overlap = bool(
        getattr(args, "allow_acdc_train_overlap", False)
    )
    max_minutes = float(getattr(args, "max_minutes", 0.0))
    if max_minutes < 0:
        raise ValueError("--max-minutes must be >= 0")

    if phase_grid == "paired" and (
        core or include_aligned or modes != ["multicoil_R8x"] or holdouts != ["joint_spatiotemporal"]
    ):
        raise ValueError("Paired clock pilot requires multicoil_R8x joint only, without --core or --include-aligned")
    if core and (not clinical or modes != ["multicoil_R8x"] or include_aligned):
        raise ValueError("--core requires clinical multicoil_R8x without aligned variants")
    if save_masks and (not clinical or len(modes) != 1 or len(holdouts) != 1 or "temporal_only" in holdouts):
        raise ValueError("--save-masks requires one clinical spatial/joint task per directory")
    acdc_dir = Path(args.acdc_dir)
    if not acdc_dir.is_absolute():
        acdc_dir = ROOT / acdc_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = str(args.device)

    patients: list[str] = []
    tasks: list[dict] = []
    if dataset == "acdc":
        patients_arg = getattr(args, "patients", DEFAULT_PATIENTS)
        if str(patients_arg).strip() == "all_test":
            patients = _discover_acdc_all_test(acdc_dir)
        else:
            patients = validate_patients(patients_arg)
        if clinical:
            _guard_acdc_train_overlap(patients, allow_acdc_train_overlap)
        for patient in patients:
            patient_dir = acdc_dir / patient
            if not patient_dir.exists():
                raise FileNotFoundError(f"Missing patient directory {patient_dir}")
            tasks.append({
                "patient": patient,
                "dataset": "acdc",
                "vendor": "Siemens",
                "centre": "Dijon",
                "acdc": True,
                "patient_dir": patient_dir,
            })
    else:
        mnms_arg = getattr(args, "mnms_root", None)
        mnms_root = Path(mnms_arg) if mnms_arg is not None else Path("data/mnms")
        if not mnms_root.is_absolute():
            mnms_root = ROOT / mnms_root
        if not mnms_root.exists():
            raise FileNotFoundError(f"Missing M&Ms root directory {mnms_root}")
        cases = find_mnms_cases(str(mnms_root), require_gt=True)
        per_vendor = int(getattr(args, "per_vendor", 20))
        if per_vendor < 0:
            raise ValueError("--per-vendor must be >= 0")
        select_n = len(cases) if per_vendor == 0 else per_vendor
        selected = select_stratified_cases(cases, per_vendor=select_n)
        if not selected:
            raise ValueError(f"No M&Ms cases with GT found under {mnms_root}")
        for case in selected:
            pid = f"{case.dataset}_{case.case_id}"
            patients.append(pid)
            tasks.append({
                "patient": pid,
                "dataset": case.dataset,
                "vendor": str(case.vendor),
                "centre": str(case.centre),
                "acdc": False,
                "mnms": True,
                "case": case,
            })

    nnunet_model = None
    if clinical:
        nnunet_cache = Path(getattr(args, "nnunet_cache", "data/nnunet_acdc"))
        if not nnunet_cache.is_absolute():
            nnunet_cache = ROOT / nnunet_cache
        ckpt = ensure_nnunet_acdc_2d_checkpoint(
            cache_dir=str(nnunet_cache), fold=0
        )
        # load_nnunet_acdc_2d validates exact 98-tensor strict=True loading.
        nnunet_model = load_nnunet_acdc_2d(
            checkpoint_path=ckpt, device=device
        )

    ckpt_path = out_dir / "phase4a_4a3_ckpt.json"
    cohort_signature = [
        (
            str(task["patient"]),
            str(task["vendor"]),
            str(task["centre"]),
            str(task["dataset"]),
        )
        for task in tasks
    ]
    cohort_sha256 = _cohort_sha256(cohort_signature)
    provenance = {
        "git_sha": _current_git_sha(),
        "source_sha256": compute_source_sha256(),
        "cohort_signature": [list(row) for row in cohort_signature],
        "cohort_sha256": cohort_sha256,
        "dataset": dataset,
        "modes": modes,
        "holdouts": holdouts,
        "steps": list(steps),
        "clinical": clinical,
        "include_aligned": include_aligned,
        "patients": patients,
    }
    provenance["phase_grid"] = phase_grid
    provenance["cell_policy"] = cell_policy
    if clinical:
        provenance.update(core=core, save_masks=save_masks, seg_normalization=seg_norm,
                          weights_sha256=hashlib.sha256(Path(ckpt).read_bytes()).hexdigest())
    cfg = {
        "cell_policy": cell_policy,
        "phase_grid": phase_grid,
        "seg_normalization": seg_norm,
        "dataset": dataset,
        "modes": modes,
        "holdouts": holdouts,
        "steps": list(steps),
        "patients": patients,
        "clinical": clinical,
        "include_aligned": include_aligned,
    }
    by_patient: dict[str, list[dict]] = {}
    if resume and ckpt_path.exists():
        prev = json.loads(ckpt_path.read_text(encoding="utf-8"))
        prev_prov = prev.get("provenance")
        if not isinstance(prev_prov, dict):
            raise ValueError(
                "Checkpoint provenance/SHA mismatch; start a fresh run "
                "directory or pass matching commit"
            )
        if prev_prov.get("git_sha") != provenance["git_sha"]:
            raise ValueError(
                "Checkpoint provenance/SHA mismatch; start a fresh run "
                "directory or pass matching commit"
            )
        if prev_prov.get("source_sha256") != provenance["source_sha256"]:
            raise ValueError(
                "Checkpoint provenance/SHA mismatch for source_sha256: "
                f"{prev_prov.get('source_sha256')!r} != "
                f"{provenance['source_sha256']!r}; "
                "start a fresh run directory or pass matching commit"
            )
        for key in (
            "cohort_sha256",
            "patients",
            "dataset",
            "modes",
            "holdouts",
            "steps",
            "clinical",
            "include_aligned",
        ):
            if prev_prov.get(key) != provenance[key]:
                raise ValueError(
                    f"Checkpoint provenance/SHA mismatch for {key}: "
                    f"{prev_prov.get(key)!r} != {provenance[key]!r}; "
                    "start a fresh run directory or pass matching commit"
                )
        for key in ("core", "save_masks", "weights_sha256", "phase_grid", "seg_normalization", "cell_policy"):
            if prev_prov.get(key) != provenance.get(key):
                raise ValueError(f"Resume mismatch for {key}")
        by_patient = {
            str(k): list(v)
            for k, v in prev.get("by_patient", {}).items()
            if str(k) in set(patients)
        }
        if save_masks:
            for pid in list(by_patient):
                if not _saved_outputs_match(out_dir, pid, by_patient[pid]):
                    print(f"[4A.3] Incomplete masks or profiles for {pid}, recomputing", flush=True)
                    del by_patient[pid]
        print(
            f"[4A.3] Resumed {len(by_patient)}/{len(patients)} patients "
            f"from {ckpt_path}",
            flush=True,
        )

    def _save_ckpt() -> None:
        if not resume:
            return
        all_recs: list[dict] = []
        for pid in patients:
            all_recs += by_patient.get(pid, [])
        _atomic_write_json(
            ckpt_path,
            {
                "stage": "4A.3.5",
                "config": cfg,
                "provenance": provenance,
                "by_patient": by_patient,
                "records": all_recs,
            },
        )

    if dataset == "mnms" and per_vendor == 20 and len(tasks) == 80:
        # Round robin across four vendor blocks without changing report order.
        tasks = [tasks[i + j] for i in range(20) for j in range(0, 80, 20)]
    initial_count = len(by_patient)
    run_t0 = time.time()
    stopped_early = False
    for task in tasks:
        patient = task["patient"]
        if patient in by_patient:
            print(f"[4A.3] {patient} loaded from checkpoint", flush=True)
            continue
        if max_minutes > 0.0 and (time.time() - run_t0) >= max_minutes * 60.0:
            stopped_early = True
            print(
                f"[4A.3] Graceful stop: reached --max-minutes={max_minutes:.1f} "
                f"({len(by_patient)}/{len(patients)} patients completed).",
                flush=True,
            )
            break
        t0 = time.time()
        if task["acdc"]:
            patient_dir = task["patient_dir"]
            vol4d = load_acdc_patient(str(patient_dir))
            raw_sp = tuple(float(s) for s in vol4d.spacing)
            vol = np.transpose(
                np.asarray(vol4d.data, dtype=np.float32), (1, 0, 2, 3)
            )
            spacing = (raw_sp[1], raw_sp[0], raw_sp[2])
            affine = np.asarray(vol4d.affine)
            (
                lab_ed_gt,
                lab_es_gt,
                ed_idx,
                es_idx,
                info,
            ) = _load_acdc_clinical_gt(patient_dir, patient)
            lab_ed_gt = np.transpose(np.asarray(lab_ed_gt), (1, 0, 2))
            lab_es_gt = np.transpose(np.asarray(lab_es_gt), (1, 0, 2))
            roi = _eval_roi(vol, lab_ed_gt, lab_es_gt, pad=8)
            pathology = str(info.get("Group", "-"))
        else:
            case = task["case"]
            (
                vol4d,
                lab_ed_gt,
                lab_es_gt,
                ed_idx,
                es_idx,
            ) = load_mnms_case(case, remap_to_acdc=True)
            raw_sp = tuple(float(s) for s in vol4d.spacing)
            vol = np.transpose(
                np.asarray(vol4d.data, dtype=np.float32), (1, 0, 2, 3)
            )
            spacing = (raw_sp[1], raw_sp[0], raw_sp[2])
            affine = np.asarray(vol4d.affine)
            lab_ed_gt = np.transpose(np.asarray(lab_ed_gt), (1, 0, 2))
            lab_es_gt = np.transpose(np.asarray(lab_es_gt), (1, 0, 2))
            patient_dir = Path(".")
            roi = _eval_roi(vol, lab_ed_gt, lab_es_gt, pad=8)
            if clinical and (not 0 <= ed_idx < vol.shape[-1] or not 0 <= es_idx < vol.shape[-1]
                             or ed_idx == es_idx or not np.any(lab_ed_gt == 3)
                             or not np.any(lab_es_gt == 3)):
                raise ValueError(f"Invalid expert ED/ES for {patient}")
            pathology = str(case.pathology)
            info = {
                "Group": case.pathology,
                "Pathology": case.pathology,
                "Vendor": case.vendor,
                "Centre": case.centre,
                "Dataset": case.dataset,
                "Height": None,
                "Weight": None,
            }
        print(
            f"[4A.3] {patient} dataset={task['dataset']} shape={vol.shape} "
            f"spacing={spacing} pathology={pathology} "
            f"elapsed={time.time()-t0:.2f}s",
            flush=True,
        )
        clinical_ctx = None
        if clinical:
            clinical_ctx = _make_clinical_ctx(
                nnunet_model,
                device,
                spacing,
                info,
                lab_ed_gt,
                lab_es_gt,
                int(ed_idx),
                int(es_idx),
                raw_vol4d=vol,
            )
            clinical_ctx["core"] = core
            clinical_ctx["seg_normalization"] = seg_norm
            if save_masks:
                clinical_ctx["mask_cache"] = {}
        patient_records: list[dict] = []
        if "magnitude" in modes:
            patient_records += evaluate_magnitude(
                patient, patient_dir, vol, spacing, affine,
                holdouts=holdouts, steps=steps, device=device, roi=roi, cell_policy=cell_policy,
                pathology=pathology, include_aligned=include_aligned,
                clinical_ctx=clinical_ctx,
                vendor=str(task["vendor"]),
                centre=str(task["centre"]),
                dataset=str(task["dataset"]),
            )
        if "multicoil_R8x" in modes:
            patient_records += evaluate_multicoil(
                patient, vol, spacing, phase_grid=phase_grid,
                holdouts=holdouts, steps=steps, device=device, roi=roi, cell_policy=cell_policy,
                pathology=pathology, include_aligned=include_aligned,
                clinical_ctx=clinical_ctx,
                vendor=str(task["vendor"]),
                centre=str(task["centre"]),
                dataset=str(task["dataset"]),
            )
        if (
            clinical_ctx is not None
            and "full_1x_gt_img" in clinical_ctx
        ):
            for rec in patient_records:
                rec["full_1x_gt_img"] = clinical_ctx["full_1x_gt_img"]
                if rec["holdout"] == "leave_2of3_slices":
                    rec["full_1x_gt_img"] = _clinical_eval_from_pred(
                        clinical_ctx["control_pred"], clinical_ctx, np.asarray(rec["z_hid_idx"]))
                if rec["holdout"] == "joint_spatiotemporal":
                    rec["ed_hidden_time"] = int(ed_idx) in rec["t_hid_idx"]
                    rec["es_hidden_time"] = int(es_idx) in rec["t_hid_idx"]
            if save_masks:
                cache = clinical_ctx["mask_cache"]
                if set(cache) != set(patient_records[0]["methods"]):
                    raise ValueError("Incomplete ED/ES mask set")
                profiles = clinical_ctx["profile_cache"]
                if set(profiles) != set(cache) | {"control"}:
                    raise ValueError("Incomplete full-cycle profile set")
                common = dict(spacing_yxz=spacing, z_hidden=patient_records[0]["z_hid_idx"])
                profile_sha = _atomic_npz(
                    out_dir / "profiles" / (patient + ".npz"), **profiles, **common, classes=STRUCTURES
                )
                mask_sha = _atomic_npz(
                    out_dir / "masks" / (patient + ".npz"), **cache, **common,
                    gt=np.stack([lab_ed_gt, lab_es_gt], axis=-1).astype(np.uint8),
                    control=clinical_ctx["control_pred"][..., [ed_idx, es_idx]].astype(np.uint8),
                    frames=[ed_idx, es_idx],
                )
                patient_records[0]["artifact_sha256"] = {"profiles": profile_sha, "masks": mask_sha}
        by_patient[patient] = patient_records
        _save_ckpt()
        n = len(by_patient)
        eta = (time.time() - run_t0) * (len(patients) - n) / (n - initial_count)
        print(f"Saved {n}/{len(patients)}, estimated remaining {eta / 3600:.2f} h", flush=True)
        del patient_records, clinical_ctx, vol, lab_ed_gt, lab_es_gt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    records: list[dict] = []
    for pid in patients:
        records += by_patient.get(pid, [])
    payload = {
        "stage": "4A.3.5",
        "dataset": dataset,
        "clinical": clinical,
        "include_aligned": include_aligned,
        "patients": patients,
        "modes": modes,
        "holdouts": holdouts,
        "steps": list(steps),
        "provenance": provenance,
        "records": records,
        "summary": _summarise(records),
        "completed_patients": len(by_patient),
        "total_patients": len(patients),
        "complete": len(by_patient) == len(patients),
        "stopped_early": stopped_early,
    }
    _atomic_write_json(out_dir / "phase4a_4a3_dev.json", payload)
    (out_dir / "PHASE4A_4A3_DEV_REPORT.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acdc-dir", type=Path, default=Path("data/acdc"))
    parser.add_argument("--dataset", choices=("acdc", "mnms"), default="acdc")
    parser.add_argument("--mnms-root", type=Path, default=None)
    parser.add_argument("--per-vendor", type=int, default=20)
    parser.add_argument("--seg-normalization", choices=("observed", "volume"), default="observed",
                        help="Anchor segmentation to observed inputs or use the original volume z-score")
    parser.add_argument("--phase-grid", choices=("physical", "index", "paired"), default="physical",
                        help="Observed times, 4A.3.1 FFT, or both with Metamorphosis magnitude only")
    parser.add_argument("--cell-policy", choices=("repair", "audit"), default="repair",
                        help="Check actual interpolation maps and repair local inversions or only report them")
    parser.add_argument("--core", action="store_true")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--clinical", action="store_true")
    parser.add_argument("--nnunet-cache", type=Path, default=Path("data/nnunet_acdc"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-sha-mismatch", action="store_true")
    parser.add_argument("--allow-acdc-train-overlap", action="store_true")
    parser.add_argument("--include-aligned", action="store_true")
    parser.add_argument("--patients", default=DEFAULT_PATIENTS)
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase4a_dev_4a35"))
    parser.add_argument("--modes", default=DEFAULT_MODES)
    parser.add_argument("--holdouts", default=DEFAULT_HOLDOUTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", default="30,30")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="Graceful wall-clock stop limit in minutes (0 = unlimited).",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
