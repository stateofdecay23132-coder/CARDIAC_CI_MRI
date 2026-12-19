"""Three paired 25-frame cases, from the existing private Phase 4A.3.1 cache only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scripts.phase431_colab import MEMBER, NN_SHA
from scripts.phase431_data import COHORT, FILES, geometry

from inr4d.clinical.cine_qc import STRUCTURES, slice_counts
from inr4d.data.mnms import find_mnms_cases, select_stratified_cases

VENDORS = ("GE", "PHILIPS", "SIEMENS")
METHODS = ("metamorphosis_magnitude_index", "metamorphosis_magnitude_physical")


def select_cases(cases, frame_count):
    """First eligible case per vendor in the original cohort order, ignoring all outcomes."""
    picked = {}
    for case in cases:
        vendor = case.vendor.split()[0].upper()
        if vendor in VENDORS and vendor not in picked and frame_count(case) == 25:
            picked[vendor] = case
    if set(picked) != set(VENDORS):
        raise ValueError("Missing eligible 25-frame series. Check the Phase 4A.3.1 Drive cache.")
    return [picked[v] for v in VENDORS]


def plan(cache):
    files = json.loads(FILES.read_text())
    cases = select_stratified_cases(find_mnms_cases(str(cache), require_gt=True), 20)
    signature = [[f"{c.dataset}_{c.case_id}", c.vendor, c.centre, c.dataset] for c in cases]
    digest = hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()
    if digest != COHORT:
        raise ValueError("The cached cohort does not match Phase 4A.3.1. No automatic downloads.")
    selected = select_cases(cases, lambda c: nib.load(c.image_path).shape[3])
    parents = {Path(c.image_path).relative_to(cache).parent for c in selected}
    paths = {
        f: size for f, size in files.items() if f.endswith(".csv") or Path(f).parent in parents
    }
    for f, size in paths.items():
        if (cache / f).stat().st_size != size:
            raise ValueError(f"Incomplete cache entry {f}")
    for c in selected:
        geometry(c)
    return [f"{c.dataset}_{c.case_id}" for c in selected], paths


def verify_profiles(dest, report):
    """Check automatic LV extrema and volume-derived EF independently of the scorer."""
    for row in report["records"]:
        name = row["patient"] + ".npz"
        with (
            np.load(dest / "profiles" / name, allow_pickle=False) as profiles,
            np.load(dest / "masks" / name, allow_pickle=False) as masks,
        ):
            if tuple(profiles["classes"]) != STRUCTURES:
                raise ValueError("Unexpected profile labels")
            for key, entry in {"control": row["full_1x_gt_img"], **row["methods"]}.items():
                counts = profiles[key]
                if counts.shape[1:] != (25, 3):
                    raise ValueError("Expected a 25-frame profile")
                np.testing.assert_array_equal(counts[:, masks["frames"]], slice_counts(masks[key]))
                total = counts.sum(axis=0)
                ed, es = total[:, 2].argmax(), total[:, 2].argmin()
                if (entry["ed_auto"], entry["es_auto"]) != (ed, es):
                    raise ValueError("Profile/automatic frame mismatch")
                for label, column in (("lv", 2), ("rv", 0)):
                    edv, esv = total[[ed, es], column]
                    err = entry[f"signed_{label}_ef_err_auto_pp"]
                    if edv == 0 or entry[f"gt_{label}_ef"] is None:
                        if err is not None:
                            raise ValueError("Finite EF error reported for undefined EF")
                    else:
                        np.testing.assert_allclose(
                            100 * (1 - esv / edv), entry[f"gt_{label}_ef"] + err, atol=1e-6
                        )


def export(dest, expected, *, paired_refit=False):
    branches = ("physical", "refit") if paired_refit else ("index", "physical")
    methods = tuple(f"metamorphosis_magnitude_{b}" for b in branches)
    report = dest / "phase4a_4a3_dev.json"
    data = json.loads(report.read_text())
    prov = data["provenance"]
    if (
        not data["complete"]
        or data["completed_patients"] != 3
        or len(data["records"]) != 3
        or prov["phase_grid"] != ("physical" if paired_refit else "paired")
        or prov.get("paired_refit", False) != paired_refit
        or prov["seg_normalization"] != "observed"
        or prov["weights_sha256"] != NN_SHA
        or sorted(r["patient"] for r in data["records"]) != sorted(expected)
        or any(set(r["methods"]) != set(methods) for r in data["records"])
    ):
        raise ValueError("Incomplete paired pilot")
    verify_profiles(dest, data)
    if paired_refit:
        if prov.get("seg_anchor") != "physical":
            raise ValueError("Missing shared segmentation calibration")
        for row in data["records"]:
            a, b = (row["methods"][key] for key in methods)
            if a["observed_zscore"] != b["observed_zscore"]:
                raise ValueError("Branches used different normalization")
            for key in branches:
                diag = row["solver_diagnostics"][key]
                if [q["z_idx"] for q in diag] != row["z_obs_idx"]:
                    raise ValueError("Incomplete solver diagnostics")
            for q in row["solver_diagnostics"]["refit"]:
                if not (0 <= q["step"] <= 1 and q["objective_reduction"] >= 0):
                    raise ValueError("Invalid refit descent")
    for clock in branches:
        field = (
            "unconstrained_relative_residual" if clock == "refit" else "relative_normal_residual"
        )
        residuals = [q[field] for row in data["records"] for q in row["solver_diagnostics"][clock]]
        if not np.isfinite(residuals).all():
            raise ValueError("Nonfinite solver residual")
        print(f"{clock}: max {field} {max(residuals):.3g}", flush=True)
    with zipfile.ZipFile(dest / "reports.part", "w", zipfile.ZIP_DEFLATED) as z:
        for src in (report, dest / "PHASE4A_4A3_DEV_REPORT.md"):
            z.write(src, src.name)
    os.replace(dest / "reports.part", dest / "reports.zip")
    metrics = ("psnr_roi", "hidden_mean_dice_3d", "abs_lv_ef_err_auto_pp")
    if paired_refit:
        metrics += (
            "hfen_roi",
            "hidden_lv_dice_3d",
            "hidden_mean_hd95_mm",
            "abs_lv_ef_err_oracle_pp",
            "abs_rv_ef_err_auto_pp",
            "abs_lv_edv_err_ml",
            "abs_lv_esv_err_ml",
        )
    for metric in metrics:
        a, b = methods
        changes = []
        for row in data["records"]:
            before, after = (row["methods"][k][metric] for k in (a, b))
            if before is not None and after is not None:
                changes.append(after - before)
        print(
            f"{branches[1]} - {branches[0]}: {metric}, n={len(changes)}/3, deltas={np.round(changes, 5)}",
            flush=True,
        )
    print("Verified 3/3. Private results:", dest / "reports.zip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", type=Path, help="Drive CARDIAC_CI_MRI folder containing phase431"
    )
    parser.add_argument("--run", action="store_true", help="Use CUDA. Default: cache check only.")
    parser.add_argument(
        "--paired-refit",
        action="store_true",
        help="Run the separate 4A.3.4 physical vs amplitude comparison.",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    if args.run and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU for the paired pilot, or omit --run for CPU preflight")
    inputs = project / "phase431" / "inputs"
    cache = inputs / "mnms"
    weights = inputs / "nnunet" / MEMBER
    dest = project / ("phase434" if args.paired_refit else "phase432") / "paired_t25"
    print("Checking cached Task027 and cohort. No Kaggle or Zenodo downloads.", flush=True)
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != NN_SHA:
        raise ValueError("Missing or inconsistent cached checkpoint. Check the phase431 folder.")
    expected, paths = plan(cache)
    print(
        f"Selected 3 cases. {len(paths)} files, {sum(paths.values()) / 1e6:.1f} MB from Drive.",
        flush=True,
    )
    if not args.run:
        print("Cache check passed. No reconstruction requested.", flush=True)
        return
    with tempfile.TemporaryDirectory(prefix="phase432-") as temp:
        root = Path(temp)
        for f, size in paths.items():
            target = root / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache / f, target)
            if target.stat().st_size != size:
                raise OSError(f"Incomplete local copy of {f}")
        local = find_mnms_cases(str(root), require_gt=True)
        if sorted(f"{c.dataset}_{c.case_id}" for c in local) != sorted(expected):
            raise ValueError("Staged cohort mismatch")
        print("Starting paired reconstruction on", torch.cuda.get_device_name(), flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.run_phase4a_4a3",
                "--dataset",
                "mnms",
                "--per-vendor",
                "1",
                "--mnms-root",
                str(root),
                "--device",
                "cuda",
                "--clinical",
                "--nnunet-cache",
                str(inputs / "nnunet"),
                "--steps",
                "30,30",
                "--phase-grid",
                "physical" if args.paired_refit else "paired",
                *(["--paired-refit"] if args.paired_refit else []),
                "--seg-normalization",
                "observed",
                "--modes",
                "multicoil_R8x",
                "--holdouts",
                "joint_spatiotemporal",
                "--resume",
                "--out-dir",
                str(dest),
                "--save-masks",
            ],
            check=True,
        )
    export(dest, expected, paired_refit=args.paired_refit)


if __name__ == "__main__":
    main()
