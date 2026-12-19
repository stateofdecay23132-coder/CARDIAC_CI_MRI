"""Run locked Phase 4A.3.1 blocks. Only small reports go into the export."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile

import torch

from scripts.phase431_data import stage, COHORT
from inr4d.models.nnunet2d import ensure_nnunet_acdc_2d_checkpoint

NN_SHA = "c8985f6e18b7738c2bd6c5c035717d7f8350b80b584d59313fe47658f58d3cd5"
MEMBER = "2d/Task027_ACDC/nnUNetTrainerV2__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model"
ALT = "https://zenodo.org/records/4003545/files/Task027_ACDC.zip?download=1"


def weights(cache):
    target = cache / MEMBER
    target.parent.mkdir(parents=True, exist_ok=True)
    manual = cache.parent / target.name
    if not target.exists() and not manual.exists():
        print("Checking Zenodo Task027 fold 0", flush=True)
        try:
            ensure_nnunet_acdc_2d_checkpoint(str(cache))
        except Exception as exc:
            print("Range unavailable:", type(exc).__name__, flush=True)
            with tempfile.TemporaryFile() as tmp:
                with urlopen(ALT, timeout=180) as resp:
                    shutil.copyfileobj(resp, tmp, 2**20)
                with zipfile.ZipFile(tmp) as zf, zf.open(MEMBER) as src, manual.with_suffix(".part").open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            os.replace(manual.with_suffix(".part"), manual)
    source = target if target.exists() else manual
    if hashlib.sha256(source.read_bytes()).hexdigest() != NN_SHA:
        raise ValueError(f"Unexpected Task027 fold 0 SHA256: {source}")
    if source != target:
        part = target.with_suffix(".part")
        shutil.copyfile(source, part)
        os.replace(part, target)
    print("Task027 SHA256 OK", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("drive", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--core", action="store_true")
    args = parser.parse_args()
    base = args.drive
    local = Path("/content/phase431_data")
    cache = base / "inputs/nnunet"
    if not args.prepare and not torch.cuda.is_available():
        raise RuntimeError("Select GPU in Colab or set PREPARE_ONLY")
    weights(cache)
    stage(base / "inputs/mnms", local)
    if args.prepare:
        return
    blocks = [("multicoil_R8x", "joint_spatiotemporal")]
    if args.extra:
        blocks += [(mode, split) for mode in ("multicoil_R8x", "magnitude")
                   for split in ("spatial_only", "leave_2of3_slices", "joint_spatiotemporal")
                   if (mode, split) not in blocks]
    for mode, split in blocks:
        core = args.core and mode == "multicoil_R8x"
        dest = base / "runs" / (mode + "_" + split + ("_core" if core else "_all"))
        print(dest, torch.cuda.get_device_name(), flush=True)
        cmd = [sys.executable, "-u", "-m", "scripts.run_phase4a_4a3", "--dataset", "mnms",
               "--per-vendor", "20", "--mnms-root", str(local), "--device", "cuda",
               "--clinical", "--nnunet-cache", str(cache), "--steps", "30,30",
               "--modes", mode, "--holdouts", split, "--resume", "--out-dir", str(dest),
               "--save-masks"]
        subprocess.run(cmd + (["--core"] if core else []), check=True)
        report = dest / "phase4a_4a3_dev.json"
        data = json.loads(report.read_text())
        if (not data["complete"] or data["completed_patients"] != 80
                or data["provenance"]["cohort_sha256"] != COHORT
                or data["provenance"]["weights_sha256"] != NN_SHA
                or len(data["records"]) != 80 or any(not r["methods"] for r in data["records"])):
            raise RuntimeError("Incomplete or mismatched report")
        with zipfile.ZipFile(dest / "reports.part", "w", zipfile.ZIP_DEFLATED) as z:
            for f in [report, dest / "PHASE4A_4A3_DEV_REPORT.md"]:
                z.write(f, f.name)
        os.replace(dest / "reports.part", dest / "reports.zip")
        print("80/80", dest / "reports.zip", flush=True)


if __name__ == "__main__":
    main()
