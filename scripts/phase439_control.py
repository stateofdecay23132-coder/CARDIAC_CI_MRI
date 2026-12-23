"""Three previously examined OCMR scans. CPU preparation, offline GPU control."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen
import zipfile

import numpy as np
import torch

from scripts import run_phase3h as h
from scripts.phase3_protocol import file_sha256, resume, seal
from inr4d.recon.vamp import llr_gd_vamp_recon, sure_llr_fista_recon

RAW = Path("results/phase3h_harmonic_sense/audit/phase3h_raw.json")
METHODS = ("fista", "harmonic", "vamp", "sure")
SPLITS = ("validation", "full")


def cases():
    rows = json.loads((h.ROOT / RAW).read_text())["records"]
    if [r["file"] for r in rows] != list(h.AUDIT) or any(r["acceleration"] != 8 for r in rows):
        raise ValueError("Unexpected R8 audit cohort")
    return rows


def package(root, dest):
    # Deterministic plain source files and a small reference JSON. No weights or scans.
    paths = [root / RAW]
    for folder in ("src/inr4d", "scripts"):
        paths.extend(sorted((root / folder).rglob("*.py")))
    with zipfile.ZipFile(dest, "w") as out:
        for path in paths:
            out.writestr(zipfile.ZipInfo(path.relative_to(root).as_posix()), path.read_bytes())


def locate(base, row):
    for folder in (base / "inputs", base.parent / "cache/ocmr",
                   base.parent.parent / "CARDIAC_CI_NRI/cache/ocmr"):
        path = folder / row["file"]
        if path.is_file() and file_sha256(path) == row["data_sha256"]:
            return path
    return None


def prepare(base, rows, expected):
    if torch.cuda.is_available():
        raise RuntimeError("Preparation runs on CPU only")
    inputs = base / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        print(f"Checking OCMR {i}/{len(rows)}", flush=True)
        if locate(base, row) is not None:
            print("Verified existing Drive cache", flush=True)
            continue
        name = row["file"]
        dest = inputs / name
        if dest.exists():
            raise ValueError("Existing input checksum mismatch. Preserved original file.")
        part = dest.with_suffix(".h5.part")
        print("CPU download from OCMR", flush=True)
        with urlopen("https://ocmr.s3.amazonaws.com/data/" + name, timeout=120) as src, part.open("wb") as f:
            shutil.copyfileobj(src, f, length=1024**2)
        if file_sha256(part) != row["data_sha256"]:
            raise ValueError("OCMR checksum mismatch")
        part.replace(dest)
    tmp = base / "sources.part"
    package(h.ROOT, tmp)
    if file_sha256(tmp) != expected:
        raise ValueError("Source mismatch")
    tmp.replace(base / "sources.zip")
    print("READY 3/3 — данные и код проверены. Теперь можно переключиться на GPU.", flush=True)


def solve_one(name, y, mask, maps, v, dev):
    if name in ("fista", "harmonic"):
        return h.solve(y, mask, maps, v, dev)[0]
    if name == "vamp":
        result = llr_gd_vamp_recon(y, mask, maps, v, patch_size=12, max_iter=16,
                                   cg_iters=6, n_hutch_probes=2, use_g_map=True, device=dev, seed=0)
    else:
        result = sure_llr_fista_recon(y, mask, maps, v, patch_size=12, max_iter=30,
                                      use_g_map=False, device=dev, seed=0)
    return {name: result["reconstructed"]}


def evaluate(sl, row, split, done, save, dev):
    mask, _ = h.make_vista_kt_mask(*sl.kspace.shape[1:], accel=8, pe_axis=0)
    train, val = h.val_split(mask)
    if (h.digest(mask) != row["mask_sha256"] or h.digest(train) != row["validation"]["train_sha256"]
            or h.digest(val) != row["validation"]["val_sha256"]):
        raise ValueError("Sampling or validation mask changed")
    validation = split == "validation"
    support = train if validation else mask
    y, w, maps, v = h.measure(sl.kspace, sl.noise_samples, support, dev)
    if validation:
        target = h.whiten_with(w, np.where(val[None], sl.kspace, 0))
    else:
        gt, proj, sense, roi = h.reference(h.whiten_with(w, sl.kspace), maps, dev)
    for method in METHODS:
        if method in done:
            continue
        print(split, method, flush=True)
        start = h.tick(dev)
        outputs = solve_one(method, y, support, maps, v, dev)
        seconds = h.tick(dev) - start
        for name, x in outputs.items():
            if not np.isfinite(x).all():
                raise FloatingPointError(name)
            if validation:
                metrics = dict(val_k_res=h._compute_dc_residual(x, target, val, maps, dev))
                key, tol = "val_k_res", .0005
            else:
                rss = h.rss_scores(h._rss_from_xhat(x, maps), gt, roi)
                metrics = dict(psnr_roi=rss["psnr_roi"], hfen_roi=rss["hfen_roi"],
                               **h.signal_scores(x, sense, proj, roi))
                key, tol = "psnr_roi", .05
            if not all(np.isfinite(list(metrics.values()))):
                raise FloatingPointError("Invalid metrics")
            if name in ("fista", "harmonic"):
                delta = metrics[key] - row["methods"][name][key]
                if abs(delta) > tol:
                    raise ValueError(f"STOP: {name} {key} drift {delta:+.6g} exceeds {tol}")
                metrics["baseline_delta"] = delta
            if name == "vamp" and not validation:
                metrics["vs_archived_vamp"] = {k: value - row["methods"][name][k]
                                                for k, value in metrics.items()}
            if name != "harmonic":
                metrics["seconds_including_refinement"] = seconds
            done[name] = metrics
            save()
            print(f"Saved {name} {key}={metrics[key]:.6f}", flush=True)


def run(base, rows, expected):
    if not torch.cuda.is_available():
        raise RuntimeError("Select GPU after READY 3/3")
    dest = base / "control.json"
    prov = dict(source=expected, scans=[r["data_sha256"] for r in rows], acceleration=8)
    data = resume(dest, prov) or dict(provenance=prov, results={}, complete=False)
    if data["complete"]:
        print("Already complete", dest)
        return

    def save():
        text = json.dumps(seal(data), allow_nan=False, indent=2)
        part = dest.with_suffix(".part")
        part.write_text(text)
        os.replace(part, dest)

    start = time.monotonic()
    paths = [locate(base, r) for r in rows]
    if None in paths:
        raise RuntimeError("Missing or changed input. Return to CPU preparation. No downloads on GPU.")
    dev = torch.device("cuda")
    for i, (path, row) in enumerate(zip(paths, rows), 1):
        result = data["results"].setdefault(row["field_group"], {})
        pending = [s for s in SPLITS if set(result.get(s, {})) != set(METHODS)]
        if not pending:
            continue
        print(f"GPU {i}/3 {row['field_group']}", flush=True)
        with tempfile.TemporaryDirectory() as temp:
            local = shutil.copyfile(path, Path(temp) / path.name)
            if file_sha256(local) != row["data_sha256"]:
                raise ValueError("Local input changed")
            sl = h.load_ocmr_h5(str(local))
            for split in pending:
                evaluate(sl, row, split, result.setdefault(split, {}), save, dev)
            del sl
        torch.cuda.empty_cache()
        print(f"Saved {i}/3, elapsed {time.monotonic()-start:.0f}s", flush=True)
    data["complete"] = True
    save()
    print("DONE 3/3", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    (prepare if args.prepare else run)(args.base, cases(), args.digest)
