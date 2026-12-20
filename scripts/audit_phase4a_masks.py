"""Read-only ED/ES audit of private Phase 4A mask ZIPs. Only aggregate output.

Pass a joint or spatial masks ZIP and --checkpoint PATH, or the paired T=25
ZIP with its embedded report. No extraction, NIfTI files, torch or inference.
ED/ES labels alone cannot verify automatic frame selection over a full cycle.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _counts(a):
    # [z, time, class] with ACDC codes RV=1, myocardium=2, LV=3.
    _check(a.dtype.kind in "iu" and a.min() >= 0 and a.max() <= 3, "Invalid mask labels")
    return np.stack([(a == i).sum((0, 1)) for i in (1, 2, 3)], axis=-1)


def _ef(counts, ml):
    ed, es = map(float, counts)
    return 100 * (1 - es / ed) if ed * ml > .001 else np.nan


def _scalar(value, expected, key):
    if np.isfinite(expected):
        _check(value is not None and abs(value - expected) <= 1e-8, "Mismatch in " + key)
    else:
        _check(value is None or np.isnan(value), "Expected undefined " + key)


def _endpoints(entry, ref, pred, ml, totals, cycle=None):
    for label, code in (("lv", 2), ("rv", 0)):
        gt = _ef(ref[:, code], ml)
        err = _ef(pred[:, code], ml) - gt
        _scalar(entry[f"gt_{label}_ef"], gt, "reference EF")
        _scalar(entry[f"abs_{label}_ef_err_oracle_pp"], abs(err), "expert-frame EF error")
        totals["reference_and_oracle_ef_checks"] += 2
        if cycle is None:
            continue
        # Both chambers are evaluated at the algorithm's LV extrema.
        ed, es = int(cycle[:, 2].argmax()), int(cycle[:, 2].argmin())
        _check((entry["ed_auto"], entry["es_auto"]) == (ed, es), "Automatic frame mismatch")
        err = _ef(cycle[[ed, es], code], ml) - gt
        _scalar(entry[f"signed_{label}_ef_err_auto_pp"], err, "signed automatic EF error")
        _scalar(entry[f"abs_{label}_ef_err_auto_pp"], abs(err), "absolute automatic EF error")
        totals["automatic_ef_checks"] += 2


def _support(entry, ref, pred, prefix, totals):
    missing = int(((ref > 0) & (pred == 0)).sum())
    extra = int(((ref == 0) & (pred > 0)).sum())
    _check(entry[prefix + "missing_seg_count"] == missing, "Miss count mismatch")
    _check(entry[prefix + "gt_nonempty_count"] == int((ref > 0).sum()), "Denominator mismatch")
    if prefix + "extra_seg_count" in entry:
        _check(entry[prefix + "extra_seg_count"] == extra, "Spurious surface count mismatch")
    valid = not (missing or extra) and np.any(ref > 0)
    hd = entry[prefix + "mean_hd95_mm"]
    _check(bool(entry[prefix + "hd95_all_detected"]) == valid, "Surface validity mismatch")
    _check((hd is not None and np.isfinite(hd)) == valid, "Inconsistent HD95 availability")
    totals[prefix + "class_frames"] += ref.size
    totals[prefix + "missed"] += missing
    totals[prefix + "extra"] += extra
    totals[prefix + "valid_hd95_records"] += int(valid)


def _verify_case(row, masks, profiles, totals):
    gt = masks["gt"]
    hidden, frames = masks["z_hidden"], masks["frames"]
    _check(gt.ndim == 4 and gt.shape[-1] == 2 and frames.shape == (2,)
           and frames.dtype.kind in "iu" and min(frames) >= 0 and frames[0] != frames[1],
           "Expected distinct ED/ES frames")
    _check(hidden.dtype.kind in "iu" and hidden.ndim == 1 and hidden.size
           and np.all(hidden[1:] > hidden[:-1]) and hidden[0] >= 0 and hidden[-1] < gt.shape[2]
           and np.array_equal(hidden, row["z_hid_idx"]), "Hidden indices mismatch")
    _check(sorted(row["z_obs_idx"] + hidden.tolist()) == list(range(gt.shape[2])),
           "Incomplete or overlapping slice partition")
    spacing = masks["spacing_yxz"].astype(float)
    _check(spacing.shape == (3,) and np.isfinite(spacing).all() and min(spacing) > 0, "Invalid grid")
    ml = spacing.prod() / 1000
    ref = _counts(gt)
    methods = dict(row["methods"], control=row["full_1x_gt_img"])
    _check(set(masks) == set(methods) | {"gt", "frames", "spacing_yxz", "z_hidden"},
           "Mask archive does not cover exactly the reported methods")
    if profiles is not None:
        _check(tuple(profiles["classes"]) == ("rv", "myo", "lv")
               and np.array_equal(profiles["spacing_yxz"], spacing)
               and np.array_equal(profiles["z_hidden"], hidden), "Profile geometry mismatch")
    for name, entry in methods.items():
        a = masks[name]
        _check(a.shape == gt.shape and np.array_equal(frames, [entry["ed_gt"], entry["es_gt"]]),
               "Reference frame or grid mismatch")
        pred = _counts(a)
        cycle = None
        if profiles is not None:
            counts = profiles[name]
            _check(counts.ndim == 3 and counts.shape[0] == gt.shape[2] and counts.shape[2] == 3
                   and counts.dtype.kind in "iu" and counts.min() >= 0
                   and counts.sum(-1).max() <= gt.shape[0] * gt.shape[1]
                   and max(frames) < counts.shape[1] and np.array_equal(counts[:, frames], pred),
                   "Cycle profile does not match ED/ES masks")
            cycle = counts.sum(0)
        _endpoints(entry, ref.sum(0), pred.sum(0), ml, totals, cycle)
        _support(entry, ref.sum(0), pred.sum(0), "", totals)
        _support(entry, ref[hidden].sum(0), pred[hidden].sum(0), "hidden_", totals)
        totals["method_records_including_control"] += 1


def audit(archive, checkpoint=None):
    totals = Counter()
    with zipfile.ZipFile(archive) as z:
        if checkpoint is None:
            reports = [f for f in z.namelist() if Path(f).name == "phase4a_4a3_dev.json"]
            _check(len(reports) == 1, "Supply the matching --checkpoint for a mask-only ZIP")
            records = json.loads(z.read(reports[0]))["records"]
        else:
            records = json.loads(Path(checkpoint).read_bytes())["records"]
        ids = {r["patient"] for r in records}
        _check(ids and len(records) == len(ids), "Expected one record per patient")
        entries = [p for p in z.namelist() if p.endswith(".npz")]
        files = {}
        for path in entries:
            key = ("profiles" if Path(path).parent.name == "profiles" else "masks", Path(path).stem)
            _check(key not in files, "Duplicate mask or profile file")
            files[key] = path
        for kind in ("masks", "profiles"):
            found = {pid for folder, pid in files if folder == kind}
            _check(found == ids or (kind == "profiles" and not found), "Archive/checkpoint mismatch")
        for row in records:
            arrays = {}
            for kind in ("masks", "profiles"):
                path = files.get((kind, row["patient"]))
                if path is None:
                    continue
                data = z.read(path)
                expected = row.get("artifact_sha256", {}).get(kind)
                if expected is not None:
                    _check(hashlib.sha256(data).hexdigest() == expected, "Artifact digest mismatch")
                    totals["verified_artifact_hashes"] += 1
                with np.load(BytesIO(data), allow_pickle=False) as snapshot:
                    _check(len(set(snapshot.files)) == len(snapshot.files), "Duplicate array in snapshot")
                    arrays[kind] = dict(snapshot)
            _verify_case(row, arrays["masks"], arrays.get("profiles"), totals)
            totals["cases"] += 1
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.checkpoint), indent=2, allow_nan=False))
