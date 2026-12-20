"""Read-only Phase 3D/G/H audit. No HDF5, inference, internet or result writes.

Run from the repository root with python -m scripts.audit_phase3h_frozen.
The unit is a scan, not an independently verified patient. All differences
are first method minus second, with no noise-floor correction.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json

import numpy as np

from scripts import run_phase3h as run
from scripts import phase3h_report as report


ROOT = run.ROOT / "results" / "phase3h_harmonic_sense"
RAW_SHA256 = {
    "locked": "53e9904a3d55062b946a658e04c0d5196d674649991b0b42cf638fa6eb4be0ec",
    "audit": "efddcefcb41e734b11b977812e7960d399da306470d8c8914fcc15745808e391",
}


def _records(cohort):
    path = ROOT / cohort / "phase3h_raw.json"
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != RAW_SHA256[cohort]:
        raise ValueError("Phase 3H raw input changed")
    expected = json.loads(path.read_text(encoding="utf-8"))["provenance"]
    raw = run.protocol.resume(path, expected)
    records = raw["records"]
    tasks = [[r["file"], r["acceleration"]] for r in records]
    if (expected["cohort"] != cohort or expected["nnunet_ckpt"] != run.NN_SHA
            or expected["data_locks"] != {p.name: sha for p, sha in run.LOCKS.items()}
            or expected["tasks"] != tasks or len(set(map(tuple, tasks))) != len(tasks)
            or len(records) != raw["n_completed"] or len(records) != raw["n_total"]):
        raise ValueError("Incomplete, duplicate or incompatible Phase 3H tasks")
    return records


def _verify_support(row, d, g):
    _, h, w, t = d["shape"]
    acc = row["acceleration"]
    mask, actual = run.make_vista_kt_mask(h, w, t, accel=acc, pe_axis=0)
    key = f"R{acc}x_vista"
    saved, base = run.check_lock(d, g, mask, d["shape"], key)
    training, held = run.val_split(mask)
    val = row["validation"]
    if (row["regime"] != key or row["mask_sha256"] != run.digest(mask)
            or not np.isclose(row["r_eff"], actual, rtol=0, atol=1e-12)
            or np.any(training & held) or not np.array_equal(training | held, mask)
            or np.any(training.any((1, 2)) & held.any((1, 2)))
            or val["train_sha256"] != run.digest(training) or val["val_sha256"] != run.digest(held)
            or val["n_val"] != int(held.sum()) or not val["n_val"]):
        raise ValueError("VISTA or held-out support mismatch")
    methods = row["methods"]
    if any(methods[k]["val_k_res"] != val[k] for k in ("harmonic", "fista")):
        raise ValueError("Stored validation score differs from per-method record")
    for k, v in methods["prompt"].items():
        if (v is None and not np.isfinite(saved[k])) or v == saved[k]:
            continue
        raise ValueError("Copied PromptMR+ score differs from Phase 3D")
    return saved, base


def _verify_fac(reference):
    lv = np.asarray(reference["lv_curve_cm2"], dtype=float)
    if (not np.isfinite(lv).all() or lv.max() <= .5
            or lv.argmax() != reference["ed_frame"] or lv.argmin() != reference["es_frame"]
            or abs(100 * (1 - lv.min() / lv.max()) - reference["lv_fac_pct"]) > 1e-10):
        raise ValueError("Inconsistent reference LV curve, ED/ES or FAC")


def _summarize(rows):
    keys = ("frames_match", "edes_areas_match", "curves_match", "masks_verified")
    agreed = {k: sum(r["agreement"][k] for r in rows) for k in keys}
    pairs = {
        "harmonic-fista": ("sense_psnr_roi", "complex_psnr", "sense_hfen_roi", "val_k_res",
                           "mean_dice_edes", "abs_lv_fac_err_auto_pp"),
        "harmonic-prompt": ("psnr_roi", "hfen_roi", "mean_dice_edes", "lv_myo_hd95_mm",
                            "abs_lv_fac_err_auto_pp", "abs_lv_fac_err_oracle_pp"),
    }
    contrasts = {key: {metric: report.paired(rows, *key.split("-"), metric) for metric in metrics}
                 for key, metrics in pairs.items()}
    return dict(n=len(rows), phase3d_reference=agreed,
                phase3g_matching_curves=sum(r["g_curves_match"] for r in rows),
                common_reference=contrasts)


def audit():
    d, g = run.locked(run.P3D), run.locked(run.P3G)
    raw = _records("locked")
    if (set(d) != set(g) or Counter(r["file"] for r in raw) != Counter({k: 2 for k in d})
            or {r["acceleration"] for r in raw} != {8, 12}):
        raise ValueError("Mismatched scan sets")
    hashes, diffs, groups = {}, [], {8: [], 12: []}
    for row in raw:
        name = row["file"]
        if hashes.setdefault(name, row["data_sha256"]) != row["data_sha256"]:
            raise ValueError("Different raw acquisition across accelerations")
        pm, base = _verify_support(row, d[name], g[name])
        ref = row["diagnostic"]["clinical_reference"]
        for src in (d[name]["gt_ref"], g[name]["gt_ref"], ref):
            _verify_fac(src)
        corrected, agreement = report.archived_prompt(pm, d[name]["gt_ref"], ref)
        new = dict(row["methods"], prompt=corrected)
        diffs.append([new["fista"]["psnr_roi"] - base["fixed_0.50"]["psnr_roi"],
                      new["fista"]["val_k_res"] - base["adaptive_step"]["val_k_res"]["0.5"]])
        if name not in (*run.DEV, *run.CHECK):
            groups[row["acceleration"]].append(dict(methods=new, agreement=agreement,
                g_curves_match=report.reference_agreement(g[name]["gt_ref"], ref)["curves_match"]))
    replays = _records("audit")
    for row in replays:
        name = row["file"]
        _verify_support(row, d[name], g[name])
        if row["data_sha256"] != hashes[name] or "prompt_replay" not in row["methods"]:
            raise ValueError("Mismatched replay acquisition or missing live prediction")
    return dict(verified_locked_tasks=len(raw), distinct_data_digests=len(set(hashes.values())),
                max_abs_fista_vs_3g=dict(zip(("psnr_roi", "valK"), np.abs(diffs).max(0).tolist())),
                separate_replay_tasks=len(replays),
                replay_tasks_outside_dev_and_check=sum(r["file"] not in (*run.DEV, *run.CHECK)
                                                        for r in replays),
                unseen_by_3h={f"R{a}x": _summarize(v) for a, v in groups.items()})


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
