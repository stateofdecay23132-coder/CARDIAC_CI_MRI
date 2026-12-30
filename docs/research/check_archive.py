"""AI-assisted: verify archived signal comparisons and automatic reference area curves.

Run with Python >=3.10. This script only reads summary tables and needs no ML stack.
"""

import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocmr_comparison import EXCLUDED, LOCK, REGIMES

RESULTS = LOCK.parents[1]
CURVES = ("lv_curve_cm2", "myo_curve_cm2", "rv_curve_cm2")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def records(path, n=36):
    doc = json.loads(path.read_bytes())
    require(
        doc["n_completed"] == doc["n_total"] == len(doc["records"]) == n, "Incomplete " + path.name
    )
    rows = {(r["file"], r.get("regime")): r for r in doc["records"]}
    require(len(rows) == n, "Duplicate " + path.name)
    if n == 36:
        rows = {f: record for (f, _), record in rows.items()}
    return doc.get("provenance", {}), rows


def pixels(ref, dy, dx, t):
    result = {}
    for key in CURVES:
        counts = [a * 100 / (dy * dx) for a in ref[key]]
        require(
            len(counts) == t and all(z >= 0 and abs(z - round(z)) < 0.05 for z in counts),
            "Area is not an integer pixel count within spacing precision",
        )
        result[key] = list(map(round, counts))
    lv = result[CURVES[0]]
    ed, es = lv.index(max(lv)), lv.index(min(lv))
    require([ref["ed_frame"], ref["es_frame"]] == [ed, es], "Frame mismatch")
    require(
        math.isclose(ref["lv_fac_pct"], 100 * (max(lv) - min(lv)) / max(lv), abs_tol=1e-7),
        "FAC mismatch",
    )
    return result


def audit():
    _, a = records(RESULTS / "phase3a_ocmr_downstream/phase3a_ocmr_downstream_raw.json")
    pd, d = records(RESULTS / "phase3d_promptmr_prospective/phase3d_retro_raw.json")
    _, g = records(RESULTS / "phase3g_adaptive_step/phase3g_raw.json")
    ph, h = records(LOCK / "phase3h_raw.json", 72)
    require(pd["nnunet_ckpt_sha256"] == ph["nnunet_ckpt"], "nnU-Net checksum differs")
    require(a.keys() == d.keys() == g.keys(), "Cohorts differ")
    require(set(h) == {(f, r) for f in d for r in REGIMES}, "Incomplete regime pairing")
    diffs = {key: [] for key in CURVES}
    alerts = []
    mismatched = set()
    old_frame = 0
    for f in sorted(d):
        old = d[f]["gt_ref"]
        ref = h[f, REGIMES[0]]["diagnostic"]["clinical_reference"]
        for r in REGIMES:
            require(h[f, r]["diagnostic"]["clinical_reference"] == ref, "Reference changed with R")
            require(
                h[f, r]["mask_sha256"]
                == d[f]["runs"][r]["mask_sha256"]
                == g[f]["runs"][r]["mask_sha256"],
                "Sampling mismatch",
            )
        for k in (*CURVES, "lv_fac_pct", "ed_frame", "es_frame"):
            require(ref[k] == g[f]["gt_ref"][k], "3G/3H reference mismatch")
        old_frame += any(ref[k] != a[f]["gt_ref"][k] for k in ("ed_frame", "es_frame"))
        geom = (*d[f]["spacing_yx_mm"], d[f]["shape"][-1])
        left, right = pixels(old, *geom), pixels(ref, *geom)
        for key in CURVES:
            for t, (i, j) in enumerate(zip(left[key], right[key], strict=True)):
                if i != j:
                    mismatched.add(f)
                    diffs[key].append((f, t, i, j))
        if (
            ref["ed_frame"] != old["ed_frame"]
            or ref["es_frame"] != old["es_frame"]
            or abs(ref["lv_fac_pct"] - old["lv_fac_pct"]) > 0.1
        ):
            alerts.append((f, old, ref))
    print("3G vs 3H: identical area curves, frames and LV FAC for 36 scans.")
    print("3A vs 3H: scans with an ED or ES discrepancy:", old_frame)
    print("3D vs 3H: scans with any area difference:", len(mismatched))
    for k, v in diffs.items():
        print(
            k,
            "scans",
            len({f for f, *_ in v}),
            "frames",
            len(v),
            "largest absolute difference in pixels",
            max((abs(j - i) for _, _, i, j in v), default=0),
        )
    for f, before, after in alerts:
        print(
            f,
            "3D -> 3H, LV counts:",
            [(t, i, j) for name, t, i, j in diffs[CURVES[0]] if name == f],
        )
        for label, r in (("3D", before), ("3H", after)):
            print(f"  {label} ED={r['ed_frame']} ES={r['es_frame']} FAC={r['lv_fac_pct']:.6f}%")
    names = sorted(set(d) - EXCLUDED)
    require(len(names) == 32, "Expected 32")
    metrics = (
        "sense_psnr_roi",
        "complex_psnr",
        "sense_hfen_roi",
        "val_k_res",
        "mean_dice_edes",
        "lv_myo_hd95_mm",
        "abs_lv_fac_err_auto_pp",
    )
    archive = json.loads((LOCK / "phase3h_summary.json").read_bytes())["groups"]
    for r in REGIMES:
        group = archive[r]["unseen_by_3h"]["harmonic-fista"]
        for key in metrics:
            pairs = [h[f, r]["methods"] for f in names]
            deltas = [row["harmonic"][key] - row["fista"][key] for row in pairs]
            require(math.isclose(mean(deltas), group[key]["delta"], abs_tol=1e-9), key)
            print(f"{r} H-FISTA {key}: {mean(deltas):+.6f}, n={len(deltas)}")


if __name__ == "__main__":
    audit()
