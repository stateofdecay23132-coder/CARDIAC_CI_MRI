"""AI-assisted: offline verifier for Phase 4C.1 (R20-R21) honest volumetry tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTO = HERE / "PHASE4C1_PROTOCOL_RU.md"
PHANTOM_JSON = HERE / "phase4c1_phantom.json"
ACDC_JSON = HERE / "phase4c1_acdc10.json"
REPORT = HERE / "PHASE4C1_RESULTS_RU.md"

EXPECTED_PHANTOM_SHA = "6fb3ccccb854e354c717ed40f25249b6c5bd413418c1ba6f147b122b7e85f837"
EXPECTED_ACDC_SHA = "20c30115b08c1ad6f279c2851196bf3e52350b6a1eb5cead792354d297a343a8"

METHODS_4C1 = (
    "linear_sdf_z",
    "cubic_sdf_z",
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "svf_harmonic_cubic",
)
PAIRED_COMPS = (
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "linear_sdf_z",
    "cubic_sdf_z",
)


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fmt(x: float, spec: str) -> str:
    return format(x, spec).replace("-", "−").replace(".", ",")


def build_tables(t1: dict, t2: dict) -> dict[str, list[str]]:
    t1_rows = []
    for m in METHODS_4C1:
        r = t1["methods"][m]
        d = r["diagnostics"]
        t1_rows.append(
            f"| `{m}` | {fmt(r['psnr_full'], '.2f')} | {fmt(r['psnr_roi'], '.2f')} "
            f"| {fmt(r['ssim_roi'], '.4f')} | {fmt(r['hfen_roi'], '.4f')} "
            f"| {fmt(r['hidden_lv_dice_3d'], '.4f')} | {fmt(r['signed_lv_edv_err_ml'], '+.2f')} "
            f"| {fmt(r['abs_lv_ef_err_pp'], '.2f')} | {fmt(d['synth_min_cell_det_j'], '+.3f')} "
            f"| {fmt(d['total_seconds'], '.1f')} |"
        )

    t2_rows = []
    for m in METHODS_4C1:
        s = t2["summary"][m]
        im = s["image"]
        gm = s["geom"]
        t2_rows.append(
            f"| `{m}` | {fmt(im['psnr_full'], '.3f')} | {fmt(im['psnr_roi'], '.3f')} "
            f"| {fmt(im['ssim_roi'], '.4f')} | {fmt(im['hfen_roi'], '.4f')} "
            f"| {fmt(gm['hidden_mean_dice_3d'], '.4f')} | {fmt(gm['hidden_lv_dice_3d'], '.4f')} "
            f"| {fmt(gm['signed_lv_edv_err_ml'], '+.2f')} | {fmt(gm['abs_lv_edv_err_ml'], '.2f')} "
            f"| {fmt(gm['abs_lv_esv_err_ml'], '.2f')} | {fmt(gm['abs_lv_ef_err_pp'], '.2f')} "
            f"| {fmt(s['min_det_j'], '+.3f')} | {fmt(s['min_cell_det_j'], '+.3f')} "
            f"| {fmt(s['mean_total_seconds'], '.1f')} |"
        )

    paired_rows = []
    for comp in PAIRED_COMPS:
        p = t2["paired"][f"svf_harmonic_cubic_minus_{comp}"]
        ps = p["psnr_full"]
        md = p["hidden_mean_dice_3d"]
        edv = p["abs_lv_edv_err_ml"]
        esv = p["abs_lv_esv_err_ml"]
        ef = p["abs_lv_ef_err_pp"]
        paired_rows.append(
            f"| `svf_harmonic_cubic − {comp}` "
            f"| {fmt(ps['mean'], '+.3f')} ({ps['wins_pos']}/10) "
            f"| {fmt(md['mean'], '+.4f')} ({md['wins_pos']}/10) "
            f"| {fmt(edv['mean'], '+.2f')} ({edv['wins_neg']}/10) "
            f"[{fmt(edv['ci95'][0], '+.2f')}; {fmt(edv['ci95'][1], '+.2f')}] "
            f"| {fmt(esv['mean'], '+.2f')} ({esv['wins_neg']}/10) "
            f"| {fmt(ef['mean'], '+.2f')} ({ef['wins_neg']}/10) "
            f"[{fmt(ef['ci95'][0], '+.2f')}; {fmt(ef['ci95'][1], '+.2f')}] |"
        )

    return {"tier1": t1_rows, "tier2": t2_rows, "paired": paired_rows}


def audit() -> None:
    t1 = json.loads(PHANTOM_JSON.read_bytes())
    t2 = json.loads(ACDC_JSON.read_bytes())
    check(digest(PHANTOM_JSON) == EXPECTED_PHANTOM_SHA, "phase4c1_phantom.json changed")
    check(digest(ACDC_JSON) == EXPECTED_ACDC_SHA, "phase4c1_acdc10.json changed")
    proto_sha = digest(PROTO)
    check(t1["protocol_sha256"] == proto_sha, "Tier 1 protocol SHA mismatch")
    check(t2["protocol_sha256"] == proto_sha, "Tier 2 protocol SHA mismatch")
    check(len(t2["records"]) == 10, "Expected 10 ACDC patients")
    check("patient051" not in t2["cohort"], "Forbidden patient051 present")

    # Verify GT self-check on Tier 1 clean phantom
    gt_sc = t1["gt_self_check"]
    check(abs(gt_sc["edv_err_ml"]) < 0.05, f"GT phantom EDV self-check failed: {gt_sc}")
    check(abs(gt_sc["esv_err_ml"]) < 0.05, f"GT phantom ESV self-check failed: {gt_sc}")
    check(gt_sc["dice"] > 0.999, f"GT phantom Dice self-check failed: {gt_sc}")

    # Recompute mean summary & min cell-Jacobian directly from per-patient records
    for m in METHODS_4C1:
        check(math.isfinite(t1["methods"][m]["psnr_full"]), f"Nonfinite Tier 1 {m}")
        check(math.isfinite(t2["summary"][m]["image"]["psnr_full"]), f"Nonfinite Tier 2 {m}")
        mean_psnr = sum(r["methods"][m]["image"]["psnr_full"] for r in t2["records"]) / 10.0
        check(abs(mean_psnr - t2["summary"][m]["image"]["psnr_full"]) <= 1e-10, f"Summary PSNR drift {m}")
        mean_edv = sum(r["methods"][m]["geom"]["abs_lv_edv_err_ml"] for r in t2["records"]) / 10.0
        check(abs(mean_edv - t2["summary"][m]["geom"]["abs_lv_edv_err_ml"]) <= 1e-10, f"Summary EDV drift {m}")
        min_cj = min(r["methods"][m]["diagnostics"]["synth_min_cell_det_j"] for r in t2["records"])
        check(abs(min_cj - t2["summary"][m]["min_cell_det_j"]) <= 1e-12, f"Summary min_cell_det_j drift {m}")

    report_text = REPORT.read_text(encoding="utf-8")
    tables = build_tables(t1, t2)
    for sec, rows in tables.items():
        for line in rows:
            check(line in report_text, f"Missing or stale {sec} row in {REPORT.name}: {line}")

    total_rows = sum(len(v) for v in tables.values())
    print(
        f"{total_rows} Phase 4C.1 table rows verified. "
        f"Tier1={t1['passes_tier1']}, Tier2={t2['passes_tier2']}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-tables", action="store_true")
    args = parser.parse_args()
    if args.print_tables:
        print("PHANTOM_SHA:", digest(PHANTOM_JSON))
        print("ACDC_SHA:", digest(ACDC_JSON))
        tables = build_tables(
            json.loads(PHANTOM_JSON.read_bytes()),
            json.loads(ACDC_JSON.read_bytes()),
        )
        for sec, rows in tables.items():
            print(f"=== {sec.upper()} ===")
            print("\n".join(rows))
    else:
        audit()


if __name__ == "__main__":
    main()
