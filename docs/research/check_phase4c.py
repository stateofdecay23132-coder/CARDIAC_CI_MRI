"""AI-assisted: offline verifier for Phase 4C (R18-R19) phantom and 10-patient ACDC tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTO = HERE / "PHASE4C_SPLINE_PROTOCOL_RU.md"
PHANTOM_JSON = HERE / "phase4c_phantom.json"
ACDC_JSON = HERE / "phase4c_acdc10.json"
REPORT = HERE / "PHASE4C_SPLINE_RESULTS_RU.md"

ALL_METHODS = (
    "linear_z_mag",
    "cubic_bspline_z_mag",
    "siren_4d",
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "svf_harmonic_cubic",
)
GEOM_METHODS = (
    "linear_z_mag",
    "cubic_bspline_z_mag",
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "svf_harmonic_cubic",
)
PAIRED_COMPS = (
    "svf_static",
    "svf_harmonic",
    "svf_cubic_static",
    "linear_z_mag",
    "cubic_bspline_z_mag",
    "siren_4d",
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
    for m in ALL_METHODS:
        r = t1["methods"][m]
        t1_rows.append(
            f"| `{m}` | {fmt(r['psnr_full'], '.2f')} | {fmt(r['psnr_roi'], '.2f')} "
            f"| {fmt(r['ssim_roi'], '.4f')} | {fmt(r['hfen_roi'], '.4f')} "
            f"| {fmt(r['hidden_lv_dice_3d'], '.4f')} | {fmt(r['signed_lv_edv_err_ml'], '+.2f')} "
            f"| {fmt(r['abs_lv_ef_err_pp'], '.2f')} | {fmt(r['diagnostics']['total_seconds'], '.1f')} |"
        )

    t2_rows = []
    for m in ALL_METHODS:
        s = t2["summary"][m]
        im = s["image"]
        gm = s["geom"]
        if gm is not None:
            g_cols = (
                f"{fmt(gm['hidden_mean_dice_3d'], '.4f')} | {fmt(gm['hidden_myo_dice_3d'], '.4f')} "
                f"| {fmt(gm['signed_lv_edv_err_ml'], '+.2f')} | {fmt(gm['abs_lv_edv_err_ml'], '.2f')} "
                f"| {fmt(gm['abs_lv_esv_err_ml'], '.2f')} | {fmt(gm['abs_lv_ef_err_pp'], '.2f')}"
            )
        else:
            g_cols = "— | — | — | — | — | —"
        t2_rows.append(
            f"| `{m}` | {fmt(im['psnr_full'], '.3f')} | {fmt(im['psnr_roi'], '.3f')} "
            f"| {fmt(im['ssim_roi'], '.4f')} | {fmt(im['hfen_roi'], '.4f')} "
            f"| {g_cols} | {fmt(s['mean_total_seconds'], '.1f')} |"
        )

    paired_rows = []
    for comp in PAIRED_COMPS:
        p = t2["paired"][f"svf_harmonic_cubic_minus_{comp}"]
        ps = p["psnr_full"]
        ss = p["ssim_roi"]
        if comp in GEOM_METHODS:
            edv = p["abs_lv_edv_err_ml"]
            ef = p["abs_lv_ef_err_pp"]
            edv_s = f"{fmt(edv['mean'], '+.2f')} ({edv['wins_neg']}/10)"
            ef_s = f"{fmt(ef['mean'], '+.2f')} ({ef['wins_neg']}/10)"
        else:
            edv_s = "—"
            ef_s = "—"
        paired_rows.append(
            f"| `svf_harmonic_cubic − {comp}` | {fmt(ps['mean'], '+.3f')} ({ps['wins_pos']}/10) "
            f"| [{fmt(ps['ci95'][0], '+.3f')}; {fmt(ps['ci95'][1], '+.3f')}] "
            f"| {fmt(ss['mean'], '+.4f')} ({ss['wins_pos']}/10) | {edv_s} | {ef_s} |"
        )

    return {"tier1": t1_rows, "tier2": t2_rows, "paired": paired_rows}


def audit() -> None:
    t1 = json.loads(PHANTOM_JSON.read_bytes())
    t2 = json.loads(ACDC_JSON.read_bytes())
    check(
        digest(PHANTOM_JSON) == "cc58ae5f10418de3c79819019a662b4cb75340104a9cd1414870c2099f0b0e4e",
        "phase4c_phantom.json changed",
    )
    check(
        digest(ACDC_JSON) == "339ebfc75ab164d9e7974834eb485d14784097cc85fe70f6a027c60a46579bb8",
        "phase4c_acdc10.json changed",
    )
    proto_sha = digest(PROTO)
    check(t1["protocol_sha256"] == proto_sha, "Tier 1 protocol SHA mismatch")
    check(t2["protocol_sha256"] == proto_sha, "Tier 2 protocol SHA mismatch")
    check(len(t2["records"]) == 10, "Expected 10 ACDC patients")
    check("patient051" not in t2["cohort"], "Forbidden patient051 present")

    # Verify bounded numerical folding (< 1e-6) and finite numbers across all records
    for m in ALL_METHODS:
        check(math.isfinite(t1["methods"][m]["psnr_full"]), f"Nonfinite Tier 1 {m}")
        check(math.isfinite(t2["summary"][m]["image"]["psnr_full"]), f"Nonfinite Tier 2 {m}")
        check(t2["summary"][m]["max_folding_frac"] <= 1e-6, f"Excessive folding in {m}")

    # Recompute mean summary directly from per-patient records
    for m in ALL_METHODS:
        mean_psnr = sum(r["methods"][m]["image"]["psnr_full"] for r in t2["records"]) / 10.0
        check(abs(mean_psnr - t2["summary"][m]["image"]["psnr_full"]) <= 1e-10, f"Summary drift {m}")

    report_text = REPORT.read_text(encoding="utf-8")
    tables = build_tables(t1, t2)
    for sec, rows in tables.items():
        for line in rows:
            check(line in report_text, f"Missing or stale {sec} row in {REPORT.name}: {line}")

    total_rows = sum(len(v) for v in tables.values())
    print(
        f"{total_rows} Phase 4C table rows verified. "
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
