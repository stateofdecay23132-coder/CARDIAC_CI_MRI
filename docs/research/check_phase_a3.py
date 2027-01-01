"""AI-assisted: offline verifier for Stage A3 held-out OCMR (R8x_vista) tables and GO verdict."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTO = HERE / "A3_OCMR_HELD_OUT_PROTOCOL_RU.md"
COHORT = HERE / "a3_ocmr_cohort.json"
RESULTS_JSON = HERE / "a3_ocmr_results.json"
REPORT = HERE / "A3_OCMR_HELD_OUT_RESULTS_RU.md"

EXPECTED_RESULTS_SHA = "8652d4f617265119df25026ecc3a80f6d02562d73f27e550b8ed13872e201443"
EXPECTED_PROTO_SHA = "5883344d1ea46f2612922d1db7253590817a1e7f06e8afb4e5666cff3aed8965"

ARMS_ORDER = ("F36", "F72", "QT", "D", "H_space_only", "H_time_only", "H", "PromptMR+")
PAIRED_ORDER = ("D", "F72", "QT", "F36", "H_space_only", "H_time_only")


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fmt(x: float, spec: str) -> str:
    return format(x, spec).replace("-", "−").replace(".", ",")


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def _boot_ci(vals: list[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float, int]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi), int(np.sum(arr > 0.0))


def build_tables(data: dict, cohort: dict) -> dict[str, list[str]]:
    r8 = data["records"]["R8x_vista"]
    s8 = data["summaries"]["R8x_vista"]
    field_map = {r["file"]: r["field_t"] for r in cohort["records"]}
    valid_names = [f for f in sorted(r8) if not r8[f].get("excluded") and r8[f].get("myo_valid")]
    valid = [r8[f] for f in valid_names]

    arms_rows = []
    for arm in ARMS_ORDER:
        scs = [r["scores"][arm] for r in valid]
        clins = [s["clinical"] for s in scs]
        if arm == "PromptMR+":
            myo_s = "—"
            valk = "—"
            hfen = fmt(_mean([s["myo_rss_hfen"] for s in scs]), ".4f")
        else:
            myo_s = fmt(_mean([s["myo_sense_psnr"] for s in scs]), ".3f")
            valk = fmt(_mean([s["valK"] for s in scs]), ".4f")
            hfen = fmt(_mean([s["myo_hfen"] for s in scs]), ".4f")
        myo_r = fmt(_mean([s["myo_rss_psnr"] for s in scs]), ".3f")
        dice = fmt(_mean([c["mean_dice_edes"] for c in clins]), ".4f")
        myo_d = fmt(_mean([c["myo_dice_edes"] for c in clins]), ".4f")
        hd95 = fmt(_mean([c["lv_myo_hd95_mm"] for c in clins]), ".2f")
        fac = fmt(_mean([c["abs_lv_fac_err_auto_pp"] for c in clins]), ".2f")
        arms_rows.append(
            f"| `{arm}` | {myo_s} | {myo_r} | {hfen} | {valk} | {dice} | {myo_d} | {hd95} | {fac} |"
        )

    paired_rows = []
    for comp in PAIRED_ORDER:
        p = s8["paired_H_minus"][comp]
        ps = p["myo_sense_psnr"]
        hf = p["myo_hfen"]
        dc = p["myo_dynamic_complex_psnr"]
        vk = p["valK"]
        paired_rows.append(
            f"| `H − {comp}` "
            f"| {fmt(ps['mean'], '+.3f')} ({ps['wins_pos']}/12) "
            f"[{fmt(ps['ci95'][0], '+.3f')}; {fmt(ps['ci95'][1], '+.3f')}] "
            f"| {fmt(hf['mean'], '+.4f')} ({hf['wins_neg']}/12) "
            f"| {fmt(dc['mean'], '+.3f')} ({dc['wins_pos']}/12) "
            f"| {fmt(vk['mean'], '+.4f')} ({vk['wins_neg']}/12) |"
        )

    rec_rows = []
    for fname in valid_names:
        r = r8[fname]
        hd = r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["D"]["myo_sense_psnr"]
        h_pm = r["scores"]["H"]["myo_rss_psnr"] - r["scores"]["PromptMR+"]["myo_rss_psnr"]
        md = r["mechanistic"]
        low_ratio = md["per_harmonic_myo_mse_H"]["low_k1_3"] / md["per_harmonic_myo_mse_D"]["low_k1_3"]
        rec_rows.append(
            f"| `{fname}` | {fmt(field_map[fname], '.2f')} | {r['slice_idx']} "
            f"| {fmt(hd, '+.3f')} | {fmt(md['myo_energy_ratio_d_over_h'], '.2f')}× "
            f"| {fmt(low_ratio, '.3f')} | {fmt(h_pm, '+.3f')} |"
        )

    strata_rows = []
    for label, sub in (
        ("prescan (строгий)", [r for r in valid if r.get("has_noise_prescan")]),
        ("fallback (без prescan)", [r for r in valid if not r.get("has_noise_prescan")]),
        ("pooled (объединённый)", valid),
    ):
        n = len(sub)
        hd_m, hd_lo, hd_hi, hd_w = _boot_ci(
            [r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["D"]["myo_sense_psnr"] for r in sub]
        )
        qt_m, qt_lo, qt_hi, qt_w = _boot_ci(
            [r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["QT"]["myo_sense_psnr"] for r in sub]
        )
        qt_hf = _mean([r["scores"]["H"]["myo_hfen"] - r["scores"]["QT"]["myo_hfen"] for r in sub])
        f72_m, _, _, f72_w = _boot_ci(
            [r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["F72"]["myo_sense_psnr"] for r in sub]
        )
        pm_m, pm_lo, pm_hi, pm_w = _boot_ci(
            [r["scores"]["H"]["myo_rss_psnr"] - r["scores"]["PromptMR+"]["myo_rss_psnr"] for r in sub]
        )
        strata_rows.append(
            f"| {label} | {n} "
            f"| {fmt(hd_m, '+.3f')} ({hd_w}/{n}) [{fmt(hd_lo, '+.3f')}; {fmt(hd_hi, '+.3f')}] "
            f"| {fmt(qt_m, '+.3f')} ({qt_w}/{n}) [{fmt(qt_lo, '+.3f')}; {fmt(qt_hi, '+.3f')}] "
            f"| {fmt(qt_hf, '+.4f')} "
            f"| {fmt(f72_m, '+.3f')} ({f72_w}/{n}) "
            f"| {fmt(pm_m, '+.3f')} ({pm_w}/{n}) [{fmt(pm_lo, '+.3f')}; {fmt(pm_hi, '+.3f')}] |"
        )

    return {"arms": arms_rows, "paired": paired_rows, "strata": strata_rows, "records": rec_rows}


def audit() -> None:
    check(digest(RESULTS_JSON) == EXPECTED_RESULTS_SHA, "a3_ocmr_results.json changed")
    check(digest(PROTO) == EXPECTED_PROTO_SHA, "A3_OCMR_HELD_OUT_PROTOCOL_RU.md changed")

    data = json.loads(RESULTS_JSON.read_bytes())
    cohort = json.loads(COHORT.read_bytes())
    check(data["protocol_sha256"] == EXPECTED_PROTO_SHA, "JSON protocol_sha256 mismatch")

    r8 = data["records"]["R8x_vista"]
    s8 = data["summaries"]["R8x_vista"]
    cohort_files = [r["file"] for r in cohort["records"]]
    check(set(r8.keys()) == set(cohort_files) and len(r8) == 15, "Incomplete R8x_vista cohort")

    valid = [r8[f] for f in cohort_files if not r8[f].get("excluded") and r8[f].get("myo_valid")]
    check(len(valid) == 12 and s8["n_valid_myo"] == 12, "Expected 12 valid R8x_vista records")
    check(s8["n_excluded_myo"] == 3 and s8["n_excluded_kspace"] == 0, "Unexpected exclusion counts")
    check(s8["passes_a3_go"] is True and s8["underpowered"] is False, "GO flag mismatch")

    # Verify all masks are genuine nnU-Net pseudo-labels and Parseval error <= 1e-6
    for r in valid:
        check(r["mask_source"] == "nnunet_pseudo_label", f"Unexpected mask_source in {r['file']}")
        check(r["mechanistic"]["parseval_rel_err"] <= 1e-6, f"Parseval drift in {r['file']}")
        for arm in ARMS_ORDER:
            if arm != "PromptMR+":
                check(math.isfinite(r["scores"][arm]["myo_sense_psnr"]), f"Nonfinite {arm} in {r['file']}")

    # Recompute primary H - D mean from raw records
    hd_raw = _mean([r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["D"]["myo_sense_psnr"] for r in valid])
    check(abs(hd_raw - s8["paired_H_minus"]["D"]["myo_sense_psnr"]["mean"]) <= 1e-12, "H-D mean drift")
    check(hd_raw >= 0.30 and s8["paired_H_minus"]["D"]["myo_sense_psnr"]["ci95"][0] > 0.0, "GO primary fail")

    report_text = REPORT.read_text(encoding="utf-8")
    tables = build_tables(data, cohort)
    for sec, rows in tables.items():
        for line in rows:
            check(line in report_text, f"Missing or stale {sec} row in {REPORT.name}: {line}")

    total_rows = sum(len(v) for v in tables.values())
    print(f"{total_rows} Stage A3 (R8x_vista) table rows verified. passes_a3_go={s8['passes_a3_go']} (12/15 valid).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-tables", action="store_true")
    args = parser.parse_args()
    if args.print_tables:
        data = json.loads(RESULTS_JSON.read_bytes())
        cohort = json.loads(COHORT.read_bytes())
        tables = build_tables(data, cohort)
        for sec, rows in tables.items():
            print(f"=== {sec.upper()} ===")
            print("\n".join(rows))
    else:
        audit()


if __name__ == "__main__":
    main()
