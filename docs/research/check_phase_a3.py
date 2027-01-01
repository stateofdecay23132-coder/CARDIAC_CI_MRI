"""AI-assisted: offline checks for the locked R23 archive and an optional R24 continuation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

if __package__:
    from . import a3_evidence as ev
else:
    import a3_evidence as ev

HERE = Path(__file__).resolve().parent
PROTO = HERE / "A3_OCMR_HELD_OUT_PROTOCOL_RU.md"
COHORT = HERE / "a3_ocmr_cohort.json"
RESULTS_JSON = HERE / "a3_ocmr_results.json"
REPORT = HERE / "A3_OCMR_HELD_OUT_RESULTS_RU.md"

EXPECTED_RESULTS_SHA = "8652d4f617265119df25026ecc3a80f6d02562d73f27e550b8ed13872e201443"
EXPECTED_PROTO_SHA = "5883344d1ea46f2612922d1db7253590817a1e7f06e8afb4e5666cff3aed8965"

EXPECTED_COHORT_SHA = "9e449e1fc89b9201897e59020a2caa20e2330f8b3e7a8c16f45258f102c98e6e"
R24_CONFIG = {
    "git_sha": "23ef12ffc4ae8f526c5b0dc1105e023e5a4319f6",
    "seed_sha256": EXPECTED_RESULTS_SHA,
    "protocol_sha256": EXPECTED_PROTO_SHA,
    "pm_sha256": "18db293f0913392e222f5f846fdd90191e918f402ce7bbf8ff5886afab225795",
    "nn_sha256": "c8985f6e18b7738c2bd6c5c035717d7f8350b80b584d59313fe47658f58d3cd5",
    "pm_source": "934eeda6d4d18cd39e406fa1eee9e1f70603cb5e",
    "accel": 12,
    "clinical": True,
    "promptmr": True,
    "components": True,
}
ARMS_ORDER = ("F36", "F72", "QT", "D", "H_space_only", "H_time_only", "H", "PromptMR+")
PAIRED_ORDER = ev.CONTROLS


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fmt(x: float, spec: str) -> str:
    return format(x, spec).replace("-", "−").replace(".", ",")


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def _boot_ci(vals):
    result = ev.paired(vals)
    return result["mean"], *result["ci95"], result["wins_pos"]


def shift_rows(records):
    out = []
    for label in ("prescan", "fallback", "pooled"):
        pair = ev.same_records(records, label)
        means = [
            fmt(pair[k]["mean"], "+.3f") for k in ("H", ev.PM, "gap8", "gap12", "change", "HD12")
        ]
        out.append(f"| {label} | {len(pair['files'])} | " + " | ".join(means) + " |")
    return out


def roi_rows(r8):
    out = []
    all_records = ev.rows(r8, myo=False)
    for arm in ("D", "QT", "F72", "F36"):
        cells = []
        for key, sign in (
            ("sense_psnr_roi", 1),
            ("sense_hfen_roi", -1),
            ("valK", -1),
            ("dynamic_complex_psnr_roi", 1),
        ):
            delta = ev.diff(all_records, arm, key)
            count = int(np.sum(delta * sign > 0))
            cells.append(f"{fmt(delta.mean(), '+.4f')} ({count}/{len(delta)})")
        out.append(f"| `H − {arm}` | " + " | ".join(cells) + " |")
    return out


def band_rows(records):
    out = []
    for label in ("prescan", "fallback", "pooled"):
        group = ev.rows(records, label)
        values = ev.error_contributions(group)
        total = ev.paired(values[:, -1])
        terms = " | ".join(fmt(x, "+.2f") for x in values.mean(axis=0))
        out.append(
            f"| {label} | {len(group)} | {terms} | {fmt(total['median'], '+.2f')} | "
            f"[{fmt(total['ci95'][0], '+.2f')}, {fmt(total['ci95'][1], '+.2f')}] |"
        )
    return out


def build_tables(data: dict, cohort: dict, *, accel: int = 8) -> dict[str, list[str]]:
    check(accel in (8, 12), "Unknown A3 acceleration")
    records = data["records"][ev.R8 if accel == 8 else ev.R12]
    summary = ev.summarize(records, accel)
    field_map = {r["file"]: r["field_t"] for r in cohort["records"]}
    valid_names = [
        f for f in sorted(records) if not records[f].get("excluded") and records[f].get("myo_valid")
    ]
    valid = [records[f] for f in valid_names]

    arms_rows = []
    for arm in ARMS_ORDER:
        scs = [r["scores"][arm] for r in valid]
        clins = [s["clinical"] for s in scs]
        if arm == "PromptMR+":
            myo_s = "—"
            valk = "—"
            hfen = "—"
        else:
            myo_s = fmt(_mean([s["myo_sense_psnr"] for s in scs]), ".3f")
            valk = fmt(_mean([s["valK"] for s in scs]), ".4f")
            hfen = fmt(_mean([s["myo_hfen"] for s in scs]), ".4f")
        rss_hfen = fmt(_mean([s["myo_rss_hfen"] for s in scs]), ".4f")
        myo_r = fmt(_mean([s["myo_rss_psnr"] for s in scs]), ".3f")
        dice = fmt(_mean([c["mean_dice_edes"] for c in clins]), ".4f")
        myo_d = fmt(_mean([c["myo_dice_edes"] for c in clins]), ".4f")
        hd95 = fmt(_mean([c["lv_myo_hd95_mm"] for c in clins]), ".2f")
        fac = fmt(_mean([c["abs_lv_fac_err_auto_pp"] for c in clins]), ".2f")
        arms_rows.append(
            f"| `{arm}` | {myo_s} | {myo_r} | {hfen} | {rss_hfen} | {valk} | {dice} | {myo_d} | {hd95} | {fac} |"
        )

    paired_rows = []
    for comp in PAIRED_ORDER:
        p = summary["paired_H_minus"][comp]
        ps = p["myo_sense_psnr"]
        hf = p["myo_hfen"]
        dc = p["myo_dynamic_complex_psnr"]
        vk = p["valK"]
        paired_rows.append(
            f"| `H − {comp}` "
            f"| {fmt(ps['mean'], '+.3f')} ({ps['wins_pos']}/{len(valid)}) "
            f"[{fmt(ps['ci95'][0], '+.3f')}; {fmt(ps['ci95'][1], '+.3f')}] "
            f"| {fmt(hf['mean'], '+.4f')} ({hf['wins_neg']}/{len(valid)}) "
            f"| {fmt(dc['mean'], '+.3f')} ({dc['wins_pos']}/{len(valid)}) "
            f"| {fmt(vk['mean'], '+.4f')} ({vk['wins_neg']}/{len(valid)}) |"
        )

    rec_rows = []
    for fname in valid_names:
        r = records[fname]
        hd = r["scores"]["H"]["myo_sense_psnr"] - r["scores"]["D"]["myo_sense_psnr"]
        h_pm = r["scores"]["H"]["myo_rss_psnr"] - r["scores"]["PromptMR+"]["myo_rss_psnr"]
        md = r["mechanistic"]
        low_ratio = (
            md["per_harmonic_myo_mse_H"]["low_k1_3"] / md["per_harmonic_myo_mse_D"]["low_k1_3"]
        )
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
            [
                r["scores"]["H"]["myo_rss_psnr"] - r["scores"]["PromptMR+"]["myo_rss_psnr"]
                for r in sub
            ]
        )
        strata_rows.append(
            f"| {label} | {n} "
            f"| {fmt(hd_m, '+.3f')} ({hd_w}/{n}) [{fmt(hd_lo, '+.3f')}; {fmt(hd_hi, '+.3f')}] "
            f"| {fmt(qt_m, '+.3f')} ({qt_w}/{n}) [{fmt(qt_lo, '+.3f')}; {fmt(qt_hi, '+.3f')}] "
            f"| {fmt(qt_hf, '+.4f')} "
            f"| {fmt(f72_m, '+.3f')} ({f72_w}/{n}) "
            f"| {fmt(pm_m, '+.3f')} ({pm_w}/{n}) [{fmt(pm_lo, '+.3f')}; {fmt(pm_hi, '+.3f')}] |"
        )

    return {
        "arms": arms_rows,
        "paired": paired_rows,
        "strata": strata_rows,
        "records": rec_rows,
        "all_roi": roi_rows(records),
        "shifts": shift_rows(data["records"]),
        "bands": band_rows(records),
    }


def check_records(records, cohort, *, complete=False):
    """Inspect reported metadata and numerical identities. Image-level resegmentation is not possible."""
    r8, r12 = records[ev.R8], records[ev.R12]
    slices = {r["file"]: r["slices"] // 2 for r in cohort["records"]}
    check(
        len(slices) == len(cohort["records"]) and r8.keys() == slices.keys(),
        "R8 cohort mismatch",
    )
    check(len({r["h5_sha256"] for r in r8.values()}) == len(slices), "Repeated acquisition hash")
    check(r12.keys() == r8.keys() if complete else r12.keys() < r8.keys(), "R12 cohort mismatch")
    for accel, group in [(8, r8), (12, r12)]:
        for name, r in group.items():
            check(
                name == r["file"] and r["slice_idx"] == slices[name] and r["accel"] == accel,
                f"File, slice or acceleration mismatch: {name}",
            )
            check(
                not r["excluded"] and r["ky_support_frac"] == 1,
                f"Unexpected aggregate support: {name}",
            )
            check(set(r["scores"]) == set(ARMS_ORDER), f"Unexpected arms: {name}")
            for field in ("shape", "h5_sha256", "has_noise_prescan", "myo_valid", "mask_source"):
                check(r[field] == r8[name][field], f"{name}: {field} mismatch")
            check(
                re.fullmatch("[0-9a-f]{64}", r["mask_sha256"]), f"Invalid sampling digest: {name}"
            )
            if r["myo_valid"]:
                for arm in ARMS_ORDER:
                    clin = r["scores"][arm]["clinical"]
                    for key in (
                        "mean_dice_edes",
                        "myo_dice_edes",
                        "lv_myo_hd95_mm",
                        "abs_lv_fac_err_auto_pp",
                    ):
                        v = clin[key]
                        if v is None:
                            print(f"REVIEW {name}/{arm}: unavailable {key}")
                        else:
                            check(
                                math.isfinite(v) and v >= 0 and ("dice" not in key or v <= 1),
                                f"Bad clinical score: {name}/{arm}/{key}",
                            )
            for k in ("F36", "F72"):
                check(r["costs"][k]["iterations"] == int(k[1:]), f"FISTA budget mismatch: {name}")
            for k in ("D", "QT", "H", "H_time_only", "H_space_only"):
                budget = r["costs"][k]
                check(
                    0 < budget["steps"] <= 28 and budget["svd_calls"] == 36,
                    f"PCG budget: {name} {k}",
                )
            for arm in ARMS_ORDER:
                keys = ["heart_roi_rss_psnr"]
                if arm != ev.PM:
                    keys += ["valK", "sense_hfen_roi", "sense_psnr_roi", "dynamic_complex_psnr_roi"]
                if r["myo_valid"]:
                    keys += [ev.RSS, "myo_rss_hfen"]
                    if arm != ev.PM:
                        keys += [
                            "myo_boundary_mag_rmse",
                            "myo_boundary_complex_rmse",
                            *ev.PHYSICS_KEYS,
                        ]
                for key in keys:
                    v = r["scores"][arm].get(key)
                    check(
                        type(v) in (int, float) and math.isfinite(v),
                        f"Missing/invalid {name} {arm} {key}",
                    )
            if not r["myo_valid"]:
                check(
                    r["mask_source"] == "none"
                    and r["myo_exclusion_reason"]
                    and r["mechanistic"] is None,
                    f"Missing reason for invalid mask: {name}",
                )
                continue
            check(r["mask_source"] == "nnunet_pseudo_label", f"Unexpected segmentation: {name}")
            md = r["mechanistic"]
            check(0 <= md["parseval_rel_err"] <= 1e-6, f"Parseval threshold: {name}")
            e = md["gt_myo_harmonic_energy_frac"]
            t = r["shape"][-1]
            check(
                set(e) == {str(i) for i in range(1, 1 + t // 2)}
                and min(e.values()) >= 0
                and abs(sum(e.values()) - 1) < 1e-10
                and len(md["h_myo_weight_profile_by_k"]) == t,
                f"Energy bins: {name}",
            )
            check(
                abs(sum(e[str(i)] for i in (1, 2, 3)) - md["gt_myo_low_k_frac"]) < 1e-10,
                f"Low-frequency energy: {name}",
            )
            for arm in ("H", "D"):
                band = md[f"per_harmonic_myo_mse_{arm}"]
                check(
                    min(band.values()) >= 0
                    and math.isclose(
                        band["dc"] + band["low_k1_3"] + band["high_k4plus"],
                        band["total"],
                        rel_tol=1e-10,
                    ),
                    f"Band energy mismatch: {name}/{arm}",
                )


def audit():
    check(digest(RESULTS_JSON) == EXPECTED_RESULTS_SHA, "R23 archive changed")
    check(digest(PROTO) == EXPECTED_PROTO_SHA, "A3 protocol changed")
    check(digest(COHORT) == EXPECTED_COHORT_SHA, "A3 cohort changed")
    data = json.loads(RESULTS_JSON.read_bytes())
    cohort = json.loads(COHORT.read_bytes())
    check(
        data["protocol_sha256"] == EXPECTED_PROTO_SHA and data["git_sha"] == "97d8522",
        "Wrong R23 version",
    )
    check(
        len(data["records"][ev.R8]) == 15 and len(data["records"][ev.R12]) == 9,
        "Invalid R23 counts",
    )
    check_records(data["records"], cohort)
    r8 = data["records"][ev.R8]
    ev.compare(data["summaries"], {ev.R8: ev.summarize(r8, 8, historical=True)})
    for label in ("prescan", "fallback", "pooled"):
        group = ev.summarize(r8, 8, label)
        checks = ev.gates(group)
        check(all(checks), f"R8 numerical criteria drift: {label}")
        print(
            f"R8 {label} n={group['n_valid_myo']}/{group['n_total']}, {sum(checks)}/7, {group['status']}"
        )
    report_lines = REPORT.read_text(encoding="utf-8").splitlines()
    tables = build_tables(data, cohort)
    for sec, lines in tables.items():
        for line in lines:
            check(report_lines.count(line) == 1, f"Missing, duplicated or stale {sec} row: {line}")
    print(
        f"R23: 45 paired summaries and {sum(map(len, tables.values()))} table rows verified. R12 partial (9/15)."
    )
    return data, cohort


def verify_masks(records):
    """Recreate deterministic sampling masks from geometry. No acquisition files needed."""
    if not __package__:
        sys.path.insert(0, str(HERE.parents[1] / "src"))
    from inr4d.recon.multicoil import make_vista_kt_mask

    for group in records.values():
        for name, r in group.items():
            mask, eff = make_vista_kt_mask(*r["shape"][1:], accel=r["accel"], pe_axis=0)
            check(
                hashlib.sha256(mask.tobytes()).hexdigest() == r["mask_sha256"]
                and eff == r["r_eff"],
                f"Unexpected sampling geometry: {name}",
            )


def check_continuation(result, seed, cohort):
    records = result["records"]
    original = seed["records"]
    check(set(records) == set(original), "Unknown acceleration")
    check(
        result["original_metadata"]
        == {k: v for k, v in seed.items() if k not in ("records", "summaries")},
        "Original acquisition metadata changed",
    )
    check(records[ev.R8] == original[ev.R8], "Original R8 records changed")
    for f, r in original[ev.R12].items():
        check(records[ev.R12].get(f) == r, f"Original R12 record changed: {f}")
    added = original[ev.R8].keys() - original[ev.R12].keys()
    state = result["manifest"]
    ev.compare(state["config"], R24_CONFIG, "continuation config")
    check(
        added == state["slices"].keys() == result["continuation"].keys(),
        "Unexpected continuation set",
    )
    for name in added:
        desc = state["slices"][name]
        r = original[ev.R8][name]
        check(
            desc["source"] == r["h5_sha256"]
            and desc["index"] == r["slice_idx"]
            and re.fullmatch("[0-9a-f]{64}", desc["sha256"]),
            f"Slice provenance: {name}",
        )
        samples = desc["noise_samples_per_coil"]
        check(samples >= 16 if r["has_noise_prescan"] else samples == 0, f"Prescan count: {name}")
        missing = desc["missing_ky_per_frame"]
        check(
            len(missing) == r["shape"][-1]
            and all(type(v) is int and 0 <= v <= r["shape"][1] for v in missing),
            f"Frame support metadata: {name}",
        )
        if any(missing):
            print(f"REVIEW {name}: missing ky counts by frame {missing}")
        env = result["continuation"][name]
        check(
            all(env[k] for k in ("gpu", "python", "numpy", "torch", "scipy", "cuda")),
            f"Missing environment: {name}",
        )
    check_records(records, cohort, complete=True)
    verify_masks(records)
    expected = {
        k: {s: ev.summarize(records[k], a, s) for s in ("prescan", "fallback", "pooled")}
        for k, a in ((ev.R8, 8), (ev.R12, 12))
    }
    ev.compare(result["summaries"], expected, "continuation summaries")
    print(
        f"R24: {sum(map(len, original.values()))} original records intact, {len(added)} additions, {sum(map(len, records.values()))} sampling masks and all strata verified."
    )
    print("Secondary R12 | n | H-D SENSE | H-QT SENSE | H-F72 SENSE | H-PromptMR+ RSS (dB)")
    for label, s in expected[ev.R12].items():
        contrasts = [s["paired_H_minus"][k][ev.SENSE] for k in ("D", "QT", "F72")]
        contrasts.append(s["comparative_H_minus_PromptMR_plus_rss"][ev.RSS])
        print(
            label,
            s["n_valid_myo"],
            *(f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for v in contrasts),
            sep=" | ",
        )
    print("Paired 12×−8× | n | H | PromptMR+ | RSS gap 8× | gap 12× | gap change | H-D SENSE 12×")
    print(*shift_rows(records), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-tables", action="store_true")
    parser.add_argument("--completed", type=Path, help="Private R24 a3_12x_completed.json")
    parser.add_argument("--sha256", help="Optional raw file digest printed by Colab")
    parser.add_argument(
        "--masks", action="store_true", help="Also regenerate VISTA-style masks locally"
    )
    args = parser.parse_args()
    if args.sha256 and not args.completed:
        parser.error("--sha256 requires --completed")
    if args.print_tables:
        tables = build_tables(
            json.loads(RESULTS_JSON.read_bytes()), json.loads(COHORT.read_bytes())
        )
        for key, lines in tables.items():
            print(f"=== {key.upper()} ===")
            print(*lines, sep="\n")
    seed, cohort = audit()
    if args.masks:
        verify_masks(seed["records"])
        print("24 R23 sampling masks verified.")
    if args.completed:
        raw = args.completed.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if args.sha256:
            check(args.sha256.lower() == sha, "Colab output SHA-256 mismatch")
        print("Continuation SHA-256", sha)
        result = json.loads(raw)
        json.dumps(result, allow_nan=False)
        check_continuation(result, seed, cohort)


if __name__ == "__main__":
    main()
