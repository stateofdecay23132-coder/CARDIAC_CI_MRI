"""AI-assisted: reproduce the final 30 A3 evaluations and audit paired tables, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __package__:
    from . import a3_evidence as ev
    from . import check_phase_a3 as audit
else:
    import a3_evidence as ev
    import check_phase_a3 as audit

HERE = Path(__file__).resolve().parent
EXTENSION = HERE / "a3_12x_extension.json"
REPORT = HERE / "A3_OCMR_12X_RESULTS_RU.md"
COLAB_SHA256 = "a9ad6873745908d7334ac44e1e3d465c7ac39b9ac56f79b776d572ca154415d0"
FAC = "abs_lv_fac_err_auto_pp"
ROI = "heart_roi_rss_psnr"
fmt = audit.fmt


def unique(pairs):
    result = dict(pairs)
    ev.check(len(result) == len(pairs), "Duplicate field in A3 extension")
    return result


def combine(seed, extension):
    """Restore the exact Colab JSON from R23 plus the six new score records and summaries."""
    ev.check(
        set(extension) == {"manifest", "continuation", "added", "summaries"}, "Unexpected fields"
    )
    original = seed["records"]
    missing = original[ev.R8].keys() - original[ev.R12].keys()
    ev.check(extension["added"].keys() == missing and len(missing) == 6, "Wrong R12 additions")
    complete = {
        "original_metadata": {k: v for k, v in seed.items() if k not in ("records", "summaries")},
        "manifest": extension["manifest"],
        "continuation": extension["continuation"],
        "records": {ev.R8: original[ev.R8], ev.R12: original[ev.R12] | extension["added"]},
        "summaries": extension["summaries"],
    }
    raw = json.dumps(complete, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ev.check(hashlib.sha256(raw).hexdigest() == COLAB_SHA256, "Colab export SHA-256 mismatch")
    return complete


def check_budgets(r):
    """Compare reported primitive counts per case, including the shared F36 pilot."""
    for name, n in (("F36", 36), ("F72", 72)):
        c = r["costs"][name]
        ev.check(
            (c["a_calls_total"], c["ah_calls_total"], c["svd_calls"]) == (30 + n, 38 + n, n)
            and c["fft_normal_calls"] == 30 + n
            and c["gram_normal_calls"] == 0,
            f"Pilot budget mismatch: {r['file']}/{name}",
        )
    for name in ("H", "D", "QT", "H_time_only", "H_space_only"):
        c = r["costs"][name]
        gram = c["gram_normal_calls"]
        ev.check(
            gram in (0, 30)
            and gram == r["costs"]["H"]["gram_normal_calls"]
            and c["svd_calls"] == 36
            and c["steps"] == 28
            and c["fft_normal_calls"] + gram == 96
            and c["a_calls_total"] + gram == 96
            and c["ah_calls_total"] + gram == 105
            and np.isfinite(c["residual"])
            and c["residual"] >= 0,
            f"PCG budget mismatch: {r['file']}/{name}",
        )


def fac_rows(records):
    out = []
    for group in records.values():
        for comparator, stratum in [
            ("F36", "pooled"),
            ("D", "pooled"),
            ("QT", "pooled"),
            (ev.PM, "pooled"),
            (ev.PM, "prescan"),
            (ev.PM, "fallback"),
        ]:
            g = ev.rows(group, stratum)
            s = ev.paired(ev.diff(g, comparator, FAC))
            out.append(
                f"| {g[0]['accel']}× | {stratum} | `H − {comparator}` | "
                f"{fmt(s['mean'], '+.3f')} {interval(s)} | {fmt(s['median'], '+.3f')} | "
                f"{s['wins_neg']}/{s['n']} |"
            )
    return out


def load():
    seed, cohort = audit.audit()
    data = combine(seed, json.loads(EXTENSION.read_bytes(), object_pairs_hook=unique))
    audit.check_continuation(data, seed, cohort)
    a, b = (data["records"][key] for key in (ev.R8, ev.R12))
    for name, r in a.items():
        check_budgets(r)
        check_budgets(b[name])
        if r["myo_valid"]:
            ev.check(
                r["mechanistic"]["myo_2d_pixels"] == b[name]["mechanistic"]["myo_2d_pixels"],
                f"Temporal union area changed: {name}",
            )
        else:
            ev.check(r["myo_exclusion_reason"] == b[name]["myo_exclusion_reason"], name)
    print("Colab SHA-256 matched.", COLAB_SHA256)
    return data, cohort


def interval(s, digits=3):
    return "[" + ", ".join(fmt(x, f"+.{digits}f") for x in s["ci95"]) + "]"


def comparisons(records):
    """Direct, same-domain differences on the identical samples for each contrast."""
    out = []
    for group in records.values():
        for key, region in [(ev.RSS, "миокард"), (ROI, "общая ROI")]:
            g = ev.rows(group, myo=key == ev.RSS)
            for a, b in [("H", ev.PM), ("QT", ev.PM), ("H", "QT")]:
                x = ev.values(g, a, key)
                y = ev.values(g, b, key)
                s = ev.paired(x - y)
                out.append(
                    f"| {g[0]['accel']}× | {region} | `{a} − {b}` | "
                    f"{fmt(x.mean(), '.3f')} | {fmt(y.mean(), '.3f')} | "
                    f"{fmt(s['mean'], '+.3f')} {interval(s)} | {fmt(s['median'], '+.3f')} | "
                    f"{s['wins_pos']}/{s['n']} |"
                )
    return out


def influence(group, key, comparator=ev.PM):
    """All leave-one-record-out means, keeping the full sample as the reported estimate."""
    x = ev.diff(group, comparator, key)
    ev.check(len(x) >= 2, "Need two records for case deletion")
    means = (x.sum() - x) / (len(x) - 1)
    return ev.paired(x), {r["file"]: float(m) for r, m in zip(group, means, strict=True)}


def sensitivity_rows(records):
    out = []
    for key, label, larger in [
        (ev.RSS, "RSS PSNR, дБ", True),
        ("myo_rss_hfen", "RSS HFEN", False),
        ("myo_dice_edes", "Dice миокарда", True),
        ("lv_myo_hd95_mm", "HD95 LV/Myo, мм", False),
        (FAC, "Ошибка FAC, п.п.", False),
        ("abs_lv_fac_err_oracle_pp", "Ошибка FAC на фазах эталона, п.п.", False),
    ]:
        s, means = influence(ev.rows(records), key)
        good, bad = s["wins_pos"], s["wins_neg"]
        if not larger:
            good, bad = bad, good
        out.append(
            f"| {label} | {fmt(s['mean'], '+.4f')} {interval(s, 4)} | "
            f"{fmt(s['median'], '+.4f')} | {good} / {s['n'] - good - bad} / {bad} | "
            f"[{fmt(min(means.values()), '+.4f')}, {fmt(max(means.values()), '+.4f')}] | "
            f"{fmt(means['fs_0045_3T.h5'], '+.4f')} |"
        )
    return out


def geometry_rows(records):
    # Only deterministic mask helpers are used. No weight loading or model evaluation.
    if not __package__:
        sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "src")]
    from scripts.run_phase3h import val_split

    from inr4d.models.promptmr_plus import window_acs_widths
    from inr4d.recon.multicoil import make_vista_kt_mask

    out = []
    for group in records.values():
        accel = next(iter(group.values()))["accel"]
        fractions, widths, effective = [], [], []
        for r in ev.rows(group, myo=False):
            mask, eff = make_vista_kt_mask(*r["shape"][1:], accel=r["accel"], pe_axis=0)
            tr, hold = val_split(mask)
            ev.check(not (tr & hold).any() and np.array_equal(tr | hold, mask), "Invalid split")
            held_lines = hold.any(axis=(1, 2))
            ev.check(
                np.array_equal(mask[held_lines], hold[held_lines])
                and np.all(np.abs(np.flatnonzero(held_lines) - mask.shape[0] // 2) > 6),
                "Expected complete outer line histories",
            )
            fractions.append(100 * hold.sum() / mask.sum())
            widths.extend(window_acs_widths(mask, periodic=True))
            effective.append(eff)
        ranges = [f"{fmt(min(xs), '.3f')}–{fmt(max(xs), '.3f')}" for xs in (effective, fractions)]
        out.append(f"| {accel}× | {ranges[0]} | {min(widths)}–{max(widths)} | {ranges[1]} |")
    return out


def trace_rows(records):
    """Published pilot ratios only. The real per-record matrix traces are unavailable."""
    out = []
    for rec in records.values():
        g = ev.rows(rec)
        ratios = np.array([r["mechanistic"]["myo_energy_ratio_d_over_h"] for r in g])
        ev.check(np.isfinite(ratios).all() and (ratios > 1).all(), "Pilot ratio claim failed")
        x = 1 / ratios
        out.append(
            f"| {g[0]['accel']}× | {len(g)} | {x.min():.5f} | {x.mean():.5f} | {x.max():.5f} |"
        )
    return out


def tables(data, cohort):
    records = data["records"]
    result = audit.build_tables(data, cohort, accel=12)
    result["rss"] = comparisons(records)
    result["fac"] = fac_rows(records)
    result["sensitivity"] = sensitivity_rows(records[ev.R12])
    result["geometry"] = geometry_rows(records)
    return result


def verify_report(report, blocks):
    for key, lines in blocks.items():
        marker = f"<!-- A3 {key} -->"
        ev.check(report.count(marker) == 1, f"Missing or duplicate {key} table")
        body = report.split(marker, 1)[1].strip().split("\n\n", 1)[0].splitlines()
        ev.check(len(body) >= 2 and body[2:] == lines, f"Stale {key} table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-tables", action="store_true", help="Print recalculated rows")
    args = parser.parse_args()
    data, cohort = load()
    blocks = tables(data, cohort)
    trace = {"trace": trace_rows(data["records"])}
    if args.print_tables:
        for key, lines in (blocks | trace).items():
            print(f"<!-- A3 {key} -->")
            print(*lines, sep="\n")
        return
    verify_report(REPORT.read_text(encoding="utf-8"), blocks)
    verify_report((HERE / "A3_AC_PENALTY.md").read_text(encoding="utf-8"), trace)
    print("R29: reciprocal pilot ratios verified for both accelerations.")
    print(f"R28: {len(blocks)} tables and {sum(map(len, blocks.values()))} rows verified.")


if __name__ == "__main__":
    main()
