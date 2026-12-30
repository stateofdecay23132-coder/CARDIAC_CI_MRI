"""AI-assisted: regenerate the descriptive A0b tables from the locked CSV, offline."""

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocmr_comparison import EXCLUDED, FIELDS, LOCK, REGIMES

SHA = "efa460770079b0d804f1fd9802ad21536381323628eae52fea923b1d77a4904a"
KEYS = (
    "sense_psnr_roi",
    "complex_psnr",
    "dynamic_complex_psnr",
    "sense_hfen_roi",
    "val_k_res",
    "sense_xt_ssim",
)
SIGNS = (1, 1, 1, -1, -1, 1)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pairs():
    table = LOCK / "phase3h_cases.csv"
    content = table.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(content).hexdigest() == SHA, "Archive changed")
    fields, scores = {}, {}
    with table.open(newline="", encoding="utf-8") as f:
        for line in csv.DictReader(f):
            method, scan = line["method"], line["file"]
            if method not in ("harmonic", "fista") or scan in EXCLUDED:
                continue
            group = line["field_group"]
            key = scan, line["regime"], method
            check(key not in scores and key[1] in REGIMES, "Unpaired sample")
            check(fields.setdefault(scan, group) == group and group in FIELDS, "Inconsistent group")
            values = [float(line[k]) for k in KEYS]
            check(all(map(math.isfinite, values)), "Invalid values")
            scores[key] = values
    check(Counter(fields.values()) == {"0.55T": 13, "1.5T": 11, "3.0T": 8}, "Cohort changed")
    check(len(scores) == 2 * len(REGIMES) * len(fields), "Incomplete set")
    data = {}
    for regime in REGIMES:
        rows = []
        for scan, group in sorted(fields.items()):
            h = scores[scan, regime, "harmonic"]
            f = scores[scan, regime, "fista"]
            # All signed values increase with quality. The raw SENSE delta is unaltered.
            diff = tuple((x - y) * sign for x, y, sign in zip(h, f, SIGNS, strict=True))
            rows.append((group, diff))
        data[regime] = rows
    return data


def summary(deltas):
    n = len(deltas)
    sense = [v[0] for v in deltas]
    better = [sum(d > 0 for d in col) for col in zip(*deltas, strict=True)]
    ties = [sum(d == 0 for d in col) for col in zip(*deltas, strict=True)]
    joint = sum(min(v[:5]) > 0 for v in deltas)
    # Keep x-t outside the five-component joint counts.
    discordant = (
        sum(v[4] > 0 and v[3] < 0 for v in deltas),
        sum(v[4] > 0 and v[0] < 0 for v in deltas),
        sum(v[4] > 0 and (v[0] < 0 or v[3] < 0) for v in deltas),
        sum(v[0] > 0 and min(v[1:5]) < 0 for v in deltas),
    )
    return {
        "n": n,
        "stats": (mean(sense), median(sense), min(sense)),
        "better": better,
        "ties": ties,
        "joint": joint,
        "discordant": discordant,
    }


def omissions(rows):
    scans = [mean(v[0] for j, (_, v) in enumerate(rows) if j != i) for i in range(len(rows))]
    groups = [mean(v[0] for g, v in rows if g != exclude) for exclude in FIELDS]
    return min(scans), max(scans), min(groups), max(groups)


def db(x):
    return f"{x:+.4f}".replace("-", "−").replace(".", ",")


def table(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def tables(data):
    yield table(
        "R",
        "Поле",
        "n",
        "Среднее",
        "Медиана",
        "Минимум",
        "SENSE",
        "C",
        "D",
        "HFEN",
        "valK",
        "5/5",
        "x–t",
    )
    yield "|---|---|" + "---:|" * 11
    for regime, label in zip(REGIMES, ("8×", "12×"), strict=True):
        for group in ("Все", *FIELDS):
            r = summary([v for g, v in data[regime] if group == "Все" or g == group])
            yield table(
                label,
                group,
                r["n"],
                *map(db, r["stats"]),
                *r["better"][:5],
                r["joint"],
                r["better"][5],
            )
    yield ""
    yield table(
        "R",
        "Ничьи по шести метрикам",
        "valK↓, HFEN↑",
        "valK↓, SENSE↓",
        "valK↓, HFEN↑ или SENSE↓",
        "SENSE↑, хотя бы один из четырёх хуже",
    )
    yield "|---|---|---:|---:|---:|---:|"
    for regime, label in zip(REGIMES, ("8×", "12×"), strict=True):
        r = summary([v for _, v in data[regime]])
        counts = [f"{v}/{r['better'][4 if i < 3 else 0]}" for i, v in enumerate(r["discordant"])]
        yield table(label, ", ".join(map(str, r["ties"])), *counts)
    yield ""
    yield table("R", "Без одного скана, мин.", "Макс.", "Без одного поля, мин.", "Макс.")
    yield "|---|---:|---:|---:|---:|"
    for regime, label in zip(REGIMES, ("8×", "12×"), strict=True):
        yield table(label, *map(db, omissions(data[regime])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    text = "\n".join(tables(pairs()))
    if args.verify:
        path = Path(__file__).with_name("ARCHIVE_PROFILE_RU.md")
        check(text in path.read_text(encoding="utf-8"), "Stale A0b tables")
        print("A0b tables verified for both masks and all fields.")
    else:
        print(text)


if __name__ == "__main__":
    main()
