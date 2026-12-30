"""AI-assisted: replay the two decisions and verify the printed pilot tables, offline."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE.parents[1] / "results/phase3h_harmonic_sense/locked"
PILOTS = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5")
METRICS = (
    "sense_psnr_roi",
    "complex_psnr",
    "dynamic_complex_psnr",
    "sense_hfen_roi",
    "sense_xt_ssim",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_tables(path):
    """Pilot table keys consist of the scan number and the first word of the contrast."""
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        fields = [x.strip() for x in line.strip("|").split("|")]
        label = fields[0].replace("`", "").removeprefix("fs_").split(",")[0]
        if len(label) != 4 or not label.isdigit():
            continue
        key = (label, fields[1].split(",")[0] if fields[1][0].isalpha() else "summary")
        check(key not in rows, f"Duplicate {key} in {path.name}")
        rows[key] = fields[2:] if key[1] != "summary" else fields[1:]
    return rows


def number(x, spec):
    return format(x, spec).replace("-", "−").replace(".", ",")


def contrast(row, arm, metrics):
    diffs = {k: row["scores"]["H"][k] - row["scores"][arm][k] for k in metrics}
    if arm in row["h_minus"]:
        check(diffs == row["h_minus"][arm], f"Stale H minus {arm}")
    return diffs


def passes(delta):
    return (
        delta["sense_psnr_roi"] >= 0.1
        and delta["dynamic_complex_psnr"] > 0
        and delta["sense_hfen_roi"] <= 0
        and delta.get("valK", 0) <= 0
    )


def validate(a2, b, archive, primary, secondary):
    """Each check is recomputed from unrounded per-arm scores."""
    for report in (a2, b):
        check(set(report["pilots"]) == set(PILOTS), "Pilot population changed")
    for name in PILOTS:
        short = name[3:7]
        x = a2["pilots"][name]
        y = b["pilots"][name]
        check(set(x["h_minus"]) == {"S", "B", "Q", "U", "T0"}, "A2 contrasts")
        check(set(y["h_minus"]) == {"G", "E"}, "A2b contrasts")
        for row, arms, solves in (
            (x, {"H", "S", "B", "Q", "U", "T0"}, [x["solves"]["observed"], x["solves"]["train"]]),
            (y, {"H", "S", "G", "E"}, [y["solves"]]),
        ):
            check(set(row["scores"]) == arms, "Missing scores")
            for scores in row["scores"].values():
                check(all(math.isfinite(v) for v in scores.values()), "Non-finite scores")
            for group in solves:
                check(set(group) == arms, "Missing solves")
                for v in group.values():
                    check(0 <= v["residual"] <= 1e-3 and 0 <= v["steps"] <= 28, "Invalid solve")
        full = archive[name]["methods"]
        h = full["harmonic"]["sense_psnr_roi"]
        f = full["fista"]["sense_psnr_roi"]
        hs = contrast(x, "S", (*METRICS, "valK"))
        expected = [
            number(f, ".4f"),
            *[number(x["scores"][arm]["sense_psnr_roi"], ".4f") for arm in ("H", "S")],
            number(h - f, "+.4f"),
            number(hs["sense_psnr_roi"], "+.4f"),
        ]
        check(primary[short, "summary"] == expected, "A2 summary " + short)
        for arm in ("S", "B", "Q", "U", "T0"):
            d = contrast(x, arm, (*METRICS, "valK"))
            check(
                primary[short, arm] == [number(v, "+.6f") for v in d.values()], f"A2 {short} {arm}"
            )
        ref = x["refined_sense_psnr"]
        drift = ref["H"] - ref["S"] - hs["sense_psnr_roi"]
        check(drift == x["contrast_drift_db"] and abs(drift) <= 0.01, "A2 refinement")
        for arm in ("H", "S"):
            check(
                0 <= x["solves"]["observed"][arm]["refined_residual"] <= 1e-3,
                "Unresolved refinement",
            )
            for key in METRICS[:2]:
                check(
                    abs(x["scores"][arm][key] - y["scores"][arm][key]) <= 0.01, "A2b replay drift"
                )
                check(abs(x["scores"]["H"][key] - full["harmonic"][key]) <= 0.01, "3H replay drift")
        check(
            abs(x["scores"]["H"]["valK"] - archive[name]["validation"]["harmonic"]) <= 0.001, "valK"
        )
        check(not x["unresolved"] and passes(hs) == x["passes_screen"], "A2 decision")
        for arm in ("H", "S", "G", "E"):
            scores = y["scores"][arm]
            check(set(scores) == set(METRICS), "Unexpected A2b metrics")
            check(
                secondary[short, arm] == [number(scores[k], ".6f") for k in METRICS],
                f"A2b {short} {arm}",
            )
        for arm in ("G", "E"):
            d = contrast(y, arm, METRICS)
            check(
                secondary[short, "H−" + arm] == [number(v, "+.6f") for v in d.values()],
                f"A2b {short} H−{arm}",
            )
        passed = passes(contrast(y, "E", METRICS))
        check(passed == y["screen"], "A2b decision")
        ratios = y["ac_energy_s_over_h"]
        check(len(ratios) == 2 and all(math.isfinite(x) and x > 0 for x in ratios), "AC ratio")
        expected = (
            [number(v, ".4f") for v in ratios]
            + [number(contrast(y, k, METRICS)["sense_psnr_roi"], "+.4f") for k in ("S", "G", "E")]
            + ["Да" if passed else "Нет"]
        )
        check(secondary[short, "summary"] == expected, "A2b summary " + short)
    check(len(primary) == 12 and len(secondary) == 14, "Unexpected table row count")
    for report, flag in ((a2, "passes_screen"), (b, "screen")):
        check(report[flag] == all(p[flag] for p in report["pilots"].values()), "Decision mismatch")
    check(a2["passes_screen"] and not b["screen"], "Review documented decisions")


def audit():
    archive = LOCK / "phase3h_raw.json"
    path = HERE / "mechanism_pilots.json"
    a2 = json.loads(path.read_bytes())
    b = json.loads((HERE / "energy_pilots.json").read_bytes())
    for p, expected in (
        (
            HERE / "energy_pilots.json",
            "71fa9ae17fdb975b00815406a00d2a190e014ebe9c25be6856f7041d33bbbe48",
        ),
        (archive, a2["archive_sha256"]),
        (path, b["a2_sha256"]),
        (HERE / "MECHANISM_PROTOCOL_RU.md", a2["protocol_sha256"]),
        (HERE / "ENERGY_PROTOCOL_RU.md", b["protocol_sha256"]),
    ):
        check(digest(p) == expected, p.name + " changed")
    locked = [
        v
        for v in json.loads(archive.read_bytes())["records"]
        if v["file"] in PILOTS and v["regime"] == "R8x_vista"
    ]
    check(len(locked) == 2 and {v["file"] for v in locked} == set(PILOTS), "Incomplete 3H")
    validate(
        a2,
        b,
        {v["file"]: v for v in locked},
        read_tables(HERE / "MECHANISM_RESULTS_RU.md"),
        read_tables(HERE / "ENERGY_RESULTS_RU.md"),
    )
    print("26 pilot table rows verified. A2 passed (2/2). A2b stopped (1/2).")


if __name__ == "__main__":
    audit()
