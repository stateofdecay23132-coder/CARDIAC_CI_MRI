"""AI-assisted: offline verifier for A2c tables, costs, and pre-registered +0.30 dB decision."""

from __future__ import annotations

import argparse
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
    "valK",
)
ARMS = ("F36", "F72", "F108", "QT_u", "QT", "D1", "D", "H")
PCG_ARMS = ("QT_u", "QT", "D1", "D", "H")
PRIMARY_COMPARATORS = ("D", "D1", "QT", "QT_u", "F72")
CONTRAST_ORDER = ("D", "D1", "QT", "QT_u", "F72", "F108", "F36")


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fmt(x: float, spec: str) -> str:
    return format(x, spec).replace("-", "−").replace(".", ",")


def build_tables(data: dict) -> dict[str, list[str]]:
    scores_rows = []
    contrast_rows = []
    compute_rows = []
    energy_rows = []
    for name in PILOTS:
        short = name[3:7]
        row = data["pilots"][name]
        for arm in ARMS:
            sc = row["scores"][arm]
            vals = " | ".join(fmt(sc[k], ".6f") for k in METRICS)
            scores_rows.append(f"| {short} | {arm} | {vals} |")

            c = row["costs"]["observed"][arm]
            res = fmt(c["residual"], ".2e") if "residual" in c else fmt(c["data_normal_residual"], ".4f")
            drift = (
                fmt(row["pcg_drift_db"][arm], "+.6f")
                if arm in row["pcg_drift_db"]
                else fmt(c["rel_step_change"], ".4f")
            )
            compute_rows.append(
                f"| {short} | {arm} | {fmt(c['total_sec'], '.2f')} | {fmt(c['stage2_sec'], '.2f')} "
                f"| {c['a_calls_total']}/{c['ah_calls_total']} "
                f"| {c['fft_normal_calls']}/{c['gram_normal_calls']} "
                f"| {c['svd_calls']} | {res} | {drift} |"
            )

        for arm in CONTRAST_ORDER:
            hm = row["h_minus"][arm]
            vals = " | ".join(fmt(hm[k], "+.6f") for k in METRICS)
            pv = row["passes_vs"].get(arm)
            flag = "Да" if pv is True else ("Нет" if pv is False else "—")
            contrast_rows.append(f"| {short} | H−{arm} | {vals} | {flag} |")

        dd = row["d_minus_d1"]
        vals = " | ".join(fmt(dd[k], "+.6f") for k in METRICS)
        contrast_rows.append(f"| {short} | D−D1 | {vals} | — |")

        ed = row["energy_diagnostics"]
        bh = [fmt(v, ".4f") for v in ed["ac_energy_b_over_h"]]
        dh = [fmt(v, ".4f") for v in ed["ac_energy_d_over_h"]]
        hd = fmt(row["h_minus"]["D"]["sense_psnr_roi"], "+.4f")
        dd_s = fmt(row["d_minus_d1"]["sense_psnr_roi"], "+.6f")
        energy_rows.append(f"| {short} | {bh[0]} / {bh[1]} | {dh[0]} / {dh[1]} | {hd} | {dd_s} |")

    return {
        "scores": scores_rows,
        "contrasts": contrast_rows,
        "compute": compute_rows,
        "energy": energy_rows,
    }


def audit() -> None:
    archive_path = LOCK / "phase3h_raw.json"
    json_path = HERE / "dcac_budget_pilots.json"
    proto_path = HERE / "DCAC_BUDGET_PROTOCOL_RU.md"
    report_path = HERE / "DCAC_BUDGET_RESULTS_RU.md"

    data = json.loads(json_path.read_bytes())
    check(
        digest(json_path) == "a10b0fd0ed33174c8cf93bae66bc69afecae6791a9fc1fb7b70b4c2f7812db2e",
        "dcac_budget_pilots.json changed",
    )
    check(digest(proto_path) == data["protocol_sha256"], "DCAC_BUDGET_PROTOCOL_RU.md changed")
    check(digest(archive_path) == data["archive_sha256"], "phase3h_raw.json changed")
    check(set(data["pilots"]) == set(PILOTS), "Pilot set changed")

    locked_rows = {
        r["file"]: r
        for r in json.loads(archive_path.read_bytes())["records"]
        if r["file"] in PILOTS and r["regime"] == "R8x_vista"
    }
    check(len(locked_rows) == 2, "Incomplete locked archive rows")

    for name in PILOTS:
        row = data["pilots"][name]
        arch = locked_rows[name]
        check(set(row["scores"]) == set(ARMS), f"Missing arms in {name}")
        for arm in ARMS:
            sc = row["scores"][arm]
            check(set(sc) == set(METRICS), f"Missing metrics in {name}/{arm}")
            check(all(math.isfinite(v) for v in sc.values()), f"Nonfinite score in {name}/{arm}")

        # Verify archive reproduction of H and F36
        for arm, key in (("H", "harmonic"), ("F36", "fista")):
            for m in ("sense_psnr_roi", "complex_psnr"):
                check(abs(row["scores"][arm][m] - arch["methods"][key][m]) <= 0.01, f"{name} {arm} {m}")
            check(abs(row["scores"][arm]["valK"] - arch["validation"][key]) <= 0.001, f"{name} {arm} valK")

        # Verify convergence & residuals
        check(not row["unresolved"], f"Unresolved PCG in {name}")
        max_drift = max(abs(row["refined_sense_psnr"][a] - row["scores"][a]["sense_psnr_roi"]) for a in PCG_ARMS)
        check(abs(max_drift - row["max_pcg_drift_db"]) <= 1e-12 and max_drift <= 0.01, f"PCG drift in {name}")
        for split in ("observed", "train"):
            for a in PCG_ARMS:
                c = row["costs"][split][a]
                check(0 <= c["residual"] <= 1e-3 and 0 <= c["steps"] <= 28, f"Solve check {name}/{split}/{a}")

        # Verify exact contrasts and +0.30 dB decision
        for arm in CONTRAST_ORDER:
            expected = {k: row["scores"]["H"][k] - row["scores"][arm][k] for k in METRICS}
            for k in METRICS:
                check(abs(expected[k] - row["h_minus"][arm][k]) <= 1e-12, f"Contrast {name} H-{arm} {k}")
        for comp in PRIMARY_COMPARATORS:
            d = row["h_minus"][comp]
            passed = (
                d["sense_psnr_roi"] >= 0.30
                and d["dynamic_complex_psnr"] > 0.0
                and d["sense_hfen_roi"] <= 0.0
                and d["valK"] <= 0.0
            )
            check(passed == row["passes_vs"][comp], f"Decision mismatch {name}/{comp}")
        check(row["passes_screen"] == all(row["passes_vs"].values()), f"Pilot screen mismatch {name}")

        ed = row["energy_diagnostics"]
        check(ed["jensen_max_violation"] <= 1e-12, f"Jensen check failed in {name}")

    check(
        data["passes_screen"] == all(data["pilots"][n]["passes_screen"] for n in PILOTS),
        "Overall screen mismatch",
    )

    report = report_path.read_text(encoding="utf-8")
    tables = build_tables(data)
    for section, rows in tables.items():
        for line in rows:
            check(line in report, f"Missing or stale {section} row in {report_path.name}: {line}")

    n_pass = sum(int(data["pilots"][n]["passes_screen"]) for n in PILOTS)
    total_rows = sum(len(v) for v in tables.values())
    print(f"{total_rows} A2c table rows verified. A2c +0.30 dB screen: {n_pass}/2 ({data['passes_screen']}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-tables", action="store_true")
    args = parser.parse_args()
    if args.print_tables:
        json_path = HERE / "dcac_budget_pilots.json"
        print("JSON_SHA:", digest(json_path))
        tables = build_tables(json.loads(json_path.read_bytes()))
        for name, rows in tables.items():
            print(f"=== {name.upper()} ===")
            print("\n".join(rows))
    else:
        audit()


if __name__ == "__main__":
    main()
