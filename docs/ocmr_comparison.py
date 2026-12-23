"""Verify the README table from archived per-scan scores. Plotting is optional."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

LOCK = Path(__file__).resolve().parents[1] / "results/phase3h_harmonic_sense/locked"
# scripts/run_phase3h.py defines DEV and CHECK. One DEV scan is absent from the 36.
EXCLUDED = {"fs_0151_0_55T.h5", "fs_0009_1_5T.h5", "fs_0038_3T.h5",
            "fs_0111_0_55T.h5", "fs_0039_3T.h5"}
FIELDS = ("0.55T", "1.5T", "3.0T")
REGIMES = ("R8x_vista", "R12x_vista")


def read_pairs():
    pairs = {}
    with (LOCK / "phase3h_cases.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            scan, method = row["file"], row["method"]
            if scan in EXCLUDED or method not in ("harmonic", "prompt"):
                continue
            scores = pairs.setdefault(scan, {"field": row["field_group"]})
            key = row["regime"], method
            value = float(row["psnr_roi"])
            if (key in scores or not math.isfinite(value) or scores["field"] != row["field_group"]
                    or scores["field"] not in FIELDS or key[0] not in REGIMES):
                raise ValueError(f"Inconsistent record for {scan}")
            scores[key] = value
    if len(pairs) != 32 or any(len(row) != 5 for row in pairs.values()):
        raise ValueError("Expected 32 scans with two methods at both accelerations")
    return list(pairs.values())


def report(rows):
    archive = json.loads((LOCK / "phase3h_summary.json").read_text())
    if not archive["complete"]:
        raise ValueError("Incomplete Phase 3H archive")
    print("Mask         Field      H       P    Mean Δ   Median Δ    H wins")
    for regime in REGIMES:
        for field in ("All", *FIELDS):
            group = [r for r in rows if field == "All" or r["field"] == field]
            h = [r[regime, "harmonic"] for r in group]
            p = [r[regime, "prompt"] for r in group]
            delta = [a-b for a, b in zip(h, p)]
            wins = sum(d > 0 for d in delta)
            if field == "All":
                ref = archive["groups"][regime]["unseen_by_3h"]["harmonic-prompt"]["psnr_roi"]
                stats = dict(n=len(group), wins=wins, mean_first=mean(h), mean_second=mean(p),
                             median=median(delta), delta=mean(delta))
                if not all(math.isclose(v, ref[k], abs_tol=1e-10) for k, v in stats.items()):
                    raise ValueError(f"Summary mismatch for {regime}")
            print(f"{regime:<12} {field:5} {mean(h):7.3f} {mean(p):7.3f} "
                  f"{mean(delta):+8.3f} {median(delta):+10.3f}    {wins:2}/{len(group)}")


def plot(rows):
    import matplotlib.pyplot as plt

    bg, ink, muted = "#101d2c", "#f1f6fa", "#b5c6d8"
    colors = ("#ffbc78", "#4dd8c3")
    fig = plt.figure(figsize=(11, 4.9), facecolor=bg)
    ax = fig.add_axes((.083, .15, .885, .65), facecolor=bg)
    fig.text(.038, .895, "Harmonic SENSE  −  PromptMR+", color=ink, weight="bold", size=19)
    fig.text(.039, .827, "Heart ROI PSNR difference (dB)   /   One vertical pair per scan", color=muted, size=13)
    x = 0
    for field in FIELDS:
        group = [r for r in rows if r["field"] == field]
        start = x
        for r in sorted(group, key=lambda r: r[REGIMES[0], "harmonic"]-r[REGIMES[0], "prompt"]):
            values = [r[k, "harmonic"]-r[k, "prompt"] for k in REGIMES]
            positions = (x-.23, x+.23) if abs(values[0]-values[1]) < .65 else (x, x)
            ax.plot(positions, values, color="#688099", lw=1.6)
            for i in (0, 1):
                ax.scatter(positions[i], values[i], s=78, c=colors[i], marker=("o", "D")[i],
                           edgecolors=bg, zorder=4, label=("8×", "12×")[i] if x == 0 else None)
            x += 1
        ax.text((start+x-1)/2, -7.8, f"{field[:-1]} T   ·   n = {len(group)}",
                color=ink, ha="center", size=13)
        if field != FIELDS[-1]:
            ax.axvline(x+.5, lw=1, color="#435870")
        x += 2
    ax.set(xlim=(-1, x-2), ylim=(-6, 9), xticks=[], yticks=[-4, 0, 4, 8])
    ax.tick_params(length=0, pad=9, colors=muted, labelsize=12)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#2c4157")
    ax.axhline(0, color="#95a7b9", lw=1)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.26), frameon=False,
              labelcolor=ink, ncol=2, fontsize=15, handletextpad=.1, columnspacing=.6)
    fig.savefig(Path(__file__).parent / "figures/ocmr.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Rebuild the figure with Matplotlib")
    args = parser.parse_args()
    scans = read_pairs()
    report(scans)
    if args.plot:
        plot(scans)
