"""AI-assisted: reproduce A3 figures from recorded scores, without any images."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

if __package__:
    from . import a3_evidence as ev
    from . import check_phase_a3 as audit
else:
    import a3_evidence as ev
    import check_phase_a3 as audit

INK, SLATE, GRID = "#152d40", "#445d6e", "#dae3e9"
TEAL, ORANGE, BLUE = "#006960", "#aa4e0e", "#204980"
HERE = Path(__file__).resolve().parent


def text(fig, x, y, s, size=10, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
    )


def rule(fig, y):
    fig.add_artist(
        Line2D([0.033, 0.967], [y, y], color=GRID, linewidth=0.9, transform=fig.transFigure)
    )


def panel(fig, rect, limits, ticks, ymax):
    ax = fig.add_axes(rect)
    ax.set(xlim=limits, ylim=(-0.5, ymax + 0.5), xticks=ticks, yticks=[])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9, colors=SLATE)
    for x in ticks:
        ax.axvline(x, color=GRID if x else SLATE, lw=0.7 if x else 1.1, zorder=0)
    return ax


def forest(records):
    fig = Figure(figsize=(11.4, 5.4))
    text(fig, 0.033, 0.928, "Myocardial PSNR at 8×", 18, bold=True)
    text(
        fig,
        0.967,
        0.928,
        "OCMR    /    12 records with valid reference masks",
        10,
        SLATE,
        align="right",
    )
    text(
        fig,
        0.033,
        0.852,
        "Harmonic SENSE minus each comparator (dB). Positive values favour Harmonic SENSE.",
        11,
        SLATE,
    )
    groups = [
        ("prescan", "Noise prescan", TEAL, "o"),
        ("fallback", "Readout edges", ORANGE, "s"),
        ("pooled", "Pooled", BLUE, "D"),
    ]
    arms = [
        ("D", "DC/AC (D)"),
        ("QT", "Temporal (QT)"),
        ("F36", "GD-FISTA (36)"),
        ("F72", "GD-FISTA (72)"),
        ("H_space_only", "Spatial term only"),
        ("H_time_only", "Temporal term only"),
        (ev.PM, ev.PM),
    ]
    bottom, height = 0.209, 0.515
    y = (6.4, 5.4, 4.4, 3.4, 2.4, 1.4, 0)

    def yfig(t):
        return bottom + height * (t + 0.5) / 7.4

    text(fig, 0.033, 0.769, "Comparator", 10, bold=True)
    for yi, (_, label) in zip(y, arms, strict=True):
        text(fig, 0.033, yfig(yi), label, 10)
    rule(fig, 0.741)
    rule(fig, yfig(0.7))
    for j, (label, head, color, marker) in enumerate(groups):
        group = ev.rows(records, label)
        left = 0.226 + 0.257 * j
        text(fig, left, 0.769, f"{head}  (n = {len(group)})", 10, color, bold=True)
        ax = panel(fig, [left, bottom, 0.163, height], (-1, 5.25), [-1, 0, 1, 2, 3, 4, 5], 6.4)
        for yi, (arm, _) in zip(y, arms, strict=True):
            data = ev.paired(ev.diff(group, arm, ev.RSS if arm == ev.PM else ev.SENSE))
            lo, hi = data["ci95"]
            ev.check(-1 <= lo <= hi <= 5.25, "Expand figure range")
            ax.plot([lo, hi], [yi, yi], color=color, lw=1.7, solid_capstyle="round")
            ax.plot(
                data["mean"],
                yi,
                marker=marker,
                color=color,
                markersize=6,
                markeredgewidth=0.6,
                markeredgecolor="white",
            )
            text(
                fig,
                left + 0.222,
                yfig(yi),
                f"{data['mean']:+.3f}",
                10,
                color,
                bold=True,
                align="right",
            )
    rule(fig, 0.122)
    text(
        fig,
        0.033,
        0.08,
        "Points show paired means. Lines show 95% percentile intervals from 10,000 record-level bootstrap samples.",
        9.3,
        SLATE,
    )
    text(
        fig,
        0.033,
        0.038,
        "The first six comparisons use SENSE magnitude. PromptMR+ uses RSS for both methods. The prescan group is below the planned minimum of 10.",
        8.8,
        SLATE,
    )
    return fig


def contributions(records, cohort):
    """Use one denominator per record to preserve additivity across bands."""
    fig = Figure(figsize=(11.4, 6.9))
    field = {r["file"]: r["field_t"] for r in cohort["records"]}
    text(fig, 0.033, 0.942, "Where did the complex error decrease?", 17, bold=True)
    text(fig, 0.967, 0.942, "OCMR    /    8×", 10, SLATE, align="right")
    text(
        fig,
        0.033,
        0.888,
        "Error reduction from DC/AC (D) to Harmonic SENSE, in percentage points of each record’s total D error.",
        10.6,
        SLATE,
    )
    gs = [ev.rows(records, label) for label in ("prescan", "fallback")]
    group = gs[0] + gs[1]
    scores = ev.error_contributions(group)
    labels = ("DC", "Harmonics 1–3", "Harmonics 4 and above")
    bottom, height = 0.221, 0.551

    def yfig(y):
        return bottom + height * (y + 0.5) / 13

    text(fig, 0.033, 0.821, "File ID", 10, bold=True)
    text(fig, 0.107, 0.821, "Field", 10, bold=True)
    text(fig, 0.967, 0.821, "Total", 10, bold=True, align="right")
    rule(fig, 0.793)
    rule(fig, yfig(6))
    for i, r in enumerate(group):
        y = 12 - i if i < len(gs[0]) else 11 - i
        text(fig, 0.033, yfig(y), r["file"][3:7], 10)
        text(fig, 0.107, yfig(y), f"{field[r['file']]:g} T", 9, SLATE)
        text(fig, 0.967, yfig(y), f"{scores[i, 3]:+.2f}%", 10, bold=True, align="right")
    for j, head in enumerate(labels):
        left = 0.19 + 0.236 * j
        text(fig, left, 0.821, head, 10, bold=True)
        ax = panel(fig, [left, bottom, 0.162, height], (-2, 18), [0, 5, 10, 15], 12)
        for i, val in enumerate(scores[:, j]):
            ev.check(-2 < val < 18, "Expand figure range")
            a = i < len(gs[0])
            marker, color, y = ("o", TEAL, 12 - i) if a else ("s", ORANGE, 11 - i)
            ax.plot([0, val], [y, y], color=color, lw=1.65, zorder=1)
            ax.plot(val, y, marker=marker, color=color, markersize=5.4, zorder=2)
            text(fig, left + 0.214, yfig(y), f"{val:+.2f}", 9.2, color, align="right")
        text(
            fig,
            left + 0.214,
            0.141,
            f"{scores[:, j].mean():+.2f} pp",
            10,
            BLUE,
            bold=True,
            align="right",
        )
    rule(fig, 0.170)
    text(fig, 0.033, 0.141, "Record mean", 10, BLUE, bold=True)
    text(fig, 0.967, 0.141, f"{scores[:, 3].mean():+.2f}%", 10, BLUE, bold=True, align="right")
    rule(fig, 0.113)
    text(fig, 0.033, 0.08, "●  Noise prescan", 9.3, TEAL, True)
    text(fig, 0.221, 0.08, "■  Readout edges", 9.3, ORANGE, True)
    text(fig, 0.432, 0.08, "Each row uses the temporal union of the myocardial masks.", 9.3, SLATE)
    text(
        fig,
        0.033,
        0.036,
        "Positive values mean less error with Harmonic SENSE. The three contributions sum to the total before rounding. All bands use the same scale.",
        9.1,
        SLATE,
    )
    return fig


def acceleration_pairs(records, cohort):
    """Both accelerations for the same records, with the 12× FAC error contrast."""
    fig = Figure(figsize=(12, 6.8))
    fields = {r["file"]: r["field_t"] for r in cohort["records"]}
    groups = [ev.same_records(records, k)["files"] for k in ("prescan", "fallback")]
    names = [name for group in groups for name in group]
    ev.check([len(g) for g in groups] == [6, 6], "Unexpected paired cohort")
    r8, r12 = ([records[acc][name] for name in names] for acc in (ev.R8, ev.R12))
    bottom, height = 0.213, 0.556
    rows = list(range(12, 6, -1)) + list(range(5, -1, -1))

    def ypos(y):
        return bottom + height * (y + 0.5) / 13

    text(fig, 0.033, 0.932, "Paired myocardial PSNR differences", 18, bold=True)
    text(
        fig,
        0.967,
        0.932,
        "OCMR   /   12 records with valid pseudo-labels",
        10,
        SLATE,
        align="right",
    )
    text(
        fig,
        0.033,
        0.865,
        "Harmonic SENSE (H) minus the indicated method. Higher PSNR favours H.",
        10.5,
        SLATE,
    )
    for x, color, marker, label in [(0.774, ORANGE, "o", "8×"), (0.854, TEAL, "D", "12×")]:
        fig.add_artist(
            Line2D(
                [x], [0.865], marker=marker, markersize=7, color=color, transform=fig.transFigure
            )
        )
        text(fig, x + 0.013, 0.865, label, 11, color, True)
    text(fig, 0.033, 0.797, "File", 10, bold=True)
    text(fig, 0.092, 0.797, "Field", 10, bold=True)
    text(fig, 0.16, 0.797, "Noise", 10, bold=True)
    text(fig, 0.967, 0.797, "Δ FAC error", 10, bold=True, align="right")
    rule(fig, 0.775)
    rule(fig, ypos(6))
    fac = ev.diff(r12, ev.PM, "abs_lv_fac_err_auto_pp")
    for name, y, error in zip(names, rows, fac, strict=True):
        text(fig, 0.033, ypos(y), name[3:7])
        text(fig, 0.092, ypos(y), f"{fields[name]:g} T", 9.5, SLATE)
        text(fig, 0.16, ypos(y), "Prescan" if y > 6 else "Edges", 9.5, SLATE)
        text(fig, 0.967, ypos(y), f"{error:+.2f} pp".replace("-", "−"), 10, align="right")
    for x, width, arm, key, lim, ticks in [
        (0.259, 0.154, "D", ev.SENSE, (-0.12, 1.94), [0, 0.5, 1, 1.5]),
        (0.46, 0.161, "QT", ev.SENSE, (-0.75, 1.4), [-0.5, 0, 0.5, 1]),
        (0.666, 0.18, ev.PM, ev.RSS, (-1.75, 7.1), [0, 2, 4, 6]),
    ]:
        domain = "RSS" if key == ev.RSS else "SENSE"
        text(fig, x + width / 2, 0.797, f"H − {arm}   ·   {domain}", 10, bold=True, align="center")
        ax = panel(fig, [x, bottom, width, height], lim, ticks, 12)
        first, second = (ev.diff(g, arm, key) for g in (r8, r12))
        for y, a, b in zip(rows, first, second, strict=True):
            ev.check(lim[0] <= min(a, b) and max(a, b) <= lim[1], "Clipped pair")
            ax.plot([a, b], [y + 0.09, y - 0.09], color="#a5b5bf", lw=1.2)
            ax.plot(a, y + 0.09, marker="o", color=ORANGE, ms=5.9, mec="white", mew=0.6)
            ax.plot(b, y - 0.09, marker="D", color=TEAL, ms=5.5, mec="white", mew=0.6)
        text(fig, x + width / 2, 0.136, "PSNR difference (dB)", 9, SLATE, align="center")
    rule(fig, 0.108)
    text(
        fig,
        0.033,
        0.073,
        "FAC column    H minus PromptMR+ at 12× in absolute LV fractional area change error. Positive values favour PromptMR+.",
        9.6,
        SLATE,
    )
    text(
        fig,
        0.033,
        0.035,
        "Both FAC and the myocardial masks use automated segmentation. Edges denotes noise calibration from the outer readout.",
        9.6,
        SLATE,
    )
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE.parent / "figures")
    p.add_argument("--format", choices=["svg", "png", "pdf"], default="svg")
    p.add_argument("--paired", action="store_true", help="Use the complete 8× and 12× cohort")
    args = p.parse_args()
    if args.paired:
        if __package__:
            from . import check_a3_final
        else:
            import check_a3_final
        data, cohort = check_a3_final.load()
        records = data["records"]
    else:
        data, cohort = audit.audit()
        records = data["records"][ev.R8]
    args.output.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "a3-r23",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    ):
        figures = (
            [("a3_paired", acceleration_pairs(records, cohort))]
            if args.paired
            else [
                ("a3_contrasts", forest(records)),
                ("a3_bands", contributions(records, cohort)),
            ]
        )
        for name, fig in figures:
            output = args.output / (name + "." + args.format)
            meta = {"Date": None} if args.format == "svg" else {}
            fig.savefig(output, metadata=meta, dpi=190)
            if args.format == "svg":
                lines = output.read_text(encoding="utf-8").splitlines()
                output.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
            print(output)


if __name__ == "__main__":
    main()
