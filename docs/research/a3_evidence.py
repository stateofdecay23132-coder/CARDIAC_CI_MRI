"""AI-assisted: recalculate A3 contrasts from records, independent of the reconstruction runner."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr

R8, R12 = "R8x_vista", "R12x_vista"
PM = "PromptMR+"
SENSE, RSS = "myo_sense_psnr", "myo_rss_psnr"
CONTROLS = ("D", "F72", "QT", "F36", "H_space_only", "H_time_only")
PHYSICS_KEYS = (
    SENSE,
    "myo_hfen",
    "myo_dynamic_complex_psnr",
    "myo_xt_ssim",
    "myo_curve_nrmse",
    "valK",
    "sense_psnr_roi",
)
RSS_KEYS = ("heart_roi_rss_psnr", RSS, "myo_rss_hfen")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, expected, where="summary"):
    """Check the complete summary tree, including count, direction, CI, median and missing keys."""
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{where}: keys")
        for key in expected:
            compare(actual[key], expected[key], f"{where}/{key}")
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), f"{where}: length")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{where}/{i}")
    elif isinstance(expected, float):
        check(
            type(actual) in (float, int)
            and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0),
            f"{where}: {actual} vs {expected}",
        )
    else:
        check(
            type(actual) is type(expected) and actual == expected,
            f"{where}: {actual} vs {expected}",
        )


def rows(records, stratum="pooled", *, myo=True):
    check(stratum in ("prescan", "fallback", "pooled"), "Unknown stratum")
    return [
        r
        for _, r in sorted(records.items())
        if not r["excluded"]
        and (r["myo_valid"] or not myo)
        and (stratum == "pooled" or r["has_noise_prescan"] == (stratum == "prescan"))
    ]


def values(group, arm, key):
    scores = [r["scores"][arm] for r in group]
    array = np.array([s[key] if key in s else s["clinical"][key] for s in scores], dtype=float)
    check(array.size and np.isfinite(array).all(), f"Empty/non-finite {arm}/{key}")
    return array


def diff(group, arm, key):
    return values(group, "H", key) - values(group, arm, key)


def paired(delta):
    x = np.asarray(delta, dtype=float)
    check(x.ndim == 1 and x.size and np.isfinite(x).all(), "Invalid paired observations")
    samples = np.random.default_rng(2026).choice(x, (10_000, x.size), replace=True)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "ci95": np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist(),
        "wins_pos": int(np.sum(x > 0)),
        "wins_neg": int(np.sum(x < 0)),
    }


def gates(summary):
    """Seven numerical checks at 8x. Eligibility and the sample-size rule are separate."""
    check(summary["accel"] == 8, "No 12x decision in the protocol")
    p = summary["paired_H_minus"]
    d = p["D"]
    return (
        d[SENSE]["mean"] >= 0.30,
        d[SENSE]["ci95"][0] > 0,
        d["myo_hfen"]["mean"] <= 0.005,
        d["valK"]["mean"] <= 0.005,
        d["myo_dynamic_complex_psnr"]["mean"] > 0,
        p["F72"][SENSE]["mean"] > 0,
        p["QT"][SENSE]["mean"] > 0,
    )


def energy_ratio(group, band):
    return np.array(
        [
            r["mechanistic"]["per_harmonic_myo_mse_H"][band]
            / r["mechanistic"]["per_harmonic_myo_mse_D"][band]
            for r in group
        ]
    )


def summarize(records, accel, stratum="pooled", *, historical=False):
    eligible = rows(records, stratum, myo=False)
    group = rows(records, stratum)
    out = {
        "accel": accel,
        "n_total": len(eligible),
        "n_valid_myo": len(group),
        "n_excluded_myo": len(eligible) - len(group),
        "n_excluded_kspace": 0,
        "underpowered": len(group) < 10,
        "paired_H_minus": {
            arm: {key: paired(diff(group, arm, key)) for key in PHYSICS_KEYS} for arm in CONTROLS
        },
        "comparative_H_minus_PromptMR_plus_rss": {k: paired(diff(group, PM, k)) for k in RSS_KEYS},
    }
    m = [r["mechanistic"] for r in group]
    low = [e["gt_myo_low_k_frac"] for e in m]
    out["mechanistic_summary"] = {
        "mean_gt_myo_low_k_frac": float(np.mean(low)),
        "mean_myo_energy_ratio_d_over_h": float(
            np.mean([e["myo_energy_ratio_d_over_h"] for e in m])
        ),
        "max_parseval_rel_err": max(e["parseval_rel_err"] for e in m),
        **{
            f"mean_{b}_mse_ratio_H_over_D": float(energy_ratio(group, b).mean())
            for b in ("low_k1_3", "high_k4plus")
        },
    }
    if len(m) >= 3:
        rho, p = spearmanr(diff(group, "D", SENSE), low)
        out["spearman_gain_vs_low_k"] = {"rho": float(rho), "pvalue": float(p)}
    if historical:
        check(stratum == "pooled" and accel == 8, "Historical flag is defined only for pooled R8")
        out["passes_a3_go"] = not out["underpowered"] and all(gates(out))
    elif accel == 12:
        out["status"] = "secondary_only"
    elif stratum != "prescan":
        out["status"] = "exploratory"
    else:
        out["status"] = (
            "inconclusive" if out["underpowered"] else ("go" if all(gates(out)) else "no-go")
        )
    return out


def same_records(records, stratum="pooled"):
    """Paired shifts with the same file, slice, label status and noise stratum at both R."""
    a, b = (rows(records[key], stratum) for key in (R8, R12))
    x, y = ({r["file"]: r for r in group} for group in (a, b))
    files = sorted(x.keys() & y.keys())
    check(files, "No records at both accelerations")
    for name in files:
        for key in ("h5_sha256", "slice_idx", "has_noise_prescan", "shape", "mask_source"):
            check(x[name][key] == y[name][key], f"Unpaired {key} in {name}")
    u, v = ([mapping[name] for name in files] for mapping in (x, y))
    first, second = diff(u, PM, RSS), diff(v, PM, RSS)
    return {
        "files": files,
        "gap8": paired(first),
        "gap12": paired(second),
        "H": paired(values(v, "H", RSS) - values(u, "H", RSS)),
        "PromptMR+": paired(values(v, PM, RSS) - values(u, PM, RSS)),
        "change": paired(second - first),
        "HD12": paired(diff(v, "D", SENSE)),
    }


BANDS = ("dc", "low_k1_3", "high_k4plus", "total")


def error_contributions(group):
    """Additive percentage points relative to D's total complex error, per record."""

    def energies(arm):
        return np.array(
            [
                [r["mechanistic"][f"per_harmonic_myo_mse_{arm}"][band] for band in BANDS]
                for r in group
            ],
            dtype=float,
        )

    d, h = energies("D"), energies("H")
    check(np.all(d[:, -1] > 0), "Zero D error")
    contributions = 100 * (d - h) / d[:, -1:]
    check(
        np.allclose(contributions[:, :3].sum(axis=1), contributions[:, -1], atol=1e-8, rtol=0),
        "Non-additive band contributions",
    )
    return contributions
