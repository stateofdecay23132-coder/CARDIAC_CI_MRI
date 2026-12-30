"""AI-assisted: post-hoc A2b on the same two pilots, without fitting the holdout.

See docs/research/ENERGY_PROTOCOL_RU.md. Independent NumPy assembly, shared 3H PCG.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.ndimage import gaussian_filter
from scripts import audit_harmonic_mechanism as a
from scripts import run_phase3h as bench

from inr4d.recon import harmonic_sense as h

DOC = a.ROOT / "docs/research"
PROTOCOL_SHA = "a058e59ac5b06d78e9005b46e47c4968bb5852b7a7d0a257030fe986a443546c"
A2_SHA = "31364e26554b4d2c172898145016747896e845a589088203d0e3c4af7b6b8952"
CACHE_SHA = {
    "fs_0151_0_55T.h5": "dd7341a693c816e2c52722e2603f5db5133ea7fb024b211279e555d93f34c97d",
    "fs_0009_1_5T.h5": "5044b7156134955dc3d571942ba9761ec15970018c81568656505032f66c6840",
}
ARMS = ("H", "S", "G", "E")


def ratio(num, den):
    a.require(np.all((den > 0) | ((num == 0) & (den == 0))), "Undefined energy ratio")
    return np.divide(num, den, out=np.ones_like(num, dtype=float), where=den > 0)


def match(ac, power):
    """Match penalties without using a reference or fitting hyperparameters."""
    r = ac.sum(axis=-1, keepdims=True)
    c = ac.sum(axis=(0, 1), keepdims=True)
    sep = r * c / c.sum() if c.sum() else np.zeros_like(ac)
    target = (ac * power).sum(axis=-1, keepdims=True)
    baseline = (sep * power).sum(axis=-1, keepdims=True)
    global_scale = ratio(target.sum(), baseline.sum())
    local_scale = ratio(target, baseline)
    weights = {"H": ac, "S": sep, "G": sep * global_scale, "E": sep * local_scale}
    np.testing.assert_allclose((weights["E"] * power).sum(-1, keepdims=True), target, rtol=1e-10)
    np.testing.assert_allclose((weights["G"] * power).sum(), target.sum(), rtol=1e-10)
    return weights, float(ratio(baseline.sum(), target.sum()))


def priors(pilot, maps, variance):
    """Build the four precisions in float64 without using 3H's precision implementation."""
    p = np.asarray(pilot, dtype=np.complex128)
    s = np.asarray(maps, dtype=np.complex128)
    z = np.fft.fft(p, axis=-1, norm="ortho")
    t = p.shape[-1]
    a.require(t >= 2 and np.isfinite(variance) and variance > 0, "Invalid prior inputs")
    k = np.arange(t)

    def pool(q):
        return gaussian_filter(q, (1.25, 1.25, 0), mode="wrap")

    dynamic = pool(np.sum(np.abs(z[..., 1:]) ** 2, axis=-1, keepdims=True) / t)
    lam = np.abs(1 - np.exp(2j * np.pi * k / t)) ** 2
    temporal = (variance * (t * t - 1) / (36 * t)) * lam / (dynamic + variance / t)
    built = {key: (temporal.copy(), []) for key in ARMS}
    ratios = []
    for axis in (0, 1):
        overlap = np.einsum("chw,chw->hw", s.conj(), np.roll(s, -1, axis + 1))[..., None]
        u = overlap / np.maximum(np.abs(overlap), 1e-8)
        power = np.abs(z - u * np.roll(z, -1, axis)) ** 2
        local = pool((power + power[..., (-k) % t]) / 2)
        weight = (np.abs(overlap) >= 1e-8) * variance / (variance + local) / (2 + (k != 0))
        ac, relative = match(weight[..., 1:], power[..., 1:])
        ratios.append(relative)
        for key, (diag, edges) in built.items():
            w = np.concatenate((weight[..., :1], ac[key]), axis=-1)
            a.require(np.isfinite(w).all() and (w >= 0).all(), "Invalid coefficient")
            diag += w + np.roll(w, 1, axis)
            edges.append(w * u)
    return built, ratios


@torch.no_grad()
def reconstruct(k, mask, s, pilot, variance):
    y, m, maps, x = h._inputs(k, mask, s, pilot, a.CPU)
    op = h.MultiCoilKTOperator(maps, m)
    normal = h._cartesian_normal(op)
    rhs, z0 = h._tfft(op.adjoint(y)), h._tfft(x)
    data_diag = maps.abs().square().sum(0)[..., None] * m.float().mean()
    built, ratios = priors(pilot, s, variance)
    out, diagnostics = {}, {}
    for arm, (diag, edges) in built.items():
        q = (
            torch.tensor(diag, dtype=torch.float32),
            [torch.tensor(edge, dtype=torch.complex64) for edge in edges],
        )
        out[arm], diagnostics[arm], _ = a.solve(normal, rhs, z0, data_diag, q, False)
        a.require(diagnostics[arm]["residual"] <= 1e-3, "Unresolved linear system")
        a.require(np.isfinite(out[arm]).all(), "Nonfinite reconstruction")
    return out, diagnostics, ratios


def evaluate(path, row, previous, cache):
    scan = bench.load_ocmr_h5(path)
    mask, _, _ = a.split(scan.kspace.shape[1:], row)
    observed = np.where(mask[None], scan.kspace, np.nan)
    k, w, s, v = bench.measure(observed, scan.noise_samples, mask, a.CPU)
    a.require(np.isfinite(k).all() and not k[:, ~mask].any(), "Invalid measured data")
    if cache is None:
        pilot = bench.llr_gd_fista_step_recon(
            k,
            mask,
            s,
            noise_var=v,
            step_size=0.50,
            patch_size=12,
            max_iter=36,
            use_g_map=True,
            device=a.CPU,
            seed=0,
        )["reconstructed"]
    else:
        p = cache / (path.name + "-fista.npy")
        a.require(hashlib.sha256(p.read_bytes()).hexdigest() == CACHE_SHA[path.name], "Wrong pilot")
        pilot = np.load(p, allow_pickle=False)
        with np.load(cache / (path.name + "-meas.npz"), allow_pickle=False) as saved:
            np.testing.assert_array_equal(mask, saved["mask"])
            np.testing.assert_allclose(k, saved["k"], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(s, saved["s"], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(v, saved["v"], atol=1e-6, rtol=1e-6)
    images, info, ratios = reconstruct(k, mask, s, pilot, v)
    _, projection, sense, roi = bench.reference(bench.whiten_with(w, scan.kspace), s, a.CPU)
    a.require(list(roi) == row["roi"], "Changed ROI")
    scores = {
        key: bench.signal_scores(image, sense, projection, roi) for key, image in images.items()
    }
    for arm in ("H", "S"):
        for key in ("sense_psnr_roi", "complex_psnr"):
            a.require(abs(previous["scores"][arm][key] - scores[arm][key]) <= 0.01, "A2 mismatch")
    delta = {
        arm: {key: v - scores[arm][key] for key, v in scores["H"].items()} for arm in ("G", "E")
    }
    e = delta["E"]
    return {
        "scores": scores,
        "solves": info,
        "ac_energy_s_over_h": ratios,
        "h_minus": delta,
        "screen": e["sense_psnr_roi"] >= 0.10
        and e["dynamic_complex_psnr"] > 0
        and e["sense_hfen_roi"] <= 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--pilot-cache", type=Path, help="Only the original SHA-verified dev cache")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name, expected in (
        ("ENERGY_PROTOCOL_RU.md", PROTOCOL_SHA),
        ("mechanism_pilots.json", A2_SHA),
    ):
        raw = (DOC / name).read_bytes().replace(b"\r\n", b"\n")
        a.require(hashlib.sha256(raw).hexdigest() == expected, "Changed " + name)
    previous = json.loads((DOC / "mechanism_pilots.json").read_bytes())["pilots"]
    rows = a.locked_inputs()
    for name in a.PILOTS:
        a.verify_input(args.data / name, rows[name])
    pilots = {
        name: evaluate(args.data / name, rows[name], previous[name], args.pilot_cache)
        for name in a.PILOTS
    }
    print(
        json.dumps(
            {
                "protocol_sha256": PROTOCOL_SHA,
                "a2_sha256": A2_SHA,
                "cached_pilot": args.pilot_cache is not None,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pilots": pilots,
                "screen": all(x["screen"] for x in pilots.values()),
            },
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
