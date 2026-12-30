"""Two local development scans only. See docs/research/MECHANISM_PROTOCOL_RU.md.

AI-assisted: isolated, fixed controls of the frozen Phase 3H precision.
Run from the repository root with PYTHONPATH=src:. No downloads, no model weights.
"""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
import torch
from scripts import run_phase3h as bench

from inr4d.recon import harmonic_sense as h

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/research/MECHANISM_PROTOCOL_RU.md"
ARCHIVE = ROOT / "results/phase3h_harmonic_sense/locked/phase3h_raw.json"
PROTOCOL_SHA = "99162929287b29fc33363987900e08a9c376ee75b74e701b09ffd783ea4cafb5"
ARCHIVE_SHA = "53e9904a3d55062b946a658e04c0d5196d674649991b0b42cf638fa6eb4be0ec"
PILOTS = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5")
ARMS = ("H", "S", "B", "Q", "U", "T0")
CPU = torch.device("cpu")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ac_control(a, arm):
    """a has layout [row, col, frequency] for one spatial direction, AC only."""
    if arm == "B":
        return a.mean(-1, keepdim=True).expand_as(a)
    if arm != "S":
        raise ValueError("Only S and B modify just the AC block")
    r = a.sum(-1, keepdim=True, dtype=torch.float64)
    c = a.sum((0, 1), keepdim=True, dtype=torch.float64)
    mass = c.sum()
    if mass == 0:
        return torch.zeros_like(a)
    return (r * (c / mass)).to(a.dtype)


def temporal(pilot, variance):
    """Rebuild only the temporal part, avoiding cancellation in the DC diagonal."""
    t = pilot.shape[-1]
    k = torch.arange(t, device=pilot.device, dtype=pilot.real.dtype)
    lap = 4 * torch.sin(math.pi * k / t).square()
    power = h._pool((pilot - pilot.mean(-1, keepdim=True)).abs().square().mean(-1, keepdim=True))
    return variance * (t * t - 1) / (12 * t) * lap / (power + variance / t) / 3


def control(precision, time_diag, arm):
    """Keep the frozen per-scan H transport and weights unless explicitly ablated."""
    if arm not in ARMS:
        raise ValueError("Unknown control")
    if arm == "H":
        return precision
    diag = torch.zeros_like(time_diag) if arm == "T0" else time_diag.clone()
    links = []
    for axis, edge in enumerate(precision[1]):
        a = edge.abs()
        if arm in ("S", "B"):
            ac = ac_control(a[..., 1:], arm)
            scale = torch.cat((a[..., :1], ac), dim=-1)
        elif arm == "Q":
            active = (a[..., :1] > 0).to(a.dtype)
            scale = active * (a.sum((0, 1), keepdim=True) / active.sum().clamp_min(1))
        else:
            scale = a
        if arm == "U":
            link = scale.to(edge.dtype)
        elif arm == "T0":
            link = edge
        else:
            phase = edge / torch.where(a > 0, a, 1)
            link = phase * scale
            if arm in ("S", "B"):
                link[..., 0] = edge[..., 0]
        diag = diag + scale + scale.roll(1, dims=axis)
        links.append(link)
    return diag, links


def relative_change(precision, sep):
    """Relative Frobenius distance on the concatenated two AC weight matrices."""
    diff, total = 0.0, 0.0
    for x, y in zip(precision[1], sep[1], strict=True):
        a, b = x[..., 1:].abs().double(), y[..., 1:].abs().double()
        diff += float((a - b).square().sum())
        total += float(a.square().sum())
    return math.sqrt(diff / total) if total else 0.0


def solve(normal, rhs, z0, data_diag, precision, refine):
    diag, links = precision

    def lhs(z):
        return h._tfft(normal(h._tifft(z))) + h._graph(z, diag, links)

    pre = (data_diag + diag).clamp_min(1e-10).reciprocal()
    z, count, residual = h._pcg(lhs, rhs, z0, pre)
    info = {"steps": count, "residual": residual}
    extra = None
    if refine:
        updated, more, rel = h._pcg(lhs, rhs, z, pre)
        extra = h._tifft(updated).numpy()
        info.update(extra_steps=more, refined_residual=rel)
    return h._tifft(z).numpy(), info, extra


@torch.no_grad()
def reconstruct(k, mask, s, pilot, variance, refine=False):
    """Only measured data. The reference and ROI are inaccessible to this function."""
    y, m, maps, x = h._inputs(k, mask, s, pilot, CPU)
    op = h.MultiCoilKTOperator(maps, m)
    normal = h._cartesian_normal(op)
    rhs, z0 = h._tfft(op.adjoint(y)), h._tfft(x)
    data_diag = maps.abs().square().sum(0)[..., None] * m.float().mean()
    precision = h._precision(x, maps, variance)
    time_diag = temporal(x, variance)
    out, diagnostics, refined = {}, {}, {}
    for arm in ARMS:
        q = control(precision, time_diag, arm)
        image, info, extra = solve(normal, rhs, z0, data_diag, q, refine and arm in ("H", "S"))
        if arm == "S":
            info["relative_ac_distance"] = relative_change(precision, q)
        out[arm], diagnostics[arm] = image, info
        if extra is not None:
            refined[arm] = extra
    for image in (*out.values(), *refined.values()):
        require(np.isfinite(image).all(), "Nonfinite image")
    return out, diagnostics, refined


def fit(raw, noise, mask, refine=False):
    masked = np.where(mask[None], raw, np.nan)
    k, w, s, v = bench.measure(masked, noise, mask, CPU)
    require(np.isfinite(k).all() and not k[:, ~mask].any(), "Mask isolation failed")
    x = bench.llr_gd_fista_step_recon(
        k,
        mask,
        s,
        noise_var=v,
        step_size=0.50,
        patch_size=12,
        max_iter=36,
        use_g_map=True,
        device=CPU,
        seed=0,
    )["reconstructed"]
    return w, s, reconstruct(k, mask, s, x, v, refine)


def locked_inputs():
    for path, expected in ((PROTOCOL, PROTOCOL_SHA), (ARCHIVE, ARCHIVE_SHA)):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == expected, f"Changed input {path.name}")
    records = json.loads(ARCHIVE.read_bytes())["records"]
    rows = [r for r in records if r["file"] in PILOTS and r["regime"] == "R8x_vista"]
    require(len(rows) == 2 and {r["file"] for r in rows} == set(PILOTS), "Pilot mismatch")
    require(h.PCG_STEPS == 28 and h.POOL_SIGMA_PX == 1.25, "Baseline constants changed")
    return {r["file"]: r for r in rows}


def verify_input(path, row):
    require(path.name == row["file"] and path.name in PILOTS, "Only the two fixed pilots")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == row["data_sha256"], "Incorrect local input")


def split(shape, row):
    mask, _ = bench.make_vista_kt_mask(*shape, accel=8, pe_axis=0)
    train, val = bench.val_split(mask)
    require(np.array_equal(train | val, mask) and not (train & val).any(), "Split overlap")
    require(bench.digest(mask) == row["mask_sha256"], "Mask mismatch")
    require(bench.digest(train) == row["validation"]["train_sha256"], "Train mismatch")
    require(bench.digest(val) == row["validation"]["val_sha256"], "Holdout mismatch")
    require(int(val.sum()) == row["validation"]["n_val"] > 0, "Empty or changed holdout")
    return mask, train, val


def assess(scores, refined, solves):
    """A2 directional screen, never a rule to select a new reconstruction."""
    require(set(scores) == set(ARMS) and set(refined) == {"H", "S"}, "Missing arm")
    require(set(solves) == {"observed", "train"}, "Both fits required")
    for fits in solves.values():
        require(set(fits) == set(ARMS), "Incomplete fit")
    differences = {
        name: {key: v - scores[name][key] for key, v in scores["H"].items()} for name in ARMS[1:]
    }
    d = differences["S"]
    drift = refined["H"] - refined["S"] - d["sense_psnr_roi"]
    unresolved = [
        f"{split_name}/{arm}"
        for split_name, fits in solves.items()
        for arm, item in fits.items()
        if max(item["residual"], item.get("refined_residual", 0)) > 1e-3
    ]
    eligible = (
        not unresolved
        and abs(drift) <= 0.01
        and d["sense_psnr_roi"] >= 0.10
        and d["dynamic_complex_psnr"] > 0
        and d["sense_hfen_roi"] <= 0
        and d["valK"] <= 0
    )
    return {
        "h_minus": differences,
        "contrast_drift_db": drift,
        "unresolved": unresolved,
        "passes_screen": eligible,
    }


def evaluate(path, row):
    scan = bench.load_ocmr_h5(path)
    mask, train, val = split(scan.kspace.shape[1:], row)
    w, s, (images, info, extra) = fit(scan.kspace, scan.noise_samples, mask, refine=True)
    wt, st, (held, info_train, _) = fit(scan.kspace, scan.noise_samples, train)
    # Evaluation starts only after freezing both fits.
    _, projection, sense, roi = bench.reference(bench.whiten_with(w, scan.kspace), s, CPU)
    require(list(roi) == row["roi"], "Reference crop mismatch")
    target = bench.whiten_with(wt, np.where(val[None], scan.kspace, 0))
    require(np.linalg.norm(target) > 0, "Empty validation target")
    scores = {}
    for arm in ARMS:
        scores[arm] = bench.signal_scores(images[arm], sense, projection, roi)
        scores[arm]["valK"] = bench._compute_dc_residual(held[arm], target, val, st, CPU)
    for key in ("sense_psnr_roi", "complex_psnr"):
        require(abs(scores["H"][key] - row["methods"]["harmonic"][key]) <= 0.01, key)
    require(abs(scores["H"]["valK"] - row["validation"]["harmonic"]) <= 0.001, "valK")
    refined = {
        a: bench.signal_scores(x, sense, projection, roi)["sense_psnr_roi"]
        for a, x in extra.items()
    }
    solves = {"observed": info, "train": info_train}
    result = dict(
        scores=scores, solves=solves, refined_sense_psnr=refined, **assess(scores, refined, solves)
    )
    json.dumps(result, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Existing OCMR pilot directory")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = locked_inputs()
    for name in PILOTS:
        verify_input(args.data / name, rows[name])
    results = {n: evaluate(args.data / n, rows[n]) for n in PILOTS}
    report = {
        "protocol_sha256": PROTOCOL_SHA,
        "archive_sha256": ARCHIVE_SHA,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pilots": results,
        "passes_screen": all(x["passes_screen"] for x in results.values()),
    }
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
