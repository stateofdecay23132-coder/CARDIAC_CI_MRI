"""AI-assisted: R30 supervised diagnostic on two known A2c pilots. No model selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scripts import audit_harmonic_dcac_budget as a

h, bench = a.h, a.bench
H, QT = (1.0, 1.0, 1.0), (0.0, 0.0, 3.0)
PSNR = "sense_psnr_roi"


def search(score):
    """Deterministic coordinate screen, with the two reference estimators included."""
    current = max([H, (0.25,) * 3, (4.0,) * 3], key=score)
    for step in (4.0, 2.0):
        for i in (1, 2, 0):
            options = [current]
            for factor in (1 / step, step):
                trial = list(current)
                trial[i] *= factor
                options.append(tuple(trial))
            current = max(options, key=score)
    deletions = [current[:i] + (0.0,) + current[i + 1 :] for i in range(3)]
    return max([current, *deletions, QT], key=score)


def precision(base, temporal, weights):
    dc, ac, time = weights
    diag, links = base
    if weights == H:
        return base
    if weights == QT:
        return temporal
    scales = torch.full_like(diag[0, 0], ac)
    scales[0] = dc
    # QT is the independent, unaveraged temporal operator. H uses one third.
    out = temporal[0] * (time / 3)
    scaled = [link * scales for link in links]
    for axis, link in enumerate(scaled):
        w = link.abs()
        out = out + w + w.roll(1, dims=axis)
    return out, scaled


def prepare(scan, mask):
    k, w, s, v = bench.measure(
        np.where(mask[None], scan.kspace, np.nan), scan.noise_samples, mask, a.CPU
    )
    pilot = a.run_fista_trajectory(k, mask, s, v, checkpoints=(36,), device=a.CPU)[0]["F36"]
    y, m, st, x = h._inputs(k, mask, s, pilot, a.CPU)
    op = a.MultiCoilKTOperator(st, m)
    normal = h._cartesian_normal(op)
    z0, rhs = h._tfft(x), h._tfft(op.adjoint(y))
    base = h._precision(x, st, v)
    temporal = a.components_to_spectral_precision(a.build_temporal_only_components(pilot, v), "QT")
    data_diag = st.abs().square().sum(0)[..., None] * m.float().mean()

    def solve(weights, refine=False):
        diag, edges = precision(base, temporal, weights)

        def lhs(z):
            return h._tfft(normal(h._tifft(z))) + h._graph(z, diag, edges)

        pre = (diag + data_diag).clamp_min(1e-10).reciprocal()
        z, steps, residual = h._pcg(lhs, rhs, z0, pre)
        if refine:
            z, extra, residual = h._pcg(lhs, rhs, z, pre)
            steps += extra
        return h._tifft(z).numpy(), steps, residual

    return w, s, solve


@torch.no_grad()
def evaluate(path, row):
    a.mech.verify_input(path, row)
    scan = bench.load_ocmr_h5(path)
    mask, train, val = a.mech.split(scan.kspace.shape[1:], row)
    w, s, solve = prepare(scan, mask)
    _, proj, sense, roi = bench.reference(bench.whiten_with(w, scan.kspace), s, a.CPU)
    a.mech.require(list(roi) == row["roi"], "ROI mismatch")

    def metrics(weights, refine=False):
        img, n, r = solve(weights, refine)
        scores = bench.signal_scores(img, sense, proj, roi)
        return dict(
            weights=weights, steps=n, residual=r, **{k: float(v) for k, v in scores.items()}
        )

    trials = {}

    def score(weights):
        if weights not in trials:
            trials[weights] = metrics(weights)
            print(path.name, weights, round(trials[weights][PSNR], 5), flush=True)
        return trials[weights][PSNR]

    reference = json.loads(Path("docs/research/dcac_budget_pilots.json").read_bytes())["pilots"][
        path.name
    ]["scores"]
    for key, weights in (("H", H), ("QT", QT)):
        a.mech.require(abs(score(weights) - reference[key][PSNR]) < 0.01, "A2c mismatch")
    best = search(score)
    refined = [metrics(weights, True) for weights in dict.fromkeys((H, best))]
    solve = None  # release the observed Gram cache before the held-out fit
    wt, st, predict = prepare(scan, train)
    target = bench.whiten_with(wt, np.where(val[None], scan.kspace, 0))
    for weights in dict.fromkeys((H, QT, best)):
        trials[weights]["valK"] = float(
            bench._compute_dc_residual(predict(weights)[0], target, val, st, a.CPU)
        )
    for key, weights in (("H", H), ("QT", QT)):
        a.mech.require(
            abs(trials[weights]["valK"] - reference[key]["valK"]) < 0.001, "valK mismatch"
        )
    return {
        "file": path.name,
        "data_sha256": row["data_sha256"],
        "mask_sha256": row["mask_sha256"],
        "trials": list(trials.values()),
        "best": best,
        "gain": trials[best][PSNR] - max(trials[H][PSNR], trials[QT][PSNR]),
        "refined": refined,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = a.locked_inputs()
    records = [evaluate(args.data / name, inputs[name]) for name in a.PILOTS]
    with args.output.open("x") as f:
        json.dump(records, f, allow_nan=False, indent=2)
        f.write("\n")
