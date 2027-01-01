"""AI-assisted: tiny checks of oracle operators and evidence conventions."""

import numpy as np
import pytest
import torch
from scripts import audit_oracle_balance as o


def test_search_includes_baselines_and_deletes_from_same_point():
    tested = set()

    def objective(weights):
        tested.add(weights)
        return -sum((x - y) ** 2 for x, y in zip(weights, (2, 0.25, 1), strict=True))

    assert o.search(objective) == (2, 0.25, 1)
    assert {o.H, o.QT, (0, 0.25, 1), (2, 0, 1), (2, 0.25, 0)} <= tested


@pytest.mark.parametrize("t", [3, 4])
def test_weighted_prior(t):
    rng = np.random.default_rng(t)
    shape = (4, 4, t)
    p = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    s = np.ones((1, 4, 4), complex)
    v = 0.7
    base = o.h._precision(
        torch.tensor(p, dtype=torch.complex64), torch.tensor(s, dtype=torch.complex64), v
    )
    qt = o.a.components_to_spectral_precision(o.a.build_temporal_only_components(p, v), "QT")
    z = torch.tensor(p, dtype=torch.complex64)
    full = o.h._graph(z, *base)
    time = o.h._graph(z, *qt) / 3
    spatial = full - time
    for weights in [o.H, o.QT, (4.0, 0.25, 1.0), (0.0, 1.0, 0.0), (0.5, 0.0, 1.0)]:
        dc, ac, tau = weights
        expected = spatial * ac + time * tau
        expected[..., 0] = spatial[..., 0] * dc
        y = o.h._graph(z, *o.precision(base, qt, weights))
        torch.testing.assert_close(y, expected, atol=2e-6, rtol=2e-6)


def test_complex_evidence_gradient_in_solver_units():
    # B is observed rows only. Prior precision Q/v makes the solver penalty Q.
    b = np.array([[1, 2j], [0.5j, 0.1]], complex)
    y = np.array([1 + 0.3j, -0.4j])
    v = 0.37
    d = np.array([[1, -1j], [1j, 1]])

    def precision(theta):
        return np.eye(2) + theta * d

    def likelihood(theta):
        c = v * (np.eye(2) + b @ np.linalg.inv(precision(theta)) @ b.conj().T)
        return -np.linalg.slogdet(c)[1] - np.vdot(y, np.linalg.solve(c, y)).real

    theta = 0.81
    q = precision(theta)
    post = v * np.linalg.inv(b.conj().T @ b + q)
    mean = post @ b.conj().T @ y / v
    analytic = np.trace(np.linalg.solve(q, d)) - (np.trace(post @ d) + np.vdot(mean, d @ mean)) / v
    eps = 1e-5
    numeric = (likelihood(theta + eps) - likelihood(theta - eps)) / (2 * eps)
    assert analytic == pytest.approx(numeric, abs=1e-8)


def test_oracle_archive_replays_selection():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs/research"
    archive = json.loads((root / "oracle_balance_pilots.json").read_bytes())
    a2c = json.loads((root / "dcac_budget_pilots.json").read_bytes())["pilots"]
    inputs = o.a.locked_inputs()
    assert [r["file"] for r in archive] == list(o.a.PILOTS)
    for row in archive:
        name = row["file"]
        for key in ("data_sha256", "mask_sha256"):
            assert row[key] == inputs[name][key]
        trials = {tuple(t["weights"]): t for t in row["trials"]}
        assert len(trials) == len(row["trials"])
        evaluated = set()

        def score(w, evaluated=evaluated, trials=trials):
            evaluated.add(w)
            return trials[w][o.PSNR]

        winner = o.search(score)
        assert evaluated == set(trials)
        assert score(winner) == max(t[o.PSNR] for t in trials.values())
        assert list(winner) == row["best"]
        assert row["gain"] == pytest.approx(score(winner) - max(score(o.H), score(o.QT)))
        for label, weights in (("H", o.H), ("QT", o.QT)):
            for key, tol in ((o.PSNR, 0.01), ("valK", 0.001)):
                assert trials[weights][key] == pytest.approx(
                    a2c[name]["scores"][label][key], abs=tol
                )
        assert {tuple(r["weights"]) for r in row["refined"]} == {o.H, winner}
        assert all(t["steps"] <= 28 for t in trials.values())
        assert all(np.isfinite(trials[w]["valK"]) for w in [o.H, o.QT, winner])
