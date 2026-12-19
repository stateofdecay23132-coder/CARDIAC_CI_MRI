"""The only dense implementations are tiny independent reference problems."""

import numpy as np
import pytest
import torch

from inr4d.recon import harmonic_sense as frozen
from inr4d.recon.amplitude_refit import refit_amplitude
from inr4d.recon.multicoil import MultiCoilKTOperator


def problem(n, tau):
    rng = np.random.default_rng(434)

    def cn(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    t = len(tau)
    smaps = cn(2, n, n)
    smaps /= np.linalg.norm(smaps, axis=0)
    m = np.broadcast_to((np.arange(n)[:, None, None] + np.arange(t)) % 3 != 1, (n, n, t)).copy()
    pilot = cn(n, n, t)
    x = (2.0 + rng.random((n, n, t))) * np.exp(1j * pilot.imag)
    op = MultiCoilKTOperator(torch.tensor(smaps), torch.tensor(m))
    y = op.forward(torch.tensor(x)).numpy() + 0.1 * cn(2, n, n, t)
    return y, m, smaps, pilot, 0.23, x


@pytest.mark.parametrize(
    "n,tau", [(2, np.arange(4) / 4), (4, np.arange(0, 7, 2) / 7), (2, np.arange(0, 25, 2) / 25)]
)
def test_dense_real_normal_equations(n, tau):
    y, m, s, pilot, var, x = problem(n, tau)
    op = MultiCoilKTOperator(torch.tensor(s), torch.tensor(m))
    t = len(tau)
    w = (np.r_[tau[1:], tau[0] + 1] - np.r_[tau[-1] - 1, tau[:-1]]) / 2
    r = abs(x)
    u = (r - (r @ w)[..., None]) * x / r
    E = np.exp(2j * np.pi * np.outer(tau, np.fft.fftfreq(t) * t)) / np.sqrt(t)

    def coefficients(z):
        return torch.tensor(np.linalg.solve(E, z.reshape(-1, t).T).T.reshape(n, n, t))

    prior = frozen._precision(frozen._tifft(coefficients(pilot)), torch.tensor(s), var)
    cols = np.eye(n * n).reshape(n * n, n, n, 1) * u
    A = torch.stack([op.forward(torch.tensor(a)).ravel() for a in cols], 1)
    V = torch.stack([coefficients(a).ravel() for a in cols], 1)
    QV = torch.stack([frozen._graph(coefficients(a), *prior).ravel() for a in cols], 1)
    b = (A.mH @ (torch.tensor(y) - op.forward(torch.tensor(x))).ravel()).real
    H = (A.mH @ A + V.mH @ QV).real + var * torch.eye(n * n, dtype=torch.float64)
    torch.testing.assert_close(H, H.T)
    assert torch.linalg.eigvalsh(H).min() >= var - 1e-12
    a = torch.linalg.solve(H, b)
    result = refit_amplitude(y, m, s, pilot, var, x, tau_obs=tau)
    assert result["bound_fraction"] == 0
    np.testing.assert_allclose(
        result["reconstructed"], x + u * a.reshape(n, n, 1).numpy(), atol=3e-6
    )
    assert result["objective_reduction"] == pytest.approx(float(a @ b), abs=2e-6)


def test_refit_mask_phase_and_thermal_units():
    tau = np.arange(0, 25, 2) / 25
    y, m, s, pilot, var, x = problem(4, tau)

    def solve(*args):
        return refit_amplitude(*args, tau_obs=tau)["reconstructed"]

    result = solve(y, m, s, pilot, var, x)
    poisoned = np.where(m[None], y, np.nan + 1j * np.inf)
    np.testing.assert_array_equal(result, solve(poisoned, m, s, pilot, var, x))
    gauge = np.exp(1j * np.arange(16).reshape(4, 4))
    transformed = solve(
        y, m, s * gauge, pilot * gauge.conj()[..., None], var, x * gauge.conj()[..., None]
    )
    np.testing.assert_allclose(result, transformed * gauge[..., None], atol=3e-6)
    np.testing.assert_allclose(result, solve(3 * y, m, s, 3 * pilot, 9 * var, 3 * x) / 3, atol=3e-6)


@pytest.mark.parametrize("sign", [-1, 1])
def test_bounds_and_static_pixels(sign):
    tau = np.array([0, 0.2, 0.45, 0.8])
    _, m, s, pilot, var, x = problem(4, tau)
    m[:] = True
    x[0, 0, :] = 2
    x[1, 1, 0] = 0
    r = abs(x)
    w = np.array([0.2, 0.225, 0.30, 0.275])
    d = (r - (r @ w)[..., None]) * np.exp(1j * np.angle(x))
    op = MultiCoilKTOperator(torch.tensor(s), torch.tensor(m))
    y = op.forward(torch.tensor(x + sign * 1000 * d)).numpy()
    out = refit_amplitude(y, m, s, pilot, var, x, tau_obs=tau)
    got = out["reconstructed"]
    assert out["bound_fraction"] > 0 and out["objective_reduction"] > 0
    np.testing.assert_allclose(abs(got) @ w, abs(x) @ w, atol=3e-6)
    np.testing.assert_allclose((got * x.conj()).imag, 0, atol=3e-6)
    assert np.min((got * x.conj()).real) >= 0
    np.testing.assert_array_equal(got[[0, 1], [0, 1]], x.astype("complex64")[[0, 1], [0, 1]])
    assert np.linalg.norm(
        op.forward(torch.tensor(got.astype("complex128"))).numpy() - y
    ) < np.linalg.norm(op.forward(torch.tensor(x)).numpy() - y)


def test_static_identity_and_rejected_inputs():
    tau = np.arange(4) / 4
    k, m, s, p, var, x = problem(2, tau)
    x.fill(1)
    got = refit_amplitude(k, m, s, p, var, x, tau_obs=tau)
    assert got["iterations"] == 0 and got["objective_reduction"] == 0
    np.testing.assert_array_equal(x, got["reconstructed"])
    for value in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            refit_amplitude(k, m, s, p, value, x, tau_obs=tau)
    with pytest.raises(ValueError):
        refit_amplitude(k, m, s, p, var, x, tau_obs=tau[::-1])
    with pytest.raises(ValueError):
        refit_amplitude(k, m, s, p, var, x[0], tau_obs=tau)


@pytest.mark.parametrize("total", [8, 9])
def test_blind_paired_reconstruction_is_shared_and_invariant(monkeypatch, total):
    from scripts import run_phase4a_4a3 as runner

    y, x, z, t = np.ogrid[:24, :24, :3, :total]
    cine = (
        np.exp(-((y - 12) ** 2 + (x - 10 - z) ** 2) / 50)
        * (1 + 0.15 * np.cos(2 * np.pi * t / total))
    ).astype("f")
    calls = []
    original = runner.harmonic_sense_at_phases

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    seen = []
    joint = runner._joint_methods

    def inspect(observed, *args, **kw):
        seen.append(observed.copy())
        return joint(observed, *args, **kw)

    monkeypatch.setattr(runner, "harmonic_sense_at_phases", count)
    monkeypatch.setattr(runner, "_joint_methods", inspect)
    kw = {
        "holdouts": ["joint_spatiotemporal"],
        "steps": (1, 1),
        "device": "cpu",
        "roi": (0, 24, 0, 24),
    }

    def run(img, **opts):
        return runner.evaluate_multicoil("sim", img, (1.0, 1.3, 8.0), **kw, **opts)[0]

    monkeypatch.setattr(
        runner,
        "_method_specs",
        lambda *_: (("metamorphosis_magnitude", "metamorphosis_magnitude", False),),
    )
    base = run(cine)
    calls.clear()
    res = run(cine, paired_refit=True)
    assert len(calls) == 2
    for k in ("psnr_roi", "hfen_roi", "ssim_roi"):
        assert (
            base["methods"]["metamorphosis_magnitude"][k]
            == res["methods"]["metamorphosis_magnitude_physical"][k]
        )
    assert not np.array_equal(seen[1], seen[2])
    cine[:, :, 1, :] += 100
    cine[:, :, :, 1::2] *= 10
    run(cine, paired_refit=True)
    np.testing.assert_array_equal(seen[0], seen[1])
    np.testing.assert_array_equal(seen[1], seen[3])
    np.testing.assert_array_equal(seen[2], seen[4])
    with pytest.raises(ValueError, match="physical joint"):
        run(cine, paired_refit=True, phase_grid="index")
