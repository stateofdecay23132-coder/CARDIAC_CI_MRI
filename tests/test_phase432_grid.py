"""Synthetic checks of the 4A.3.2 clock, including a dense reference solve."""

import numpy as np
import pytest
import torch

from inr4d.recon import harmonic_sense as frozen
from inr4d.recon.harmonic_grid import harmonic_sense_at_phases, synthesis_matrix
from inr4d.recon.multicoil import MultiCoilKTOperator


def sample(t, n=2):
    rng = torch.Generator().manual_seed(432)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=rng)

    s = rand(2, n, n)
    s /= s.abs().square().sum(0).sqrt()
    m = (torch.arange(n)[:, None, None] + torch.arange(t)) % 3 != 0
    m = m.expand(n, n, t).clone()
    m[n // 2] = True
    return rand(2, n, n, t), m, s, rand(n, n, t), 0.52


@pytest.mark.parametrize("frames", [3, 4, 13])
def test_nonuniform_solution_vs_dense(frames):
    tau = np.arange(frames) * 2 / (2 * frames - 1)
    k, mask, s, pilot, var = sample(frames)
    op = MultiCoilKTOperator(s, mask)
    # Independent column-vector convention, including the complex Nyquist mode.
    omega = np.arange(frames)
    omega[omega >= (frames + 1) // 2] -= frames
    E = torch.tensor(np.exp(2j * np.pi * tau[:, None] * omega) / np.sqrt(frames))
    assert not torch.allclose(E.mH, torch.linalg.inv(E))
    init = torch.linalg.solve(E, pilot.flatten(0, 1).T).T.reshape_as(pilot)
    precision = frozen._precision(frozen._tifft(init), s, var)

    def eval_t(z):
        return torch.einsum("tf,ijf->ijt", E, z)

    eye = torch.eye(pilot.numel(), dtype=E.dtype).reshape(-1, *pilot.shape)
    A = torch.stack([op.forward(eval_t(col)).flatten() for col in eye], dim=1)
    Q = torch.stack([frozen._graph(col, *precision).flatten() for col in eye], dim=1)
    lhs = A.mH @ A + Q
    torch.testing.assert_close(lhs, lhs.mH)
    assert torch.linalg.eigvalsh(lhs).min() > 0
    z = torch.linalg.solve(lhs, A.mH @ k.flatten()).reshape_as(pilot)
    got = harmonic_sense_at_phases(k, mask, s, pilot, var, tau_obs=tau)
    assert got["relative_residual"] < 1e-5
    np.testing.assert_allclose(got["reconstructed"], eval_t(z).numpy(), atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("n", [2, 4, 12, 15])
def test_uniform_results_bit_identical(n):
    args = sample(n, 4)
    ref = frozen.harmonic_sense(*args)
    for offset in [0, 0.2]:
        out = harmonic_sense_at_phases(*args, tau_obs=(np.arange(n) + offset) / n)
        np.testing.assert_array_equal(out["reconstructed"], ref["reconstructed"])
        assert out["iterations"] == ref["iterations"]
        assert out["relative_residual"] == ref["relative_residual"]


def test_grid_25_harmonics_and_gauge():
    tau = np.arange(0, 25, 2) / 25
    E = synthesis_matrix(tau, 13)
    for h in [-6, -1, 0, 1, 3, 6]:
        y = np.exp(2j * np.pi * h * tau)
        c = np.linalg.solve(E, y)
        expected = np.zeros(13)
        expected[h] = np.sqrt(13)
        np.testing.assert_allclose(c, expected, atol=2e-14)
        if h == 3:
            leak = 1 - abs(np.fft.fft(y)[h] / len(y)) ** 2
            assert 0.046 < leak < 0.047
    k, mask, s, x, v = sample(13, 4)
    ref = harmonic_sense_at_phases(k, mask, s, x, v, tau_obs=tau)
    k2 = torch.where(mask, k, torch.nan)
    clean = harmonic_sense_at_phases(k2, mask, s, x, v, tau_obs=tau)
    np.testing.assert_array_equal(clean["reconstructed"], ref["reconstructed"])
    g = torch.exp(1j * torch.arange(16, dtype=torch.float64).reshape(4, 4, 1))
    moved = harmonic_sense_at_phases(k, mask, s * g[..., 0].conj(), x * g, v, tau_obs=tau)
    np.testing.assert_allclose(moved["reconstructed"], ref["reconstructed"] * g.numpy(), atol=3e-5)


@pytest.mark.parametrize(
    "times",
    [
        [0, 0.3, 0.3],
        [0, 0.5, 0.3],
        [0, 0.5, 1],
        [-0.5, 0, 0.5],
        [0, np.nan, 0.5],
        [0, 1e-12, 0.5],
        [0, 0.5],
        [[0, 0.2, 0.6]],
        [0, 1j, 0.6],
    ],
)
def test_bad_clock_rejected(times):
    with pytest.raises(ValueError):
        synthesis_matrix(times, 3)


def test_odd_joint_clock_and_no_hidden_inputs(monkeypatch):
    """The pilot and data term may never depend on the held-out odd phases or z."""
    from scripts import run_phase4a_4a3 as r

    rng = np.random.default_rng(17)
    cine = rng.random((16, 16, 3, 25), dtype=np.float32)
    original = cine.copy()
    passed = []

    def reconstruct(sim, device, *, tau_obs=None):
        passed.append((tau_obs, [item["k_under"] for item in sim]))
        return np.ones((16, 16, 2, 13), np.complex64)

    monkeypatch.setattr(r, "_reconstruct_multicoil_observed", reconstruct)
    monkeypatch.setattr(r, "_method_specs", lambda *_: (("linear_z", "linear_z", False),))

    def run(grid):
        return r.evaluate_multicoil(
            "tiny",
            cine,
            (1.0, 1.0, 8.0),
            holdouts=["joint_spatiotemporal"],
            steps=(1, 1),
            device="cpu",
            roi=(0, 16, 0, 16),
            phase_grid=grid,
        )[0]

    physical = run("physical")
    cine[:, :, 1, :] = 100 * original[:, :, 1, :]
    cine[:, :, :, 1::2] = -original[:, :, :, 1::2]
    run("physical")
    legacy = run("index")
    assert physical["harmonic_grid"] == "nonuniform" and legacy["harmonic_grid"] == "fft"
    np.testing.assert_array_equal(passed[0][0], np.arange(0, 25, 2) / 25)
    assert passed[2][0] is None
    for _, data in passed[1:]:
        np.testing.assert_array_equal(passed[0][1], data)


def test_real_small_multicoil_reconstruction_with_odd_cycle():
    from scripts import run_phase4a_4a3 as r

    phases = np.arange(0, 25, 2)
    tau = phases / 25
    yy, xx = np.mgrid[:32, :32]
    base = np.exp(-((yy - 14) ** 2 + (xx - 17) ** 2) / 56)
    cine = (base[..., None] * (1 + 0.2 * np.sin(2 * np.pi * tau + yy[..., None] / 10)))[
        :, :, None, :
    ]
    observed = r.simulate_observed_slices_zero_leakage(
        cine,
        np.array([0]),
        accel=4.0,
        snr_db=20.0,
        n_coils=4,
        coil_corr=0.3,
        base_seed=1000,
        device="cpu",
        t_obs_idx=phases,
        T_full=25,
    )
    legacy = r._reconstruct_multicoil_observed(observed, "cpu")
    actual = r._reconstruct_multicoil_observed(observed, "cpu", tau_obs=tau)
    assert np.isfinite(actual).all() and actual.shape == legacy.shape == cine.shape
    assert not np.array_equal(legacy, actual)
    # Neither oracle sensitivities nor the ground truth simulation can enter the solver.
    acquired = [{k: v for k, v in observed[0].items() if k in ("z_idx", "mask", "k_under")}]
    repeat = r._reconstruct_multicoil_observed(acquired, "cpu", tau_obs=tau)
    np.testing.assert_array_equal(actual, repeat)
