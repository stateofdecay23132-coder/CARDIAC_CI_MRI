"""Translation of the cardiac clock must not change the physical samples."""

import numpy as np
import pytest

from inr4d.recon import phase4a_temporal as temporal


@pytest.mark.parametrize("n", [2, 4, 8, 12])
def test_half_frame_offset_keeps_the_alternating_component(n):
    tau = (np.arange(n) + 0.5) / n
    x = (2 + 3j) * (-1) ** np.arange(n)
    q = np.r_[tau, tau + 0.5 / n, 0.1, -0.3, 1.9]
    reference = (2 + 3j) * np.cos(np.pi * n * (q - tau[0]))
    for y in (
        temporal.synthesize_fourier_sym_nyquist(x, q, tau),
        temporal.synthesize_fourier_ls(x, tau, q),
    ):
        np.testing.assert_allclose(y, reference, atol=2e-6)


@pytest.mark.parametrize("n", [3, 4, 7, 10, 13])
def test_shifted_uniform_grid_closed_form_fourier(n):
    rng = np.random.default_rng(436)
    tau = (np.arange(n) + 0.37) / n
    q = np.linspace(-0.9, 1.1, 31)
    k = np.arange(-((n - 1) // 2), (n - 1) // 2 + 1)
    c = rng.normal(size=(2, 3, len(k))) + 1j * rng.normal(size=(2, 3, len(k)))

    def signal(t):
        return c @ np.exp(2j * np.pi * np.outer(k, t))

    for values in (
        temporal.synthesize_fourier_sym_nyquist(signal(tau), q, tau),
        temporal.synthesize_fourier_ls(signal(tau), tau, q),
    ):
        np.testing.assert_allclose(values, signal(q), atol=2e-6)


@pytest.mark.parametrize("n", [4, 6, 12, 16])
def test_even_irregular_matches_constrained_minimum_energy_solution(n):
    rng = np.random.default_rng(n)
    t = (np.arange(n) + rng.uniform(0.15, 0.85, size=n)) / n
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    q = np.linspace(0, 1, 29)
    # Use both outer modes independently. The KKT system leaves the inner
    # coefficients unpenalized and minimizes only |c_-|^2 + |c_+|^2.
    k = np.arange(-n // 2, n // 2 + 1)
    basis = np.exp(2j * np.pi * np.outer(t, k))
    penalty = np.diag((np.abs(k) == n // 2).astype(float))
    kkt = np.block([[penalty, basis.conj().T], [basis, np.zeros((n, n))]])
    coeff = np.linalg.solve(kkt, np.r_[np.zeros(n + 1), x])[:n + 1]
    ref = np.exp(2j * np.pi * np.outer(q, k)) @ coeff
    pred = temporal.synthesize_fourier_ls(x, t, q)
    np.testing.assert_allclose(pred, ref, atol=1e-6)
    np.testing.assert_allclose(temporal.synthesize_fourier_ls(x, t, t), x, atol=1e-6)


@pytest.mark.parametrize("weight", [0.0, 0.2])
def test_rolling_origin_on_irregular_grid_and_wrapping_samples(weight):
    # Sum of sample phases is exactly 1. An absolute cosine loses a dimension.
    t = np.array([0, 0.12, 0.33, 0.55])
    x = np.array([2, 3 + 1j, -1j, 5])
    q = np.linspace(-0.5, 1.2, 21)
    if not weight:
        np.testing.assert_allclose(temporal.synthesize_fourier_ls(x, t, t), x, atol=1e-6)
    ref = temporal.synthesize_fourier_ls(x, t, q, weight)
    offset = 0.613
    shifted = (t + offset) % 1
    order = np.argsort(shifted)
    new = temporal.synthesize_fourier_ls(x[order], shifted[order], q + offset, weight)
    np.testing.assert_allclose(new, ref, atol=1e-6)


@pytest.mark.parametrize("interpolate", [
    temporal.synthesize_linear_periodic, temporal.synthesize_cubic_periodic,
    temporal.synthesize_fourier_ls,
])
def test_all_cycles_use_same_phase(interpolate):
    tau = np.array([0.05, 0.28, 0.49, 0.80])
    q = np.array([0, 0.001, 0.245, 0.934])
    x = np.array([2, 1j, 1 - 4j, 5])
    ref = interpolate(x, tau, q)
    for delta in [-4, -1, 1, 7]:
        np.testing.assert_allclose(interpolate(x, tau, q + delta), ref, atol=1e-6)
    np.testing.assert_allclose(interpolate(x, tau, tau), x, atol=1e-6)


def test_bad_inputs_fail_before_silent_coefficient_loss():
    x = np.ones(4)
    t = np.arange(4) / 4
    with pytest.raises(ValueError, match="length"):
        temporal.synthesize_fourier_sym_nyquist(x, [0], [0, 0.5])
    with pytest.raises(ValueError, match="distinct"):
        temporal.synthesize_fourier_ls(x, [0, 0.25, 0.5, 1], [0])
    with pytest.raises(ValueError, match="finite"):
        temporal.synthesize_fourier_ls(x, t, [1j])
    with pytest.raises(ValueError, match="finite"):
        temporal.synthesize_fourier_ls(x, t, [np.nan])
    with pytest.raises(ValueError, match="reg_lambda"):
        temporal.synthesize_fourier_ls(x, t, [0], -1)
    with pytest.raises(ValueError, match="increase"):
        temporal.synthesize_linear_periodic(x, t[::-1], [0.35])
    assert not temporal.is_uniform_periodic_grid([0, 0.25, 0.500002, 0.75])
