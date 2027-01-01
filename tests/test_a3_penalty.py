"""AI-assisted: compare AC identities to both production weight paths on small arrays."""

from fractions import Fraction

import numpy as np
import pytest
import torch
from docs.research import a3_penalty as ac
from scripts import audit_harmonic_dcac_budget as controls

from inr4d.recon import harmonic_sense as h


def production(p, s, v, region):
    """Use the unaveraged complex edge powers for both original penalties."""
    dcac = controls.build_image_space_components(p, s, v)
    d = controls.components_to_spectral_precision(dcac, "D")[1]
    ht = h._precision(
        torch.as_tensor(p, dtype=torch.complex64), torch.as_tensor(s, dtype=torch.complex64), v
    )[1]
    z = np.fft.fft(p, axis=-1, norm="ortho")
    result = np.zeros(2)
    for axis in (0, 1):
        diff = z - dcac["u"][axis][..., None] * np.roll(z, -1, axis=axis)
        keep = region | np.roll(region, -1, axis=axis)
        for idx, links in enumerate((d, ht)):
            result[idx] += np.sum(links[axis].abs().numpy()[keep, 1:] * abs(diff[keep, 1:]) ** 2)
    return result


@pytest.mark.parametrize("t", [2, 3, 4, 7, 8])
def test_identity_matches_frozen_penalties_and_local_phase(t):
    rng = np.random.default_rng(t)

    def draw(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    p = draw((4, 4, t))
    s = draw((3, 4, 4))
    s /= np.linalg.norm(s, axis=0)
    s[:, 0, 0] = 0  # inactive edges still contribute to the implementation's pooled power
    v = 0.75
    region = rng.random((4, 4)) > 0.47
    a = ac.decompose(p, s, v, region=region)
    np.testing.assert_allclose([a["D"], a["H"]], production(p, s, v, region), rtol=3e-6)
    assert a["gap"] == pytest.approx(a["covariance_sum"], abs=1e-11)
    assert a["gap"] == pytest.approx(a["J"] + a["R"], abs=1e-11)
    assert a["J"] >= 0 and a["gap"] + 1e-11 >= a["lower_bound"]
    if t <= 3:
        assert a["gap"] == pytest.approx(0.0, abs=1e-13)
    phase = np.exp(1j * rng.normal(size=(4, 4)))
    rotated = ac.decompose(p * phase.conj()[..., None], s * phase, v, region=region)
    for k, val in a.items():
        assert rotated[k] == pytest.approx(val, abs=2e-11)


def test_global_sign_reversal_on_real_positive_cine():
    p, s, v = ac.example()
    assert np.all(p.imag == 0) and p.real.min() == 7.5
    a = ac.decompose(p, s, v)
    d, hval = production(p, s, v, np.ones((4, 4), bool))
    np.testing.assert_allclose([d, hval], [a["D"], a["H"]], rtol=5e-7)
    assert d / hval == pytest.approx(0.98027491, abs=5e-7)
    assert a["R"] < -a["J"] < 0
    direct = ac.decompose(p, s, v, sigma=0)
    assert direct["R"] == direct["M"] == 0 and direct["gap"] > 0


def test_counterexample_interval_bound():
    # Normalized truncated Gaussian response to the period-four mode. For x in
    # [0,8], Taylor remainders after degrees 47 and 48 have opposite signs.
    def exponential(n):
        x = Fraction(-8 * n * n, 25)
        term = low = Fraction(1)
        for j in range(1, 48):
            term *= x / j
            low += term
        return low, low + term * x / 48

    lo, hi = zip(*(exponential(j) for j in range(1, 6)), strict=True)
    lower = (1 - 2 * hi[1] + 2 * lo[3]) / (1 + 2 * sum(hi))
    upper = (1 - 2 * lo[1] + 2 * hi[3]) / (1 + 2 * sum(lo))
    a, b = Fraction(14549, 100000), Fraction(14550, 100000)
    assert a < lower < upper < b
    gap_bound = Fraction(8, 3) * (
        825 / (1 + (400 * (1 + a) + 25) / 3)
        + 25 / (1 + (400 * (1 - b) + 25) / 3)
        - 800 / (1 + 200 * (1 + b))
        - Fraction(50, 26)
    )
    assert gap_bound < Fraction(-2839, 10000)
