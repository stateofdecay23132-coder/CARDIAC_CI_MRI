"""AI-assisted: energy matching and independent reconstruction checks, no data files."""

import numpy as np
import pytest
import torch
from scripts import audit_harmonic_energy as energy
from scripts import audit_harmonic_mechanism as a

from inr4d.recon import harmonic_sense as h


def example(size, t):
    rng = torch.Generator().manual_seed(2917)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=rng)

    s = rand(3, size, size)
    s /= torch.linalg.vector_norm(s, dim=0)
    p = rand(size, size, t)
    mask = torch.ones_like(p, dtype=torch.bool)
    mask[0, :, ::2] = False
    return s, p, mask, rand(3, size, size, t)


@pytest.mark.parametrize("size,t", [(2, 2), (2, 4), (4, 5), (4, 6)])
def test_manual_energy_and_precisions(size, t):
    s, p, _, _ = example(size, t)
    s[:, 0, 0] = 0
    q, ratios = energy.priors(p, s, 0.4)
    orig = h._precision(p, s, 0.4)
    sep = a.control(orig, a.temporal(p, 0.4), "S")
    for name, ref in (("H", orig), ("S", sep)):
        np.testing.assert_allclose(q[name][0], ref[0].numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(q[name][1], torch.stack(ref[1]).numpy(), atol=1e-12, rtol=1e-12)
    z = h._tfft(p)[..., 1:]
    for axis in range(2):
        dot = (s.conj() * s.roll(-1, dims=axis + 1)).sum(0)[..., None]
        unit = dot / dot.abs().clamp_min(1e-8)
        power = (z - unit * z.roll(-1, dims=axis)).abs().square().numpy()
        energies = {}
        for name, (diag, links) in q.items():
            link = links[axis]
            np.testing.assert_array_equal(link[..., 0], q["H"][1][axis][..., 0])
            np.testing.assert_array_equal(diag[..., 0], q["H"][0][..., 0])
            assert np.isfinite(diag).all() and np.all(diag >= 0)
            assert np.isfinite(link).all() and not link[0, 0].any()
            ac = np.abs(link[..., 1:])
            np.testing.assert_allclose(ac, ac[..., ::-1], atol=1e-14)
            if name != "H":
                assert np.linalg.matrix_rank(ac.reshape(-1, t - 1)) == 1
            energies[name] = (ac * power).sum(-1)
        np.testing.assert_allclose(energies["H"], energies["E"], rtol=1e-12)
        np.testing.assert_allclose(energies["H"].sum(), energies["G"].sum(), rtol=1e-12)
        np.testing.assert_allclose(ratios[axis], energies["S"].sum() / energies["H"].sum())


def test_known_ratio_and_zero_cases():
    w = np.array([[[1.0, 2.0], [2.0, 1.0]]])
    power = np.array([[[3.0, 0.0], [0.0, 1.0]]])
    q, relative = energy.match(w, power)
    assert relative == pytest.approx(1.5)
    np.testing.assert_array_equal(q["E"], np.ones_like(w))
    for weights, d in ((w, power * 0), (w * 0, power)):
        q, relative = energy.match(weights, d)
        assert relative == 1
        for key in ("G", "E"):
            np.testing.assert_array_equal(q[key], q["S"])
    with pytest.raises(ValueError, match="Undefined energy"):
        energy.ratio(np.array([1.0]), np.array([0.0]))
    s, p, _, _ = example(2, 5)
    with pytest.raises(ValueError, match="Invalid prior"):
        energy.priors(p, s, 0.0)


def test_gauge_covariance():
    s, p, _, _ = example(4, 6)
    f = torch.exp(1j * p[..., 0].real)
    base, ratios = energy.priors(p, s, 0.7)
    altered, other = energy.priors(p * f[..., None], s * f.conj(), 0.7)
    np.testing.assert_allclose(ratios, other, rtol=1e-12)
    for arm in energy.ARMS:
        np.testing.assert_allclose(base[arm][0], altered[arm][0], atol=1e-12)
        for axis, link in enumerate(base[arm][1]):
            transform = (f * f.conj().roll(-1, dims=axis)).numpy()[..., None]
            np.testing.assert_allclose(link * transform, altered[arm][1][axis], atol=1e-12)


def test_tiny_dense_solution_and_mask_isolation():
    s, p, m, y = example(2, 4)
    out, _, _ = energy.reconstruct(y, m, s, p, 0.6)
    other, _, _ = energy.reconstruct(torch.where(m, y, torch.nan), m, s, p, 0.6)
    op = h.MultiCoilKTOperator(s, m)
    rhs = h._tfft(op.adjoint(y)).flatten()
    q, _ = energy.priors(p, s, 0.6)
    basis = torch.eye(p.numel(), dtype=p.dtype).view(-1, *p.shape)
    for key, (diag, links) in q.items():
        np.testing.assert_array_equal(out[key], other[key])
        args = torch.from_numpy(diag), [torch.from_numpy(link) for link in links]
        columns = []
        for e in basis:
            columns.append((h._tfft(op.normal(h._tifft(e))) + h._graph(e, *args)).flatten())
        system = torch.stack(columns, dim=1)
        torch.testing.assert_close(system, system.mH)
        assert torch.linalg.eigvalsh(system).min() > 0
        sol = h._tifft(torch.linalg.solve(system, rhs).reshape_as(p))
        np.testing.assert_allclose(out[key], sol.numpy(), atol=2e-5, rtol=2e-5)
