"""AI-assisted: numerical controls for the frozen two-pilot protocol. No datasets."""

import numpy as np
import pytest
import torch
from scripts import audit_harmonic_mechanism as audit

from inr4d.recon import harmonic_sense as h


def example(t=5, size=4):
    rng = torch.Generator().manual_seed(534)

    def z(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=rng)

    s = z(3, size, size)
    s /= torch.linalg.vector_norm(s, dim=0)
    x = z(size, size, t)
    m = torch.ones_like(x, dtype=torch.bool)
    m[0, :, ::2] = False
    return s, x, m, z(3, *x.shape)


@pytest.mark.parametrize("t", [2, 3, 4, 5, 6])
def test_separable_control(t):
    s, x, _, _ = example(t)
    # Suppress all incidents at a zero-sensitivity vertex.
    s[:, 0, 0] = 0
    q = h._precision(x, s, 0.4)
    b = audit.temporal(x, 0.4)
    sep = audit.control(q, b, "S")
    flat = audit.control(q, b, "B")
    spatial_mean = audit.control(q, b, "Q")
    for link, replaced, uniform, spatial in zip(
        q[1], sep[1], flat[1], spatial_mean[1], strict=True
    ):
        a = link.abs()[..., 1:]
        r = replaced.abs()[..., 1:]
        torch.testing.assert_close(r.sum((0, 1)), a.sum((0, 1)))
        torch.testing.assert_close(r.sum(-1), a.sum(-1))
        torch.testing.assert_close(replaced[..., 0], link[..., 0], atol=0, rtol=0)
        torch.testing.assert_close(uniform[..., 0], link[..., 0], atol=0, rtol=0)
        torch.testing.assert_close(uniform.abs()[..., 1:], a.mean(-1, keepdim=True).expand_as(a))
        torch.testing.assert_close(spatial.abs().sum((0, 1)), link.abs().sum((0, 1)))
        assert not spatial[0, 0].any() and not r[0, 0].any()
        assert torch.linalg.matrix_rank(r.flatten(0, 1)) == 1
        torch.testing.assert_close(r, r.flip(-1))
    torch.testing.assert_close(q[0].sum(), sep[0].sum())
    if t <= 3:
        torch.testing.assert_close(q, sep)
    else:
        assert audit.relative_change(q, sep) > 0
    zero = torch.zeros_like(x.real[..., 1:])
    assert not audit.ac_control(zero, "S").any()


def test_known_product_control_and_vanishing_graph():
    a = torch.tensor([[[1.0, 1.0], [1.0, 3.0]]], dtype=torch.float64)
    expected = torch.tensor([[[2.0, 4.0], [4.0, 8.0]]], dtype=a.dtype) / 3
    torch.testing.assert_close(audit.ac_control(a, "S"), expected)
    s, x, _, _ = example()
    s.zero_()
    q = h._precision(x, s, 1.0)
    b = audit.temporal(x, 1.0)
    for arm in audit.ARMS:
        diag, links = audit.control(q, b, arm)
        assert not any(link.any() for link in links)
        torch.testing.assert_close(diag, torch.zeros_like(b) if arm == "T0" else b)


@pytest.mark.parametrize("arm", audit.ARMS)
def test_energy_adjoint_and_phase(arm):
    s, x, _, y = example()
    a, b = y[:2]
    u = x[..., :1] / x[..., :1].abs()

    def build(p, maps):
        return audit.control(h._precision(p, maps, 0.7), audit.temporal(p, 0.7), arm)

    q = build(x, s)
    ga, gb = h._graph(a, *q), h._graph(b, *q)
    torch.testing.assert_close((a.conj() * gb).sum(), (ga.conj() * b).sum())
    energy = torch.zeros((), dtype=x.real.dtype)
    for axis, edge in enumerate(q[1]):
        phase = edge / edge.abs().clamp_min(1e-14)
        energy += (edge.abs() * (a - phase * a.roll(-1, dims=axis)).abs().square()).sum()
    if arm != "T0":
        energy += (audit.temporal(x, 0.7) * a.abs().square()).sum()
    torch.testing.assert_close(h._dot(a, ga), energy)
    assert energy >= 0
    other = h._graph(u * a, *build(x * u, s * u[..., 0].conj()))
    if arm == "U":
        assert not torch.allclose(other, u * ga)
    else:
        torch.testing.assert_close(other, u * ga)


def test_h_equals_frozen_code_and_small_dense_solutions():
    s, pilot, m, y = example(t=4, size=2)
    v = 0.6
    imgs, _, _ = audit.reconstruct(y, m, s, pilot, v, refine=True)
    h0 = h.harmonic_sense(y, m, s, pilot, v)["reconstructed"]
    np.testing.assert_array_equal(imgs["H"], h0)
    masked = torch.where(m, y, torch.nan)
    replay, _, _ = audit.reconstruct(masked, m, s, pilot, v)
    op = h.MultiCoilKTOperator(s, m)
    basis = torch.eye(pilot.numel(), dtype=s.dtype)
    rhs = h._tfft(op.adjoint(y)).flatten()
    for arm in audit.ARMS:
        np.testing.assert_array_equal(imgs[arm], replay[arm])
        q = audit.control(h._precision(pilot, s, v), audit.temporal(pilot, v), arm)
        columns = []
        for e in basis:
            z = e.view_as(pilot)
            columns.append((h._tfft(op.normal(h._tifft(z))) + h._graph(z, *q)).flatten())
        system = torch.stack(columns, dim=1)
        torch.testing.assert_close(system, system.mH)
        assert torch.linalg.eigvalsh(system).min() > 0
        solution = h._tifft(torch.linalg.solve(system, rhs).view_as(pilot))
        np.testing.assert_allclose(imgs[arm], solution.numpy(), atol=2e-5, rtol=2e-5)


def test_no_leak_before_calibration(monkeypatch):
    rng = np.random.default_rng(42)
    raw = (rng.standard_normal((3, 32, 17, 5)) + 1j * rng.standard_normal((3, 32, 17, 5))).astype(
        np.complex64
    )
    m = np.ones(raw.shape[1:], dtype=bool)
    m[::4] = False
    train, val = audit.bench.val_split(m)
    saved = []

    def capture(k, mask, s, noise_var, **kwargs):
        saved.append((k.copy(), mask.copy(), s.copy(), noise_var))
        return {"reconstructed": np.zeros(mask.shape, dtype=np.complex64)}

    monkeypatch.setattr(audit.bench, "llr_gd_fista_step_recon", capture)
    monkeypatch.setattr(audit, "reconstruct", lambda *args: None)
    audit.fit(raw, None, train)
    raw[:, val] *= 2000
    raw[:, ~m] = 1e9
    audit.fit(raw, None, train)
    for p, q in zip(*saved, strict=True):
        np.testing.assert_array_equal(p, q)


def test_protocol_and_screen_fail_closed():
    assert set(audit.locked_inputs()) == set(audit.PILOTS)
    scores = {
        arm: {
            "sense_psnr_roi": 1.0,
            "dynamic_complex_psnr": 1.0,
            "sense_hfen_roi": 0.2,
            "valK": 0.4,
        }
        for arm in audit.ARMS
    }
    scores["H"].update(sense_psnr_roi=1.15, dynamic_complex_psnr=1.01)
    solves = {n: {arm: {"residual": 1e-5} for arm in audit.ARMS} for n in ("observed", "train")}
    refined = {"H": 1.15, "S": 1.0}
    assert audit.assess(scores, refined, solves)["passes_screen"]
    assert not audit.assess(scores, {"H": 1.2, "S": 1.0}, solves)["passes_screen"]
    scores["H"]["valK"] += 0.001
    assert not audit.assess(scores, refined, solves)["passes_screen"]
    scores["H"]["valK"] = 0.4
    solves["train"]["S"]["residual"] = 0.003
    assert not audit.assess(scores, refined, solves)["passes_screen"]
    del scores["Q"]
    with pytest.raises(ValueError, match="Missing arm"):
        audit.assess(scores, refined, solves)
