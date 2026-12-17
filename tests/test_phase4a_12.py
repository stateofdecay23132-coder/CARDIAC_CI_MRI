"""Fast deterministic CPU tests for Phase 4A.1 and 4A.2 mathematical invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from inr4d.recon import harmonic_ext as he
from inr4d.recon import harmonic_sense as hs
from inr4d.recon import phase4a_temporal as tp
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh,
    ifft2c_torch,
    prewhiten_multicoil_kspace,
)


def _synthetic_multicoil(H=6, W=5, T=4, C=3, seed=0):
    rng = np.random.default_rng(seed)
    smaps = (
        rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))
    ).astype(np.complex64)
    smaps /= np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
    mask_ht = rng.random((H, 1, T)) > 0.35
    mask_ht[H // 2, :, :] = True
    mask = np.broadcast_to(mask_ht, (H, W, T)).copy()
    k = (
        rng.normal(size=(C, H, W, T)) + 1j * rng.normal(size=(C, H, W, T))
    ).astype(np.complex64)
    pilot = (
        rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))
    ).astype(np.complex64)
    return k, mask, smaps, pilot


def test_harmonic_ext_matches_frozen_3h_default():
    k, mask, smaps, pilot = _synthetic_multicoil(seed=1)
    v = 0.37
    frozen = hs.harmonic_sense(k, mask, smaps, pilot, v, device="cpu")
    extended = he.harmonic_sense_ext(k, mask, smaps, pilot, v, device="cpu")
    a = extended["reconstructed"]
    b = frozen["reconstructed"]
    rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)
    assert rel < 1e-5
    assert np.isfinite(a).all()


def test_static_phase_transport_gauge_covariance_and_singularity():
    k, mask, smaps, pilot = _synthetic_multicoil(seed=2)
    rng = np.random.default_rng(3)
    psi = rng.uniform(-np.pi, np.pi, size=smaps.shape[1:])
    gauge = np.exp(1j * psi).astype(np.complex64)
    smaps_g = (smaps * gauge[None]).astype(np.complex64)
    pilot_g = (pilot * gauge.conj()[..., None]).astype(np.complex64)
    v = 0.4
    ref = he.harmonic_sense_ext(
        k, mask, smaps, pilot, v, use_static_phase=True, device="cpu"
    )["reconstructed"]
    gv = he.harmonic_sense_ext(
        k, mask, smaps_g, pilot_g, v, use_static_phase=True, device="cpu"
    )["reconstructed"]
    assert np.isfinite(ref).all() and np.isfinite(gv).all()
    rel = np.linalg.norm(np.abs(gv) - np.abs(ref)) / max(
        np.linalg.norm(np.abs(ref)), 1e-12
    )
    assert rel < 1e-4

    variance = 0.25
    H = W = 4
    z0 = (
        math.sqrt(variance)
        * ((-1.0) ** np.arange(H))[:, None]
        * np.ones((1, W))
    ).astype(np.complex64)
    const_smaps = np.ones((1, H, W), dtype=np.complex64)
    u, valid = he._edge_transport(
        torch.as_tensor(const_smaps),
        torch.as_tensor(z0),
        variance,
        1,
        0,
        True,
    )
    assert bool(valid.all())
    assert bool(torch.isfinite(u.real).all() and torch.isfinite(u.imag).all())
    assert float((u.abs() - 1.0).abs().max().item()) < 1e-5

    z_pair = torch.tensor([[1.0 + 0.0j, 0.0 + 1.0j]], dtype=torch.complex64)
    pair_smaps = torch.ones((1, 1, 2), dtype=torch.complex64)
    small_v = 1e-10
    u_ns, _ = he._edge_transport(pair_smaps, z_pair, small_v, 0, 1, False)
    d_ns = z_pair - u_ns * z_pair.roll((0, -1), dims=(0, 1))
    assert abs(float(d_ns.abs().max().item()) - math.sqrt(2.0)) < 1e-5
    u_s, _ = he._edge_transport(pair_smaps, z_pair, small_v, 0, 1, True)
    d_s = z_pair - u_s * z_pair.roll((0, -1), dims=(0, 1))
    assert float(d_s.abs().max().item()) < 1e-5


def test_8neighbor_and_nonperiodic_dct_hermitian_psd():
    for t in (2, 3, 4, 7):
        c = he._dct_matrix(t, torch.float64, torch.device("cpu"))
        eye = torch.eye(t, dtype=torch.float64)
        assert float(torch.linalg.norm(c @ c.T - eye).item()) < 1e-6
        kk = torch.arange(1, t, dtype=torch.float64)
        lam = 4.0 * torch.sin(math.pi * kk / (2.0 * t)).square()
        lhs = float((1.0 / lam).sum().item()) / float(t)
        rhs = (t * t - 1.0) / (6.0 * t)
        assert abs(lhs - rhs) < 1e-10

    k, mask, smaps, pilot = _synthetic_multicoil(H=5, W=4, T=4, C=3, seed=4)
    pilot_t = torch.as_tensor(pilot)
    smaps_t = torch.as_tensor(smaps)
    rng = torch.Generator().manual_seed(5)

    def complex_rand():
        return torch.complex(
            torch.randn((5, 4, 4), generator=rng),
            torch.randn((5, 4, 4), generator=rng),
        ).to(torch.complex64)

    configs = [
        dict(use_8_neighbors=True, periodic=True),
        dict(vectorial_edges=True, periodic=True),
        dict(per_harmonic_temporal=True, periodic=True),
        dict(use_8_neighbors=True, periodic=False),
        dict(
            use_8_neighbors=True,
            vectorial_edges=True,
            per_harmonic_temporal=True,
            periodic=False,
        ),
    ]
    for cfg in configs:
        diag, edges = he._precision_ext(pilot_t, smaps_t, 0.37, **cfg)
        u, v = complex_rand(), complex_rand()
        lu, lv = he._graph_ext(u, diag, edges), he._graph_ext(v, diag, edges)
        inner_uv = torch.sum(u.conj() * lv)
        inner_vu = torch.sum(lu.conj() * v)
        assert abs(complex(inner_uv) - complex(inner_vu)) < 1e-5
        quad = float(torch.sum(u.conj() * lu).real.item())
        assert quad >= -1e-6


def test_pnp_hqs_finite_and_stable():
    k, mask, smaps, pilot = _synthetic_multicoil(H=4, W=4, T=3, C=3, seed=6)
    res = he.harmonic_pnp_hqs(
        k,
        mask,
        smaps,
        pilot,
        0.37,
        outer_iters=2,
        rho_scale=0.15,
        patch_size=4,
        device="cpu",
        seed=0,
    )
    assert set(res.keys()) == {
        "reconstructed",
        "outer_completed",
        "rolled_back",
        "train_residual",
    }
    x = res["reconstructed"]
    assert x.shape == (4, 4, 3)
    assert np.isfinite(x).all()
    assert isinstance(res["rolled_back"], bool)
    assert np.isfinite(res["train_residual"])


def test_temporal_synthesis_nyquist_and_odd_T():
    x4 = np.array([[[1.0, -1.0, 1.0, -1.0]]], dtype=np.complex64)
    val = tp.synthesize_fourier_sym_nyquist(x4, np.array([1.0 / 8.0]))
    assert abs(complex(val[0, 0, 0])) < 1e-6

    rng = np.random.default_rng(7)
    x8 = (
        rng.normal(size=(2, 3, 8)) + 1j * rng.normal(size=(2, 3, 8))
    ).astype(np.complex128)
    tau_q = np.linspace(0.0, 1.0, 17, endpoint=False)
    tau_obs8 = np.arange(8, dtype=np.float64) / 8.0
    ls = tp.synthesize_fourier_ls(x8, tau_obs8, tau_q, reg_lambda=0.0)
    sym = tp.synthesize_fourier_sym_nyquist(x8, tau_q)
    assert float(np.max(np.abs(ls.astype(np.complex128) - sym.astype(np.complex128)))) < 1e-6

    T = 21
    t_obs = np.arange(0, T, 2)
    t_hid = np.arange(1, T, 2)
    tau_obs = t_obs.astype(np.float64) / float(T)
    tau_hid = t_hid.astype(np.float64) / float(T)
    ks = (-3, 0, 2, 4)
    coeffs = (
        rng.normal(size=(2, 2, len(ks))) + 1j * rng.normal(size=(2, 2, len(ks)))
    ) * 0.25

    def exact(tau):
        out = np.zeros((2, 2, tau.size), dtype=np.complex128)
        for idx, kfreq in enumerate(ks):
            out += coeffs[..., idx, None] * np.exp(1j * 2.0 * np.pi * kfreq * tau)
        return out

    x_obs = exact(tau_obs)
    x_true = exact(tau_hid)
    est = tp.synthesize_fourier_ls(x_obs, tau_obs, tau_hid, reg_lambda=0.0)
    assert float(np.max(np.abs(est.astype(np.complex128) - x_true))) < 1e-6
    naive = tp.synthesize_fourier_sym_nyquist(x_obs, tau_hid)
    assert float(np.max(np.abs(naive.astype(np.complex128) - x_true))) > 1e-2


def test_fourier_sym_nyquist_rejects_nonuniform_odd_T():
    rng = np.random.default_rng(12)
    T_odd = 21
    t_obs_odd = np.arange(0, T_odd, 2)
    tau_obs_odd = t_obs_odd.astype(np.float64) / float(T_odd)
    assert not tp.is_uniform_periodic_grid(tau_obs_odd)
    x_odd = (
        rng.normal(size=(2, 3, t_obs_odd.size))
        + 1j * rng.normal(size=(2, 3, t_obs_odd.size))
    ).astype(np.complex128)
    tau_q_odd = np.arange(1, T_odd, 2).astype(np.float64) / float(T_odd)
    with pytest.raises(ValueError, match="uniform periodic grid"):
        tp.synthesize_fourier_sym_nyquist(x_odd, tau_q_odd, tau_obs=tau_obs_odd)

    T_even = 20
    t_obs_even = np.arange(0, T_even, 2)
    tau_obs_even = t_obs_even.astype(np.float64) / float(T_even)
    assert tp.is_uniform_periodic_grid(tau_obs_even)
    x_even = (
        rng.normal(size=(2, 3, t_obs_even.size))
        + 1j * rng.normal(size=(2, 3, t_obs_even.size))
    ).astype(np.complex128)
    tau_q_even = np.arange(1, T_even, 2).astype(np.float64) / float(T_even)
    out = tp.synthesize_fourier_sym_nyquist(
        x_even, tau_q_even, tau_obs=tau_obs_even
    )
    assert out.shape == (2, 3, tau_q_even.size)
    assert np.isfinite(out).all()


def test_leave50_zero_leakage():
    rng = np.random.default_rng(8)
    C, H, W, T = 2, 8, 8, 8
    kspace = (
        rng.normal(size=(C, H, W, T)) + 1j * rng.normal(size=(C, H, W, T))
    ).astype(np.complex64)

    def pipeline(raw):
        k_obs, _, tau_obs, tau_hid = tp.split_leave50_temporal(raw)
        T_obs = k_obs.shape[-1]
        mask_obs = np.ones((H, W, T_obs), dtype=bool)
        k_w, w_mat, _ = prewhiten_multicoil_kspace(
            np.where(mask_obs[None], k_obs, 0).astype(np.complex64),
            noise_samples=None,
        )
        s_obs = estimate_coil_maps_walsh(
            k_w, is_kspace=True, kernel_size=9, device="cpu"
        )
        k_t = torch.as_tensor(k_w, dtype=torch.complex64, device="cpu")
        s_t = torch.as_tensor(s_obs, dtype=torch.complex64, device="cpu")
        x_obs = (
            (s_t.conj().unsqueeze(-1) * ifft2c_torch(k_t, dims=(-3, -2)))
            .sum(0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.complex64)
        )
        synth = {
            "linear": tp.synthesize_linear_periodic(x_obs, tau_obs, tau_hid),
            "cubic": tp.synthesize_cubic_periodic(x_obs, tau_obs, tau_hid),
            "sym": tp.synthesize_fourier_sym_nyquist(x_obs, tau_hid),
            "ls": tp.synthesize_fourier_ls(x_obs, tau_obs, tau_hid, reg_lambda=0.0),
        }
        return k_obs, w_mat, s_obs, synth

    a = pipeline(kspace)
    mutated = kspace.copy()
    mutated[..., 1::2] += np.complex64(1e6)
    b = pipeline(mutated)
    assert float(np.max(np.abs(a[0] - b[0]))) == 0.0
    assert float(np.max(np.abs(a[1] - b[1]))) == 0.0
    assert float(np.max(np.abs(a[2] - b[2]))) == 0.0
    for key in a[3]:
        assert float(np.max(np.abs(a[3][key] - b[3][key]))) == 0.0
