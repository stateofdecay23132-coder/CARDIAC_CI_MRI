"""Unit tests for L0.8a-c audit remediation (tie stability, factorization, residual reuse, checkpointing, mask CLI)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from scripts import verify_l0_st_graph as l0
from scripts import verify_l0_8_remediation as l08
from scripts.analyze_mask_psf import load_binary_mask


def test_l08a_tie_counterexample_all_28_shifts():
    """Regression test for Audit §2.3 counterexample: H=176, T=28, Sheared_kt R=6, K=6."""
    m0, _ = l0.make_sheared_kt_mask(176, 4, 28, 6)
    m0_ht = torch.as_tensor(m0[:, 0, :], dtype=torch.bool)
    base = [(c["dy"], c["h"]) for c in l08.enumerate_1d_alias_classes_stable(l0.compute_st_psf_1d(m0_ht))[:6]]
    for t0 in range(28):
        ms = torch.roll(m0_ht, shifts=-t0, dims=1)
        cur = [(c["dy"], c["h"]) for c in l08.enumerate_1d_alias_classes_stable(l0.compute_st_psf_1d(ms))[:6]]
        assert cur == base, f"Tie-breaking changed at shift t0={t0}: {cur} != {base}"


def test_l08a_dc_protected_joint_covariance_f64():
    """DC protection (zeroing h!=0 edges touching k=0) preserves exact gauge + cyclic time-shift covariance."""
    H, W, T, C = 24, 12, 12, 3
    rng = np.random.default_rng(909)
    s_np = rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))
    s_np /= np.sqrt(np.sum(np.abs(s_np) ** 2, axis=0, keepdims=True))
    x_np = rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T))
    u = torch.as_tensor(np.exp(1j * rng.uniform(-np.pi, np.pi, size=(H, W))), dtype=torch.complex128)
    m_np, _ = l0.make_sheared_kt_mask(H, W, T, 6)
    m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)

    torch.manual_seed(909)
    mod = l08.FactorizedSTEADOModel(
        graph_mode="st_psf_stable", k_alias=6, n_stages=3, n_pcg=6,
        base_ch=8, edge_hidden=12, dc_protect=True,
    ).to(torch.float64).eval()

    s0 = torch.as_tensor(s_np, dtype=torch.complex128)
    x0 = torch.as_tensor(x_np, dtype=torch.complex128)
    y0 = l0.fft2c_torch(s0.unsqueeze(-1) * x0.unsqueeze(0), dims=(-3, -2)) * m_ht.to(torch.float64)[None, :, None, :]

    with torch.no_grad():
        zb = mod(y0, s0, m_ht)
        for t0 in [1, 5, 11]:
            zt = mod(torch.roll(y0, -t0, dims=-1), s0 * u.conj().unsqueeze(0), torch.roll(m_ht, -t0, dims=1))
            k_arr = torch.arange(T, dtype=torch.float64)
            V = u.unsqueeze(-1) * torch.exp(1j * (2.0 * math.pi * k_arr * t0 / float(T))).to(torch.complex128)[None, None, :]
            rel = float(torch.linalg.vector_norm(zt - V * zb).item() / torch.linalg.vector_norm(zb).item())
            assert rel < 1e-11


def test_l08b_factorized_edge_head_and_residual_reuse_exact():
    """Verify exact Layer-1 algebraic factorization (fwd+bwd) and PCG residual reuse (n_pcg+1 calls)."""
    torch.manual_seed(808)
    H, W, T, C = 12, 8, 6, 3
    m_np, _ = l0.make_vista_kt_mask(H, W, T, accel=3.0, acs_lines=2)
    m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
    s = torch.randn(C, H, W, dtype=torch.complex128)
    s /= torch.sqrt((s.abs() ** 2).sum(dim=0, keepdim=True))
    x = torch.randn(H, W, T, dtype=torch.complex128)
    y = l0.fft2c_torch(s.unsqueeze(-1) * x.unsqueeze(0), dims=(-3, -2)) * m_ht.to(torch.float64)[None, :, None, :]

    orig = l0.STEADOModel("st_psf", k_alias=6, n_stages=2, n_pcg=4, base_ch=8, edge_hidden=12).to(torch.float64)
    fact = l08.FactorizedSTEADOModel("st_psf_stable", k_alias=6, n_stages=2, n_pcg=4, base_ch=8, edge_hidden=12).to(torch.float64)
    fact.load_from_steado(orig)

    z_o = orig(y, s, m_ht)
    z_f, ctrs = fact(y, s, m_ht, pcg_tol=0.0, return_counters=True)
    assert float((z_o - z_f).abs().max().item()) < 1e-12
    assert ctrs["aa_calls"] == 2 * (4 + 1)

    # Check backward gradient equivalence with real torch.utils.checkpoint (edge & stage)
    (z_f.real ** 2 + z_f.imag ** 2).mean().backward()
    grads_ref = [p.grad.detach().clone() for p in fact.parameters()]

    for ck in ("edge", "stage"):
        fact_ck = l08.FactorizedSTEADOModel(
            "st_psf_stable", k_alias=6, n_stages=2, n_pcg=4, base_ch=8, edge_hidden=12, checkpoint_mode=ck
        ).to(torch.float64)
        fact_ck.load_state_dict(fact.state_dict())
        z_ck = fact_ck(y, s, m_ht, pcg_tol=0.0)
        (z_ck.real ** 2 + z_ck.imag ** 2).mean().backward()
        for g_ref, p_ck in zip(grads_ref, fact_ck.parameters()):
            assert float((g_ref - p_ck.grad).abs().max().item()) < 1e-12


def test_l08c_mask_analyzer_npy_roundtrip(tmp_path: Path):
    m_np, _ = l0.make_sheared_kt_mask(48, 8, 12, 6)
    p = tmp_path / "sheared_r6.npy"
    np.save(p, m_np[:, 0, :])
    loaded = load_binary_mask(p)
    rep = l08.analyze_binary_mask_array(loaded, name="sheared_r6")
    assert rep["is_1d_readout_decoupled"] is True
    assert math.isclose(rep["r_eff"], 6.0, rel_tol=1e-9)
    assert rep["frac_h_nonzero"] == 1.0
    assert rep["by_K"]["K12"]["global_st"]["eta_l2"] == 1.0
    assert rep["structural_st_ready"] is False  # only 3 active classes on pure 48x12 R6 (< 4 threshold)
