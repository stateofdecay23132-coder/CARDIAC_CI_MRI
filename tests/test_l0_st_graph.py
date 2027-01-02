"""Unit tests for L0.2-L0.7 Spatiotemporal Encoding Graph mathematical invariants."""

from __future__ import annotations

import math

import numpy as np
import torch

from scripts import verify_l0_st_graph as l0


def test_l0_2_dense_normal_operator_and_1d_decoupling():
    res = l0.run_l0_2_dense_verification()
    assert res["passed"] is True
    assert res["max_error_overall"] < 1e-12
    assert res["max_1d_dx_leak"] < 1e-14


def test_l0_2_difference_operator_adjoint_and_exact_diagonal():
    rng = np.random.default_rng(17)
    H, W, T, C = 8, 6, 5, 3
    smaps = torch.as_tensor(rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W)), dtype=torch.complex128)
    smaps = smaps / torch.sqrt((smaps.abs() ** 2).sum(dim=0, keepdim=True))
    m_np, _ = l0.build_mask_family("VISTA", H, W, T, 4.0)
    m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.bool)
    g = l0.prepare_graph(smaps, m_ht, mode="st_psf", k_alias=6)

    z = torch.as_tensor(rng.normal(size=(H, W, T)) + 1j * rng.normal(size=(H, W, T)), dtype=torch.complex128)
    r = torch.as_tensor(
        rng.normal(size=(len(g.edges), H, W, T)) + 1j * rng.normal(size=(len(g.edges), H, W, T)),
        dtype=torch.complex128,
    )
    lhs = torch.vdot(l0.apply_D(z, g).reshape(-1), r.reshape(-1))
    rhs = torch.vdot(z.reshape(-1), l0.apply_D_adj(r, g).reshape(-1))
    assert abs((lhs - rhs).item()) < 1e-12

    w = torch.as_tensor(rng.uniform(0.1, 2.0, size=(len(g.edges), H, W, T)), dtype=torch.float64)
    diag_fast = l0.diag_DtWD(w, g).reshape(-1)
    # Check against explicit unit-basis diagonal entries e_m^* (D^* W D) e_m
    N = H * W * T
    diag_exact = torch.zeros(N, dtype=torch.float64)
    for idx in range(N):
        e = torch.zeros(N, dtype=torch.complex128)
        e[idx] = 1.0
        out = l0.apply_D_adj(w * l0.apply_D(e.reshape(H, W, T), g), g).reshape(-1)
        diag_exact[idx] = out[idx].real
    assert float((diag_fast - diag_exact).abs().max().item()) < 1e-13


def test_l0_3_parseval_identities_and_sheared_comb():
    # Exact sheared lattice H=48, T=12, R=6 -> 100% inter-harmonic, exact 5 off-diag spikes of height 1/6
    m_np, r_eff = l0.make_sheared_kt_mask(48, 8, 12, 6)
    assert math.isclose(r_eff, 6.0, rel_tol=1e-12)
    m_ht = torch.as_tensor(m_np[:, 0, :], dtype=torch.float64)
    P = l0.compute_st_psf_1d(m_ht)
    p_abs = P.abs().numpy()
    nz = p_abs > 1e-12
    assert int(nz.sum()) == 6
    assert np.allclose(p_abs[nz], 1.0 / 6.0, atol=1e-13)
    # Static h=0 has ONLY (0,0) nonzero -> 100% of off-diagonal energy is in h != 0
    assert float(np.sum(p_abs[:, 0] ** 2) - p_abs[0, 0] ** 2) < 1e-24
    e_off = float(np.sum(p_abs ** 2) - p_abs[0, 0] ** 2)
    assert abs(e_off - (1.0 / 6.0) * (5.0 / 6.0)) < 1e-14


def test_l0_4_joint_gauge_and_cyclic_time_shift_covariance():
    res = l0.run_l0_4_symmetry_verification()
    assert res["passed"] is True
    assert res["float64"]["max_z_rel_err"] < 1e-11
    assert res["float64"]["max_mag_err"] < 1e-11
    assert res["float32"]["max_z_rel_err"] < 1e-4
    assert res["pixel_modl_float64_z_rel_err"] < 1e-11
    # Negative controls MUST fail symmetry
    assert res["float64"]["neg_ctrl_drop_psf_phase_err"] > 1e-2
    assert res["float64"]["neg_ctrl_time_varying_phase_err"] > 1e-2


def test_l0_5_op_norm_never_exceeds_l1_tail_bound():
    m_np, _ = l0.build_mask_family("VISTA", 64, 16, 16, 8.0)
    P = l0.compute_st_psf_1d(torch.as_tensor(m_np[:, 0, :], dtype=torch.float64)).numpy()
    cls_list = l0.enumerate_1d_alias_classes(torch.as_tensor(P), static_only=False)
    keep = np.zeros_like(P, dtype=bool)
    keep[0, 0] = keep[1, 0] = keep[-1, 0] = True
    for c in cls_list[:8]:
        keep[c["dy"], c["h"]] = True
        keep[c["inv"][0], c["inv"][1]] = True
    q_disc = np.where(keep, 0.0 + 0.0j, P)
    op_norm = float(np.abs(np.fft.fftn(q_disc)).max())
    l1_bound = float(np.abs(q_disc).sum())
    assert op_norm <= l1_bound + 1e-12


def test_l0_7_param_parity_and_2x2_nullspace_orthogonality():
    arms = ["Pixel_MoDL", "Local_Graph", "Static_PSF_Graph", "ST_PSF_Graph", "Random_Nonlocal_Graph"]
    counts = {a: l0.count_parameters(l0._build_arm_model(a, seed=0)) for a in arms}
    rel_diff = (max(counts.values()) - min(counts.values())) / max(counts.values())
    assert rel_diff <= 0.05, f"Param counts out of +-5% parity: {counts}"

    # Verify disjoint phantom seeds produce distinct anatomies and nonzero complex flow phase
    p_tr = l0.generate_synthetic_cardiac_phantom(1000)
    p_te = l0.generate_synthetic_cardiac_phantom(3000)
    assert not torch.allclose(p_tr["x_gt"].abs(), p_te["x_gt"].abs())
    # Non-zero imaginary phase (anti-inverse-crime check)
    assert float(p_tr["x_gt"].imag.abs().max().item()) > 0.1
    # Check 2x2 exact orthogonality
    theta = 1.15
    A = np.array([[1.0, np.exp(-1j * theta)]], dtype=np.complex128) / math.sqrt(2.0)
    tau = (A.conj().T @ A)[0, 1] / abs((A.conj().T @ A)[0, 1])
    D_good = np.array([[1.0, -tau]], dtype=np.complex128)
    D_bad = np.array([[1.0, +tau]], dtype=np.complex128)
    assert np.linalg.norm(A @ D_good.conj().T) < 1e-14
    assert np.linalg.norm(A @ D_bad.conj().T) > 0.9
