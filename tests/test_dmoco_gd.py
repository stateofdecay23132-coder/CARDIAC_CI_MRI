"""Fast deterministic CPU unit tests for Frozen DMoCo-Fwd-GD operators and synthesis."""

from __future__ import annotations

import math

import numpy as np
import torch

from inr4d.recon.dmoco_gd import (
    build_anchored_velocity,
    compute_jacobian_and_inv_consistency,
    compute_pre_shrinkage_ranks,
    dmoco_fwd_gd_recon,
    estimate_pseudo_replica_noise_map,
    posthoc_diffeo_flow_interpolate,
    power_iter_lipschitz,
    scaling_and_squaring,
    synthesize_continuous_phases,
    warp_complex_adjoint,
    warp_complex_fwd,
)
from inr4d.recon.multicoil import MultiCoilKTOperator, fft2c_torch


def test_dmoco_complex_adjoint_and_fd_gradients():
    for (H, W, T) in [(16, 16, 6), (18, 14, 8)]:
        for cdtype, rdtype, tol_adj in [
            (torch.complex128, torch.float64, 1e-12),
            (torch.complex64, torch.float32, 1e-5),
        ]:
            gen = torch.Generator().manual_seed(11)
            zr = torch.randn((H, W, T), generator=gen, dtype=rdtype)
            zi = torch.randn((H, W, T), generator=gen, dtype=rdtype)
            z = torch.complex(zr, zi).to(cdtype)
            gr = torch.randn((H, W, T), generator=gen, dtype=rdtype)
            gi = torch.randn((H, W, T), generator=gen, dtype=rdtype)
            g = torch.complex(gr, gi).to(cdtype)
            disp = 0.1 * torch.randn((T, 2, H, W), generator=gen, dtype=rdtype)
            wz = warp_complex_fwd(z, disp, mode="bicubic")
            g_adj = warp_complex_adjoint(g, disp, mode="bicubic")
            lhs = torch.sum(g.conj() * wz).real
            rhs = torch.sum(g_adj.conj() * z).real
            rel = abs(float(lhs.item()) - float(rhs.item())) / max(abs(float(rhs.item())), 1e-12)
            assert rel < tol_adj, f"adjoint rel_err={rel} shape={(H, W, T)} dtype={cdtype}"
            assert wz.shape == z.shape and g_adj.shape == g.shape
            assert wz.dtype == cdtype and g_adj.dtype == cdtype

            # Directional FD of grad_Z through warp_complex_fwd
            dzr = torch.randn((H, W, T), generator=gen, dtype=rdtype)
            dzi = torch.randn((H, W, T), generator=gen, dtype=rdtype)
            dz = torch.complex(dzr, dzi).to(cdtype)
            if cdtype == torch.complex128:
                eps = 1e-6
                fp = torch.sum(g.conj() * warp_complex_fwd(z + eps * dz, disp, mode="bicubic")).real
                fm = torch.sum(g.conj() * warp_complex_fwd(z - eps * dz, disp, mode="bicubic")).real
                fd = float((fp - fm).item()) / (2.0 * eps)
                an = float(torch.sum(g_adj.conj() * dz).real.item())
                rel_z = abs(fd - an) / max(abs(an), 1e-12)
                assert rel_z < 1e-6, f"grad_Z FD rel_err={rel_z}"

            if cdtype == torch.complex128:
                # Directional FD of grad_v through scaling_and_squaring + warp
                vr = torch.randn((T, 2, H, W), generator=gen, dtype=rdtype)
                v = 0.05 * vr
                dv = 0.05 * torch.randn((T, 2, H, W), generator=gen, dtype=rdtype)
                v_var = v.clone().requires_grad_(True)
                disp_v = scaling_and_squaring(v_var, n_steps=3)
                out_v = warp_complex_fwd(z, disp_v, mode="bicubic")
                loss_v = torch.sum(g.conj() * out_v).real
                grad_v = torch.autograd.grad(loss_v, v_var)[0]
                an_v = float(torch.sum(grad_v * dv).item())
                eps_v = 1e-6
                out_p = warp_complex_fwd(
                    z, scaling_and_squaring(v + eps_v * dv, n_steps=3), mode="bicubic"
                )
                out_m = warp_complex_fwd(
                    z, scaling_and_squaring(v - eps_v * dv, n_steps=3), mode="bicubic"
                )
                fp_v = torch.sum(g.conj() * out_p).real
                fm_v = torch.sum(g.conj() * out_m).real
                fd_v = float((fp_v - fm_v).item()) / (2.0 * eps_v)
                rel_v = abs(fd_v - an_v) / max(abs(an_v), 1e-12)
                assert rel_v < 1e-3, f"grad_v FD rel_err={rel_v}"

            # Power-iteration Lipschitz estimate
            sr = torch.randn((2, H, W), generator=gen, dtype=rdtype)
            si = torch.randn((2, H, W), generator=gen, dtype=rdtype)
            smaps = torch.complex(sr, si).to(cdtype)
            norm = torch.sqrt((smaps.abs() ** 2).sum(dim=0, keepdim=True)).clamp(min=1e-8)
            smaps = smaps / norm
            mask = torch.ones((H, W, T), dtype=torch.bool)
            op = MultiCoilKTOperator(smaps, mask)
            disp_inv = torch.zeros((T, 2, H, W), dtype=rdtype)
            phi = torch.randn((H, W, 1), generator=gen, dtype=rdtype)
            demod = torch.exp(-1j * phi.to(cdtype)).to(cdtype)
            remod = torch.exp(1j * phi.to(cdtype)).to(cdtype)
            L_v, rel_diff = power_iter_lipschitz(
                op, disp_inv, demod, remod, n_iters=10, seed=0
            )
            assert L_v > 0.0, f"L_v={L_v}"
            assert rel_diff < 1e-2, f"power_iter rel_diff={rel_diff}"


def test_pseudo_replica_variance_matches_theory_1_over_R():
    H = W = 4
    T = 4
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij"
    )
    s0 = np.exp(1j * (0.8 * xx + 0.4 * yy)) * (0.8 + 0.2 * xx)
    s1 = np.exp(1j * (-0.5 * xx + 0.7 * yy)) * (0.6 + 0.2 * yy)
    smaps = np.stack([s0, s1], axis=0).astype(np.complex64)
    norm = np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True)).clip(1e-8)
    smaps = smaps / norm
    smaps_t = torch.as_tensor(smaps, dtype=torch.complex64)
    disp_zero = torch.zeros((T, 2, H, W), dtype=torch.float32)
    demod = torch.ones((H, W, 1), dtype=torch.complex64)
    step_lag = 0.25
    noise_var = 1.0
    for R, rows in [(1, [0, 1, 2, 3]), (2, [1, 2]), (4, [2])]:
        mask = np.zeros((H, W, T), dtype=bool)
        mask[rows, :, :] = True
        op = MultiCoilKTOperator(smaps_t, torch.as_tensor(mask, dtype=torch.bool))
        rep_std = estimate_pseudo_replica_noise_map(
            op,
            disp_zero,
            demod,
            step_lag=step_lag,
            noise_var=noise_var,
            n_rep=64,
            seed=0,
        )
        mean_var = float((rep_std ** 2).mean().item())
        theory = (step_lag ** 2) / float(R)
        rel = abs(mean_var - theory) / theory
        assert rel < 0.35, f"R={R}: mean_var={mean_var:.6f} theory={theory:.6f} rel={rel:.3f}"


def test_diffeomorphism_identity_anchor_and_no_folding():
    H, W, T = 32, 32, 6
    K = 2
    hc, wc = 8, 8
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, hc),
        torch.linspace(-1.0, 1.0, wc),
        indexing="ij",
    )
    u_basis = torch.zeros((K, 2, hc, wc), dtype=torch.float32)
    u_basis[0, 0] = 0.55 * gx
    u_basis[0, 1] = 0.55 * gy
    u_basis[1, 0] = 0.20 * torch.sin(math.pi * gy) * torch.cos(math.pi * gx)
    u_basis[1, 1] = 0.20 * torch.cos(math.pi * gy) * torch.sin(math.pi * gx)
    t_idx = torch.arange(T, dtype=torch.float32)
    c_temp = torch.stack(
        [
            0.35 * torch.cos(2.0 * math.pi * t_idx / T),
            0.35 * torch.sin(2.0 * math.pi * t_idx / T),
        ],
        dim=1,
    )
    t_ref = T // 2
    v = build_anchored_velocity(u_basis, c_temp, t_ref, H, W, v_max=0.10)
    assert float(v[t_ref].abs().max().item()) == 0.0
    disp_fwd = scaling_and_squaring(v, n_steps=5)
    disp_inv = scaling_and_squaring(-v, n_steps=5)
    jac = compute_jacobian_and_inv_consistency(disp_fwd, disp_inv)
    assert jac["fold_pct"] == 0.0
    assert jac["min_det_j"] > 0.0
    assert jac["max_det_j"] >= 1.0
    assert jac["inv_cons_mean_px"] < 0.05
    for k in (
        "min_det_j", "max_det_j", "p01", "p05", "p50", "p95", "p99",
        "fold_pct", "inv_cons_mean_px", "inv_cons_max_px",
    ):
        assert k in jac and np.isfinite(jac[k])


def test_zero_motion_control_and_continuous_phase_synthesis():
    H = W = 24
    T = 6
    C = 2
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij"
    )
    smaps = np.zeros((C, H, W), dtype=np.complex64)
    for c in range(C):
        ang = 2.0 * math.pi * c / C
        rad = np.sqrt((xx - 1.2 * math.cos(ang)) ** 2 + (yy - 1.2 * math.sin(ang)) ** 2 + 0.3)
        smaps[c] = (np.exp(1j * (0.4 * xx - 0.3 * yy)) / rad).astype(np.complex64)
    smaps = smaps / np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True)).clip(1e-8)

    rng = np.random.default_rng(7)
    x_gt = np.zeros((H, W, T), dtype=np.complex64)
    for t in range(T):
        cy = 12.0 + 2.0 * math.sin(2.0 * math.pi * t / T)
        cx = 12.0 + 1.5 * math.cos(2.0 * math.pi * t / T)
        r2 = (yy * H / 2.0 - cy) ** 2 + (xx * W / 2.0 - cx) ** 2
        mag = 0.2 + np.exp(-r2 / 18.0) + 0.5 * np.exp(-((yy * H / 2.0 - 6.0) ** 2 + (xx * W / 2.0 - 6.0) ** 2) / 30.0)
        x_gt[:, :, t] = (mag * np.exp(1j * (0.2 * xx + 0.1 * yy))).astype(np.complex64)
    x_gt = x_gt + (rng.normal(0, 0.01, x_gt.shape) + 1j * rng.normal(0, 0.01, x_gt.shape)).astype(np.complex64)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64)
    x_t = torch.as_tensor(x_gt, dtype=torch.complex64)
    k_full = fft2c_torch(s_t.unsqueeze(-1) * x_t.unsqueeze(0), dims=(-3, -2))
    mask = np.ones((H, W, T), dtype=bool)
    k_under = np.where(mask[None], k_full.numpy(), 0.0).astype(np.complex64)

    res_eul = dmoco_fwd_gd_recon(
        k_under, mask, smaps,
        noise_var=0.1,
        roi_box=None,
        mode="euler_zero_motion",
        noise_mode="no_corr",
        patch_size=12,
        init_iters=4,
        moco_iters=6,
        rank_k=2,
        grid_ds=4,
        vel_iters=4,
        lipschitz_iters=10,
        step_safety=0.9,
        device="cpu",
        seed=0,
    )
    assert res_eul["L_v"] <= 1.02
    assert res_eul["jac"]["min_det_j"] == 1.0
    assert res_eul["jac"]["fold_pct"] == 0.0

    res_frozen = dmoco_fwd_gd_recon(
        k_under, mask, smaps,
        noise_var=0.1,
        roi_box=(2, 22, 2, 22, 12, 12),
        mode="frozen",
        noise_mode="no_corr",
        patch_size=12,
        init_iters=4,
        moco_iters=6,
        rank_k=2,
        grid_ds=4,
        vel_iters=5,
        lipschitz_iters=10,
        step_safety=0.9,
        device="cpu",
        seed=0,
    )
    assert np.isfinite(res_frozen["train_k_res"])
    assert res_frozen["ranks_t5"] is not None
    for k in ("eul", "lag", "ctrl_wrong_warp"):
        for rk in ("stable_rank", "eff_rank", "dyn_stable_rank", "dyn_eff_rank"):
            assert np.isfinite(res_frozen["ranks_t5"][k][rk])

    measured_times = np.arange(T, dtype=np.float64)
    query_times = np.array([0.5, 1.25, 3.7], dtype=np.float64)
    synth = synthesize_continuous_phases(
        res_frozen,
        measured_times,
        query_times,
        T_total=float(T),
        periodic=True,
        device="cpu",
    )
    assert synth.shape == (H, W, 3)
    assert np.iscomplexobj(synth)
    assert np.all(np.isfinite(synth))

    post_c = posthoc_diffeo_flow_interpolate(
        res_eul["reconstructed"],
        measured_times,
        query_times,
        T_total=float(T),
        rank_k=2,
        grid_ds=4,
        vel_iters=3,
        periodic=True,
        device="cpu",
    )
    assert post_c.shape == (H, W, 3)
    assert np.iscomplexobj(post_c)
    assert np.all(np.isfinite(post_c))

    real_frames = np.abs(res_frozen["reconstructed"]).astype(np.float32)
    post_r = posthoc_diffeo_flow_interpolate(
        real_frames,
        measured_times,
        query_times,
        T_total=float(T),
        rank_k=2,
        grid_ds=4,
        vel_iters=3,
        periodic=True,
        device="cpu",
    )
    assert post_r.shape == (H, W, 3)
    assert post_r.dtype == np.float32
    assert not np.iscomplexobj(post_r)
    assert np.all(np.isfinite(post_r))


def test_pre_shrinkage_raw_and_dynamic_ranks():
    H = W = 24
    T = 8
    static_bg = np.full((H, W), 2.0 + 0.5j, dtype=np.complex64)
    sq = np.zeros((H, W), dtype=np.complex64)
    sq[7:17, 7:17] = 1.0
    checker = np.zeros((H, W), dtype=np.complex64)
    ck = np.ones((10, 10), dtype=np.complex64)
    ck[::2, 1::2] = -1.0
    ck[1::2, ::2] = -1.0
    checker[7:17, 7:17] = ck
    f1 = np.cos(2.0 * math.pi * np.arange(T) / T).astype(np.float32)
    f2 = np.sin(4.0 * math.pi * np.arange(T) / T).astype(np.float32)
    phantom = np.zeros((H, W, T), dtype=np.complex64)
    for t in range(T):
        phantom[:, :, t] = (
            static_bg + 1.5 * sq * f1[t] + 1.5 * checker * f2[t]
        ).astype(np.complex64)
    ranks = compute_pre_shrinkage_ranks(
        torch.as_tensor(phantom, dtype=torch.complex64),
        roi_box=(0, H, 0, W, H // 2, W // 2),
        patch_size=12,
    )
    for k in ("stable_rank", "eff_rank", "dyn_stable_rank", "dyn_eff_rank"):
        assert k in ranks
        assert np.isfinite(ranks[k])
    assert ranks["dyn_eff_rank"] > ranks["eff_rank"]
