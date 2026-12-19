"""Fast CPU tests for Phase 4A.3 physical 4D volume synthesis invariants."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from inr4d.recon.metamorphosis4d import (
    estimate_slice_stack_alignment,
    fit_pair_metamorphosis,
    fit_pair_svf,
    simulate_observed_slices_zero_leakage,
    synthesize_volume_4d,
)


def _psnr(pred: np.ndarray, gt: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(peak ** 2 / max(mse, 1e-12)))


def _blob(H, W, cy, cx, sigma=4.0):
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2)).astype(
        np.float32
    )[..., None]


def _annulus(H, W, r_in, r_out):
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    yy = yy - (H - 1) / 2.0
    xx = xx - (W - 1) / 2.0
    rr = np.sqrt(yy ** 2 + xx ** 2)
    return ((rr >= r_in) & (rr <= r_out)).astype(np.float32)[..., None]


def test_identical_volume_identity():
    rng = np.random.default_rng(0)
    x = rng.random((32, 32, 1)).astype(np.float32)
    vol = np.stack([x, x], axis=2)
    z_obs = np.array([0.0, 10.0])
    z_q = np.array([5.0])
    spacing = (1.5, 1.5)
    for method in (
        "linear_z",
        "cubic_bspline_z",
        "gauge_svf_4d",
        "gauge_metamorphosis_4d",
    ):
        res = synthesize_volume_4d(
            vol, z_obs, z_q, spacing, method=method, steps=(6, 6)
        )
        out = res["synthesized"][:, :, 0, :]
        assert float(np.max(np.abs(out - x))) < 1e-4
        if method.startswith("gauge_"):
            diag = res["pair_diagnostics"][0]
            assert diag["transport_energy"] < 1e-6
            assert diag["source_energy"] < 1e-6
            assert diag["min_det_j"] >= 0.99
            assert diag["folding_frac"] == 0.0


def test_known_shift_no_source_absorption():
    H = W = 48
    x0 = _blob(H, W, 24.0, 24.0)
    x1 = _blob(H, W, 27.0, 26.0)  # dy=3 px, dx=2 px
    vol = np.stack([x0, x1], axis=2)
    z_obs = np.array([0.0, 10.0])
    z_q = np.array([5.0])
    spacing = (1.5, 1.5)
    truth = _blob(H, W, 25.5, 25.0)
    baselines = {}
    for method in ("linear_z", "cubic_bspline_z"):
        res = synthesize_volume_4d(
            vol, z_obs, z_q, spacing, method=method, steps=(20, 20)
        )
        baselines[method] = _psnr(res["synthesized"][:, :, 0, :], truth)
    gauges = {}
    for method in ("gauge_svf_4d", "gauge_metamorphosis_4d"):
        res = synthesize_volume_4d(
            vol, z_obs, z_q, spacing, method=method, steps=(20, 20)
        )
        gauges[method] = _psnr(res["synthesized"][:, :, 0, :], truth)
        if method == "gauge_metamorphosis_4d":
            diag = res["pair_diagnostics"][0]
            assert diag["transport_explained_frac"] > 0.70
            assert diag["source_ratio"] < 0.25
    for method, psnr in gauges.items():
        assert psnr > baselines["linear_z"] + 3.0
        assert psnr > baselines["cubic_bspline_z"] + 3.0


def test_ring_deformation_beats_eulerian():
    H = W = 48
    x0 = _annulus(H, W, 8.0, 13.0)
    x1 = _annulus(H, W, 5.0, 10.0)
    vol = np.stack([x0, x1], axis=2)
    spacing = (1.5, 1.5)
    truth = _annulus(H, W, 6.5, 11.5)
    scores = {}
    for method in ("linear_z", "cubic_bspline_z"):
        res = synthesize_volume_4d(
            vol, np.array([0.0, 10.0]), np.array([5.0]), spacing,
            method=method, steps=(20, 20),
        )
        scores[method] = _psnr(res["synthesized"][:, :, 0, :], truth)
    for method in ("gauge_svf_4d", "gauge_metamorphosis_4d"):
        res = synthesize_volume_4d(
            vol, np.array([0.0, 10.0]), np.array([5.0]), spacing,
            method=method, steps=(20, 20),
        )
        scores[method] = _psnr(res["synthesized"][:, :, 0, :], truth)
    assert scores["gauge_svf_4d"] > scores["linear_z"]
    assert scores["gauge_svf_4d"] > scores["cubic_bspline_z"]
    assert scores["gauge_metamorphosis_4d"] > scores["linear_z"]
    assert scores["gauge_metamorphosis_4d"] > scores["cubic_bspline_z"]


def test_cavity_appearance_disappearance_metamorphosis():
    H = W = 48
    x0 = _annulus(H, W, 8.0, 13.0)
    x1 = _annulus(H, W, 8.0, 13.0).copy()
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rr = np.sqrt((yy - (H - 1) / 2.0) ** 2 + (xx - (W - 1) / 2.0) ** 2)
    x1[rr <= 3.5] = 1.0  # central bright papillary/cavity appearance
    vol = np.stack([x0, x1], axis=2)
    res = synthesize_volume_4d(
        vol, np.array([0.0, 10.0]), np.array([5.0]), (1.5, 1.5),
        method="gauge_metamorphosis_4d", steps=(20, 20),
    )
    diag = res["pair_diagnostics"][0]
    assert diag["source_energy"] > 1e-4
    assert diag["min_det_j"] > 0.2
    assert diag["folding_frac"] == 0.0
    assert np.isfinite(res["synthesized"]).all()


def test_jacobian_positivity_and_complex_gauge_transport():
    H = W = 32
    rng_y, rng_x = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    m = np.exp(
        -((rng_y - 15.5) ** 2 + (rng_x - 15.5) ** 2) / (2.0 * 5.0 ** 2)
    ).astype(np.float32)[..., None]
    x0 = (m + 0.0j).astype(np.complex64)
    x1 = (-m + 0.0j).astype(np.complex64)
    vol = np.stack([x0, x1], axis=2)
    spacing = (1.5, 1.5)
    z = np.array([0.0, 10.0])
    zq = np.array([5.0])

    lin = synthesize_volume_4d(
        vol, z, zq, spacing, method="linear_z", steps=(4, 4)
    )["synthesized"]
    assert float(np.mean(np.abs(lin))) < 1e-5

    for method in ("gauge_svf_4d", "gauge_metamorphosis_4d"):
        res = synthesize_volume_4d(
            vol, z, zq, spacing, method=method, steps=(4, 4)
        )
        mid = res["synthesized"][:, :, 0, 0]
        assert float(np.mean(np.abs(mid))) > 0.95 * float(np.mean(m))
        diag = res["pair_diagnostics"][0]
        assert diag["min_det_j"] > 0.0
        assert diag["folding_frac"] == 0.0


def test_slice_stack_alignment_removes_jitter_preserves_axis():
    H = W = 64
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    def img(cy, cx):
        return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 7.0 ** 2)).astype(
            np.float32
        )

    z_obs = np.arange(5, dtype=np.float64) * 10.0
    tilt_y = np.arange(5, dtype=np.float64) * 1.0
    tilt_x = np.arange(5, dtype=np.float64) * 1.0
    jitter = np.array([2.0, -2.0, 2.0, -2.0, 0.0])
    vol = np.zeros((H, W, 5, 1), dtype=np.float32)
    for d in range(5):
        vol[:, :, d, 0] = img(
            32.0 + tilt_y[d] + jitter[d], 32.0 + tilt_x[d] + jitter[d]
        )
    shifts = estimate_slice_stack_alignment(vol, z_obs, (1.0, 1.0))
    assert shifts.shape == (5, 2)
    err_y = float(np.mean(np.abs(shifts[:, 0] - jitter)))
    err_x = float(np.mean(np.abs(shifts[:, 1] - jitter)))
    assert err_y < 0.6
    assert err_x < 0.6
    # Linear oblique tilt trend must be removed, not returned as jitter.
    slope_y = float(np.polyfit(z_obs, shifts[:, 0], 1)[0])
    slope_x = float(np.polyfit(z_obs, shifts[:, 1], 1)[0])
    assert abs(slope_y) < 0.05
    assert abs(slope_x) < 0.05


def test_zero_leakage_corrupted_hidden_magnitude_and_multicoil():
    rng = np.random.default_rng(11)
    vol = rng.random((32, 32, 5, 6)).astype(np.float32)
    obs_z = np.array([0, 2, 4])
    obs_t = np.array([0, 2, 4])
    z_obs_mm = obs_z.astype(np.float64) * 10.0
    z_query_mm = np.array([5.0, 15.0])

    def synth_mag(v):
        return synthesize_volume_4d(
            v[:, :, obs_z, :],
            z_obs_mm,
            z_query_mm,
            (1.5, 1.5),
            method="gauge_metamorphosis_4d",
            align_stack=True,
            steps=(4, 4),
        )

    ref_mag = synth_mag(vol)
    # Corrupt hidden slices only for the magnitude spatial call.
    mut_slices = vol.copy()
    mut_slices[:, :, [1, 3], :] += 1e6
    got_mag = synth_mag(mut_slices)
    assert float(
        np.max(np.abs(ref_mag["synthesized"] - got_mag["synthesized"]))
    ) == 0.0
    assert float(
        np.max(np.abs(ref_mag["align_shifts_mm"] - got_mag["align_shifts_mm"]))
    ) == 0.0
    assert ref_mag["pair_diagnostics"] == got_mag["pair_diagnostics"]
    assert ref_mag["summary"] == got_mag["summary"]

    def sim(v):
        return simulate_observed_slices_zero_leakage(
            v[:, :, obs_z, :][:, :, :, obs_t],
            obs_z,
            accel=8.0,
            snr_db=20.0,
            n_coils=2,
            base_seed=1000,
            device="cpu",
        )

    ref_sim = sim(vol)
    mut_both = vol.copy()
    mut_both[:, :, [1, 3], :] += 1e6
    mut_both[:, :, :, [1, 3, 5]] += 1e6
    got_sim = sim(mut_both)
    assert len(ref_sim) == len(got_sim) == len(obs_z)
    for a, b in zip(ref_sim, got_sim):
        assert a["z_idx"] == b["z_idx"]
        assert a["r_eff"] == b["r_eff"]
        assert a["sigma_w"] == b["sigma_w"]
        assert np.array_equal(a["mask"], b["mask"])
        for key in ("k_under", "x_gt", "smaps_gt"):
            assert float(np.max(np.abs(a[key] - b[key]))) == 0.0


def test_multicoil_unwhitening_recovers_physical_scale():
    from scripts import run_phase4a_4a3 as runner

    rng = np.random.default_rng(7)
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    base = np.exp(
        -((yy - 15.5) ** 2 + (xx - 15.5) ** 2) / (2.0 * 6.0 ** 2)
    ).astype(np.float32)
    phases = np.linspace(0.0, 1.0, 6, endpoint=False, dtype=np.float32)
    vol = np.stack(
        [
            400.0
            * base
            * (0.8 + 0.2 * np.sin(2.0 * math.pi * p + 0.1 * yy))
            for p in phases
        ],
        axis=-1,
    ).astype(np.float32)[..., None, :]  # [32, 32, 1, 6]
    sim = simulate_observed_slices_zero_leakage(
        vol,
        np.array([0]),
        accel=4.0,
        snr_db=20.0,
        n_coils=4,
        coil_corr=0.30,
        base_seed=1000,
        device="cpu",
    )
    x_rec = runner._reconstruct_multicoil_observed(sim, device="cpu")
    mag_rec = np.abs(x_rec[:, :, 0, :]).astype(np.float32)
    ratio = float(np.mean(mag_rec) / np.mean(vol))
    assert 0.75 <= ratio <= 1.25
    peak = float(np.max(vol))
    mse = float(np.mean((mag_rec - vol[:, :, 0, :]) ** 2))
    psnr = float(10.0 * np.log10(peak ** 2 / max(mse, 1e-12)))
    assert psnr > 18.0


def test_patient051_forbidden_guard():
    from scripts import run_phase4a_4a3 as runner

    with pytest.raises(ValueError):
        runner.validate_patients(["patient015", "patient051"])
    with pytest.raises(ValueError):
        runner.parse_patients("patient051,patient016")


def test_new_z_baselines_and_gauge_phase_preservation():
    H = W = 32
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    m = np.exp(
        -((yy - 15.5) ** 2 + (xx - 15.5) ** 2) / (2.0 * 5.0 ** 2)
    ).astype(np.float32)[..., None]
    vol = np.stack(
        [((m if d % 2 == 0 else -m) + 0.0j).astype(np.complex64) for d in range(4)],
        axis=2,
    )
    z = np.arange(4, dtype=np.float64) * 10.0
    zq = np.array([5.0, 15.0, 25.0])
    m_mean = float(np.mean(m))
    for method in (
        "gauge_linear_z",
        "gauge_cubic_z",
        "linear_z_mag",
        "cubic_bspline_z_mag",
        "svf_magnitude",
    ):
        res = synthesize_volume_4d(
            vol, z, zq, (1.5, 1.5), method=method, steps=(4, 4),
            device="cpu",
        )
        synth = res["synthesized"]
        assert np.isfinite(synth).all()
        assert float(np.mean(np.abs(synth))) > 0.95 * m_mean
        for key in (
            "mean_log_det_j_mean_abs",
            "mean_log_det_j_std",
            "max_log_det_j_p99_abs",
            "max_det_j",
            "mean_extreme_deform_frac",
            "mean_inv_cons_mean_mm",
            "max_inv_cons_max_mm",
        ):
            assert key in res["summary"]
            assert math.isfinite(float(res["summary"][key]))
    lin = synthesize_volume_4d(
        vol, z, zq, (1.5, 1.5), method="linear_z", steps=(4, 4),
        device="cpu",
    )["synthesized"]
    assert float(np.mean(np.abs(lin))) < 1e-5


def test_log_jacobian_and_inverse_consistency_diagnostics():
    fields = (
        "log_det_j_mean_abs",
        "log_det_j_std",
        "log_det_j_p99_abs",
        "max_det_j",
        "extreme_deform_frac",
        "inv_cons_mean_mm",
        "inv_cons_max_mm",
    )
    H = W = 40
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    def blob(cy, cx):
        return np.exp(
            -((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 5.0 ** 2)
        ).astype(np.float32)[..., None]

    x0 = blob(19.0, 19.0)
    x1 = blob(22.0, 21.0)
    for fit in (fit_pair_svf, fit_pair_metamorphosis):
        res = fit(x0, x1, (1.5, 1.5), 10.0, steps=(20, 20), device="cpu")
        diag = res["diagnostics"]
        for key in fields:
            assert key in diag
            assert math.isfinite(float(diag[key]))
        assert float(diag["inv_cons_mean_mm"]) < 0.2

    H = W = 48
    x0r = _annulus(H, W, 8.0, 13.0)
    x1r = _annulus(H, W, 5.0, 10.0)
    vol = np.stack([x0r, x1r], axis=2)
    res = synthesize_volume_4d(
        vol, np.array([0.0, 10.0]), np.array([5.0]), (1.5, 1.5),
        method="gauge_svf_4d", steps=(20, 20), device="cpu",
    )
    diag = res["pair_diagnostics"][0]
    for key in fields:
        assert key in diag
        assert math.isfinite(float(diag[key]))
    assert float(diag["inv_cons_mean_mm"]) < 0.2
    summary = res["summary"]
    for key in (
        "mean_log_det_j_mean_abs",
        "mean_log_det_j_std",
        "max_log_det_j_p99_abs",
        "max_det_j",
        "mean_extreme_deform_frac",
        "mean_inv_cons_mean_mm",
        "max_inv_cons_max_mm",
    ):
        assert key in summary
        assert math.isfinite(float(summary[key]))


def test_end_to_end_multicoil_unwhitening_zero_leakage():
    from scripts import run_phase4a_4a3 as runner

    rng = np.random.default_rng(23)
    vol = rng.random((32, 32, 5, 4)).astype(np.float32)
    z_obs = np.array([0, 2, 4])
    z_hid = np.array([1, 3])
    t_obs = np.array([0, 2])
    t_hid = np.array([1, 3])
    z_obs_mm = z_obs.astype(np.float64) * 10.0
    z_hid_mm = z_hid.astype(np.float64) * 10.0

    def pipeline(v):
        obs = v[:, :, z_obs, :][:, :, :, t_obs]
        sim = simulate_observed_slices_zero_leakage(
            obs,
            z_obs,
            accel=4.0,
            snr_db=20.0,
            n_coils=2,
            coil_corr=0.30,
            base_seed=1000,
            device="cpu",
        )
        x_obs = runner._reconstruct_multicoil_observed(sim, device="cpu")
        res = synthesize_volume_4d(
            x_obs,
            z_obs_mm,
            z_hid_mm,
            (1.5, 1.5),
            method="gauge_metamorphosis_4d",
            steps=(2, 2),
            device="cpu",
        )
        return x_obs, res["synthesized"]

    ref_x, ref_synth = pipeline(vol)
    mutated = vol.copy()
    mutated[:, :, z_hid, :] += 1e6
    mutated[:, :, :, t_hid] += 1e6
    got_x, got_synth = pipeline(mutated)
    assert float(np.max(np.abs(ref_x - got_x))) == 0.0
    assert float(np.max(np.abs(ref_synth - got_synth))) == 0.0


def test_joint_st_four_quadrants_and_identical_coordinate_check():
    from scripts import run_phase4a_4a3 as runner

    rng = np.random.default_rng(31)
    vol = rng.random((32, 32, 5, 6)).astype(np.float32)
    spacing = (1.5, 1.5, 10.0)
    affine = np.eye(4)
    records = runner.evaluate_magnitude(
        "patient015",
        Path("."),
        vol,
        spacing,
        affine,
        holdouts=["spatial_only", "joint_spatiotemporal"],
        steps=(2, 2),
        device="cpu",
        roi=(0, 32, 0, 32),
    )
    spatial = [r for r in records if r["holdout"] == "spatial_only"][0]
    joint = [r for r in records if r["holdout"] == "joint_spatiotemporal"][0]
    assert spatial["methods"]
    assert joint["methods"]
    for name, entry in spatial["methods"].items():
        assert "on_zhid_thid" in entry, name
        for key, value in entry["on_zhid_thid"].items():
            assert math.isfinite(float(value)), (name, key)
    for name, entry in joint["methods"].items():
        for quad in (
            "quad_zobs_tobs",
            "quad_zobs_thid",
            "quad_zhid_tobs",
            "quad_zhid_thid",
        ):
            assert quad in entry, (name, quad)
            for key, value in entry[quad].items():
                assert math.isfinite(float(value)), (name, quad, key)
        assert "delta_vs_spatial_on_zhid_thid" in entry
        assert math.isfinite(float(entry["delta_vs_spatial_on_zhid_thid"]))


def test_metamorphosis_and_svf_reversal_invariance():
    import torch
    from inr4d.recon import metamorphosis4d as m4

    H = W = 16
    spacing = (1.5, 1.5)
    x0_real = np.zeros((H, W, 1), dtype=np.float32)
    x1_real = np.ones((H, W, 1), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    phase = (0.35 * yy + 0.25 * xx).astype(np.float32)
    x0_c = np.zeros((H, W, 1), dtype=np.complex64)
    x1_c = np.exp(1j * phase).astype(np.complex64)[..., None]

    zero_v = torch.zeros((2, H, W), dtype=torch.float32)
    for mode in ("svf", "metamorphosis"):
        for x0, x1 in ((x0_real, x1_real), (x0_c, x1_c)):
            t0 = torch.as_tensor(x0)
            t1 = torch.as_tensor(x1)
            pair = {
                "v_mm": zero_v,
                "spacing_xy": spacing,
                "mode": mode,
                "lam_q": 1.0,
                "mu_q": 2.0,
            }
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                sf = m4._synthesize_pair_at_alpha(pair, t0, t1, alpha)
                sr = m4._synthesize_pair_at_alpha(pair, t1, t0, 1.0 - alpha)
                diff = float((sf - sr).abs().max().item())
                assert diff < 1e-4, (mode, alpha, diff)
                if alpha == 0.5:
                    assert abs(float(sf.abs().mean().item()) - 0.5) < 1e-4
                    assert abs(float(sr.abs().mean().item()) - 0.5) < 1e-4

    for fit in (fit_pair_svf, fit_pair_metamorphosis):
        for x0, x1 in ((x0_real, x1_real), (x0_c, x1_c)):
            t0 = torch.as_tensor(x0)
            t1 = torch.as_tensor(x1)
            res_f = fit(x0, x1, spacing, 10.0, steps=(4, 4), device="cpu")
            res_r = fit(x1, x0, spacing, 10.0, steps=(4, 4), device="cpu")
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                sf = m4._synthesize_pair_at_alpha(res_f, t0, t1, alpha)
                sr = m4._synthesize_pair_at_alpha(res_r, t1, t0, 1.0 - alpha)
                diff = float((sf - sr).abs().max().item())
                assert diff < 1e-4, (fit.__name__, alpha, diff)

    H = W = 24
    x0 = _annulus(H, W, 8.0, 11.0)
    x1 = _annulus(H, W, 6.0, 10.0)
    vol = np.stack([x0, x1], axis=2)
    vol_rev = np.stack([x1, x0], axis=2)
    z_obs = np.array([0.0, 10.0])
    for method in ("gauge_svf_4d", "gauge_metamorphosis_4d"):
        for alpha in (0.25, 0.5, 0.75):
            fwd = synthesize_volume_4d(
                vol, z_obs, np.array([alpha * 10.0]), (1.5, 1.5),
                method=method, steps=(8, 8), device="cpu",
            )["synthesized"]
            rev = synthesize_volume_4d(
                vol_rev, z_obs, np.array([(1.0 - alpha) * 10.0]),
                (1.5, 1.5), method=method, steps=(8, 8), device="cpu",
            )["synthesized"]
            assert float(np.max(np.abs(fwd - rev))) < 1e-4, (
                method, alpha, float(np.max(np.abs(fwd - rev)))
            )


def test_spatial_split_keeps_both_boundaries_and_no_nearest_copy():
    from scripts import run_phase4a_4a3 as runner

    for D in (3, 4, 5, 6, 9, 10):
        z_obs, z_hid = runner._spatial_split(D)
        assert z_obs[0] == 0
        assert z_obs[-1] == D - 1
        assert set(z_obs.tolist()) | set(z_hid.tolist()) == set(range(D))
        assert set(z_obs.tolist()) & set(z_hid.tolist()) == set()
        assert np.all((z_hid > 0) & (z_hid < D - 1))
        assert np.all((z_hid - 1) % 2 == 0)
        if z_hid.size >= 2:
            assert np.all(np.diff(z_hid) == 2)

    obs = np.zeros((4, 4, 3, 1), dtype=np.float32)
    hid = np.zeros((4, 4, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="Incomplete or overlapping slice partition"):
        runner._assemble_full_volume(
            obs, np.array([0, 2, 4]), hid, np.array([1]), D=5
        )


def test_hidden_slice_hd95_uses_actual_physical_spacing():
    from scripts import run_phase4a_4a3 as runner

    D = 6
    gt_ed = np.zeros((6, 6, D), dtype=np.int16)
    gt_es = np.zeros((6, 6, D), dtype=np.int16)
    gt_ed[1:4, 1:4, 1] = 1
    gt_es[1:4, 1:4, 1] = 1
    pred = np.zeros((6, 6, D, 2), dtype=np.int16)
    pred[1:4, 1:4, 3, 0] = 1
    pred[1:4, 1:4, 3, 1] = 1
    scores = runner._geometry_scores(
        pred, gt_ed, gt_es, 0, 1, (2.0, 3.0, 10.0),
        slice_idx=np.array([1, 3], dtype=int),
    )
    assert float(scores["rv"]["hd95"]) == pytest.approx(20.0, abs=1e-6)


def test_ssim_data_range_independent_of_prediction_outliers(monkeypatch):
    from scripts import run_phase4a_4a3 as runner

    calls = []

    def fake_ssim(b, a, data_range=None, win_size=None):
        calls.append(float(data_range))
        return 0.0

    monkeypatch.setattr(runner, "ssim_fn", fake_ssim)
    gt = np.zeros((8, 8, 1), dtype=np.float64)
    gt[:4, :4, 0] = 5.0
    gt[4:, :, 0] = 10.0
    pred = gt.copy()
    pred[7, 7, 0] = 1e6
    runner._metrics_dict(pred, gt, (0, 4, 0, 4))
    assert calls
    assert all(abs(dr - 1.0) < 1e-9 for dr in calls)


def test_missing_segmentation_not_silently_dropped_in_hd95():
    from scripts import run_phase4a_4a3 as runner

    H = W = D = 8
    gt_ed = np.zeros((H, W, D), dtype=np.int16)
    gt_es = np.zeros((H, W, D), dtype=np.int16)
    gt_ed[1:3, 1:3, 3] = 1
    gt_ed[3:5, 1:3, 3] = 2
    gt_ed[1:3, 3:5, 3] = 3
    gt_es[:] = gt_ed
    pred = np.zeros((H, W, D, 2), dtype=np.int16)
    pred[..., 0] = gt_ed
    ctx = runner._make_clinical_ctx(
        None, "cpu", (1.0, 1.0, 5.0), {}, gt_ed, gt_es, 0, 1
    )
    clinical = runner._clinical_eval_from_pred(
        pred, ctx, np.array([3], dtype=int)
    )
    assert math.isnan(float(clinical["rv_hd95_mm"]))
    assert float(clinical["missing_seg_frac"]) > 0.0
    assert int(clinical["missing_seg_count"]) > 0


def test_phase_transport_global_equivariance_and_spatial_ramp_characterization():
    H = W = 24
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    m0 = np.exp(
        -((yy - 11.5) ** 2 + (xx - 11.5) ** 2) / (2.0 * 4.0 ** 2)
    ).astype(np.float32)
    m1 = np.exp(
        -((yy - 12.5) ** 2 + (xx - 11.0) ** 2) / (2.0 * 4.0 ** 2)
    ).astype(np.float32)
    x0 = (m0 * np.exp(1j * (0.15 * yy + 0.05 * xx))).astype(np.complex64)
    x1 = (m1 * np.exp(1j * (0.12 * yy + 0.08 * xx))).astype(np.complex64)
    vol = np.stack([x0[..., None], x1[..., None]], axis=2)
    vol_shift = vol.copy()
    vol_shift[:, :, 1, :] = vol_shift[:, :, 1, :] * np.exp(1j * 1.2)
    z = np.array([0.0, 10.0])
    zq = np.array([5.0])
    for method in ("gauge_svf_4d", "gauge_metamorphosis_4d"):
        ref = synthesize_volume_4d(
            vol, z, zq, (1.5, 1.5), method=method, steps=(4, 4),
            device="cpu",
        )["synthesized"]
        got = synthesize_volume_4d(
            vol_shift, z, zq, (1.5, 1.5), method=method, steps=(4, 4),
            device="cpu",
        )["synthesized"]
        diff = float(np.max(np.abs(np.abs(got) - np.abs(ref))))
        assert diff < 1e-3, (method, diff)

    m = m0.astype(np.float32)[..., None]
    vol_mag = np.stack(
        [
            ((m if d % 2 == 0 else -m) + 0.0j).astype(np.complex64)
            for d in range(4)
        ],
        axis=2,
    )
    z4 = np.arange(4, dtype=np.float64) * 10.0
    zq4 = np.array([5.0, 15.0, 25.0])
    res = synthesize_volume_4d(
        vol_mag, z4, zq4, (1.5, 1.5), method="metamorphosis_magnitude",
        steps=(4, 4), device="cpu",
    )
    synth = res["synthesized"]
    assert np.isfinite(synth).all()
    assert float(np.mean(np.abs(synth))) > 0.95 * float(np.mean(m))


def test_resume_checkpoint_rejects_sha_mismatch_and_acdc_train_overlap_guard(
    tmp_path,
):
    import argparse
    import json
    from scripts import run_phase4a_4a3 as runner

    acdc_dir = tmp_path / "acdc"
    (acdc_dir / "patient015").mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    current_sha = runner._current_git_sha()
    wrong_sha = "0" * 40 if current_sha != "0" * 40 else "f" * 40
    ckpt = {
        "stage": "4A.3",
        "provenance": {
            "git_sha": wrong_sha,
            "dataset": "acdc",
            "modes": ["magnitude"],
            "holdouts": ["spatial_only"],
            "steps": [2, 2],
            "clinical": False,
            "include_aligned": False,
            "patients": ["patient015"],
        },
        "by_patient": {},
        "records": [],
    }
    (out_dir / "phase4a_4a3_ckpt.json").write_text(
        json.dumps(ckpt), encoding="utf-8"
    )

    def _args(**overrides):
        base = dict(
            acdc_dir=acdc_dir,
            dataset="acdc",
            mnms_root=None,
            per_vendor=20,
            clinical=False,
            nnunet_cache=tmp_path / "nnunet",
            resume=True,
            allow_sha_mismatch=False,
            allow_acdc_train_overlap=False,
            include_aligned=False,
            patients="patient015",
            out_dir=out_dir,
            modes="magnitude",
            holdouts="spatial_only",
            device="cpu",
            steps="2,2",
        )
        base.update(overrides)
        return argparse.Namespace(**base)

    with pytest.raises(ValueError, match="provenance/SHA mismatch"):
        runner.run(_args())

    with pytest.raises(ValueError, match="overlap with nnU-Net Task027_ACDC training folds"):
        runner.run(
            _args(
                clinical=True,
                resume=False,
                out_dir=tmp_path / "out_overlap",
            )
        )


def test_paired_stats_lower_is_better_wins_direction():
    from scripts import run_phase4a_4a3 as runner

    first = [0.99, 0.98, 0.97]
    second = [1.00, 1.00, 1.00]
    low = runner._paired_stats(first, second, lower_is_better=True)
    assert low["wins"] == 3
    assert low["ties"] == 0
    assert low["direction"] == "lower_is_better"
    assert abs(float(low["mean_delta"]) - (-0.02)) < 1e-12

    high = runner._paired_stats(first, second)
    assert high["wins"] == 0
    assert high["direction"] == "higher_is_better"


def test_multicoil_spatial_and_joint_identical_on_intersection():
    rng = np.random.default_rng(41)
    H = W = 12
    D, T = 5, 6
    vol = (rng.random((H, W, D, T)) * 100.0 + 5.0).astype(np.float32)
    z_obs = np.array([0, 2, 4], dtype=int)
    z_hid = np.array([1, 3], dtype=int)
    t_even = np.arange(0, T, 2)
    t_hid = np.array([1, 3, 5], dtype=int)

    def sim(v, t_obs):
        calib_vol = v[:, :, z_obs, :][:, :, :, t_even]
        return simulate_observed_slices_zero_leakage(
            v[:, :, z_obs, :][:, :, :, t_obs],
            z_obs,
            accel=8.0,
            snr_db=20.0,
            n_coils=4,
            coil_corr=0.30,
            base_seed=1000,
            device="cpu",
            t_obs_idx=t_obs,
            T_full=T,
            calib_vol=calib_vol,
        )

    spatial = sim(vol, np.arange(T))
    joint = sim(vol, t_even)

    def check_intersection(a_sp, a_jo):
        for sp_rec, jo_rec in zip(a_sp, a_jo):
            assert sp_rec["z_idx"] == jo_rec["z_idx"]
            assert sp_rec["sigma_w"] == jo_rec["sigma_w"]
            assert float(
                np.max(np.abs(sp_rec["smaps_gt"] - jo_rec["smaps_gt"]))
            ) == 0.0
            for j, t in enumerate(t_even):
                assert np.array_equal(
                    sp_rec["mask"][:, :, t], jo_rec["mask"][:, :, j]
                )
                diff_x = float(
                    np.max(
                        np.abs(
                            sp_rec["x_gt"][:, :, t]
                            - jo_rec["x_gt"][:, :, j]
                        )
                    )
                )
                diff_k = float(
                    np.max(
                        np.abs(
                            sp_rec["k_under"][..., t]
                            - jo_rec["k_under"][..., j]
                        )
                    )
                )
                assert diff_x == 0.0
                assert diff_k == 0.0

    check_intersection(spatial, joint)

    mutated = vol.copy()
    mutated[:, :, z_hid, :] += 1e6
    mutated[:, :, :, t_hid] += 1e6
    mut_spatial = sim(mutated, np.arange(T))
    mut_joint = sim(mutated, t_even)
    check_intersection(spatial, mut_joint)
    check_intersection(mut_spatial, joint)
    check_intersection(mut_spatial, mut_joint)


def test_leave_2of3_slices_split_and_alpha_one_third_two_thirds():
    from scripts import run_phase4a_4a3 as runner

    for D in (4, 5, 6, 7, 9, 10):
        z_obs, z_hid = runner._spatial_split_2of3(D)
        assert z_obs[0] == 0
        assert z_obs[-1] == D - 1
        assert set(z_obs.tolist()) | set(z_hid.tolist()) == set(range(D))
        assert set(z_obs.tolist()) & set(z_hid.tolist()) == set()
    for D in (4, 5):
        z_obs, z_hid = runner._spatial_split_2of3(D)
        alphas = []
        for z in z_hid:
            lo = max(int(o) for o in z_obs if o < z)
            hi = min(int(o) for o in z_obs if o > z)
            alphas.append((int(z) - lo) / float(hi - lo))
        assert np.allclose(sorted(alphas), [1.0 / 3.0, 2.0 / 3.0])

    rng = np.random.default_rng(43)
    vol = rng.random((16, 16, 5, 4)).astype(np.float32)
    records = runner.evaluate_magnitude(
        "patient015",
        Path("."),
        vol,
        (1.5, 1.5, 10.0),
        np.eye(4),
        holdouts=["leave_2of3_slices"],
        steps=(2, 2),
        device="cpu",
        roi=(0, 16, 0, 16),
    )
    assert len(records) == 1
    rec = records[0]
    assert rec["holdout"] == "leave_2of3_slices"
    assert rec["methods"]
    for key in (
        "r_total",
        "obs_slice_frac",
        "obs_phase_frac",
        "mean_kspace_r_eff",
    ):
        assert key in rec
        assert math.isfinite(float(rec[key]))
    assert rec["obs_slice_frac"] == pytest.approx(3.0 / 5.0)
    assert rec["obs_phase_frac"] == pytest.approx(1.0)
    assert rec["mean_kspace_r_eff"] == pytest.approx(1.0)
    assert rec["r_total"] == pytest.approx(5.0 / 3.0)


def test_complex_antipodal_reversal_invariance():
    import torch
    from inr4d.recon import metamorphosis4d as m4

    H = W = 16
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    m = np.exp(
        -((yy - 7.5) ** 2 + (xx - 7.5) ** 2) / (2.0 * 4.0 ** 2)
    ).astype(np.float32)
    x0 = m.astype(np.complex64)[..., None]
    x1 = (-m).astype(np.complex64)[..., None]
    t0 = torch.as_tensor(x0)
    t1 = torch.as_tensor(x1)
    zero_v = torch.zeros((2, H, W), dtype=torch.float32)
    for mode in ("svf", "metamorphosis"):
        pair = {
            "v_mm": zero_v,
            "spacing_xy": (1.5, 1.5),
            "mode": mode,
            "lam_q": 1.0,
            "mu_q": 2.0,
        }
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            sf = m4._synthesize_pair_at_alpha(pair, t0, t1, alpha)
            sr = m4._synthesize_pair_at_alpha(pair, t1, t0, 1.0 - alpha)
            diff = float((sf.abs() - sr.abs()).abs().max().item())
            assert diff < 1e-5, (mode, alpha, diff)
            assert float(sf.abs().mean().item()) > 0.95 * float(m.mean())
            assert float(sr.abs().mean().item()) > 0.95 * float(m.mean())


def test_resume_checks_cohort_and_source_sha256(tmp_path):
    import argparse
    import json
    from scripts import run_phase4a_4a3 as runner

    acdc_dir = tmp_path / "acdc"
    (acdc_dir / "patient015").mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    signature = [["patient015", "Siemens", "Dijon", "acdc"]]
    provenance = {
        "git_sha": runner._current_git_sha(),
        "source_sha256": runner.compute_source_sha256(),
        "cohort_signature": signature,
        "cohort_sha256": runner._cohort_sha256(signature),
        "dataset": "acdc",
        "modes": ["magnitude"],
        "holdouts": ["spatial_only"],
        "steps": [2, 2],
        "clinical": False,
        "include_aligned": False,
        "patients": ["patient015"],
    }

    def _write_and_run(prov_override):
        prov = dict(provenance)
        prov.update(prov_override)
        ckpt = {
            "stage": "4A.3",
            "provenance": prov,
            "by_patient": {"patient015": []},
            "records": [],
        }
        (out_dir / "phase4a_4a3_ckpt.json").write_text(
            json.dumps(ckpt), encoding="utf-8"
        )
        args = argparse.Namespace(
            acdc_dir=acdc_dir,
            dataset="acdc",
            mnms_root=None,
            per_vendor=20,
            clinical=False,
            nnunet_cache=tmp_path / "nnunet",
            resume=True,
            allow_sha_mismatch=False,
            allow_acdc_train_overlap=False,
            include_aligned=False,
            patients="patient015",
            out_dir=out_dir,
            modes="magnitude",
            holdouts="spatial_only",
            device="cpu",
            steps="2,2",
        )
        return runner.run(args)

    with pytest.raises(ValueError, match="provenance/SHA mismatch"):
        _write_and_run({"cohort_sha256": "0" * 64})
    with pytest.raises(ValueError, match="provenance/SHA mismatch"):
        _write_and_run({"source_sha256": "0" * 64})


def test_run_phase4a_4a3_max_minutes_graceful_stop(tmp_path, monkeypatch):
    import argparse
    import json
    from scripts import run_phase4a_4a3 as runner

    acdc_dir = tmp_path / "acdc"
    (acdc_dir / "patient015").mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    clock = [0.0]

    def _fake_time():
        clock[0] += 10.0
        return clock[0]

    monkeypatch.setattr(runner.time, "time", _fake_time)
    args = argparse.Namespace(
        acdc_dir=acdc_dir,
        dataset="acdc",
        mnms_root=None,
        per_vendor=20,
        clinical=False,
        nnunet_cache=tmp_path / "nnunet",
        resume=True,
        allow_sha_mismatch=False,
        allow_acdc_train_overlap=False,
        include_aligned=False,
        patients="patient015",
        out_dir=out_dir,
        modes="magnitude",
        holdouts="spatial_only",
        device="cpu",
        steps="2,2",
        max_minutes=1e-9,
    )
    payload = runner.run(args)
    assert payload["stopped_early"] is True
    assert payload["complete"] is False
    assert payload["completed_patients"] == 0
    dev_json = out_dir / "phase4a_4a3_dev.json"
    report = out_dir / "PHASE4A_4A3_DEV_REPORT.md"
    assert dev_json.exists() and report.exists()
    loaded = json.loads(dev_json.read_text(encoding="utf-8"))
    assert loaded["stopped_early"] is True
    assert loaded["complete"] is False
    assert loaded["completed_patients"] == 0
    assert report.read_text(encoding="utf-8").startswith("# Phase 4A.3")


def test_geometry_scores_nonuniform_volumetric_dice_and_3d_hd95():
    """Items 1 & 2: irregular z uses true 3D volumetric Dice and exact cKDTree 3D HD95."""
    from inr4d.evaluation.geometry import compare_nonuniform
    from scripts import run_phase4a_4a3 as runner

    # Irregular hidden indices: z = [1, 2, 4] -> gaps 10 mm and 20 mm (sz = 10 mm)
    H, W, D, T = 16, 16, 6, 2
    gt_ed = np.zeros((H, W, D), dtype=np.int16)
    pred_4d = np.zeros((H, W, D, T), dtype=np.uint8)
    # Put a large 4x4 block on slice z=1 (matched) and a tiny 1x1 voxel on z=2 (missed)
    gt_ed[4:8, 4:8, 1] = 3  # 16 voxels
    pred_4d[4:8, 4:8, 1, 0] = 3
    pred_4d[4:8, 4:8, 1, 1] = 3
    gt_ed[4, 4, 2] = 3      # 1 voxel (missed in pred!)
    # Leave z=4 empty in both -> naive 2D slice mean gives (1.0 + 0.0 + 1.0)/3 = 0.6667!
    # True 3D volumetric Dice = 2*16 / (16 + 17) = 32/33 = 0.9697!
    scores = runner._geometry_scores(
        pred_4d, gt_ed, gt_ed, 0, 1, (1.5, 1.5, 10.0), slice_idx=np.array([1, 2, 4])
    )
    assert scores["eval_geom_mode"] == "nonuniform_3d_ckdtree"
    assert abs(scores["lv"]["dice"] - (32.0 / 33.0)) < 1e-6

    # Verify exact physical z-gap sensitivity in compare_nonuniform (10 mm vs 20 mm gap)
    a = np.zeros((10, 10, 2), dtype=bool)
    b = np.zeros((10, 10, 2), dtype=bool)
    a[5, 5, 0] = True
    b[5, 5, 1] = True
    c10 = compare_nonuniform(a, b, (1.0, 1.0), np.array([0.0, 10.0]))
    c20 = compare_nonuniform(a, b, (1.0, 1.0), np.array([0.0, 20.0]))
    assert abs(c10["hd95"] - 10.0) < 1e-6
    assert abs(c20["hd95"] - 20.0) < 1e-6


def test_mnms_loader_geometry_and_ed_es_guards(tmp_path):
    """Item 7: fail-loud NIfTI shape, affine, and ED/ES checks in load_mnms_case."""
    import nibabel as nib
    from inr4d.data.mnms import MnMsCase, load_mnms_case

    aff = np.diag([1.5, 1.5, 10.0, 1.0])
    cine = np.ones((8, 8, 4, 4), dtype=np.float32)
    p_cine = tmp_path / "001_SA_CINE.nii.gz"
    nib.save(nib.Nifti1Image(cine, aff), str(p_cine))

    gt_ed = np.zeros((8, 8, 4), dtype=np.int16)
    gt_es = np.zeros((8, 8, 4), dtype=np.int16)
    gt_ed[2:6, 2:6, 1] = 1  # M&Ms LV=1 (larger)
    gt_es[3:5, 3:5, 1] = 1  # M&Ms LV=1 (smaller)
    p_ed = tmp_path / "001_SA_ED_gt.nii.gz"
    p_es = tmp_path / "001_SA_ES_gt.nii.gz"
    nib.save(nib.Nifti1Image(gt_ed, aff), str(p_ed))
    nib.save(nib.Nifti1Image(gt_es, aff), str(p_es))

    case = MnMsCase(
        case_id="001", dataset="mnms2", vendor="SIEMENS", centre="C",
        pathology="NOR", image_path=str(p_cine), gt_path=None,
        ed_gt_path=str(p_ed), es_gt_path=str(p_es), ed_frame=0, es_frame=2,
    )
    vol, ed_arr, es_arr, ed_i, es_i = load_mnms_case(case, remap_to_acdc=True)
    assert (ed_i, es_i) == (0, 2)
    assert ed_arr.shape == (8, 8, 4)

    # Swapped ED/ES must fail loud
    swapped = MnMsCase(
        case_id="001", dataset="mnms2", vendor="SIEMENS", centre="C",
        pathology="NOR", image_path=str(p_cine), gt_path=None,
        ed_gt_path=str(p_es), es_gt_path=str(p_ed), ed_frame=0, es_frame=2,
    )
    with pytest.raises(ValueError, match="ED LV voxels"):
        load_mnms_case(swapped, remap_to_acdc=True)

    # Mismatched affine must fail loud
    bad_aff = aff.copy()
    bad_aff[0, 3] = 5.0
    p_ed_bad = tmp_path / "001_SA_ED_bad_gt.nii.gz"
    nib.save(nib.Nifti1Image(gt_ed, bad_aff), str(p_ed_bad))
    bad_case = MnMsCase(
        case_id="001", dataset="mnms2", vendor="SIEMENS", centre="C",
        pathology="NOR", image_path=str(p_cine), gt_path=None,
        ed_gt_path=str(p_ed_bad), es_gt_path=str(p_es), ed_frame=0, es_frame=2,
    )
    with pytest.raises(ValueError, match="affine mismatch"):
        load_mnms_case(bad_case, remap_to_acdc=True)


def test_clinical_eval_signed_errors_and_full_1x_by_holdout():
    """Items 3 & 4: signed clinical errors (pred - gt) and predicted values saved."""
    from scripts import run_phase4a_4a3 as runner

    gt_ed = np.zeros((10, 10, 4), dtype=np.int16)
    gt_es = np.zeros((10, 10, 4), dtype=np.int16)
    gt_ed[2:8, 2:8, 1:3] = 3
    gt_es[3:7, 3:7, 1:3] = 3
    gt_ed[1:2, 1:2, 1:3] = 2
    gt_es[1:2, 1:2, 1:3] = 2
    gt_ed[8:9, 2:4, 1:3] = 1
    gt_es[8:9, 2:3, 1:3] = 1
    pred = np.zeros((10, 10, 4, 2), dtype=np.uint8)
    pred[..., 0] = gt_ed
    pred[..., 1] = gt_es
    # Slightly shrink predicted ED LV so signed error is strictly negative
    pred[2, 2, 1, 0] = 0
    ctx = runner._make_clinical_ctx(
        None, "cpu", (1.5, 1.5, 10.0), {}, gt_ed, gt_es, 0, 1
    )
    ev = runner._clinical_eval_from_pred(pred, ctx, np.array([1, 2]))
    assert ev["lv_edv_err_ml"] < 0.0
    assert abs(ev["lv_edv_err_ml"] - (ev["lv_edv_ml"] - ev["gt_lv_edv"])) < 1e-9
    assert abs(abs(ev["lv_ef_err_oracle_pp"]) - ev["abs_lv_ef_err_oracle_pp"]) < 1e-9
    assert "lv_ef_auto_pct" in ev and "myo_mass_ed_err_g" in ev


def test_metamorphosis_midpoint_symmetry_and_smooth_phase_grad():
    """Items 5 & 6: exact midpoint symmetry theorem + branch-cut-free phase grad check."""
    import torch
    from inr4d.recon.metamorphosis4d import (
        GAUGE_NOISE_FLOOR,
        GAUGE_SIGMA_MM,
        gaussian_smooth_2d_mm,
        warp_2dt_mm,
        _synthesize_pair_at_alpha,
    )

    # Item 6: alpha=0.5 identity: use_source_blend=True == False exactly
    torch.manual_seed(0)
    H = W = 12
    x0 = torch.rand((H, W, 3), dtype=torch.float32)
    x1 = torch.rand((H, W, 3), dtype=torch.float32)
    res = {
        "v_mm": torch.randn((2, H, W), dtype=torch.float32) * 0.2,
        "spacing_xy": (1.5, 1.5),
        "mode": "metamorphosis",
        "lam_q": 1.0,
        "mu_q": 2.0,
    }
    p_ga = _synthesize_pair_at_alpha(res, x0, x1, 0.5, use_source_blend=True)
    p_lin = _synthesize_pair_at_alpha(res, x0, x1, 0.5, use_source_blend=False)
    assert float((p_ga - p_lin).abs().max().item()) == 0.0

    # Item 5: smooth branch-cut-free phasor gradient matches central FD at non-integer w
    sp = (1.5, 1.5)
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, dtype=torch.float64),
        torch.linspace(-1, 1, W, dtype=torch.float64),
        indexing="ij",
    )
    m0 = torch.exp(-(yy ** 2 + xx ** 2) / 0.3)
    m1 = torch.exp(-((yy - 0.1) ** 2 + (xx + 0.1) ** 2) / 0.3)
    y0d = (m0[..., None] * torch.ones(3, dtype=torch.float64)).to(torch.complex128)
    y1d = ((m1[..., None] * torch.ones(3, dtype=torch.float64)) * torch.exp(1j * (0.6 + 2.0 * (xx - yy))[..., None])).to(torch.complex128)

    def _loss(w_t):
        v = gaussian_smooth_2d_mm(w_t, 3.0, sp)
        w0 = warp_2dt_mm(y0d, -0.5 * v, sp)
        w1 = warp_2dt_mm(y1d, 0.5 * v, sp)
        g = (w0 * w1.conj()).mean(dim=-1)
        sr = gaussian_smooth_2d_mm(g.real, GAUGE_SIGMA_MM, sp)
        si = gaussian_smooth_2d_mm(g.imag, GAUGE_SIGMA_MM, sp)
        mag = torch.sqrt(sr ** 2 + si ** 2 + 1e-24)
        scale = GAUGE_NOISE_FLOOR + 1e-8 * (mag.mean() + 1.0)
        denom = torch.sqrt(sr ** 2 + si ** 2 + scale ** 2)
        inner = (w1 * w0.conj()).mean(dim=-1)
        return 0.5 * ((w0.abs() ** 2 + w1.abs() ** 2).mean() - 2.0 * ((sr / denom) * inner.real - (si / denom) * inner.imag).mean())

    w_base = torch.full((2, H, W), 0.13, dtype=torch.float64)
    u = torch.randn((2, H, W), dtype=torch.float64)
    u = u / u.norm()
    eps = 1e-5
    fd = (_loss(w_base + eps * u) - _loss(w_base - eps * u)).item() / (2 * eps)
    wg = w_base.clone().requires_grad_(True)
    _loss(wg).backward()
    dd = (wg.grad * u).sum().item()
    assert abs(dd - fd) / max(abs(fd), 1e-12) < 1e-5

