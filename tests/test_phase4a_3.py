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
