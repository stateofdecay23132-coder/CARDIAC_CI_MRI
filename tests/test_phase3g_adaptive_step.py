"""Fast deterministic CPU tests for Phase 3G isolated-k-space adaptive-step FISTA."""

from __future__ import annotations

import numpy as np

from inr4d.recon import vamp
from inr4d.recon.multicoil import make_vista_kt_mask


def _synthetic_2coil(shape=(2, 24, 24, 6), seed=0):
    rng = np.random.default_rng(seed)
    k_raw = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    k_raw[:, shape[1] // 2, shape[2] // 2, :] += 20.0
    return k_raw


def _smaps_2coil(shape=(2, 24, 24), seed=1):
    rng = np.random.default_rng(seed)
    s = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    s /= np.sqrt(np.sum(np.abs(s) ** 2, axis=0, keepdims=True))
    return s.astype(np.complex64)


def test_llr_gd_fista_step_recon_shapes_and_finiteness():
    C, H, W, T = 2, 24, 24, 6
    k_raw = _synthetic_2coil((C, H, W, T), seed=0)
    mask, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
    k_under = np.where(mask[None], k_raw, 0.0).astype(np.complex64)
    smaps = _smaps_2coil((C, H, W), seed=1)
    for step_size in (0.35, 0.95):
        res = vamp.llr_gd_fista_step_recon(
            k_under,
            mask,
            smaps,
            noise_var=1.0,
            step_size=step_size,
            patch_size=12,
            max_iter=2,
            device="cpu",
            seed=0,
        )
        x = res["reconstructed"]
        assert x.shape == (H, W, T)
        assert x.dtype == np.complex64
        assert np.all(np.isfinite(x))
        assert res["step_size"] == float(step_size)
        assert res["max_iter"] == 2


def test_select_step_isolated_kspace_zero_leakage(monkeypatch):
    C, H, W, T = 2, 24, 24, 6
    k_raw = _synthetic_2coil((C, H, W, T), seed=3)
    mask = np.zeros((H, W, T), dtype=bool)
    mask[10:14, :, :] = True
    for ky in (0, 3, 20, 23):
        mask[ky, :, :] = True
    smaps = _smaps_2coil((C, H, W), seed=4)

    original = vamp.llr_gd_fista_step_recon
    logs = []

    def capturing_step_recon(k, m, s, **kwargs):
        logs.append(
            (
                np.asarray(k, dtype=np.complex64).copy(),
                np.asarray(m, dtype=bool).copy(),
                np.asarray(s, dtype=np.complex64).copy(),
                float(kwargs.get("noise_var", 0.0)),
            )
        )
        return original(k, m, s, **kwargs)

    monkeypatch.setattr(vamp, "llr_gd_fista_step_recon", capturing_step_recon)
    opts = dict(
        steps=(0.35, 0.95),
        val_frac=0.10,
        acs_half_width=6,
        rel_tol=0.001,
        patch_size=6,
        max_iter=1,
        use_g_map=False,
        device="cpu",
        seed=0,
    )
    res_base = vamp.select_step_isolated_kspace(k_raw, None, mask, **opts)
    base_logs = list(logs)
    assert len(base_logs) == 2
    train_mask = base_logs[0][1]
    val_mask = mask & (~train_mask)
    assert bool(np.any(val_mask))

    logs.clear()
    k_val_changed = k_raw.copy()
    k_val_changed[:, val_mask] += 100.0 - 25.0j
    vamp.select_step_isolated_kspace(k_val_changed, None, mask, **opts)
    val_logs = list(logs)
    assert len(val_logs) == len(base_logs)
    for (k0, m0, s0, v0), (k1, m1, s1, v1) in zip(base_logs, val_logs):
        np.testing.assert_array_equal(k0, k1)
        np.testing.assert_array_equal(m0, m1)
        np.testing.assert_array_equal(s0, s1)
        assert v0 == v1

    logs.clear()
    k_unacq_changed = k_raw.copy()
    k_unacq_changed[:, ~mask] += -70.0 + 40.0j
    res_unacq = vamp.select_step_isolated_kspace(k_unacq_changed, None, mask, **opts)
    unacq_logs = list(logs)
    for (k0, m0, s0, v0), (k2, m2, s2, v2) in zip(base_logs, unacq_logs):
        np.testing.assert_array_equal(k0, k2)
        np.testing.assert_array_equal(m0, m2)
        np.testing.assert_array_equal(s0, s2)
        assert v0 == v2
    assert res_base["selected_step"] == res_unacq["selected_step"]
    assert res_base["val_k_res"] == res_unacq["val_k_res"]


def test_tie_breaker_prefers_larger_step_within_0p1_pct():
    val_k_res = {0.35: 0.30000, 0.50: 0.30025, 0.70: 0.30029, 0.95: 0.30500}
    assert vamp._select_best_step_tiebreak(val_k_res, 0.001) == 0.70


def test_adaptive_step_full_pipeline_runs_on_100pct_mask():
    C, H, W, T = 2, 24, 24, 6
    k_raw = _synthetic_2coil((C, H, W, T), seed=5)
    mask, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
    res = vamp.llr_gd_fista_adaptive_step_recon(
        k_raw,
        None,
        mask,
        steps=(0.35, 0.50, 0.70, 0.95),
        rel_tol=0.001,
        patch_size=12,
        max_iter=2,
        use_g_map=True,
        device="cpu",
        seed=0,
    )
    assert res["selected_step"] in (0.35, 0.50, 0.70, 0.95)
    assert res["reconstructed"].shape == (H, W, T)
    assert res["reconstructed"].dtype == np.complex64
    assert np.all(np.isfinite(res["reconstructed"]))
    assert res["seconds"] >= res["selection_seconds"]
    assert res["seconds"] == res["selection_seconds"] + res["recon_seconds"]
