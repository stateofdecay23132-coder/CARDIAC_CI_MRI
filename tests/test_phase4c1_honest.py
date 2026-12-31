"""AI-assisted: strict anti-bias unit tests for Phase 4C.1 (GT identity, SDF symmetry, cell-Jacobian)."""

from __future__ import annotations

import numpy as np
import torch

from inr4d.recon import spline_diffeo4d as sd
from inr4d.recon.metamorphosis4d import jacobian_det_mm
from scripts import run_phase4c1_honest_volumetry as p4c1


def test_clean_phantom_gt_identity_has_zero_threshold_bias():
    vol, lv_gt, spacing = p4c1.build_clean_beating_ellipsoid_phantom()
    for t_idx in (0, 8):
        pred = vol[:, :, :, t_idx] > 0.675
        edv_err = abs(p4c1._vol_ml(pred, spacing) - p4c1._vol_ml(lv_gt[:, :, :, t_idx], spacing))
        dice = p4c1._dice_3d(pred, lv_gt[:, :, :, t_idx])
        assert edv_err < 0.05
        assert dice > 0.999


def test_bilinear_cell_jacobian_catches_folded_cell_missed_by_central_diff():
    """Construct a displacement field whose central-diff Jacobian at one corner is > 0
    while an adjacent 1x1 bilinear cell is inverted (min_cell_det_j < 0)."""
    H, W = 5, 5
    disp = torch.zeros((2, H, W), dtype=torch.float32)
    # Push pixel (2, 2) past pixel (2, 3) by +1.5 mm when spacing = 1.0 mm -> cell (2,2)-(2,3) folds!
    disp[1, 2, 2] = 1.5
    cmin, cfold = sd.bilinear_cell_jacobian_mm(disp, (1.0, 1.0))
    assert cmin < 0.0
    assert cfold > 0.0

    # Identity warp must have exact 1.0 cell Jacobian and 0 folding
    cmin_id, cfold_id = sd.bilinear_cell_jacobian_mm(torch.zeros_like(disp), (1.5, 1.5))
    assert abs(cmin_id - 1.0) < 1e-6
    assert cfold_id == 0.0


def test_sdf_interpolation_is_class_permutation_invariant_and_unbiased_at_midpoint():
    """Eliminates Audit #6 argmax tie-breaking bias at alpha=0.5."""
    H, W = 64, 64
    sp = (1.0, 1.0)
    yy, xx = np.meshgrid(np.arange(H) - H / 2.0, np.arange(W) - W / 2.0, indexing="ij")
    rr = np.sqrt(yy ** 2 + xx ** 2)

    # Slice 0: LV radius 20mm (class 3); Slice 1: LV radius 12mm (class 3)
    m0 = np.where(rr <= 20.0, 3, 0).astype(np.int32)
    m1 = np.where(rr <= 12.0, 3, 0).astype(np.int32)
    obs = np.stack([m0, m1], axis=2)
    z_obs = np.array([0.0, 20.0])
    z_q = np.array([0.0, 10.0, 20.0])

    sdf_obs = sd.masks_to_sdf_2d_stack(obs, sp, n_classes=4)
    # Exact identity on observed slices
    np.testing.assert_array_equal(sd.sdf_to_masks_3d(sdf_obs), obs)

    sdf_lin = sd.interpolate_sdf_masks_baseline(sdf_obs, z_obs, z_q, mode="linear")
    pred_mid = sd.sdf_to_masks_3d(sdf_lin)[:, :, 1]

    # Exact midpoint radius must be 16.0 mm (area pi*16^2 ≈ 804 px), NOT intersection pi*12^2 ≈ 452 px!
    true_mid = (rr <= 16.0)
    dice_mid = p4c1._dice_3d(pred_mid == 3, true_mid)
    assert dice_mid > 0.98

    # Exact invariance under class label permutation (swap 0 <-> 3)
    perm_map = np.array([3, 1, 2, 0], dtype=np.int32)
    obs_perm = perm_map[obs]
    sdf_perm = sd.masks_to_sdf_2d_stack(obs_perm, sp, n_classes=4)
    pred_perm_mid = sd.sdf_to_masks_3d(
        sd.interpolate_sdf_masks_baseline(sdf_perm, z_obs, z_q, mode="linear")
    )[:, :, 1]
    np.testing.assert_array_equal(pred_perm_mid == 0, pred_mid == 3)


def test_natural_cubic_spline_exact_linear_system_and_audit2_counterexample():
    """Verify exact C^2 natural spline tridiagonal system to 1e-12 AND Audit #2 f(z)=z^2 counterexample."""
    z = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    f = z ** 2  # [0, 1, 4]
    v = torch.tensor(np.diff(f), dtype=torch.float64)[:, None]  # [2, 1]
    m = sd.solve_natural_cubic_tangents(v, z)  # [3, 1]

    # Exact natural spline tangents for [0, 1, 4] on [0, 1, 2]:
    # 2 m0 + m1 = 3, m0 + 4 m1 + m2 = 12, m1 + 2 m2 = 9 -> m = [0.5, 2.0, 3.5]
    np.testing.assert_allclose(m.squeeze(-1).numpy(), [0.5, 2.0, 3.5], atol=1e-12)
    d0, _ = sd.cubic_hermite_displacements(v[0], m[0], m[1], 1.0, alpha=0.5, use_cubic_z=True)
    # Audit #2 exact counterexample: S(0.5) = 0.3125 vs f(0.5) = 0.25 (error 0.0625, NOT zero!)
    assert abs(float(d0.item()) - 0.3125) < 1e-12


def test_zero_leakage_spatial_only_ignores_corrupted_hidden_slices():
    rng = np.random.default_rng(29)
    vol = rng.uniform(0.0, 1.0, size=(16, 16, 5, 4)).astype(np.float32)
    z_obs = [0, 2, 4]
    vol_b = vol.copy()
    vol_b[:, :, [1, 3], :] = np.nan

    p_a, _, _ = p4c1.run_6_methods_spatial_only(vol, (1.5, 1.5, 10.0), z_obs, svf_steps=(4, 4))
    p_b, _, _ = p4c1.run_6_methods_spatial_only(vol_b, (1.5, 1.5, 10.0), z_obs, svf_steps=(4, 4))
    for m in p4c1.METHODS_4C1:
        np.testing.assert_array_equal(p_a[m], p_b[m])


def test_phase4c1_saved_report_matches_json_offline():
    from docs.research import check_phase4c1

    check_phase4c1.audit()
