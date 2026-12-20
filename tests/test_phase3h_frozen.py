"""Offline controls for reference identity and Phase 3H endpoint eligibility."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import audit_phase3h_frozen as audit
from scripts import phase3h_report as report
from scripts import run_phase3h as run


def _ref(labels, spacing=(2., 2.)):
    probs = np.eye(4, dtype=np.float32)[labels].transpose(3, 0, 1, 2)
    return run._extract_gt_reference(labels, probs, spacing)


def _labels():
    labels = np.zeros((12, 12, 3), np.uint8)
    labels[1:6, 3:9] = 3
    labels[3:6, 3:9, 1] = 0
    labels[4:6, 3:9, 2] = 0
    return labels


def test_area_or_frame_parity_does_not_prove_segmentation_identity():
    labels = _labels()
    ref = _ref(labels)
    shifted = _ref(np.roll(labels, 1, axis=1))
    saved = dict(psnr_roi=20., mean_dice_edes=.7, lv_hd95_mm=3., anat_heart_psnr_db=17.,
                 lv_fac_auto_pct=52., lv_fac_oracle_pct=55.,
                 abs_lv_fac_err_auto_pp=99., abs_lv_fac_err_oracle_pp=99.)
    unchanged = saved.copy()
    for other in (shifted, _ref(labels, (1., 4.)), {k: v for k, v in ref.items()
                                                    if k != "mask_grid_sha256"}):
        new, flag = report.archived_prompt(saved, other, ref)
        assert flag["curves_match"] and flag["edes_areas_match"] and not flag["masks_verified"]
        assert new["mean_dice_edes"] is new["lv_hd95_mm"] is new["anat_heart_psnr_db"] is None
        assert new["abs_lv_fac_err_auto_pp"] == pytest.approx(8.)
        assert new["abs_lv_fac_err_oracle_pp"] == pytest.approx(5.)
        assert new["psnr_roi"] == 20.
    same, flag = report.archived_prompt(saved, ref, _ref(labels.astype(int)))
    assert flag["masks_verified"] and same["mean_dice_edes"] == .7
    reordered = _ref(labels[..., [1, 2, 0]])
    new, flag = report.archived_prompt(saved, ref, reordered)
    assert not flag["frames_match"]
    assert new["abs_lv_fac_err_oracle_pp"] is None
    assert new["abs_lv_fac_err_auto_pp"] == pytest.approx(8.)
    assert saved == unchanged


def test_residual_is_measured_only_even_if_unobserved_is_nan():
    x = np.ones((3, 4, 2), np.complex64)
    mask = np.ones_like(x, dtype=bool)
    mask[0] = False
    s = np.ones((2, 3, 4), np.complex64)
    y = np.ones((2, 3, 4, 2), np.complex64)

    def residual(data):
        return run._compute_dc_residual(x, data, mask, s, torch.device("cpu"))

    assert residual(np.where(mask, y, np.nan)) == residual(np.where(mask, y, 0))
    with pytest.raises(ValueError, match="nonzero"):
        residual(np.zeros_like(y))


def test_frozen_phase3h_directory_is_protected():
    args = SimpleNamespace(device="cpu", out_dir=audit.ROOT / "locked")
    with pytest.raises(ValueError, match="outside the locked"):
        run.run(args)


def test_full_archive_reconciliation_without_inference():
    result = audit.audit()
    assert result["verified_locked_tasks"] == 72
    assert result["distinct_data_digests"] == 36
    assert result["max_abs_fista_vs_3g"] == {"psnr_roi": 0., "valK": 0.}
    assert result["separate_replay_tasks"] == 3
    assert result["replay_tasks_outside_dev_and_check"] == 1
    for acc, r in result["unseen_by_3h"].items():
        assert r["n"] == r["phase3g_matching_curves"] == 32
        assert r["phase3d_reference"] == dict(frames_match=31, edes_areas_match=26,
                                             curves_match=11, masks_verified=0)
        vs_pm = r["common_reference"]["harmonic-prompt"]
        assert vs_pm["mean_dice_edes"]["n"] == vs_pm["lv_myo_hd95_mm"]["n"] == 0
        assert vs_pm["abs_lv_fac_err_auto_pp"]["n"] == 32
        assert vs_pm["abs_lv_fac_err_oracle_pp"]["n"] == 31
        assert vs_pm["abs_lv_fac_err_auto_pp"]["delta"] == pytest.approx(
            1.2595121095974853 if acc == "R8x" else -.6157159911375003)
        assert r["common_reference"]["harmonic-fista"]["sense_psnr_roi"]["wins"] == 32
