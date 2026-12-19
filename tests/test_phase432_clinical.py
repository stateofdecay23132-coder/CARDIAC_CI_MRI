"""No network, real patients, trained networks or CUDA required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts import run_phase4a_4a3 as runner

from inr4d.clinical.cine_qc import profile_qc, slice_counts
from inr4d.models import nnunet2d


def labels():
    lab = np.zeros((8, 8, 5, 3), dtype=np.uint8)
    lab[1:3, 1:3] = 1
    lab[1:3, 4:6] = 2
    lab[4:6, 4:6] = 3
    lab[1, 1, :, -1] = 0
    lab[4, 4, :, -1] = 0
    return lab


def test_full_cycle_flags_never_repair_labels_or_use_expert_times():
    lab = labels()
    spacing = (1, 2, 10)
    q = profile_qc(slice_counts(lab), spacing, [1, 3])
    assert not q["review"] and not q["has_internal_gap"]
    lab[1:3, 1:3, :, 1] = 0  # RV disappears outside the two expert frames
    lab[4:6, 4:6, 1, 0] = 0
    lab[4:6, 4:6, 3, 0] = 0
    frozen = lab.copy()
    q = profile_qc(slice_counts(lab), spacing, [1, 3])
    assert q["review"] and q["rv"]["empty_frames"] == [1]
    assert q["lv"]["gap_zt"] == [[1, 0], [3, 0]]
    assert q["lv"]["max_hidden_excess_ml"] == pytest.approx(0.16)
    ctx = runner._make_clinical_ctx(None, "cpu", spacing, {}, lab[..., 0], lab[..., 2], 0, 2)
    out = runner._clinical_eval_from_pred(lab, ctx, np.array([1, 3]))
    assert out["prediction_qc"] == q and out["missing_seg_count"] == 0
    np.testing.assert_array_equal(lab, frozen)


def test_two_consecutive_hidden_sections_share_the_same_anchors():
    cnt = slice_counts(labels())
    cnt[1:3, 0, 2] = [0, 12]
    q = profile_qc(cnt, (1.0, 1.0, 10.0), [1, 2])
    assert q["lv"]["max_hidden_excess_ml"] == pytest.approx(0.12)
    # RV can expand at LV systole even when no class mask has disappeared.
    cnt[1:3, 0, 2] = 4
    cnt[:, 2, 0] = 8
    assert profile_qc(cnt, (1, 1, 1))["rv_nonpositive_sv_at_lv_frames"]


@pytest.mark.parametrize("indices", [[1, 1], [0, 1], [4], [-1], [1.2], [3, 2]])
def test_invalid_hidden_indices(indices):
    with pytest.raises(ValueError):
        profile_qc(slice_counts(labels()), (1, 1, 1), indices)


def test_same_observed_pixels_get_same_network_input(monkeypatch):
    # Inspect real pre-processing, stub the forward pass completely.
    inputs = []

    def fake(predictor, batch, **kwargs):
        inputs.append(batch.cpu().numpy().copy())
        return torch.ones((len(batch), 4, *batch.shape[-2:]), device=batch.device) * 0.25

    monkeypatch.setattr(nnunet2d, "_forward_with_tta", fake)
    x = np.arange(16 * 16 * 3 * 3, dtype=np.float32).reshape(16, 16, 3, 3)
    anchor = x[:, :, ::2, ::2]
    opt = runner._segmentation_context({"seg_normalization": "observed"}, anchor)
    stats = opt["normalization_stats"]
    assert stats == pytest.approx((anchor.mean(), anchor.std()))
    assert "normalization_stats" not in runner._segmentation_context(
        {"seg_normalization": "volume"}, anchor
    )

    def capture(x, stats):
        inputs.clear()
        nnunet2d.predict_volume_4d_nnunet(None, x, device="cpu", normalization_stats=stats)
        return np.concatenate(inputs)[[0, 2, 6, 8]]

    other = x.copy()
    other[:, :, 1, :] += 1e6
    other[:, :, :, 1] += 1e5
    np.testing.assert_array_equal(capture(x, stats), capture(other, stats))
    assert not np.array_equal(capture(x, None), capture(other, None))
    with pytest.raises(ValueError):
        capture(x, (0, float("nan")))


def test_full_cycle_profiles_and_provenance(tmp_path, monkeypatch):
    case = SimpleNamespace(
        case_id="tiny", dataset="mnms1", vendor="A", centre="5", pathology="test"
    )
    y = labels()
    cine = np.random.default_rng(42).random((8, 8, 5, 3), dtype=np.float32)
    raw = SimpleNamespace(data=cine, spacing=(1.0, 2.0, 8.0), affine=np.eye(4))
    monkeypatch.setattr(runner, "find_mnms_cases", lambda *a, **k: [case])
    monkeypatch.setattr(runner, "load_mnms_case", lambda *a, **k: (raw, y[..., 0], y[..., 2], 0, 2))
    monkeypatch.setattr(runner, "ensure_nnunet_acdc_2d_checkpoint", lambda **k: __file__)
    monkeypatch.setattr(runner, "load_nnunet_acdc_2d", lambda **k: object())
    stats = []

    def segment(*a, **kw):
        stats.append(kw.get("normalization_stats"))
        return {"pred": y.swapaxes(0, 1)}

    monkeypatch.setattr(runner, "predict_volume_4d_nnunet", segment)
    monkeypatch.setattr(runner, "_method_specs", lambda *a: (("linear_z", "linear_z", False),))
    args = SimpleNamespace(
        dataset="mnms",
        acdc_dir=tmp_path,
        mnms_root=tmp_path,
        out_dir=tmp_path,
        clinical=True,
        device="cpu",
        modes="magnitude",
        phase_grid="physical",
        holdouts="spatial_only",
        save_masks=True,
        resume=True,
        steps="1,1",
        seg_normalization="observed",
    )
    out = runner.run(args)
    assert stats[0] is None and stats[1] is not None
    row = out["records"][0]["methods"]["linear_z"]
    with np.load(tmp_path / "profiles/mnms1_tiny.npz", allow_pickle=False) as a:
        assert a["classes"].tolist() == ["rv", "myo", "lv"]
        np.testing.assert_array_equal(a["linear_z"], slice_counts(y))
        np.testing.assert_array_equal(a["control"], slice_counts(y))
        assert row["prediction_qc"] == profile_qc(a["linear_z"], a["spacing_yxz"], a["z_hidden"])
    assert runner.run(args)["complete"] and len(stats) == 2
    assert out["provenance"]["cell_policy"] == "repair"
    args.cell_policy = "audit"
    with pytest.raises(ValueError, match="cell_policy"):
        runner.run(args)
    args.cell_policy = "repair"
    args.seg_normalization = "volume"
    with pytest.raises(ValueError, match="seg_normalization"):
        runner.run(args)
    args.seg_normalization = "observed"
    args.phase_grid = "index"
    with pytest.raises(ValueError, match="phase_grid"):
        runner.run(args)


def test_json_null_missing_hd_and_matched_denominators(tmp_path):
    import json

    rows = []
    for i, (a, b) in enumerate([(np.nan, 3.0), (2.0, None), (4.0, 9.0)]):
        metrics = {}
        for name, val in [("linear_z_mag", a), ("metamorphosis_magnitude", b)]:
            metrics[name] = {
                "hidden_mean_hd95_mm": val,
                "mean_hd95_mm": np.nan,
                "mean_dice_3d": 0.8,
                "abs_rv_ef_err_auto_pp": 10.0 if name == "linear_z_mag" else 9.0,
                "prediction_qc": {"review": i == 1, "has_internal_gap": i != 1},
            }
        rows.append(
            {
                "patient": str(i),
                "mode": "multicoil_R8x",
                "holdout": "joint_spatiotemporal",
                "methods": metrics,
            }
        )
    dest = tmp_path / "checkpoint.json"
    runner._atomic_write_json(dest, {"records": rows})
    assert "NaN" not in dest.read_text()
    for records in [rows, json.loads(dest.read_text())["records"]]:
        summary = runner._summarise(records)
        table = summary["multicoil_R8x"]["joint_spatiotemporal"]
        assert table["linear_z_mag"]["hidden_mean_hd95_mm"] == 3.0
        assert table["linear_z_mag"]["mean_hd95_mm"] is None
        assert table["linear_z_mag"]["n_valid"]["hidden_mean_hd95_mm"] == 2
        assert table["linear_z_mag"]["qc_counts"] == {"review": 1, "has_internal_gap": 2}
        pairs = summary["paired_comparisons"]["multicoil_R8x"]["joint_spatiotemporal"]
        key = "metamorphosis_magnitude - linear_z_mag"
        paired = pairs["hidden_mean_hd95_mm"][key]
        assert (paired["n_valid"], paired["n_missing"], paired["mean_delta"]) == (1, 2, 5.0)
        assert pairs["abs_rv_ef_err_auto_pp"][key]["wins"] == 3
        md = runner._markdown(
            {
                "summary": summary,
                "modes": ["multicoil_R8x"],
                "holdouts": ["joint_spatiotemporal"],
                "clinical": True,
            }
        )
        assert "3.0000 [2/3]" in md and "NA [0/3]" in md
