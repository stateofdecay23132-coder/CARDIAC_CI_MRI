"""Undefined surface distances and paired denominators on tiny label grids."""
import math

import numpy as np
import pytest

from scripts import run_phase4a_4a3 as phase


def _example():
    ed = np.zeros((4, 4, 3), np.uint8)
    ed[0:2, :, 1] = 1
    ed[2:, :, :] = 3
    es = ed.copy()
    es[es == 1] = 0
    return np.stack((ed, ed), axis=-1), ed, es


def test_false_positive_in_one_frame_cannot_produce_perfect_surface_distance():
    pred, ed, es = _example()
    scores = phase._geometry_scores(pred, ed, es, 0, 1, (1., 1., 5.))
    assert scores["rv"]["dice"] == .5
    assert math.isnan(scores["rv"]["hd95"])
    assert not scores["hd95_all_detected"]
    assert (scores["missing_seg_count"], scores["extra_seg_count"]) == (0, 1)
    ctx = phase._make_clinical_ctx(None, "cpu", (1., 1., 5.), {}, ed, es, 0, 1)
    metrics = phase._clinical_eval_from_pred(pred, ctx, np.array([1]))
    assert metrics["hidden_extra_seg_count"] == 1
    assert math.isnan(metrics["mean_hd95_mm"]) and math.isnan(metrics["hidden_mean_hd95_mm"])
    # Both masks absent for a class in both frames is a different case.
    pred[..., 1] = es
    scores = phase._geometry_scores(pred, ed, es, 0, 1, (1., 1., 5.))
    assert scores["hd95_all_detected"] and scores["rv"]["hd95"] == 0.
    assert math.isnan(scores["myo"]["hd95"]) and scores["myo"]["dice"] == 1.


def test_extra_class_with_no_reference_in_either_frame_and_all_empty_slice():
    pred, ed, es = _example()
    pred[..., 1] = es
    pred[0, 0, 1, 0] = 2
    ctx = phase._make_clinical_ctx(None, "cpu", (1., 1., 5.), {}, ed, es, 0, 1)
    metrics = phase._clinical_eval_from_pred(pred, ctx, np.array([1]))
    assert math.isnan(metrics["hidden_mean_hd95_mm"])
    assert metrics["hidden_extra_seg_count"] == 1
    result = phase._geometry_scores(pred * 0, ed * 0, es * 0, 0, 1, (1., 1., 5.))
    assert math.isnan(result["missing_seg_frac"]) and not result["hd95_all_detected"]


@pytest.mark.parametrize('sl', [[-1], [3], [0.5], [1, 1], [2, 1]])
def test_geometry_rejects_silent_slice_reassignment(sl):
    pred, ed, es = _example()
    with pytest.raises(ValueError):
        phase._geometry_scores(pred, ed, es, 0, 1, (1., 1., 5.), sl)


def test_geometry_rejects_broadcasting_and_wrong_frames():
    pred, ed, es = _example()
    with pytest.raises(ValueError):
        phase._geometry_scores(pred, ed, es[:1], 0, 1, (1., 1., 5.))
    with pytest.raises(ValueError):
        phase._geometry_scores(pred, ed, es, 0, 0, (1., 1., 5.))
    with pytest.raises(ValueError):
        phase._geometry_scores(pred, ed, es, 0, 1, (1., 1., 0.))
