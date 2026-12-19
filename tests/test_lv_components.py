import numpy as np
import pytest
from scripts import run_phase4a_4a3 as runner

from inr4d.clinical.cine_qc import lv_error_components


def test_signed_identity_and_symmetry():
    rng = np.random.default_rng(1)
    for _ in range(100):
        p, g = rng.integers(1, 500, (2, 8, 2))
        ed, es = g.sum(axis=0)
        a = lv_error_components(p, g, [1, 3, 5], 0.012, 58)
        b = lv_error_components(g, p, [1, 3, 5], 0.012, 58)
        assert sum(v for k, v in a.items() if k.endswith("_pp")) == pytest.approx(
            58 - 100 * (1 - es / ed)
        )
        for k in a.keys() - {"frame_selection_pp"}:
            assert a[k] == pytest.approx(-b[k])
        assert a["hidden_ed_ml"] == pytest.approx((p - g)[[1, 3, 5], 0].sum() * 0.012)


def test_missing_and_invalid():
    g = np.ones((2, 2))
    a = lv_error_components(g * 0, g, [], 1, None)
    assert a["observed_es_ml"] == -2 and a["hidden_ed_ml"] is None
    assert all(v is None for k, v in a.items() if k.endswith("_pp"))
    for bad in [[1, 1], [-1], [2], [0.5]]:
        with pytest.raises(ValueError):
            lv_error_components(g, g, bad, 1, 10)


def test_nested_resume():
    def summary(missing):
        records = [
            {
                "patient": str(i),
                "mode": "m",
                "holdout": "h",
                "methods": {"a": {"quad_zobs_thid": {"psnr_roi": v, "ssim_roi": missing}}},
            }
            for i, v in enumerate([missing, 24])
        ]
        return runner._summarise(records)["m"]["h"]["a"]

    m = summary(None)
    assert summary(float("nan")) == m
    assert m["quad_zobs_thid"] == {"psnr_roi": 24, "ssim_roi": None}
    assert m["n_valid"]["quad_zobs_thid.psnr_roi"] == 1


def test_clinical_report_identity():
    p = np.zeros((6, 6, 3, 3), dtype=np.uint8)
    p[:4, :4, :, 0] = 3
    p[:3, :3, :, 1] = 3
    p[:2, :2, :, 2] = 3
    gt_ed, gt_es = p[..., 0].copy(), p[..., 1].copy()
    gt_ed[4, :, 1] = 3
    gt_es[2, :, 0] = 0
    ctx = runner._make_clinical_ctx(None, "cpu", (1, 1, 10), {}, gt_ed, gt_es, 0, 1)
    a = runner._clinical_eval_from_pred(p, ctx, np.array([1]))
    parts = a["lv_error_components"]
    assert parts["hidden_ed_ml"] == pytest.approx(-0.06)
    assert parts["observed_es_ml"] == pytest.approx(0.03)
    assert parts["frame_selection_pp"] > 0
    assert sum(v for k, v in parts.items() if k.endswith("_pp")) == pytest.approx(
        a["signed_lv_ef_err_auto_pp"]
    )
