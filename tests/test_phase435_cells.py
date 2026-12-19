"""Discrete cell orientation, actual interpolation times and reporting."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scripts import run_phase4a_4a3 as runner

from inr4d.recon import cell_geometry as cells
from inr4d.recon import metamorphosis4d as m4


def step_field(dtype=torch.float32):
    v = torch.zeros(2, 8, 8, dtype=dtype)
    v[1, :, 4:] = -1.75
    return v


def euler(v, alpha, sp):
    return v * alpha


@pytest.mark.parametrize("size", [2, 4, 11])
def test_extrema_vs_independent_triangles(size):
    rng = np.random.default_rng(435)
    sy, sx = 2.5, 0.8
    dp = rng.normal(size=(2, size, size + 2))
    p = (np.indices(dp.shape[1:]) * np.array([sy, sx])[:, None, None] + dp).transpose(1, 2, 0)
    expected = []
    for i in range(size - 1):
        row = []
        for j in range(size + 1):
            pts = np.stack([p[i, j], p[i + 1, j], p[i + 1, j + 1], p[i, j + 1]])
            areas = [
                np.linalg.det(np.stack([pts[(k + 1) % 4] - pts[k], pts[(k - 1) % 4] - pts[k]]))
                for k in range(4)
            ]
            row.append(min(areas) / (sy * sx))
        expected.append(row)
    got = cells.min_cell_jacobian(torch.tensor(dp), (sx, sy))
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-13)


def test_midpoint_and_central_differences_can_both_miss_inversions():
    v = step_field()
    sp = (1.0, 1.6)
    assert cells.min_cell_jacobian(0.5 * v, sp).min() > 0
    assert m4.jacobian_det_mm(2 * v / 3, sp).min() > 0
    raw, report = cells.checked_pullbacks(v, 1 / 3, sp, euler, policy="audit")
    assert report["before"] == report["after"]
    assert report["before"]["nonpositive"] == 7
    assert report["before"]["min_det"] == pytest.approx(-1 / 6, abs=1e-6)
    fixed, report = cells.checked_pullbacks(v, 1 / 3, sp, euler)
    assert report["before"]["nonpositive"] == 7
    assert report["after"]["min_det"] > cells.CELL_FLOOR
    assert report["velocity_scale"] == 1
    assert 0 < report["changed_nodes"] < 64
    assert torch.equal(raw[0], fixed[0])
    assert torch.equal(raw[1][:, :, :2], fixed[1][:, :, :2])
    assert torch.equal(raw[1][:, :, -2:], fixed[1][:, :, -2:])
    flipped, _ = cells.checked_pullbacks(-v, 2 / 3, sp, euler)
    for a, b in zip(fixed, flipped[::-1]):
        torch.testing.assert_close(a, b)


def test_hinge_gradient_and_translation_invariance():
    rng = np.random.default_rng(5)
    pts = rng.normal(size=(5, 2))
    triangles = np.array([[0, 2, 3], [2, 0, 1], [2, 3, 4], [1, 0, 2]])
    loss, g = cells._area_penalty(pts, triangles)
    assert loss > 0
    direction = rng.normal(size=pts.shape)
    h = 1e-6
    plus, minus = [cells._area_penalty(pts + t * h * direction, triangles)[0] for t in [1, -1]]
    assert (plus - minus) / (2 * h) == pytest.approx((g * direction).sum(), abs=1e-7)
    np.testing.assert_allclose(g.sum(0), 0, atol=1e-12)


def test_grid_rounding_and_positive_near_collapse():
    # A positive, extremely thin first column collapses after float32 grid
    # conversion. A second case stays positive but lies below the guard.
    for width in (2**-24, 2**-15):
        v = torch.zeros((2, 4, 8), dtype=torch.float32)
        v[1, :, 4:] = -1 + width
        exact = cells._cell_min(v[0].double(), v[1].double())
        assert float(exact.min()) == width
        assert float(cells.min_cell_jacobian(v, (1, 1)).min()) <= width
        _, info = cells.checked_pullbacks(v * 2, 0.5, (1, 1), euler)
        assert info["before"]["below_margin"] == 3
        assert info["before"]["nonpositive"] == (3 if width == 2**-24 else 0)
        assert info["after"]["below_margin"] == 0


def test_fallback_scales_both_maps_or_stops(monkeypatch):
    v = step_field()
    monkeypatch.setattr(cells, "_untangle", lambda u, *args: u)
    maps, d = cells.checked_pullbacks(v, 1 / 3, (1.0, 2.0), euler)
    assert d["velocity_scale"] == 0.5 and d["after"]["nonpositive"] == 0
    torch.testing.assert_close(maps[0], -v / 6)
    torch.testing.assert_close(maps[1], v / 3)
    with pytest.raises(FloatingPointError, match="orientation"):
        cells.checked_pullbacks(v, 1 / 3, (1.0, 2.0), lambda *_: v)
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        cells.checked_pullbacks(v * float("nan"), 0.5, (1.0, 2.0), euler)


@pytest.mark.parametrize("bad", [(0.0, 1.0), (-1.0, 0.1), (1.0, np.nan)])
def test_spacing_guard(bad):
    with pytest.raises(ValueError, match="spacing"):
        cells.min_cell_jacobian(step_field(), bad)


def test_full_wrapper_and_pooled_counts(monkeypatch):
    # A controlled integration fixture isolates the two queried time steps.
    monkeypatch.setattr(m4, "integrate_svf_mm", euler)
    actual = m4.fit_pair_metamorphosis

    def with_velocity(*args, **kwargs):
        pair = actual(*args, **kwargs)
        pair["v_mm"] = step_field()
        return pair

    monkeypatch.setattr(m4, "fit_pair_metamorphosis", with_velocity)
    vol = np.random.default_rng(13).random((8, 8, 2, 3), dtype=np.float32)

    def synth(queries, policy):
        return m4.synthesize_volume_4d(
            vol,
            [0.0, 30.0],
            queries,
            (1.0, 1.6),
            method="metamorphosis_magnitude",
            steps=(1, 1),
            cell_policy=policy,
        )

    audit = synth([10.0, 20.0], "audit")
    repaired = synth([10.0, 20.0], "repair")
    assert len(repaired["pair_diagnostics"]) == 1
    assert [q["z_mm"] for q in repaired["query_diagnostics"]] == [10.0, 20.0]
    assert repaired["query_geometry"]["query_cells"] == 4 * 7 * 7
    assert audit["query_geometry"]["query_nonpositive_after"] == 7
    assert repaired["query_geometry"]["query_nonpositive_after"] == 0
    assert not np.array_equal(audit["synthesized"][:, :, 0], repaired["synthesized"][:, :, 0])
    np.testing.assert_array_equal(audit["synthesized"][:, :, 1], repaired["synthesized"][:, :, 1])
    safe = synth([15.0], "repair")
    np.testing.assert_array_equal(safe["synthesized"], synth([15.0], "audit")["synthesized"])
    records = [
        {
            "mode": "magnitude",
            "holdout": "test",
            "patient": str(i),
            "methods": {"m": runner._diag_block(obj)},
        }
        for i, obj in enumerate([safe, repaired])
    ]
    summary = runner._summarise(records)
    geo = summary["magnitude"]["test"]["m"]["query_geometry"]
    assert geo["query_cells"] == 6 * 7 * 7
    assert geo["query_nonpositive_before"] == 7
    assert geo["query_nonpositive_after"] == 0
    assert geo["query_min_det_before"] == pytest.approx(-1 / 6, abs=1e-6)
    text = runner._markdown({"modes": ["magnitude"], "holdouts": ["test"], "summary": summary})
    assert "| m | 294 | 7 | 0 |" in text
    del records[0]["methods"]["m"]["query_geometry"]
    with pytest.raises(ValueError, match="Missing geometry"):
        runner._summarise(records)
    with pytest.raises(ValueError, match="cell_policy"):
        synth([15.0], "invalid")


def test_local_nifti_check_has_no_access_to_expert_labels(tmp_path, monkeypatch):
    import nibabel as nib
    from scripts import phase435_geometry_check as audit

    rng = np.random.default_rng(7)
    vol = rng.random((16, 16, 5, 2), dtype=np.float32)
    affine = np.diag([1.4, 1.5, 8.0, 1.0])
    for i, name in enumerate(["ED", "ES"]):
        nib.save(nib.Nifti1Image(vol[..., i], affine), tmp_path / f"001_SA_{name}.nii")
        mask = np.zeros((16, 16, 5), np.uint8)
        mask[6:10, 6:10] = 1
        nib.save(nib.Nifti1Image(mask, affine), tmp_path / f"001_SA_{name}_gt.nii")
    original = audit._predict
    seen = []

    def record(*args):
        assert len(args) == 4
        obs, z_obs, z_hid, _spacing = args
        assert set(z_hid).isdisjoint(z_obs)
        np.testing.assert_array_equal(obs, vol.transpose(1, 0, 2, 3)[:, :, z_obs, :])
        result = original(*args)
        seen.append(result[0]["repair"])
        return result

    monkeypatch.setattr(audit, "_predict", record)
    res = audit.check_case(tmp_path / "001_SA_ED.nii")
    assert res["spatial_only"]["metrics"]["repair"]["lv_band_nrmse"] is not None
    for key in res:
        assert res[key]["geometry"]["query_nonpositive_after"] == 0
        assert res[key]["geometry"]["query_below_margin_after"] == 0
        assert res[key]["geometry"]["query_nonpositive_before_roi"] <= (
            res[key]["geometry"]["query_nonpositive_before"]
        )
    for phase in ("ED", "ES"):
        wrong = np.full(vol.shape[:3], 2, dtype=np.uint8)
        nib.save(nib.Nifti1Image(wrong, affine), tmp_path / f"001_SA_{phase}_gt.nii")
    other = audit.check_case(tmp_path / "001_SA_ED.nii")
    assert other["spatial_only"]["metrics"]["repair"]["lv_band_nrmse"] is None
    assert len(seen) == 4
    for first, second in zip(seen[:2], seen[2:]):
        np.testing.assert_array_equal(first, second)
