"""Acquired planes in dense volume queries must retain their native samples."""

import numpy as np
import pytest

from inr4d.recon import metamorphosis4d as m4

METHODS = (
    "linear_z", "cubic_bspline_z", "linear_z_mag", "cubic_bspline_z_mag",
    "gauge_linear_z", "gauge_cubic_z", "svf_magnitude", "metamorphosis_magnitude",
    "gauge_svf_4d", "gauge_metamorphosis_4d",
)


def cine():
    rng = np.random.default_rng(435)
    re, im = rng.standard_normal((2, 12, 14, 4, 3), dtype=np.float32)
    return re + 1j * im


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("align", [False, True])
def test_dense_queries_preserve_acquired_and_do_not_change_hidden(monkeypatch, method, align):
    vol = cine()
    original = vol.copy()
    z = np.array([-5.0, 2.0, 12.0, 23.0])
    shifts = np.array([[0.3, 0.2], [-0.6, 0.3], [0.2, -0.4], [0.1, -0.1]])
    monkeypatch.setattr(m4, "estimate_slice_stack_alignment", lambda *args: shifts)
    kwargs = {"method": method, "align_stack": align, "steps": (1, 1)}
    # A query one float64 step away from an acquired plane is still a query.
    near = np.nextafter(2.0, 12.0)
    queries = [23.0, 7.0, 2.0, -5.0, near, 12.0, 7.0, 23.0]
    native = np.abs(vol) if method.endswith(("_mag", "_magnitude")) else vol
    mixed = m4.synthesize_volume_4d(vol, z, queries, (0.8, 1.4), **kwargs)
    hidden = m4.synthesize_volume_4d(vol, z, [7.0, near, 7.0], (0.8, 1.4), **kwargs)
    result = mixed["synthesized"]
    assert result.dtype == native.dtype
    np.testing.assert_array_equal(result[:, :, [0, 2, 3, 5, 7]], native[:, :, [3, 1, 0, 2, 3]])
    np.testing.assert_array_equal(result[:, :, [1, 4, 6]], hidden["synthesized"])
    assert mixed["pair_diagnostics"] == hidden["pair_diagnostics"]
    if "query_diagnostics" in mixed:
        assert [item["z_mm"] for item in mixed["query_diagnostics"]] == [7.0, near, 7.0]
        assert mixed["query_geometry"] == hidden["query_geometry"]
    np.testing.assert_array_equal(vol, original)


def test_no_warp_or_fit_for_acquired_and_empty_queries(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Acquired-only queries must bypass interpolation")

    monkeypatch.setattr(m4, "fit_pair_metamorphosis", forbidden)
    monkeypatch.setattr(m4, "warp_2dt_mm", forbidden)
    vol = cine()
    z = np.arange(4) * 7.0
    for order in ([0, 2, 1, 3, 1], []):
        res = m4.synthesize_volume_4d(
            vol, z, z[order], (1.1, 1.7), method="gauge_metamorphosis_4d", align_stack=True,
        )
        np.testing.assert_array_equal(res["synthesized"], vol[:, :, order])
        assert res["pair_diagnostics"] == [] and res["query_geometry"] == {}
        assert res["align_shifts_mm"].shape == (4, 2)


@pytest.mark.parametrize("z", [[0, 8, 8, 16], [0, 8, 6, 16], [0, np.nan, 8, 16]])
def test_ambiguous_grid_rejected_even_for_acquired_query(z):
    with pytest.raises(ValueError, match="strictly increasing"):
        m4.synthesize_volume_4d(cine(), z, [0], (1, 1))
    with pytest.raises(ValueError, match="z_query_mm"):
        m4.synthesize_volume_4d(cine(), [0, 8, 16, 24], [np.inf], (1, 1))
