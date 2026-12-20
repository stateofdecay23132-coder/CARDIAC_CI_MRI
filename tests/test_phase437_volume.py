"""Small numerical, leakage and NIfTI checks for local cine export."""

import json

import nibabel as nib
import numpy as np
import pytest
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scripts import phase437_volume as pipeline

from inr4d.recon.cine_volume import interpolate_cine, positive_periodic_cubic
from inr4d.recon.phase4a_temporal import synthesize_cubic_periodic


def test_positive_cubic_matches_independent_periodic_hermite_construction():
    t = np.array([0.07, 0.19, 0.52, 0.78, 0.89])
    y = np.array([[0, 0, 1, 0, 0], [3, 0.1, 0, 0.1, 2]], dtype=float)
    q = np.linspace(-1, 2, 3001)
    knots = np.r_[t, 1 + t[0]]
    vals = y[:, [0, 1, 2, 3, 4, 0]]
    cubic = CubicSpline(knots, vals, axis=1, bc_type="periodic")
    slope = cubic(t, 1)
    for j, w in enumerate(np.diff(knots)):
        k = (j + 1) % len(t)
        slope[:, j] = np.maximum(slope[:, j], -3 * y[:, j] / w)
        slope[:, k] = np.minimum(slope[:, k], 3 * y[:, k] / w)
    ref = CubicHermiteSpline(knots, vals, slope[:, [0, 1, 2, 3, 4, 0]], axis=1)
    raw = synthesize_cubic_periodic(y, t, q).real
    got = positive_periodic_cubic(y, t, q)
    assert raw.min() < 0 and got.min() >= 0
    assert not np.allclose(got, raw.clip(min=0))
    np.testing.assert_allclose(got, ref((q - t[0]) % 1 + t[0]), atol=2e-6)
    np.testing.assert_array_equal(positive_periodic_cubic(y, t, t), y.astype(np.float32))
    np.testing.assert_array_equal(got[:, :1000], got[:, 1000:2000])
    with pytest.raises(ValueError, match="nonnegative"):
        positive_periodic_cubic(-y, t, q)


def test_nonnegative_projection_inactive_for_bright_smooth_curve():
    t = np.arange(7) / 7
    y = 10 + np.sin(2 * np.pi * t)
    q = np.arange(30) / 30
    np.testing.assert_allclose(
        positive_periodic_cubic(y, t, q), synthesize_cubic_periodic(y, t, q).real, atol=1e-6
    )


@pytest.mark.parametrize("method", ["linear_z_mag", "metamorphosis_magnitude"])
def test_volume_is_independent_of_extra_queries(method):
    x = np.random.default_rng(3).random((12, 14, 3, 4), dtype=np.float32)
    z = [0, 12, 24]
    t = [0, 0.2, 0.5, 0.7]
    kwargs = {"spacing_xy_mm": (0.9, 1.2), "steps": (1, 1), "method": method}
    a = interpolate_cine(x, z, t, [6], [0.1, 0.6], **kwargs)
    b = interpolate_cine(x, z, t, [12, 6, 18, 0, 24], [*t, 0.1, 0.6], **kwargs)
    np.testing.assert_array_equal(a["volume"], b["volume"][:, :, 1:2, 4:])
    np.testing.assert_array_equal(b["volume"][:, :, [3, 0, 4], :4], x)
    assert b["negative_voxels"] == 0
    with pytest.raises(ValueError, match="slab"):
        interpolate_cine(x, z, t, [25], [0], **kwargs)


def test_blinding_of_all_three_held_out_subsets(monkeypatch):
    rng = np.random.default_rng(437)
    cine = rng.random((12, 14, 6, 7), dtype=np.float32)
    corrupt = cine.copy()
    corrupt[:, :, [1, 3]] = 777
    corrupt[..., 1::2] = 888
    observed = cine[:, :, [0, 2, 4, 5], ::2]
    predictions = []
    original = pipeline.interpolate_cine

    def record(data, *args, **kwargs):
        np.testing.assert_array_equal(data, observed)
        result = original(data, *args, **kwargs)
        predictions.append(result["volume"])
        return result

    monkeypatch.setattr(pipeline, "interpolate_cine", record)
    reports = [pipeline.check_hidden(x, (1, 1, 7), steps=(1, 1)) for x in (cine, corrupt)]
    assert len(predictions) == 4
    for k in range(2):
        np.testing.assert_array_equal(predictions[k], predictions[k + 2])
    for method, result in reports[0].items():
        for group in ("hidden_z", "hidden_t", "hidden_z_and_t"):
            assert result[group] != reports[1][method][group]


def _save_fixture(path, units, form):
    # Anisotropic, oblique and left-handed, with a nonzero origin and time offset.
    affine = np.array([[0.8, -1.2, 0, 7], [0.6, 1.6, 0, -2], [0, 0, -9, 44], [0, 0, 0, 1]])
    data = np.arange(8 * 11 * 4 * 5).reshape(8, 11, 4, 5).astype(np.uint16)
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1 if "q" in form else 0)
    img.set_sform(affine, code=2 if "s" in form else 0)
    img.header.set_zooms((1, 2, 9, 36))
    img.header.set_xyzt_units(*units)
    img.header["toffset"] = 12
    img.header["descrip"] = b"PRIVATE_TEST_FIELD"
    img.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"PRIVATE_TEST_FIELD"))
    nib.save(img, path)
    return data


@pytest.mark.parametrize("form", ["q", "s", "qs", ""])
def test_export_grid_and_safe_metadata_round_trip(tmp_path, form):
    path = tmp_path / "fixture.nii.gz"
    data = _save_fixture(path, ("mm", "msec"), form)
    src, x, sp = pipeline.read_cine(path)
    dest = tmp_path / "dense"
    log = pipeline.export_cine(src, x, sp, dest, z_factor=3, time_factor=2)
    assert log == json.loads((dest / "geometry.json").read_text())
    assert not log["assumed_mm"] and log["negative_voxels"] == 0
    assert log["observed_samples_bitwise_equal_float32"]
    output = nib.load(dest / "cine_dense.nii")
    assert output.shape == (8, 11, 10, 10)
    assert output.header.get_xyzt_units() == ("mm", "msec")
    np.testing.assert_allclose(output.header.get_zooms(), [1, 2, 3, 18])
    assert output.header["toffset"] == 12
    assert not output.header.extensions and b"PRIVATE" not in bytes(output.header["descrip"])
    np.testing.assert_array_equal(np.asarray(output.dataobj)[:, :, ::3, ::2], data)
    np.testing.assert_allclose(output.affine @ np.diag([1, 1, 3, 1]), src.affine, atol=1e-5)
    if "q" in form:
        np.testing.assert_allclose(output.get_qform() @ np.diag([1, 1, 3, 1]), src.get_qform())
    with pytest.raises(FileExistsError):
        pipeline.export_cine(src, x, sp, dest)


def test_unknown_units_require_explicit_choice(tmp_path):
    path = tmp_path / "native.nii"
    _save_fixture(path, ("unknown", "unknown"), "s")
    with pytest.raises(ValueError, match="assume-mm"):
        pipeline.read_cine(path)
    src, x, sp = pipeline.read_cine(path, assume_mm=True)
    info = pipeline.export_cine(src, x, sp, tmp_path / "out")
    assert info["assumed_mm"] and info["time_unit"] == "cycle_fraction"
    assert info["spacing_xyzt"][3] == pytest.approx(1 / 10)
    _save_fixture(path, ("meter", "sec"), "s")
    with pytest.raises(ValueError, match="millimetres"):
        pipeline.read_cine(path, assume_mm=True)


def test_local_cache_reuse_safe_retry_and_orthogonal_preview(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt
    from scripts import phase437_drive as drive

    src = tmp_path / "phase431" / "inputs" / "mnms" / "tiny_SA_CINE.nii"
    src.parent.mkdir(parents=True)
    _save_fixture(src, ("unknown", "unknown"), "s")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({src.name: src.stat().st_size, "a.csv": 1}))
    monkeypatch.setattr(drive, "FILES", manifest)
    revision = "a" * 40
    dest, log, hit = drive.cached_series(tmp_path, 0, revision)
    assert not hit and log["assumed_mm"]
    assert drive.cached_series(tmp_path, 0, revision) == (dest, log, True)
    assert log["volume_sha256"] == pipeline.file_hash(dest / "cine_dense.nii")
    fig = drive.preview(dest, phase=0.1, plane=0.5)
    assert len(fig.axes) == 3
    assert [ax.get_aspect() for ax in fig.axes] == [2.0, 4.5, 2.25]
    fig.canvas.draw()
    plt.close(fig)
    (dest / "cine_dense.nii").write_bytes(b"incomplete")
    new_dest, _, hit = drive.cached_series(tmp_path, 0, revision)
    assert not hit and new_dest != dest
    assert (dest / "cine_dense.nii").read_bytes() == b"incomplete"
    assert drive.cached_series(tmp_path, 0, revision)[2]
    src.write_bytes(b"bad input")
    with pytest.raises(ValueError, match="incomplete"):
        drive.cached_series(tmp_path, 0, revision)
