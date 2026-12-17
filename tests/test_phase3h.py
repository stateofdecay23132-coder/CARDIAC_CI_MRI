"""Small deterministic tests for the Phase 3H reconstruction and its readout."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import gammaln, hyp1f1
import torch

from inr4d.recon import harmonic_sense as h
from inr4d.recon.multicoil import MultiCoilKTOperator
from scripts import run_phase3h as runner


def sample(height=5, width=4, frames=3, seed=199):
    rng = torch.Generator().manual_seed(seed)
    def z(*shape):
        return torch.randn(shape, dtype=torch.complex128, generator=rng)
    s = z(3, height, width)
    s /= s.abs().square().sum(0).sqrt()
    m = torch.rand((height, 1, frames), generator=rng).expand(-1, width, -1) > .45
    m = m.clone()
    m[height//2] = True
    return MultiCoilKTOperator(s, m), z(height, width, frames), z(3, height, width, frames)


@pytest.mark.parametrize("height", [4, 5])
def test_hybrid_normal_and_fallback(height):
    op, x, _ = sample(height)
    for i in range(2):
        torch.testing.assert_close(h._cartesian_normal(op)(x), op.normal(x), atol=2e-12, rtol=2e-12)
        op.mask[0, 0, 0] = ~op.mask[0, 0, 0]


@pytest.mark.parametrize("frames", [2, 5, 6])
def test_precision_positive_hermitian_and_phase_transport(frames):
    op, x, k = sample(frames=frames)
    y = k[0]
    w = h._precision(x, op.smaps, .37)
    Qx, Qy = h._graph(x, *w), h._graph(y, *w)
    torch.testing.assert_close((x.conj()*Qy).sum(), (Qx.conj()*y).sum())
    assert h._dot(x, Qx) >= 0
    gauge = y[..., :1] / y[..., :1].abs()
    new_s = op.smaps * gauge[..., 0].conj()
    Q2 = h._precision(x*gauge, new_s, .37)
    torch.testing.assert_close(h._graph(gauge*x, *Q2), gauge*Qx)
    e = torch.exp(2j * torch.pi * torch.arange(frames) / frames)
    eig = (1-e[1:]).abs().square()
    assert (1/eig).sum().item() / frames == pytest.approx((frames**2-1)/(12*frames), rel=1e-5)


def test_small_solver_matches_dense_and_ignores_unmeasured_values():
    op, x, y = sample(3, 4, 3)
    x = x.to(torch.complex64)
    v = .61
    precision = h._precision(x.to(torch.complex128), op.smaps, v)
    def matrix(z):
        return h._tfft(op.normal(h._tifft(z))) + h._graph(z, *precision)
    eye = torch.eye(x.numel(), dtype=torch.complex128)
    dense = torch.stack([matrix(e.view_as(x)).flatten() for e in eye], dim=1)
    torch.testing.assert_close(dense, dense.mH)
    b = h._tfft(op.adjoint(y))
    expected = h._tifft(torch.linalg.solve(dense, b.flatten()).view_as(b))
    got = h.harmonic_sense(y, op.mask, op.smaps, x, v)
    np.testing.assert_allclose(got["reconstructed"], expected.numpy(), atol=2e-5)
    y2 = torch.where(op.mask, y, torch.nan)
    other = h.harmonic_sense(y2, op.mask, op.smaps, x, v)
    np.testing.assert_array_equal(got["reconstructed"], other["reconstructed"])
    for k in ("dc_rss", "expected_rss"):
        np.testing.assert_array_equal(h.coil_prediction(y, op.mask, op.smaps, x, v)[k],
                                      h.coil_prediction(y2, op.mask, op.smaps, x, v)[k])


def test_mean_rss_matches_noncentral_chi_and_zero_noise():
    v = torch.tensor([.001, .7, 4.], dtype=torch.float64)
    l = np.r_[0., np.logspace(-8, 6, 57)]
    power = v * torch.tensor(l[:, None])
    for coils in (1, 2, 15, 18, 34):
        m = np.exp(gammaln(coils+.5)-gammaln(coils)) * hyp1f1(-.5, coils, -l)
        ref = np.sqrt(v.numpy()) * m[:, None]
        got = h.mean_rss(power, v, coils)
        np.testing.assert_allclose(got, ref, rtol=1e-9)
        np.testing.assert_allclose(h.mean_rss(power.float(), v.float(), coils), ref, rtol=2e-6)
        torch.testing.assert_close(h.mean_rss(power, 0*v, coils), power.sqrt())


def test_measured_replacement_and_fully_sampled_limit():
    op, x, y = sample()
    op.mask[..., 1] = True
    out = h.coil_prediction(y, op.mask, op.smaps, x, .82)
    direct = h.ifft2c_torch(torch.where(op.mask, y, h.fft2c_torch(x * op.smaps[..., None])))
    np.testing.assert_allclose(out["dc_rss"], torch.linalg.vector_norm(direct, dim=0), atol=1e-6)
    np.testing.assert_array_equal(out["expected_rss"][..., 1], out["dc_rss"][..., 1])
    assert np.all(out["expected_rss"] >= out["dc_rss"]-1e-6)


def test_split_before_all_calibration_and_same_val_projection(monkeypatch):
    rng = np.random.default_rng(7)
    shape = (3, 32, 17, 5)
    raw = (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
    sl = SimpleNamespace(kspace=raw, noise_samples=None)
    mask = np.ones(shape[1:], bool)
    mask[::3] = False
    train, val = runner.val_split(mask)
    assert not (train & val).any() and not val[10:23].any()
    np.testing.assert_array_equal(train | val, mask)
    observed = []
    def capture(k, m, s, v, dev):
        observed.append((k.copy(), m.copy(), s.copy(), v))
        return {"test": np.ones(m.shape, np.complex64)}, {}
    monkeypatch.setattr(runner, "solve", capture)
    a = runner.validation(sl, mask, torch.device("cpu"))
    raw[:, val] *= 12
    raw[:, ~mask] = 1e8
    b = runner.validation(sl, mask, torch.device("cpu"))
    for x, y in zip(*observed):
        np.testing.assert_array_equal(x, y)
    assert a["test"] != b["test"]


def test_locked_manifest_and_corrupt_mask():
    d, g = runner.locked(runner.P3D), runner.locked(runner.P3G)
    assert d.keys() == g.keys()
    assert len(set(g)-set(runner.DEV)) == 34
    assert len(set(g)-set(runner.DEV)-set(runner.CHECK)) == 32
    assert not set(runner.EXTRA) & set(g)
    for fn in d:
        for acc in (8, 12):
            shape = g[fn]["shape"]
            mask, _ = runner.make_vista_kt_mask(*shape[1:], accel=acc, pe_axis=0)
            key = f"R{acc}x_vista"
            runner.check_lock(d[fn], g[fn], mask, shape, key)
    mask[0, 0, 0] ^= True
    with pytest.raises(ValueError, match="Incompatible"):
        runner.check_lock(d[fn], g[fn], mask, shape, key)


def test_quantitative_partition_and_paired_report():
    from scripts import phase3h_report as rep
    rng = np.random.default_rng(55)
    ref = rng.uniform(1, 3, (24, 20, 6))
    xs = ref + .1*rng.normal(size=ref.shape)
    roi = (3, 21, 4, 18, 12, 10)
    weak = np.mean(ref[runner.crop(roi)], axis=-1) < 2
    pred = np.zeros_like(ref, dtype=np.uint8)
    pred[9:12] = 2
    m = runner.score_image(xs, ref, roi, weak, pred)
    for a, b in (("weak", "other"), ("myo", "nonmyo")):
        mse = m[a+"_nmse_contrib"]+m[b+"_nmse_contrib"]
        assert -10*np.log10(mse) == pytest.approx(m["psnr_roi"])
    assert m["myo_hfen"] > 0
    rows = [{"methods": {"x": {"hfen_roi": .4}, "y": {"hfen_roi": .6}}} for _ in range(8)]
    rows[0]["methods"]["x"]["hfen_roi"] = None
    p = rep.paired(rows, "x", "y", "hfen_roi")
    assert p["n"] == p["wins"] == 7 and p["missing"] == 1
    np.testing.assert_allclose(p["ci95"], [-.2, -.2])


def test_end_to_end_complex_pipeline_with_heldout_data(monkeypatch):
    # A deterministic toy scan exercises real whitening, FISTA, PCG and readout.
    rng = np.random.default_rng(71)
    shape = (2, 48, 36, 8)
    k = (rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(np.complex64)
    k[:, 24, 18] += 200 + 50*np.sin(np.arange(8))
    k[:, 22, 18] += 130
    sl = SimpleNamespace(kspace=k, noise_samples=None)
    mask, _ = runner.make_vista_kt_mask(*shape[1:], accel=8., pe_axis=0)
    m = dict.fromkeys(("psnr_roi", "psnr_full", "ssim_roi", "xt_ssim", "hfen_roi",
                       "anat_heart_psnr_db", "anat_myo_psnr_db", "anat_lv_psnr_db"), 0.0)
    row = dict(shape=list(shape), runs={"R8x_vista": dict(mask_sha256=runner.digest(mask),
               methods={"promptmr_plus": m, "fixed_0.50": m, "adaptive_step": {"val_k_res": {"0.5": 0.0}}})})
    pred = np.zeros(shape[1:], dtype=np.uint8)
    pred[12:23] = 2
    dev = torch.device("cpu")
    images = []
    def save(gt, box, img):
        images.append(img)
    from inr4d.models import nnunet2d
    pred[25:34, 5:15] = 3
    pred[30:34, 5:15, 1] = 0
    seg = dict(pred=pred, probs=np.eye(4, dtype=np.float32)[pred].transpose(3,0,1,2))
    sl.meta = {"spacing_yx_mm": (1., 1.)}
    ref = runner._extract_gt_reference(pred, seg["probs"], (1., 1.))
    row["gt_ref"] = ref
    m.update(dict.fromkeys(runner.report.CLINICAL, 0.5))
    seen = []
    def infer(model, image, **kw):
        seen.append(image)
        return seg
    monkeypatch.setattr(nnunet2d, "predict_slice_2dt_nnunet", infer)
    one = runner.evaluate(sl, 8, dev, row, row, pred, plot=save, clinical=(object(), ref))
    assert len(seen) == 2
    for image, name in zip(seen, ("fista", "harmonic")):
        np.testing.assert_array_equal(image, images[0][name])
        assert one["methods"][name]["mean_dice_edes"] == 1
        assert "mean_dice_edes" not in one["methods"][name+"_expected"]
    assert one["methods"]["prompt"]["mean_dice_edes"] == 0.5
    one.update(file="toy", field_group="test")
    group = runner.report.summarize([one], (), ())["R8x_vista"]["unseen_by_3h"]
    assert group["harmonic-prompt"]["mean_dice_edes"]["delta"] == .5
    k[:, ~mask] *= 30
    two = runner.evaluate(sl, 8, dev, row, row, None, plot=save)
    for name in images[0]:
        np.testing.assert_array_equal(images[0][name], images[1][name])
    for name in ("fista", "harmonic"):
        assert one["validation"][name] == two["validation"][name]
        assert np.isfinite(one["methods"][name]["myo_sense_psnr"])
        assert one["methods"][name]["psnr_roi"] != two["methods"][name]["psnr_roi"]


def test_resume_progress_and_reject_changed_configuration(tmp_path, monkeypatch):
    """Test the checkpoint state machine, independent of any model downloads."""
    import json
    path = tmp_path/"phase3h_raw.json"
    args = SimpleNamespace(cohort="check", accel=[8], device="cpu", out_dir=tmp_path,
                           ocmr_cache=tmp_path, anatomy=False, replay=False, vamp=False,
                           first_only=True, figures=False)
    seen = []
    def ensure(fn, cache):
        seen.append(fn)
        return __file__
    def record(*args):
        return dict(regime="R8x_vista", weak_fraction=0.1, diagnostic={},
                    methods={k: {"psnr_roi": 10.0} for k in
                             ("fista", "harmonic", "harmonic_expected", "fista_expected", "prompt")})
    monkeypatch.setattr(runner, "ensure_ocmr_file", ensure)
    monkeypatch.setattr(runner, "load_ocmr_h5", lambda f: SimpleNamespace(meta={"field_T": 1.5}))
    monkeypatch.setattr(runner, "evaluate", record)
    runner.run(args)
    assert json.loads(path.read_text())["n_completed"] == 1
    args.first_only = False
    runner.run(args)
    runner.run(args)
    assert seen == list(runner.CHECK)
    assert json.loads(path.read_text())["n_completed"] == 2
    assert json.loads((tmp_path/"phase3h_summary.json").read_text())["complete"]
    args.accel = [8, 12]
    with pytest.raises(ValueError, match="Incompatible"):
        runner.run(args)


def test_clinical_metrics_and_phases(monkeypatch):
    from inr4d.models import nnunet2d
    mask = np.zeros((32, 32, 3), dtype=np.uint8)
    mask[1:6, 1:7] = 1
    mask[9:13, 4:20] = 2
    for i, height in enumerate((10, 5, 8)):
        mask[15:15+height, 8:18, i] = 3
    def segmentation(m):
        return dict(pred=m, probs=np.eye(4, dtype=np.float32)[m].transpose(3, 0, 1, 2))
    spacing = (2., 1.)
    ref = runner._extract_gt_reference(mask, segmentation(mask)["probs"], spacing)
    assert ref["lv_fac_pct"] == 50
    image = mask.astype(np.float32)
    def measure(m):
        def infer(model, x, spacing_yx_mm, device):
            assert spacing_yx_mm == spacing
            np.testing.assert_array_equal(x, image)
            return segmentation(m)
        monkeypatch.setattr(nnunet2d, "predict_slice_2dt_nnunet", infer)
        return runner.clinical_scores(None, image, image, mask, ref, spacing, "cpu")
    same = measure(mask)
    assert same["mean_dice_edes"] == 1 and same["lv_myo_hd95_mm"] == 0
    shifted = measure(np.roll(mask, 1, axis=0))
    assert shifted["lv_myo_hd95_mm"] == pytest.approx(2)
    assert shifted["mean_dice_edes"] < 1
    temporal = measure(mask[:, :, [0, 2, 1]])
    assert temporal["abs_lv_fac_err_auto_pp"] == 0
    assert temporal["abs_lv_fac_err_oracle_pp"] == pytest.approx(30)
    missing = measure(np.zeros_like(mask))
    assert missing["mean_dice_edes"] == 0 and missing["lv_myo_hd95_mm"] == 50


def test_locked_clinical_fields_and_direction():
    import json
    from scripts import phase3h_report as rep
    path = runner.ROOT/"results/phase3d_promptmr_prospective/phase3d_retro_raw.json"
    rows = json.loads(path.read_text())["records"]
    assert len(rows) == 36
    for r in rows:
        for key in ("R8x_vista", "R12x_vista"):
            pm = r["runs"][key]["methods"]["promptmr_plus"]
            assert set(rep.CLINICAL) <= pm.keys()
            assert np.isfinite(pm["mean_dice_edes"])
    for k in rep.CLINICAL:
        a, b = (1., 0.) if "dice" in k else (0., 1.)
        records = [{"methods": {"harmonic": {k: a}, "prompt": {k: b}}}]
        assert rep.paired(records, "harmonic", "prompt", k)["wins"] == 1
