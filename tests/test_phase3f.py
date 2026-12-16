"""CPU checks for the opt-in Phase 3F experiment."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import run_phase3f_dynamics as f
from inr4d.recon import dmoco_gd as dm
from inr4d.recon.dynamics import contrasts, denoise_template, dynamic_logdet
from inr4d.models.promptmr_plus import reconstruct_2dt_promptmr_plus


@pytest.mark.parametrize("t", [1, 2, 4, 65])
def test_centered_denoiser(t):
    x = torch.randn(8, 8, t, dtype=torch.complex64)
    q = contrasts(x)
    torch.testing.assert_close(q.mH @ q, torch.eye(t-1, dtype=x.dtype))
    torch.testing.assert_close(q.sum(0), torch.zeros(t-1, dtype=x.dtype))
    def shrink(z):
        return denoise_template(z, q, noise_var=.2, patch_size=4, shift=(1, 2),
                                compute_div=False, use_fp64=False)
    y = shrink(x)
    torch.testing.assert_close(y.mean(-1), x.mean(-1))
    torch.testing.assert_close(shrink(1j*x), 1j*y, atol=2e-5, rtol=1e-4)


def test_complex_logdet_and_gradient():
    x = torch.randn(4, 4, 4, dtype=torch.complex128, requires_grad=True)
    h = torch.randn_like(x)
    loss = dynamic_logdet(x, 4, 2.0)
    s = torch.linalg.svdvals(x.reshape(16, 4) @ contrasts(x))
    torch.testing.assert_close(loss, torch.log1p(s.square()/2).mean())
    eps = 1e-6
    fd = (dynamic_logdet(x+eps*h, 4, 2.) - dynamic_logdet(x-eps*h, 4, 2.))/(2*eps)
    grad, = torch.autograd.grad(loss, x)
    torch.testing.assert_close(fd, (grad.conj()*h).sum().real)
    torch.testing.assert_close(dynamic_logdet(x+2j, 4, 2.), loss)


def test_guard_and_replay(monkeypatch):
    k = np.random.default_rng(10).normal(size=(1, 16, 16, 4)).astype(np.complex64)
    mask = np.ones(k.shape[1:], bool)
    mask[::2] = False
    s = np.ones(k.shape[:-1], np.complex64)
    opts = dict(init_iters=1, moco_iters=2, patch_size=4, lipschitz_iters=2)
    eu = dm.dmoco_fwd_gd_recon(k*mask, mask, s, mode="euler_zero_motion", **opts)
    def reject(x, t, **kwargs):
        kwargs["diagnostics"]["rejected_updates"] = 1
        return torch.ones(4, 2, 4, 4), torch.randn(4, 4)
    monkeypatch.setattr(dm, "fit_initial_velocity", reject)
    res = dm.dmoco_fwd_gd_recon(k, mask, s, **opts, **f.GUARDED)
    assert res["fallback_used"] and not res["centered"]
    np.testing.assert_array_equal(res["reconstructed"], eu["reconstructed"])
    replay = dm.dmoco_fwd_gd_recon(k, mask, s, mode="euler_zero_motion", step_schedule=[.1, .2], **opts)
    assert replay["step_history"] == [.1, .2]
    with pytest.raises(ValueError):
        dm.dmoco_fwd_gd_recon(k, mask, s, mode="euler_zero_motion", step_schedule=[.1, np.nan], **opts)


def test_nonperiodic_warm_start():
    mask = np.zeros((4, 4, 5), bool)
    mask[..., [1, 3]] = True
    k = (mask * np.arange(5))[None].astype(np.complex64)
    s = np.ones(k.shape[:-1], np.complex64)
    x = f.kt_linear_multicoil_recon(k, mask, s, periodic=False)
    np.testing.assert_allclose(x[2, 2], [4, 4, 8, 12, 12])


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.sens_net = torch.nn.Identity()

    def forward(self, k, mask, width, **kwargs):
        if not width.item():
            maps = torch.view_as_complex(self.sens_net(k, mask, width))
            assert maps.shape == k.shape[:-1]
            assert not k[~mask.expand_as(k)].any()
            assert torch.equal(maps[:, :2], maps[:, -2:])
        return {"img_pred": torch.view_as_complex(k).abs().sum(1)+1}


def test_walsh_does_not_change_official_model():
    net = Network()
    original = net.sens_net
    k = np.ones((2, 6, 4, 3), np.complex64)
    mask = np.zeros(k.shape[1:], bool)
    mask[1] = True
    with pytest.raises(ValueError, match="ACS"):
        reconstruct_2dt_promptmr_plus(net, k, mask, "cpu")
    result = reconstruct_2dt_promptmr_plus(net, k, mask, "cpu", periodic=False, external_smaps=k[..., 0])
    assert result["acs_ky_by_frame"] == [0]*3 and net.sens_net is original
    np.testing.assert_array_equal(result["rss_reconstructed"], 1 + 10*mask)


def synthetic():
    rng = np.random.default_rng(17)
    shape = (2, 96, 48, 10)
    k = (rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(np.complex64)
    k[:, 48, 24] += 300 + 50*np.cos(np.arange(10))
    k[:, 46, 24] += 150
    return SimpleNamespace(kspace=k, noise_samples=None, meta=dict(spacing_yx_mm=(2., 2.), field_T=1.5))


def test_validation_isolation(monkeypatch):
    sl = synthetic()
    saved = []
    def capture(k, mask, s, v, **kwargs):
        saved.append((k.copy(), s.copy(), v))
        return dict(reconstructed=np.ones(mask.shape, np.complex64), jac=dict(rejected_updates=0),
                    step_history=[.1])
    for fn in ("dmoco_fwd_gd_recon", "llr_gd_fista_recon"):
        monkeypatch.setattr(f.e, fn, capture)
    mask = f.e.make_vista_kt_mask(*sl.kspace.shape[1:], accel=8., pe_axis=0)[0]
    _, val = f.e._build_val_mask(mask, 0)
    f.retrospective(sl, 8, "cpu", 0, None, None, True)
    sl.kspace[:, val] *= 1234.
    f.retrospective(sl, 8, "cpu", 0, None, None, True)
    for a, b in zip(saved[0], saved[-1]):
        np.testing.assert_array_equal(a, b)


def test_smoke_and_resume(tmp_path, monkeypatch):
    def loader(fn):
        sl = synthetic()
        if fn.startswith("us_"):
            sl.kspace[:, 1::2] = 0
            sl.kspace[:, 48] = 0
        return sl
    def seg(net, rss, **kw):
        pred = np.zeros_like(rss, dtype=int)
        pred[24:48, 10:28] = 1
        pred[25:36, 12:27] = 2
        pred[27:32, 15:24] = 3
        return dict(pred=pred, probs=np.eye(4)[pred].transpose(3, 0, 1, 2))
    def tiny(*args, **kw):
        return dm.dmoco_fwd_gd_recon(*args, **kw, vel_iters=2, init_iters=1,
                                     moco_iters=2, lipschitz_iters=2, patch_size=6)
    for name, func in dict(dmoco_fwd_gd_recon=tiny, ensure_ocmr_file=lambda fn, cache: fn,
                           load_ocmr_h5=loader, predict_slice_2dt_nnunet=seg,
                           ensure_nnunet_acdc_2d_checkpoint=lambda **kw: __file__,
                           load_nnunet_acdc_2d=lambda **kw: None,
                           load_promptmr_plus_cmr24=lambda *a, **kw: Network()).items():
        monkeypatch.setattr(f.e, name, func)
    (tmp_path/"promptmr-plus-cmr24.ckpt").write_bytes(b"test")
    a = SimpleNamespace(smoke=True, seed=0, device="cpu", out_dir=tmp_path,
                        nnunet_cache=tmp_path, promptmr_cache=tmp_path, ocmr_cache=tmp_path,
                        retro_raw_json=f.ROOT/"results/phase2_ocmr_multifield/phase2_ocmr_raw.json",
                        downstream_raw_json=f.ROOT/"results/phase3a_ocmr_downstream/phase3a_ocmr_downstream_raw.json")
    f.run(a)
    data = json.loads((tmp_path/"phase3f_raw.json").read_text())
    assert len(data["records"]) == 6
    us = data["records"][-1]["methods"]["promptmr_plus_walsh"]
    assert us["dc_residual"] is None and us["acs_ky_by_frame"] == [0]*10
    monkeypatch.setattr(f.e, "load_ocmr_h5", lambda fn: pytest.fail("resume recomputed a completed scan"))
    f.run(a)
    a.seed += 1
    with pytest.raises(ValueError, match="Incompatible"):
        f.run(a)
