from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import phase439_control as c


def test_real_solver_smoke_and_mask_isolation():
    rng = np.random.default_rng(4)
    shape = (2, 48, 36, 8)
    raw = (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
    raw[:, 24, 18] += 100
    m, _ = c.h.make_vista_kt_mask(*shape[1:], accel=8, pe_axis=0)
    train, val = c.h.val_split(m)
    dev = torch.device("cpu")
    sl = SimpleNamespace(kspace=raw, noise_samples=None)
    base = c.h.validation(sl, m, dev)
    y, w, s, v = c.h.measure(raw, None, m, dev)
    gt, _, _, roi = c.h.reference(c.h.whiten_with(w, raw), s, dev)
    xs, _ = c.h.solve(y, m, s, v, dev)
    methods = {k: dict(val_k_res=base[k], psnr_roi=c.h.rss_scores(c.h._rss_from_xhat(x, s), gt, roi)["psnr_roi"])
               for k, x in xs.items()}
    row = dict(mask_sha256=c.h.digest(m), validation=base, methods=methods)
    done = {}
    c.evaluate(sl, row, "validation", done, lambda: None, dev)
    assert set(done) == set(c.METHODS)
    row["methods"]["vamp"] = dict.fromkeys(("psnr_roi", "hfen_roi", "sense_psnr_roi",
        "sense_hfen_roi", "sense_xt_ssim", "complex_psnr", "dynamic_complex_psnr"), 0.)
    full = {}
    c.evaluate(sl, row, "full", full, lambda: None, dev)
    assert full["harmonic"]["baseline_delta"] == 0.
    assert not np.any(train & val)
    row["methods"]["fista"]["val_k_res"] += .01
    with pytest.raises(ValueError, match="drift"):
        c.evaluate(sl, row, "validation", {}, lambda: None, dev)


def test_resume_and_no_gpu_download(tmp_path, monkeypatch):
    base = tmp_path / "CARDIAC_CI_MRI/phase439"
    legacy = tmp_path / "CARDIAC_CI_NRI/cache/ocmr"
    legacy.mkdir(parents=True)
    raw = legacy / "example.h5"
    raw.write_bytes(b"tiny test")
    rows = [dict(file=raw.name, data_sha256=c.file_sha256(raw), field_group="test")]
    assert len(c.cases()) == 3
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(c, "urlopen", lambda *a, **kw: pytest.fail("Network on GPU"))
    with pytest.raises(RuntimeError, match="CPU only"):
        c.prepare(base, rows, "src")
    base.mkdir(parents=True)
    monkeypatch.setattr(c.h, "load_ocmr_h5", lambda path: None)
    visits = []

    def fake(sl, row, split, done, save, dev):
        visits.append((split, len(done)))
        for method in c.METHODS:
            done[method] = 1
            save()
            if len(visits) == 1:
                raise InterruptedError()

    monkeypatch.setattr(c, "evaluate", fake)
    with pytest.raises(InterruptedError):
        c.run(base, rows, "src")
    c.run(base, rows, "src")
    c.run(base, rows, "src")
    assert visits == [("validation", 0), ("validation", 1), ("full", 0)]
    with pytest.raises(ValueError, match="Incompatible"):
        c.run(base, rows, "different")
    with pytest.raises(RuntimeError, match="Missing"):
        c.run(tmp_path, [dict(rows[0], file="absent")], "src")
