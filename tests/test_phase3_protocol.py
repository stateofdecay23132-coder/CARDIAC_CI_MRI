"""Regression checks for Colab resume and phase-specific evaluation."""

import json
import numpy as np
import pytest

from scripts.phase3_protocol import resume, seal
from scripts.run_phase3d_promptmr_and_prospective import _roughness
from scripts.run_phase3e_dmoco_benchmark import _build_val_mask
from inr4d.recon.multicoil import make_vista_kt_mask


@pytest.mark.parametrize("key", ["seed", "git_sha", "config", "smoke", "promptmr_ckpt_sha256"])
def test_resume_rejects_incompatible_runs_and_mask_tampering(tmp_path, key):
    path = tmp_path / "checkpoint.json"
    prov = dict(seed=0, git_sha="abc", config={"patch": 12}, smoke=True,
                promptmr_ckpt_sha256="weights", timestamp_utc="before")
    payload = {"provenance": prov, "records": [{"mask_sha256": "ours"}]}
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Legacy"):
        resume(path, prov)
    valid = seal(payload)
    path.write_text(json.dumps(valid))
    assert resume(path, {**prov, "timestamp_utc": "after"}) == payload
    with pytest.raises(ValueError, match=key):
        resume(path, {**prov, key: "changed"})
    valid["records"][0]["mask_sha256"] = "different"
    path.write_text(json.dumps(valid))
    with pytest.raises(ValueError, match="damaged"):
        resume(path, prov)


def test_nonperiodic_ramp_and_sampling_rates():
    assert _roughness(np.arange(1, 11), 5.5) == 0.
    base, r = make_vista_kt_mask(136, 16, 20, 8.)
    train, val = _build_val_mask(base, 0)
    np.testing.assert_array_equal(train | val, base)
    assert not (train & val).any()
    assert not val[base.all(axis=(1, 2))].any()
    assert 1 / train.mean() > r
