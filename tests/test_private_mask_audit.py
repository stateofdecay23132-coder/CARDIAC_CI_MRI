"""Synthetic archives only. No external data, torch model or inference."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from scripts.audit_phase4a_masks import audit


def _npz(**items):
    buf = io.BytesIO()
    np.savez_compressed(buf, **items)
    return buf.getvalue()


def _fixture(tmp_path, *, profiles=True, tamper=None):
    labels = np.zeros((4, 4, 3, 2), np.uint8)
    labels[0] = 1
    labels[1] = 2
    labels[2:] = 3
    labels[3, :, :, 1] = 0
    common = dict(spacing_yxz=np.array([1., 1., 6.]), z_hidden=np.array([1]))
    masks = _npz(**common, gt=labels, control=labels, estimate=labels, frames=np.array([0, 2]))
    counts = np.tile([[4, 4, 8], [4, 4, 6], [4, 4, 4]], (3, 1, 1))
    if tamper == "counts":
        counts[0, 0, -1] -= 1
    curves = _npz(**common, classes=["rv", "myo", "lv"], control=counts, estimate=counts)
    entry = dict(ed_gt=0, es_gt=2, ed_auto=0, es_auto=2, gt_lv_ef=50., gt_rv_ef=0.)
    for prefix in ("", "hidden_"):
        for k, v in dict(missing_seg_count=0, gt_nonempty_count=6, hd95_all_detected=True,
                         mean_hd95_mm=0.).items():
            entry[prefix + k] = v
    for ch in ("lv", "rv"):
        for metric in ("abs_{}_ef_err_oracle_pp", "abs_{}_ef_err_auto_pp", "signed_{}_ef_err_auto_pp"):
            entry[metric.format(ch)] = 0.
    if tamper == "value":
        entry["abs_lv_ef_err_oracle_pp"] = 3.
    if tamper == "frames":
        entry["es_auto"] = 1
    if tamper == "distance":
        entry["mean_hd95_mm"] = None
    row = dict(patient="example", z_obs_idx=[0, 2], z_hid_idx=[1],
               methods={"estimate": entry}, full_1x_gt_img=entry)
    path = tmp_path / "artifacts.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("run/masks/example.npz", masks)
        if profiles:
            z.writestr("run/profiles/example.npz", curves)
            row["artifact_sha256"] = dict(masks=hashlib.sha256(masks).hexdigest(),
                                          profiles=hashlib.sha256(curves).hexdigest())
            if tamper == "hash":
                row["artifact_sha256"]["masks"] = "0" * 64
            z.writestr("run/phase4a_4a3_dev.json", json.dumps(dict(records=[row])))
    if profiles:
        return path, None
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(dict(records=[row])))
    return path, checkpoint


@pytest.mark.parametrize("profiles", [True, False])
def test_archive_coverage_and_privacy(tmp_path, profiles):
    path, checkpoint = _fixture(tmp_path, profiles=profiles)
    before = set(tmp_path.iterdir())
    result = audit(path, checkpoint)
    assert "example" not in json.dumps(result)
    assert result["reference_and_oracle_ef_checks"] == 8
    assert result["class_frames"] == result["hidden_class_frames"] == 12
    assert result.get("automatic_ef_checks", 0) == (8 if profiles else 0)
    assert result.get("verified_artifact_hashes", 0) == (2 if profiles else 0)
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("key", ["frames", "counts", "value", "distance", "hash"])
def test_reject_inconsistent_archives(tmp_path, key):
    path, _ = _fixture(tmp_path, tamper=key)
    with pytest.raises(ValueError):
        audit(path)
