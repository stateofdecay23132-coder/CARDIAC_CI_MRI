import json

import numpy as np
import pytest
import torch

from scripts import audit_phase3i as audit
from scripts import phase3i_sure_harmonic as p
from scripts import run_phase3h as h


def test_decomposition_is_the_actual_complex_splice():
    rng = np.random.default_rng(12)
    images = [rng.normal(size=(12, 16, 8))+1j*rng.normal(size=(12, 16, 8))
              for _ in range(3)]
    a, b, ref = images

    def scores(x):
        return h.signal_scores(x, abs(ref), ref, (1, 11, 2, 15, 6, 8))

    s = audit.decompose(scores(a), scores(b))
    assert s["splice_db"] == pytest.approx(
        scores(p.combine(a, b, 1))["complex_psnr"] - scores(a)["complex_psnr"], abs=1e-12)
    with pytest.raises(ValueError):
        audit.components(dict(complex_psnr=30, dynamic_complex_psnr=20))


def test_same_endpoint_powers_allow_opposite_mixing_decisions():
    # With equal mean errors and the same two reported MSEs, aligning vs
    # opposing the dynamic errors reverses the benefit of a small correction.
    err = np.array([1., -1.])
    x = dict(complex_psnr=0., dynamic_complex_psnr=0.)
    y = dict.fromkeys(x, -10*np.log10(4.))
    assert audit.decompose(x, y)["rho_limit"] == pytest.approx(.5)
    aligned, opposite = (np.mean((.8*err+.2*factor*err)**2) for factor in (2, -2))
    assert aligned > 1 > opposite


def test_control_masks_and_seal(tmp_path):
    rows = audit.control.cases()
    prov = dict(source=audit.SOURCE, scans=[r["data_sha256"] for r in rows], acceleration=8)
    data = dict(provenance=prov, results={}, complete=True)
    for row in rows:
        # Identical synthetic endpoints isolate the holdout geometry calculation.
        scores = {k: row["methods"][k] for k in ("fista", "harmonic")}
        scores.update(sure=scores["harmonic"], vamp=scores["fista"])
        data["results"][row["field_group"]] = dict(full=scores, validation=scores)
    path = tmp_path / "control.json"
    path.write_text(json.dumps(h.protocol.seal(data)))
    result = list(audit.audit(path))
    assert [(r["held"], r["repeated"], r["contrasts"]) for r in result] == [
        (11, 7, 7), (11, 1, 1), (11, 7, 8)]
    assert [(r["inner_train"], r["inner_full"]) for r in result] == [(56, 63), (15, 16), (41, 48)]
    assert all(r["splice_db"] == 0 for r in result)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="damaged"):
        list(audit.audit(path))


def test_real_fit_has_no_access_to_held_data():
    rng = np.random.default_rng(4)
    shape = (2, 24, 24, 8)
    raw = (rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(np.complex64)
    raw[:, 12, 12] += 100
    support = np.zeros(shape[1:], dtype=bool)
    support[10:14] = True
    support[::3, :, ::2] = True
    support[1::3, :, 1::2] = True
    dev = torch.device("cpu")
    a, fit, w, maps = p.reconstruct(raw, None, support, dev)
    assert len(p.inner_blocks(support)) == 4 and 0 <= fit["alpha"] <= 1
    poison = np.where(support, raw, np.complex64(np.nan+1j*np.nan))
    b, fit2, w2, maps2 = p.reconstruct(poison, None, support, dev)
    np.testing.assert_array_equal(w, w2)
    np.testing.assert_array_equal(maps, maps2)
    assert fit == fit2
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    # Perturb a calibration line. Its own fold's whitening, Walsh maps and two
    # pilots must be unchanged, while its validation target is allowed to move.
    held = p.inner_blocks(support)[0]
    keep = support & ~held
    x, w0, s0, y0, v0 = p.pilots(raw, None, keep, dev)
    x2, w1, s1, y1, v1 = p.pilots(np.where(held, np.nan, raw), None, keep, dev)
    np.testing.assert_array_equal(w0, w1)
    np.testing.assert_array_equal(s0, s1)
    np.testing.assert_array_equal(y0, y1)
    assert v0 == v1
    for k in x:
        np.testing.assert_array_equal(x[k], x2[k])


def test_outer_split_and_reference_separation(monkeypatch):
    raw, noise, clean = p.cine(True, 48, 36, 8, 2, 3)
    mask, _ = h.make_vista_kt_mask(*raw.shape[1:], accel=8)
    train, val = h.val_split(mask)
    assert not p.inner_blocks(mask)
    seen = []
    original = p.reconstruct

    def record(k, n, support, dev):
        seen.append(support)
        return original(k, n, support, dev)

    monkeypatch.setattr(p, "reconstruct", record)
    result = p.evaluate(raw, noise, clean)
    np.testing.assert_array_equal(seen, [train, mask])
    assert not np.any(seen[0] & val)
    assert result["validation"]["alpha"] == result["full"]["alpha"] == 0.
    assert result["scores"]["harmonic"] == result["scores"]["hybrid"]
    assert set(result["scores"]) == {"fista", "harmonic", "sure", "hybrid", "coupled"}
    for scores in result["scores"].values():
        assert all(np.isfinite(v) for v in scores.values())
