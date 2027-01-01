"""AI-assisted: exercise CPU staging and Drive recovery without any inference or network."""

import io
import json
import zipfile

import numpy as np
import pytest
from scripts import a3_inputs as inputs
from scripts import complete_a3_12x as resume

from inr4d.data.ocmr import OCMRSlice


def test_seed_and_original_masks():
    data, todo = resume.seed_data()
    assert [name.split("_")[1] for name in todo] == ["0068", "0069", "0074", "0095", "0146", "0150"]
    records = data["records"]
    for name, record in records[resume.R12].items():
        resume.validate_record(record, records[resume.R8][name])
    with pytest.raises(ValueError, match="mask"):
        resume.validate_record(dict(record, mask_sha256="stale"), records[resume.R8][name])
    with pytest.raises(ValueError, match="Arm missing"):
        resume.validate_record(dict(record, scores={}), records[resume.R8][name])
    with pytest.raises(ValueError, match="h5_sha256"):
        resume.validate_record(dict(record, h5_sha256="changed"), records[resume.R8][name])
    strata = resume.stratify(records[resume.R8], 8)
    assert (strata["prescan"]["n_valid_myo"], strata["prescan"]["status"]) == (6, "inconclusive")
    assert strata["pooled"]["n_valid_myo"] == 12
    assert strata["pooled"]["status"] == strata["fallback"]["status"] == "exploratory"
    assert all("passes_a3_go" not in r for r in strata.values())


@pytest.mark.parametrize("prescan", [False, True])
def test_lossless_slice_cache(tmp_path, prescan):
    k = np.full((2, 4, 4, 3), 2 + 3j, np.complex64)
    k[:, 1, :, 2] = 0
    noise = np.arange(40, dtype=np.complex64).reshape(2, 20) if prescan else None
    sl = OCMRSlice(k, noise, {"spacing_yx_mm": (1.7, 1.4)})
    ref = {
        "file": "scan.h5",
        "shape": list(k.shape),
        "has_noise_prescan": prescan,
        "ky_support_frac": 1.0,
        "h5_sha256": "digest",
        "slice_idx": 3,
    }
    path = tmp_path / "scan.npz"
    desc = inputs.pack_slice(sl, ref, path)
    assert desc["missing_ky_per_frame"] == [0, 0, 1]
    restored = inputs.unpack_slice(path, ref, desc)
    np.testing.assert_array_equal(restored.kspace, k)
    np.testing.assert_array_equal(restored.noise_samples, noise)
    assert restored.meta["spacing_yx_mm"] == sl.meta["spacing_yx_mm"]
    with pytest.raises(ValueError, match="Wrong source"):
        inputs.unpack_slice(path, dict(ref, slice_idx=4), desc)
    with pytest.raises(ValueError, match="Changed prescan"):
        inputs.validate_slice(sl, dict(ref, has_noise_prescan=not prescan))
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Corrupt slice"):
        inputs.unpack_slice(path, ref, desc)


def test_download_resumes_partial_file(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    path.write_bytes(b"first")

    def read(request, timeout):
        assert request.headers["Range"] == "bytes=5-"
        stream = io.BytesIO(b"end")
        stream.status = 206
        stream.headers = {"Content-Range": "bytes 5-7/8", "Content-Length": "3"}
        return stream

    monkeypatch.setattr(inputs.urllib.request, "urlopen", read)
    inputs.download("https://example.invalid/", path)
    assert path.read_bytes() == b"firstend"


def test_no_download_on_gpu_or_with_missing_checkpoint(tmp_path, monkeypatch):
    data, todo = resume.seed_data()
    monkeypatch.setattr(resume.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inputs, "prepare_models", lambda *_: pytest.fail("touched network"))
    with pytest.raises(ValueError, match="CPU runtime"):
        resume.prepare(tmp_path, todo, {})
    with pytest.raises(ValueError, match="CPU preparation"):
        resume.compute(tmp_path, data, todo, {})
    inputs.write_json(tmp_path / resume.PREP, {"config": {"git_sha": "old"}})
    with pytest.raises(ValueError, match="Changed code"):
        resume.compute(tmp_path, data, todo, {})
    with zipfile.ZipFile(tmp_path / inputs.SOURCE, "w") as archive:
        archive.writestr("models/promptmr.py", "changed")
    with pytest.raises(ValueError, match="source mismatch"):
        inputs.verified_source(tmp_path / inputs.SOURCE, tmp_path / "model")
    assert not (tmp_path / "model").exists()


def test_interruption_and_resume_only_missing_records(tmp_path, monkeypatch):
    # Hide two *existing* R12 results in a test copy. Never invent the six absent results.
    data, _ = resume.seed_data()
    r12 = data["records"][resume.R12]
    r8 = data["records"][resume.R8] = {f: data["records"][resume.R8][f] for f in r12}
    original = r12.copy()
    restore = {f: r12.pop(f) for f in list(r12)[:2]}
    todo = {f: r8[f] for f in restore}
    config = {"revision": 1}
    cache = tmp_path / "inputs"
    cache.mkdir()
    slices = {}
    for name, ref in todo.items():
        path = cache / (name + ".npz")
        path.write_bytes(name.encode())
        slices[name] = {
            "sha256": inputs.sha(path),
            "source": ref["h5_sha256"],
            "index": ref["slice_idx"],
        }
    inputs.write_json(tmp_path / resume.PREP, {"config": config, "slices": slices})
    monkeypatch.setattr(resume.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(resume.torch.cuda, "get_device_name", lambda _: "test device")
    monkeypatch.setattr(inputs, "load_local_models", lambda *args: (object(), object()))
    monkeypatch.setattr(inputs, "unpack_slice", lambda *args: None)
    calls = []

    def replay(sl, name, digest, accel, dev, **options):
        assert options["slice_idx"] == r8[name]["slice_idx"] and digest == r8[name]["h5_sha256"]
        assert accel == 12 and options["include_clinical"] and options["include_synergy"]
        calls.append(name)
        if len(calls) == 2:
            raise InterruptedError("runtime restart")
        return restore[name]

    monkeypatch.setattr(resume.a3, "evaluate_loaded_slice", replay)
    with pytest.raises(InterruptedError):
        resume.compute(tmp_path, data, todo, config)
    assert not (tmp_path / resume.BUNDLE).exists()
    resume.compute(tmp_path, data, todo, config)
    first, second = list(todo)
    assert calls == [first, second, second]
    out = tmp_path / resume.BUNDLE
    result = json.loads(out.read_bytes())
    assert result["records"] == {resume.R8: r8, resume.R12: original}
    assert all(s["status"] == "secondary_only" for s in result["summaries"][resume.R12].values())
    assert set(result["continuation"]) == set(todo)
    monkeypatch.setattr(resume.torch.cuda, "is_available", lambda: False)
    digest = inputs.sha(out)
    resume.compute(tmp_path, data, todo, config)
    assert inputs.sha(out) == digest and len(calls) == 3
    part = tmp_path / (first + ".result.json")
    checkpoint = json.loads(part.read_bytes())
    checkpoint["record"]["accel"] = 8
    inputs.write_json(part, checkpoint)
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        resume.compute(tmp_path, data, todo, config)
