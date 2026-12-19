"""Tiny, offline paired pilot with real data plumbing and no trained inference."""

import hashlib
import json
import sys
import zipfile
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from scripts import phase432_pilot as pilot
from scripts import run_phase4a_4a3 as runner


def test_pilot_selection_is_fixed_by_vendor_and_header():
    cases = [
        SimpleNamespace(vendor=v, case_id=str(i))
        for i, v in enumerate(
            ["GE", "SIEMENS", "Philips Medical Systems", "Canon", "GE MEDICAL SYSTEMS", "GE"]
        )
    ]
    picked = pilot.select_cases(cases, lambda c: 30 if c.case_id == "0" else 25)
    assert [c.case_id for c in picked] == ["4", "2", "1"]
    with pytest.raises(ValueError, match="Missing eligible"):
        pilot.select_cases(cases, lambda _: 30)


@pytest.mark.parametrize("paired_refit", [False, True])
def test_drive_pilot_and_resume(tmp_path, monkeypatch, paired_refit):
    inputs = tmp_path / "phase431/inputs"
    cache = inputs / "mnms"
    cache.mkdir(parents=True)
    weights = inputs / "nnunet" / pilot.MEMBER
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"fixture")
    monkeypatch.setattr(pilot, "NN_SHA", hashlib.sha256(weights.read_bytes()).hexdigest())
    affine = np.diag([1.0, 1.0, 8.0, 1.0])
    labels = np.zeros((16, 16, 4, 25), np.uint8)
    labels[2:5, 2:5, :, :] = 1
    labels[3:6, 6:9, :, :] = 2
    labels[4:8, 9:12, :, :] = 3
    labels[2, 2, :, 10] = 0
    labels[4, 9, :, 10] = 0
    expert = labels.copy()
    expert[:, :, :, 1:10] = 0
    expert[:, :, :, 11:] = 0
    expert = np.array([0, 3, 2, 1], dtype=np.uint8)[expert]
    meta = ["External code,VendorName,Centre"]
    signature = []
    for i, v in enumerate(pilot.VENDORS):
        cid = "X" + str(i)
        d = cache / cid
        d.mkdir()
        signature.append(["mnms1_" + cid, v, "1", "mnms1"])
        meta.append(f"{cid},{v},1")
        raw = np.random.default_rng(i).random(labels.shape, dtype=np.float32)
        nib.save(nib.Nifti1Image(raw, affine), d / (cid + "_sa.nii"))
        nib.save(nib.Nifti1Image(expert, affine), d / (cid + "_sa_gt.nii"))
    (cache / "data.csv").write_text("\n".join(meta))
    manifest = tmp_path / "files.json"
    manifest.write_text(
        json.dumps(
            {str(f.relative_to(cache)): f.stat().st_size for f in cache.rglob("*") if f.is_file()}
        )
    )
    monkeypatch.setattr(pilot, "FILES", manifest)
    monkeypatch.setattr(pilot, "COHORT", runner._cohort_sha256(signature))
    argv = ["pilot", str(tmp_path)] + (["--paired-refit"] if paired_refit else [])
    monkeypatch.setattr(sys, "argv", argv)
    pilot.main()
    assert not (tmp_path / "phase432").exists()
    assert not (tmp_path / "phase434").exists()
    monkeypatch.setattr(pilot.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pilot.torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(pilot.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner, "_current_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(runner, "ensure_nnunet_acdc_2d_checkpoint", lambda **kwargs: str(weights))
    monkeypatch.setattr(runner, "load_nnunet_acdc_2d", lambda **kwargs: object())
    monkeypatch.setattr(
        runner, "predict_volume_4d_nnunet", lambda *args, **kwargs: {"pred": labels}
    )
    calls = []

    def fake_llr(k, *a, **kw):
        calls.append(kw["step_size"])
        return {"reconstructed": np.ones(k.shape[1:], dtype=np.complex64)}

    monkeypatch.setattr(runner, "llr_gd_fista_step_recon", fake_llr)

    def launch(cmd, check):
        assert check and cmd[2:4] == ["-m", "scripts.run_phase4a_4a3"]
        args = cmd[3:]
        args[args.index("cuda")] = "cpu"
        args[args.index("30,30")] = "1,1"
        with monkeypatch.context() as ctx:
            ctx.setattr(sys, "argv", args)
            runner.main()

    monkeypatch.setattr(pilot.subprocess, "run", launch)
    monkeypatch.setattr(sys, "argv", argv + ["--run"])
    pilot.main()
    assert calls == [0.5] * 9  # 3 patients x 3 observed sections, shared across clocks
    dest = tmp_path / ("phase434" if paired_refit else "phase432") / "paired_t25"
    assert not (tmp_path / ("phase432" if paired_refit else "phase434")).exists()
    with zipfile.ZipFile(dest / "reports.zip") as z:
        assert set(z.namelist()) == {"phase4a_4a3_dev.json", "PHASE4A_4A3_DEV_REPORT.md"}
        data = json.loads(z.read("phase4a_4a3_dev.json"))
        paired = data["summary"]["paired_comparisons"]["multicoil_R8x"]["joint_spatiotemporal"]
        if paired_refit:
            assert data["stage"] == "4A.3.4"
            assert data["provenance"]["seg_anchor"] == "physical"
            key = "metamorphosis_magnitude_refit - metamorphosis_magnitude_physical"
            for row in data["records"]:
                a, b = (row["methods"][m] for m in key.split(" - "))
                assert a["observed_zscore"] == b["observed_zscore"]
                assert len(row["solver_diagnostics"]["refit"]) == 3
        else:
            assert data["stage"] == "4A.3.2"
            key = "metamorphosis_magnitude_physical - metamorphosis_magnitude_index"
        assert paired["psnr_roi"][key]["n_valid"] == 3
    pilot.main()
    assert len(calls) == 9
    # A partial Drive write must invalidate only the affected patient.
    next((dest / "profiles").glob("*.npz")).write_bytes(b"incomplete")
    pilot.main()
    assert len(calls) == 12
