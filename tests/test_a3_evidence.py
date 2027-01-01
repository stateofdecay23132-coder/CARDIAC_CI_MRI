"""AI-assisted: test the independent evidence checks using only real archived score records."""

import copy
import json

import pytest
from docs.research import a3_evidence as ev
from docs.research import check_phase_a3 as check
from scripts import complete_a3_12x as run


def test_corrupt_secondary_interval_and_bands_are_detected():
    seed, _ = run.seed_data()
    rows = seed["records"][ev.R8]
    stats = seed["summaries"][ev.R8]
    original = ev.summarize(rows, 8, historical=True)
    ev.compare(stats, original)
    stats["paired_H_minus"]["QT"]["myo_hfen"]["ci95"][1] += 0.001
    with pytest.raises(ValueError, match="QT/myo_hfen/ci95/1"):
        ev.compare(stats, original)
    md = ev.rows(rows)[0]["mechanistic"]
    md["per_harmonic_myo_mse_D"]["low_k1_3"] *= 0.9
    with pytest.raises(ValueError, match="Band energy mismatch"):
        check.check_records(seed["records"], json.loads(check.COHORT.read_bytes()))


def test_paired_composition_and_eligibility():
    records = run.seed_data()[0]["records"]
    g = ev.summarize(records[ev.R8], 8, "prescan")
    assert all(ev.gates(g)) and g["status"] == "inconclusive" and g["n_valid_myo"] == 6
    with pytest.raises(ValueError, match="No 12x decision"):
        ev.gates(ev.summarize(records[ev.R12], 12))
    strict, fallback, pooled = (
        ev.same_records(records, label) for label in ("prescan", "fallback", "pooled")
    )
    assert len(strict["files"]) == len(fallback["files"]) == 4
    assert len(pooled["files"]) == 8
    for s in (strict, fallback, pooled):
        assert s["change"]["mean"] == pytest.approx(s["H"]["mean"] - s["PromptMR+"]["mean"])
    assert strict["gap12"]["mean"] == pytest.approx(-0.058, abs=0.001)
    assert fallback["gap12"]["mean"] == pytest.approx(4.785, abs=0.001)
    records[ev.R12][strict["files"][0]]["slice_idx"] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        ev.same_records(records)


def test_replay_archive_subset_and_check_continuation(tmp_path):
    # Test the entire export/read-back path by withholding two known 12x records in memory.
    seed, _ = run.seed_data()
    r12 = seed["records"][ev.R12]
    r8 = seed["records"][ev.R8] = {f: seed["records"][ev.R8][f] for f in r12}
    cohort = json.loads(check.COHORT.read_bytes())
    cohort["records"] = [r for r in cohort["records"] if r["file"] in r12]
    todo = {f: r8[f] for f in list(r12)[:2]}
    saved = {
        f: {
            "record": r12.pop(f),
            "environment": dict.fromkeys(
                ("gpu", "torch", "python", "numpy", "scipy", "cuda"), "test"
            ),
        }
        for f in todo
    }
    state = {
        "config": check.R24_CONFIG,
        "slices": {
            f: {
                "source": r["h5_sha256"],
                "sha256": "0" * 64,
                "index": r["slice_idx"],
                "missing_ky_per_frame": [0] * r["shape"][-1],
                "noise_samples_per_coil": 16 if r["has_noise_prescan"] else 0,
            }
            for f, r in todo.items()
        },
    }
    run.finish(tmp_path, seed, todo, state, saved)
    result = json.loads((tmp_path / run.BUNDLE).read_bytes())
    check.check_continuation(result, seed, cohort)
    tampered = copy.deepcopy(result)
    tampered["records"][ev.R12][next(iter(r12))]["scores"]["H"]["valK"] += 0.01
    with pytest.raises(ValueError, match="Original R12 record changed"):
        check.check_continuation(tampered, seed, cohort)
    result["records"][ev.R12][next(iter(todo))]["mask_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Unexpected sampling geometry"):
        check.check_continuation(result, seed, cohort)


def test_error_decomposition_uses_one_denominator_per_record():
    import numpy as np

    def row(d, h):
        return {
            "mechanistic": {
                f"per_harmonic_myo_mse_{arm}": dict(zip(ev.BANDS, energy, strict=True))
                for arm, energy in [("H", h), ("D", d)]
            }
        }

    # The first record loses on DC but gains on both AC bands. The two records have
    # different total D energies, so taking a ratio of pooled errors would be wrong.
    g = [row((1, 3, 6, 10), (2, 2, 4, 8)), row((10, 40, 50, 100), (10, 50, 40, 100))]
    values = ev.error_contributions(g)
    np.testing.assert_allclose(values, [[-10, 10, 20, 20], [0, -10, 10, 0]])
    assert values[:, -1].mean() == 10
    g[0]["mechanistic"]["per_harmonic_myo_mse_D"]["total"] = 11
    with pytest.raises(ValueError, match="Non-additive"):
        ev.error_contributions(g)
    r8 = run.seed_data()[0]["records"][ev.R8]
    real = ev.error_contributions(ev.rows(r8))
    np.testing.assert_allclose(real.mean(axis=0), [0.137, 8.189, 7.333, 15.659], atol=0.001)
    assert np.all(real[:, 1:] > 0) and (real[:, 0] < 0).sum() == 4
