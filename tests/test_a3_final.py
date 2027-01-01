"""AI-assisted: regression checks on the paired A3 score exports, without GPU inference."""

import copy
import json

import numpy as np
import pytest
from docs.research import a3_evidence as ev
from docs.research import check_a3_final as final
from docs.research import check_phase_a3 as audit
from scipy.stats import binomtest


@pytest.fixture(scope="module")
def checked():
    return final.load()


def test_equal_pair_sets_and_exact_extension(checked):
    data, _ = checked
    records = data["records"]
    orig = json.loads(audit.RESULTS_JSON.read_bytes())
    assert records[ev.R8] == orig["records"][ev.R8]
    assert len(records[ev.R8]) == len(records[ev.R12]) == 15
    assert len(data["continuation"]) == 6
    assert all(records[ev.R12][k] == r for k, r in orig["records"][ev.R12].items())
    for label, count in (("prescan", 6), ("fallback", 6), ("pooled", 12)):
        pair = ev.same_records(records, label)
        assert len(pair["files"]) == count
        assert pair["change"]["mean"] == pytest.approx(pair["H"]["mean"] - pair[ev.PM]["mean"])
        assert data["summaries"][ev.R12][label]["status"] == "secondary_only"
    assert data["summaries"][ev.R8]["prescan"]["status"] == "inconclusive"
    assert pair["change"]["wins_pos"] == 10
    assert pair["change"]["mean"] == pytest.approx(1.6866688, abs=1e-6)


def test_extension_blocks_edits_to_old_or_new_cases():
    seed = json.loads(audit.RESULTS_JSON.read_bytes())
    ext = json.loads(final.EXTENSION.read_bytes())
    name = next(iter(seed["records"][ev.R12]))
    new = next(iter(ext["added"]))
    ext["added"][name] = ext["added"].pop(new)
    with pytest.raises(ValueError, match="Wrong R12 additions"):
        final.combine(seed, ext)
    ext["added"][new] = ext["added"].pop(name)
    ext["added"][new]["scores"]["H"]["valK"] += 1e-12
    with pytest.raises(ValueError, match="SHA-256"):
        final.combine(seed, ext)
    with pytest.raises(ValueError, match="Duplicate field"):
        json.loads('{"records": 1, "records": 2}', object_pairs_hook=final.unique)


def test_budget_and_reproducible_tables(checked):
    data, cohort = checked
    r = copy.deepcopy(ev.rows(data["records"][ev.R12])[0])
    r["costs"]["QT"]["steps"] -= 1
    with pytest.raises(ValueError, match="PCG budget"):
        final.check_budgets(r)
    blocks = final.tables(data, cohort)
    report = final.REPORT.read_text(encoding="utf-8")
    final.verify_report(report, blocks)
    final.verify_report(
        (final.HERE / "A3_AC_PENALTY.md").read_text(encoding="utf-8"),
        {"trace": final.trace_rows(data["records"])},
    )
    with pytest.raises(ValueError, match="Stale paired"):
        final.verify_report(report.replace(blocks["paired"][0], "| edited |"), blocks)
    with pytest.raises(ValueError, match="duplicate"):
        final.verify_report(report + "\n<!-- A3 rss -->", blocks)


def test_rss_contrasts_and_fac_influence_have_different_signs(checked):
    r = checked[0]["records"][ev.R12]
    g = ev.rows(r)
    gap = ev.diff(g, ev.PM, ev.RSS)
    qt = ev.values(g, "QT", ev.RSS) - ev.values(g, ev.PM, ev.RSS)
    np.testing.assert_allclose(gap, ev.diff(g, "QT", ev.RSS) + qt)
    assert gap.mean() == pytest.approx(2.0916, abs=5e-5)
    assert qt.mean() == pytest.approx(1.7562, abs=1e-4)
    assert binomtest(int((gap > 0).sum()), len(gap)).pvalue == pytest.approx(0.14599609375)
    assert sum(ev.diff(ev.rows(r, myo=False), ev.PM, final.ROI) > 0) == 15
    scores, loo = final.influence(g, final.FAC)
    assert scores["mean"] < 0 < scores["median"] and scores["wins_pos"] == 10
    assert all(ev.diff(ev.rows(r, "prescan"), ev.PM, final.FAC) > 0)
    assert min(final.influence(g, ev.RSS)[1].values()) > 1.68
    assert max(loo, key=loo.get) == "fs_0045_3T.h5"
    assert loo["fs_0045_3T.h5"] == pytest.approx(2.4445, abs=5e-5)
    for name, v in loo.items():
        rest = [row for row in g if row["file"] != name]
        assert ev.diff(rest, ev.PM, final.FAC).mean() == pytest.approx(v)


def test_band_decomposition_and_guardrails(checked):
    records = checked[0]["records"]
    for r in records.values():
        g = ev.rows(r)
        c = ev.error_contributions(g)
        assert list((c > 0).sum(axis=0)) == [8, 12, 12, 12]
        assert np.all(ev.diff(g, "D", ev.SENSE) > 0)
        assert np.all(ev.diff(g, "F36", ev.SENSE) > 0)
        assert np.all(ev.diff(g, "D", "myo_boundary_mag_rmse") < 0)
        assert np.all(ev.diff(g, "D", "myo_boundary_complex_rmse") < 0)
    g = ev.rows(records[ev.R12])
    np.testing.assert_allclose(c.mean(axis=0), [0.47, 13.27, 3.82, 17.55], atol=0.005)
    assert sum(ev.diff(g, "QT", ev.SENSE) > 0) == 11
    assert sum(ev.diff(g, "D", "valK") < 0) == 11
