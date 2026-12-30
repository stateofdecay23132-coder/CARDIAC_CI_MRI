"""AI-assisted: exercise the small, offline, archived-evidence checks."""

import json
from pathlib import Path

import pytest
from docs.research import archive_profile as profile
from docs.research import check_pilots


def test_joint_metrics_keep_their_direction_and_ties():
    # Signed deltas, positive means improvement. The sixth item is x-t.
    result = profile.summary(
        [
            (1, 1, 1, 1, 1, -1),
            (1, 1, 1, -1, 1, 0),
            (-1, 1, 1, -1, 1, 1),
            (1, 1, 0, 1, 1, 1),
        ]
    )
    assert result["joint"] == 1
    assert result["ties"] == [0, 0, 1, 0, 0, 1]
    assert result["discordant"] == (2, 1, 2, 1)


def test_archive_matches_json_and_report():
    data = profile.pairs()
    locked = json.loads((profile.LOCK / "phase3h_raw.json").read_bytes())["records"]
    for regime, rows in data.items():
        subset = [r for r in locked if r["file"] not in profile.EXCLUDED and r["regime"] == regime]
        for (_, diff), case in zip(rows, sorted(subset, key=lambda r: r["file"]), strict=True):
            h = case["methods"]["harmonic"]
            f = case["methods"]["fista"]
            for key, d in zip(profile.KEYS, diff, strict=True):
                sign = -1 if key in {"sense_hfen_roi", "val_k_res"} else 1
                assert d == sign * (h[key] - f[key])
    report = Path(profile.__file__).with_name("ARCHIVE_PROFILE_RU.md").read_text(encoding="utf-8")
    assert "\n".join(profile.tables(data)) in report


def test_pilot_tables_and_decisions(monkeypatch):
    check_pilots.audit()
    read = check_pilots.read_tables

    def stale(path):
        rows = read(path)
        if path.name == "MECHANISM_RESULTS_RU.md":
            rows["0151", "U"][-2] = "−0,000105"
        return rows

    monkeypatch.setattr(check_pilots, "read_tables", stale)
    with pytest.raises(ValueError, match="A2 0151 U"):
        check_pilots.audit()


def test_split_counts_distinguish_series_and_prefix():
    from docs.research.check_prompt_split import counts

    train = ["cmrxrecon2024/train/P001_cine_lax.h5", "cmrxrecon2024/train/P002_T1map.h5"]
    val = [f"cmrxrecon2024/val/P00{i}_cine_sax.h5" for i in (1, 2, 3)]
    out = counts({"train": train, "val": val})
    assert out["same_file"] == out["val_sax_prefix_in_train_sax"] == 0
    assert out["val_sax_prefix_in_train_cine"] == 1
    assert out["val_sax_prefix_in_train_any"] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        counts({"train": train * 2, "val": val})


def test_withdrawals_pertain_to_training_release_sax_only():
    from docs.research.check_prompt_split import counts

    train = [f"cmrxrecon2024/train/{f}.h5" for f in ["P109_cine_sax", "P109_cine_lax"]]
    val = [f"cmrxrecon2024/val/{f}.h5" for f in ["P100_cine_sax", "P109_cine_sax"]]
    data = {"train": train, "val": val}
    original = counts(data)
    restricted = counts(data, omit_withdrawn_sax=True)
    assert (original["train_sax"], original["val_sax"]) == (1, 2)
    assert restricted["train_sax"] == restricted["val_sax"] == 0
    assert restricted["train_files"] == 1
    assert counts(data) == original


def test_inventory_counts_sizes_only_and_never_authorizes_use(tmp_path, monkeypatch):
    import sys

    from docs.research import cmr24_inventory as inv

    root = tmp_path.joinpath(*inv.TREE)
    for code in ("P004", "P100", "P109", "P110", "P120", "P130", "P150", "P160"):
        (root / code).mkdir(parents=True)
    for code in ("P004", "P100", "P109", "P110"):
        (root / code / "cine_sax.mat").write_bytes(b"fixture")
    (root / "P004" / "cine_lax.mat").write_bytes(b"unused")
    (root / "P120" / "cine_sax.mat").touch()
    (root / "P130" / "cine_sax.mat").symlink_to(root / "P004" / "cine_sax.mat")
    (root / "P150" / "cine_sax.mat").hardlink_to(root / "P109" / "cine_sax.mat")
    (root / "P170").symlink_to(root / "P004", target_is_directory=True)
    extra = tmp_path / "more.txt"
    extra.write_text("P110\n", encoding="utf-8")
    real_open = Path.open

    def no_open(path, *args, **kwargs):
        assert path == extra, "No scan may be opened for a directory inventory"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_open)
    r = inv.inventory(root, {"P110"})
    assert r["status"] == "review_inventory"
    assert r["candidate_files"] == 1 and r["candidate_bytes"] == 7
    assert r["excluded_sax_present"] == 3
    assert r["folders_without_sax"] == r["unexpected_entries"] == r["hard_link_repeats"] == 1
    assert r["empty_or_nonregular_sax"] == 2
    assert not r["ready_to_run"] and not r["contents_checked"] and not r["participants_verified"]
    with pytest.raises(ValueError):
        inv.inventory(root.parent)
    with pytest.raises(ValueError):
        inv.inventory(root, ["P4"])
    monkeypatch.setattr(
        sys, "argv", ["inventory", "--full-sample", str(root), "--extra-exclusions", str(extra)]
    )
    assert inv.main() == 2


def test_clean_inventory_reports_no_identifiers(tmp_path, monkeypatch, capsys):
    import sys

    from docs.research import cmr24_inventory as inv

    root = tmp_path.joinpath(*inv.TREE)
    (root / "P023").mkdir(parents=True)
    (root / "P023" / "cine_sax.mat").write_bytes(b"local")
    monkeypatch.setattr(sys, "argv", ["inventory", "--full-sample", str(root)])
    assert inv.main() == 0
    printed = capsys.readouterr().out
    assert str(tmp_path) not in printed and "P023" not in printed
    result = json.loads(printed)
    assert result["candidate_files"] == 1 and result["candidate_bytes"] == 5
    assert result["status"] == "inventory_only" and not result["ready_to_run"]
