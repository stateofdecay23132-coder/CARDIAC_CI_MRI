"""AI-assisted: count locally authorised CMRxRecon2024 SAX files without opening any scans."""

import argparse
import json
import re
import stat
from pathlib import Path

# Synapse syn57407073 wiki 627329, checked 2026-12-30. Always recheck before use.
# These exclusions apply only to cine_sax from the 2024 training release.
WITHDRAWN_SAX = frozenset({"P100", "P109"})
TREE = ("MultiCoil", "Cine", "TrainingSet", "FullSample")
CASE = re.compile(r"P[0-9]{3}")


def inventory(folder, extra=()):
    """Only directory entries and lstat sizes. Counts are files, never participants."""
    root = Path(folder).absolute()
    if root.parts[-len(TREE) :] != TREE:
        raise ValueError("Wrong data tree")
    for parent in reversed([root, *list(root.parents)[: len(TREE) - 1]]):
        if not stat.S_ISDIR(parent.lstat().st_mode):
            raise ValueError("Expected physical directories in the release")
    exclusions = WITHDRAWN_SAX.union(extra)
    if not all(CASE.fullmatch(code) for code in exclusions):
        raise ValueError("Invalid additional exclusion")

    sizes, file_keys = [], set()
    excluded = missing = unexpected = invalid = duplicate = 0
    for case in sorted(root.iterdir(), key=lambda path: path.name not in exclusions):
        if not CASE.fullmatch(case.name) or not stat.S_ISDIR(case.lstat().st_mode):
            unexpected += 1
            continue
        try:
            info = (case / "cine_sax.mat").lstat()
        except FileNotFoundError:
            missing += 1
            continue
        key = (info.st_dev, info.st_ino)
        if case.name in exclusions:
            file_keys.add(key)
            excluded += 1
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            invalid += 1
            continue
        # Catch local hard links. Distinct files can still come from the same person.
        if info.st_ino and key in file_keys:
            duplicate += 1
            continue
        file_keys.add(key)
        sizes.append(info.st_size)
    review = bool(not sizes or excluded or unexpected or missing or invalid or duplicate)
    return {
        "status": "review_inventory" if review else "inventory_only",
        "candidate_files": len(sizes),
        "candidate_bytes": sum(sizes),
        "excluded_sax_present": excluded,
        "folders_without_sax": missing,
        "unexpected_entries": unexpected,
        "empty_or_nonregular_sax": invalid,
        "hard_link_repeats": duplicate,
        "contents_checked": False,
        "participants_verified": False,
        "ready_to_run": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-sample", type=Path, required=True, help="/".join(TREE))
    parser.add_argument("--extra-exclusions", type=Path, help="Local text list, one Pnnn per line")
    args = parser.parse_args()
    try:
        codes = []
        if args.extra_exclusions is not None:
            path = args.extra_exclusions
            if path.suffix.lower() != ".txt" or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Expected an ordinary text file")
            if path.stat().st_size > 16384:
                raise ValueError("Unexpected exclusion list size")
            lines = args.extra_exclusions.read_text(encoding="utf-8-sig").splitlines()
            codes = [line.strip() for line in lines if line.strip()]
        result = inventory(args.full_sample, codes)
    except (OSError, ValueError):
        parser.error("Check the 2024 FullSample path, access and exclusion format locally.")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "inventory_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
