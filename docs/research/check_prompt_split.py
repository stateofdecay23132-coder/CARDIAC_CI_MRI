"""AI-assisted: aggregate a pinned public file list. Never download scans or weights."""

import argparse
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .cmr24_inventory import WITHDRAWN_SAX
else:
    from cmr24_inventory import WITHDRAWN_SAX

REV = "934eeda6d4d18cd39e406fa1eee9e1f70603cb5e"
SHA = "2be2e995e394bb80c5224d144d4ad97fa9ea400f2349964bfc0a963efa31feb6"
URL = f"https://raw.githubusercontent.com/hellopipu/PromptMR-plus/{REV}/configs/data_split/cmr24-cardiac.json"


def counts(data, *, omit_withdrawn_sax=False):
    groups = {}
    for group in ("train", "val"):
        rows = []
        for name in data[group]:
            m = re.fullmatch(rf"cmrxrecon2024/{group}/(P[0-9]+)_(.+)\.h5", name)
            if m is None:
                raise ValueError("Unexpected file name structure")
            rows.append(m.groups())
        unique = set(rows)
        if len(rows) != len(unique):
            raise ValueError("Duplicate file")
        if omit_withdrawn_sax:
            unique -= {(p, "cine_sax") for p in WITHDRAWN_SAX}
        groups[group] = unique
    train, valid = groups["train"], groups["val"]
    sax = {p for p, sequence in valid if sequence == "cine_sax"}
    return {
        "train_files": len(train),
        "val_files": len(valid),
        "same_file": len(train & valid),
        "train_sax": sum(s == "cine_sax" for _, s in train),
        "val_sax": len(sax),
        "val_sax_prefix_in_train_sax": len(sax & {p for p, s in train if s == "cine_sax"}),
        "val_sax_prefix_in_train_cine": len(sax & {p for p, s in train if s.startswith("cine_")}),
        "val_sax_prefix_in_train_any": len(sax & {p for p, _ in train}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="Existing cmr24-cardiac.json from " + REV)
    src.add_argument("--fetch-list", action="store_true", help="Fetch only the 66 kB public JSON")
    args = parser.parse_args()
    if args.file is not None:
        raw = args.file.read_bytes()
    else:
        import urllib.request

        with urllib.request.urlopen(URL, timeout=20) as response:
            raw = response.read(100_000)
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Different split file")
    data = json.loads(raw)
    results = {
        "published": counts(data),
        "omitting_two_withdrawn_sax_only": counts(data, omit_withdrawn_sax=True),
    }
    print(json.dumps(results, indent=2))
    print("File-name overlaps only. Patient identity and training exposure are unverified.")


if __name__ == "__main__":
    main()
