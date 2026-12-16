"""Identity and integrity checks shared by the two resumable Phase 3 runners."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import subprocess
from datetime import datetime, timezone

import numpy as np
import scipy
import torch


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _python_digest(base):
    base = Path(base)
    return _digest({str(f.relative_to(base)): file_sha256(f)
                    for f in sorted(base.rglob("*.py"))})


def source_revision():
    # The downloadable Colab export verifies a git archive, then records its commit.
    if (ROOT / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    revision = (ROOT / ".phase3-revision").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid Phase 3 archive revision")
    return revision


def provenance(args, dev, part, config, *, promptmr=False, nnunet=False):
    """Fingerprint inputs that affect the experiment, including uncommitted source edits."""
    info = {
        "part": part,
        "git_sha": source_revision(),
        "source_sha256": [_python_digest(ROOT / folder) for folder in ("src/inr4d", "scripts")],
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "config": config,
        "device": str(dev),
        "versions": [str(torch.__version__), np.__version__, scipy.__version__],
        "phase2_sha256": file_sha256(args.retro_raw_json),
        "phase3a_sha256": file_sha256(args.downstream_raw_json),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if promptmr:
        cache = Path(args.promptmr_cache)
        info["promptmr_ckpt_sha256"] = file_sha256(cache / "promptmr-plus-cmr24.ckpt")
        info["promptmr_code_sha256"] = _python_digest(cache / "PromptMR-plus")
    if nnunet:
        info["nnunet_ckpt_sha256"] = file_sha256(args.nnunet_ckpt)
    return info


def seal(payload):
    """Bind records (including their mask hashes) to the provenance they were produced with."""
    return {**payload, "checkpoint_sha256": _digest(payload)}


def resume(path, expected):
    path = Path(path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    checksum = payload.pop("checkpoint_sha256", None)
    if checksum != _digest(payload):
        raise ValueError(f"Legacy or damaged checkpoint {path}. Use a separate --out-dir.")
    actual = payload["provenance"]
    changed = sorted(k for k in set(actual) | set(expected)
                     if k != "timestamp_utc" and _digest(actual.get(k)) != _digest(expected.get(k)))
    if changed:
        raise ValueError(f"Incompatible checkpoint {path} ({', '.join(changed)}). Use a separate --out-dir.")
    return payload
