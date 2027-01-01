"""AI-assisted: complete only the missing secondary R23 records on an independent Drive."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy
import torch
from docs.research import check_phase_a3 as audit
from scripts import a3_inputs as inputs
from scripts import run_phase_a3_ocmr_validation as a3
from scripts.a3_inputs import require, write_json

R8, R12 = "R8x_vista", "R12x_vista"
PREP = "ready.json"
BUNDLE = "a3_12x_completed.json"


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def seed_data():
    """The original 24 records come only from Git, never from a previous Drive run."""
    require(audit.digest(audit.RESULTS_JSON) == audit.EXPECTED_RESULTS_SHA, "Wrong R23 seed")
    require(audit.digest(audit.PROTO) == audit.EXPECTED_PROTO_SHA, "Wrong protocol")
    require(
        audit.digest(audit.COHORT)
        == "9e449e1fc89b9201897e59020a2caa20e2330f8b3e7a8c16f45258f102c98e6e",
        "Wrong cohort",
    )
    data = json.loads(audit.RESULTS_JSON.read_bytes())
    r8, r12 = data["records"][R8], data["records"][R12]
    require(len(r8) == 15 and len(r12) == 9 and set(r12) < set(r8), "Wrong R23 counts")
    todo = {f: r for f, r in r8.items() if f not in r12}
    return data, todo


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=a3.ROOT, text=True).strip()

    require(
        not git(
            "status", "--porcelain", "--untracked-files=no", "--", "src", "scripts", "docs/research"
        ),
        "Modified study files",
    )
    return {
        "seed_sha256": audit.EXPECTED_RESULTS_SHA,
        "protocol_sha256": audit.EXPECTED_PROTO_SHA,
        "git_sha": git("rev-parse", "HEAD"),
        "nn_sha256": a3.bench.NN_SHA,
        "pm_sha256": a3.bench.PM_SHA,
        "pm_source": a3.bench.PM_REV,
        "accel": 12,
        "clinical": True,
        "promptmr": True,
        "components": True,
    }


def validate_record(rec, ref):
    for key in ("file", "slice_idx", "shape", "h5_sha256", "has_noise_prescan", "ky_support_frac"):
        require(rec[key] == ref[key], f"Changed {key}: {ref['file']}")
    mask, eff = a3.make_vista_kt_mask(*ref["shape"][1:], accel=12, pe_axis=0)
    require(
        rec["accel"] == 12
        and not rec["excluded"]
        and rec["r_eff"] == eff
        and rec["mask_sha256"] == a3.bench.digest(mask),
        "Wrong 12x mask or exclusion",
    )
    require(set(rec["scores"]) == set(audit.ARMS_ORDER), "Arm missing")
    require(
        rec["myo_valid"] == ref["myo_valid"] and rec["mask_source"] == ref["mask_source"],
        "Reference segmentation status differs between accelerations. Review separately.",
    )
    if not rec["myo_valid"]:
        require(
            rec["myo_exclusion_reason"] and rec["mechanistic"] is None,
            "Missing reference exclusion",
        )
    for arm, scores in rec["scores"].items():
        keys = ["heart_roi_rss_psnr"]
        if arm != "PromptMR+":
            keys += ["sense_psnr_roi", "valK"]
        if rec["myo_valid"]:
            keys += ["myo_rss_psnr", "myo_rss_hfen"]
            if arm != "PromptMR+":
                keys += ["myo_sense_psnr", "myo_dynamic_complex_psnr", "myo_hfen"]
            require(
                set(scores.get("clinical", {})) == set(a3.bench.report.CLINICAL)
                and rec["mechanistic"]["parseval_rel_err"] <= 1e-6,
                "Missing clinical scores or Parseval mismatch",
            )
        require(
            all(scores.get(k) is not None and np.isfinite(scores[k]) for k in keys),
            f"Invalid scores for {arm}",
        )


def prepare(base, todo, config):
    cache = base / "inputs"
    cache.mkdir(exist_ok=True, parents=True)
    require(not torch.cuda.is_available(), "Use a CPU runtime for preparation")
    marker = base / PREP
    if marker.exists():
        require(json.loads(marker.read_bytes())["config"] == config, "Foreign CPU cache")
    print("CPU only. Protocol", config["protocol_sha256"], flush=True)
    print(
        f"Free GiB: scratch {shutil.disk_usage(tempfile.gettempdir()).free / 2**30:.1f} / Drive mount {shutil.disk_usage(base).free / 2**30:.1f}"
    )
    inputs.prepare_models(cache)
    desc = {}
    for name, ref in todo.items():
        desc[name] = inputs.prepare_slice(cache, ref)
        print(f"{len(desc)}/{len(todo)} verified: {name}, slice {ref['slice_idx']}", flush=True)
    state = {"config": config, "slices": desc, "numpy": np.__version__}
    if marker.exists():
        old = json.loads(marker.read_bytes())
        require(old["slices"] == desc, "Prepared input changed")
    else:
        write_json(marker, state)
    print("READY FOR GPU — 6/6 slices, 2/2 weights and model code verified. No inference run.")


def load_progress(base, todo, config):
    marker = base / PREP
    require(marker.is_file(), "CPU preparation required first on this Drive. No downloads started.")
    state = json.loads(marker.read_bytes())
    require(
        state["config"] == config and set(state["slices"]) == set(todo),
        "Changed code, configuration or slice manifest",
    )
    saved = {}
    for name, ref in todo.items():
        desc = state["slices"][name]
        require(
            desc["source"] == ref["h5_sha256"] and desc["index"] == ref["slice_idx"],
            f"Foreign slice manifest: {name}",
        )
        path = base / (name + ".result.json")
        if not path.exists():
            continue
        item = json.loads(path.read_bytes())
        require(
            item.pop("checksum") == fingerprint(item) and item["manifest"] == fingerprint(state),
            f"Wrong checkpoint: {name}",
        )
        validate_record(item["record"], ref)
        saved[name] = item
    return state, saved


def stratify(records, accel):
    """Only records with noise prescans qualify under section 2 of the frozen protocol."""
    out = {}
    for label, prescan in (("prescan", True), ("fallback", False), ("pooled", None)):
        rows = [r for r in records.values() if prescan is None or r["has_noise_prescan"] == prescan]
        result = a3.summarize_a3(rows, accel)
        result.pop("passes_a3_go")
        if accel == 12:
            result["status"] = "secondary_only"
        elif label != "prescan":
            result["status"] = "exploratory"
        else:
            require(result["underpowered"], "Unexpected change to R23 prescan cohort")
            result["status"] = "inconclusive"
        out[label] = a3.bench.finite_json(result)
    return out


def finish(base, data, todo, state, saved):
    require(set(saved) == set(todo), "Cannot finalize a partial cohort")
    records = dict(data["records"][R12])
    for name, item in saved.items():
        require(name not in records, "Attempt to replace an R23 result")
        records[name] = item["record"]
    require(set(records) == set(data["records"][R8]), "Incomplete R12")
    records = {f: records[f] for f in data["records"][R8]}
    result = {
        "original_metadata": {k: v for k, v in data.items() if k not in ("records", "summaries")},
        "manifest": state,
        "continuation": {name: item["environment"] for name, item in saved.items()},
        "records": {R8: data["records"][R8], R12: records},
        "summaries": {
            R8: stratify(data["records"][R8], 8),
            R12: stratify(records, 12),
        },
    }
    out = base / BUNDLE
    if out.exists():
        require(
            json.loads(out.read_bytes()) == result, "Existing output differs, keep both for review"
        )
    else:
        write_json(out, result)
    print(
        "COMPLETE — 8x 15/15 preserved, 12x 15/15, valid 12x:",
        result["summaries"][R12]["pooled"]["n_valid_myo"],
    )
    print("Report only:", out, inputs.sha(out))


def compute(base, data, todo, config):
    state, saved = load_progress(base, todo, config)
    remaining = [f for f in todo if f not in saved]
    print("Frozen 8x: 15/15. 12x:", 9 + len(saved), "/15. Remaining:", remaining, flush=True)
    if remaining:
        require(torch.cuda.is_available(), "Switch to a Colab GPU runtime after CPU preparation")
        env = {
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cuda": torch.version.cuda,
        }
        print(env, flush=True)
        cache = base / "inputs"
        with tempfile.TemporaryDirectory() as td:
            local = Path(td)
            # Check all missing inputs before starting either network.
            for name in remaining:
                dest = local / (name + ".npz")
                shutil.copyfile(cache / dest.name, dest)
                require(
                    inputs.sha(dest) == state["slices"][name]["sha256"], f"Cache changed: {name}"
                )
            dev = torch.device("cuda")
            nn, pm = inputs.load_local_models(cache, local, dev)
            for name in remaining:
                ref = todo[name]
                sl = inputs.unpack_slice(local / (name + ".npz"), ref, state["slices"][name])
                print("12x", name, flush=True)
                rec = a3.evaluate_loaded_slice(
                    sl,
                    name,
                    ref["h5_sha256"],
                    12,
                    dev,
                    slice_idx=ref["slice_idx"],
                    nn_model=nn,
                    pm_model=pm,
                    include_synergy=True,
                    include_clinical=True,
                )
                rec = a3.bench.finite_json(rec)
                validate_record(rec, ref)
                item = {"record": rec, "environment": env, "manifest": fingerprint(state)}
                path = base / (name + ".result.json")
                require(not path.exists(), "Concurrent write, stop the other runtime")
                write_json(path, dict(item, checksum=fingerprint(item)))
                saved[name] = item
                print(f"Saved 12x {9 + len(saved)}/15. Mask valid: {rec['myo_valid']}", flush=True)
                del sl
        state, saved = load_progress(base, todo, config)
    finish(base, data, todo, state, saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "compute", "plan"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data, todo = seed_data()
    config = provenance()
    if args.mode == "prepare":
        prepare(args.directory, todo, config)
    elif args.mode == "compute":
        compute(args.directory, data, todo, config)
    else:
        print("8x 15/15, 12x 9/15. CPU staging list:", *todo, sep="\n")


if __name__ == "__main__":
    main()
