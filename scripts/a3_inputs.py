"""AI-assisted: stage the six missing R23 slices privately on CPU, verify again before GPU."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scripts import run_phase3h as bench
from scripts.run_phase2_ocmr_benchmark import OCMR_S3_BASE
from scripts.run_phase_a3_ocmr_validation import digest_binary_file as sha

from inr4d.data.ocmr import OCMRSlice, load_ocmr_h5
from inr4d.models import nnunet2d as nn
from inr4d.models import promptmr_plus as pm

# Checksums for the weights are the original Phase 3H constants. The code hash covers
# sorted Git blobs (file name, NUL, raw SHA256) from PM_REV, including its license.
PM_CODE = "b48901b5851c9124f94b35054d5840024bd256488d6f6d2b01717944aaea5f4a"
PM_FILE = "promptmr-plus-cmr24.ckpt"
NN_FILE = "model_final_checkpoint.model"
SOURCE = "promptmr-source.zip"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, payload):
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)
    require(path.read_text(encoding="utf-8") == content, f"Write failed: {path}")


def download(url, dest):
    """Resume incomplete HTTP transfers only within this local scratch directory."""
    for attempt in range(3):
        offset = dest.stat().st_size if dest.is_file() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=100
            ) as response:
                append = response.status == 206
                if append:
                    require(
                        response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"),
                        "Unexpected HTTP range",
                    )
                size = int(response.headers.get("Content-Length", 0))
                with dest.open("ab" if append else "wb") as target:
                    start = target.tell()
                    reported = start
                    while block := response.read(4 << 20):
                        target.write(block)
                        if target.tell() - reported >= 512 << 20:
                            reported = target.tell()
                            total = f"/{(start + size) / 2**30:.2f}" if size else ""
                            print(f"{dest.name}: {reported / 2**30:.2f}{total} GiB", flush=True)
                    if size and target.tell() - start != size:
                        raise OSError("Truncated download")
            return
        except OSError:
            if attempt == 2:
                raise
            print(f"Retry {dest.name} ({attempt + 1}/2)", flush=True)
            time.sleep(2**attempt)


def source_zip(folder, path):
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(folder),
            "fetch",
            "-q",
            "--depth=1",
            pm.PROMPTMR_PLUS_REPO_URL,
            bench.PM_REV,
        ],
        check=True,
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(folder), *args])

    names = (
        git(
            "ls-tree",
            "-r",
            "--name-only",
            bench.PM_REV,
            "--",
            "LICENSE.md",
            "models",
            "mri_utils",
            "data",
        )
        .decode()
        .splitlines()
    )
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, git("show", f"{bench.PM_REV}:{name}"))


def verified_source(path, output=None):
    with zipfile.ZipFile(path) as archive:
        files = sorted(archive.namelist())
        digest = hashlib.sha256()
        for name in files:
            digest.update(name.encode() + b"\0" + hashlib.sha256(archive.read(name)).digest())
        require(digest.hexdigest() == PM_CODE, f"PromptMR+ source mismatch: {path}")
        if output is not None:
            archive.extractall(output)


def verify_weight(path, expected):
    require(path.is_file() and sha(path) == expected, f"Missing or changed weights: {path}")


def prepare_models(cache):
    """Stage files only. Never instantiate either network on CPU."""
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp)
        for name, checksum in [(NN_FILE, bench.NN_SHA), (PM_FILE, bench.PM_SHA), (SOURCE, None)]:
            target = cache / name
            if not target.exists():
                print(f"CPU staging {name}", flush=True)
                src = local / name
                # A private shortcut to an existing R23 cache on Drive is optional.
                old = cache.parent.parent / "CARDIAC_A3_OCMR/cache"
                previous = {
                    NN_FILE: old
                    / "nnunet/2d/Task027_ACDC/nnUNetTrainerV2__nnUNetPlansv2.1/fold_0"
                    / NN_FILE,
                    PM_FILE: old / "promptmr" / PM_FILE,
                }
                if name in previous and previous[name].is_file():
                    src = previous[name]
                elif name == NN_FILE:
                    try:
                        src = Path(nn.ensure_nnunet_acdc_2d_checkpoint(tmp, fold=0))
                    except (
                        OSError,
                        KeyError,
                        TypeError,
                        ValueError,
                        RuntimeError,
                        zipfile.BadZipFile,
                    ) as exc:
                        raise RuntimeError(
                            f"Zenodo unavailable. Keep CPU. Add the original fold_0 "
                            f"checkpoint or a private shortcut at {target} and rerun."
                        ) from exc
                elif name == PM_FILE:
                    download(pm.PROMPTMR_PLUS_CKPT_URL, src)
                else:
                    source_zip(local / "code", src)
                if checksum:
                    verify_weight(src, checksum)
                else:
                    verified_source(src)
                part = target.with_suffix(".part")
                shutil.copyfile(src, part)
                part.replace(target)
            if checksum:
                verify_weight(target, checksum)
            else:
                verified_source(target)
            print("Verified", name, flush=True)


def load_local_models(cache, local, device):
    """Use a clean local directory. No Git, weight or data downloads in this stage."""
    verified_source(cache / SOURCE, local / "PromptMR-plus")
    for name, expected in [(PM_FILE, bench.PM_SHA), (NN_FILE, bench.NN_SHA)]:
        shutil.copyfile(cache / name, local / name)
        verify_weight(local / name, expected)
    require(
        (local / "PromptMR-plus/models/promptmr.py").is_file()
        and (local / PM_FILE).stat().st_size > 300_000_000,
        "Incomplete PromptMR+ cache",
    )
    return (
        nn.load_nnunet_acdc_2d(str(local / NN_FILE), device=device),
        pm.load_promptmr_plus_cmr24(str(local), device=device),
    )


def validate_slice(sl, ref):
    k, noise = sl.kspace, sl.noise_samples
    require(
        list(k.shape) == ref["shape"] and k.dtype == np.complex64 and np.isfinite(k).all(),
        f"Invalid k-space for {ref['file']}",
    )
    require((noise is not None) == ref["has_noise_prescan"], "Changed prescan status")
    if noise is not None:
        require(
            noise.ndim == 2
            and noise.shape[0] == k.shape[0]
            and noise.shape[1] >= 16
            and np.isfinite(noise).all()
            and noise.dtype == np.complex64
            and float(noise.var(axis=1).mean()) > 1e-24,
            "Invalid reference noise",
        )
    spacing = np.asarray(sl.meta["spacing_yx_mm"])
    require(
        spacing.shape == (2,) and np.isfinite(spacing).all() and np.all(spacing > 0),
        "Invalid pixel spacing",
    )
    # Preserve the original 12x endpoint. Report support by frame, don't select by outcome.
    support = np.any(k != 0, axis=(0, 2))
    require(float(support.any(axis=1).mean()) == ref["ky_support_frac"], "Changed ky support")
    return {
        "missing_ky_per_frame": (~support).sum(axis=0).tolist(),
        "noise_samples_per_coil": int(noise.shape[1]) if noise is not None else 0,
    }


def pack_slice(sl, ref, path):
    qc = validate_slice(sl, ref)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as handle:
        np.savez(
            handle,
            k=sl.kspace,
            noise=sl.noise_samples if sl.noise_samples is not None else np.empty(0, np.complex64),
            spacing=sl.meta["spacing_yx_mm"],
            source=ref["h5_sha256"],
            index=ref["slice_idx"],
        )
    tmp.replace(path)
    return {"sha256": sha(path), "source": ref["h5_sha256"], "index": ref["slice_idx"], **qc}


def unpack_slice(path, ref, desc):
    require(sha(path) == desc["sha256"], f"Corrupt slice: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        require(
            str(arrays["source"]) == desc["source"] == ref["h5_sha256"]
            and int(arrays["index"]) == desc["index"] == ref["slice_idx"],
            f"Wrong source or slice: {path}",
        )
        noise = arrays["noise"]
        sl = OCMRSlice(
            arrays["k"],
            noise if noise.size else None,
            {"spacing_yx_mm": tuple(arrays["spacing"].tolist()), "file": ref["file"]},
        )
    for key, value in validate_slice(sl, ref).items():
        require(desc[key] == value, f"Invalid {key}: {path}")
    return sl


def prepare_slice(cache, ref):
    name = ref["file"]
    path = cache / (name + ".npz")
    info = path.with_suffix(".json")
    if not info.exists():
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / name
            print(f"CPU downloading {name} to local scratch", flush=True)
            download(OCMR_S3_BASE + name, raw)
            require(sha(raw) == ref["h5_sha256"], f"Raw SHA-256 mismatch: {name}")
            sl = load_ocmr_h5(str(raw), slice_idx=ref["slice_idx"])
            desc = pack_slice(sl, ref, path)
            restored = unpack_slice(path, ref, desc)
            require(
                np.array_equal(restored.kspace, sl.kspace)
                and np.array_equal(restored.noise_samples, sl.noise_samples)
                and restored.meta["spacing_yx_mm"] == sl.meta["spacing_yx_mm"],
                f"Lossy cache: {name}",
            )
            write_json(info, desc)
    else:
        desc = json.loads(info.read_bytes())
        unpack_slice(path, ref, desc)
    return desc
