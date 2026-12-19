"""Stage the locked M&Ms cohort directly from Kaggle v1 to private Drive and VM."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time
from urllib.parse import quote
from urllib.request import urlopen

import nibabel as nib
import numpy as np

from inr4d.data.mnms import find_mnms_cases, select_stratified_cases

FILES = Path(__file__).resolve().parents[1] / "configs/phase431_files.json"
COHORT = "ac7659ef86071739c0bd46e11936dcff95ae31b828aa996bc08de61274d6ea74"


def fetch(name, size, cache, local):
    slug = "m-and-ms-dataset" if name.startswith("MnM/") else "m-and-m2-dataset"
    url = ("https://api.kaggle.com/v1/datasets/download/tailength/" + slug
           + "/" + quote(name, safe="") + "?datasetVersionNumber=1")
    src, dst = cache / name, local / name
    for path in (src, dst):
        path.parent.mkdir(parents=True, exist_ok=True)
    # Only complete, validated files are promoted. Never expose signed URLs in logs.
    for attempt in range(6):
        try:
            part = dst.with_suffix(".part")
            if not (src.is_file() and src.stat().st_size == size):
                with urlopen(url, timeout=120) as response, part.open("wb") as out:
                    shutil.copyfileobj(response, out, 2**20)
                if part.stat().st_size != size:
                    raise ValueError("Unexpected file size")
                os.replace(part, dst)
                shutil.copyfile(dst, src.with_suffix(".part"))
                os.replace(src.with_suffix(".part"), src)
            else:
                shutil.copyfile(src, part)
                if part.stat().st_size != size:
                    raise ValueError("Incomplete copy")
                os.replace(part, dst)
            return
        except (OSError, ValueError) as exc:
            if attempt == 5:
                raise RuntimeError(f"Cannot stage {name}, status {getattr(exc, 'code', type(exc).__name__)}") from None
            time.sleep(2 ** attempt)


def geometry(case):
    cine = nib.load(case.image_path)
    if len(cine.shape) != 4 or min(cine.shape[2:]) < 4:
        raise ValueError(f"Invalid cine {case.case_id}")
    sp = np.asarray(cine.header.get_zooms()[:3])
    axes = cine.affine[:3, :3] / sp
    if not np.all(sp > 0) or not np.allclose(axes.T @ axes, np.eye(3), atol=.002):
        raise ValueError(f"Invalid spacing or nonorthogonal affine {case.case_id}")
    if case.gt_path:
        paths = [case.gt_path]
    else:
        paths = [case.ed_gt_path, case.es_gt_path]
        paths += [s.replace("_gt.", ".") for s in paths]
    for path in paths:
        im = nib.load(path)
        expected = cine.shape if case.gt_path else cine.shape[:3]
        if im.shape != expected or not np.allclose(im.affine, cine.affine, atol=.01, rtol=0):
            raise ValueError(f"Inspect cine and annotation geometry before use: {path}")


def stage(cache, local):
    cache, local = Path(cache), Path(local)
    files = json.loads(FILES.read_text())
    print(f"Preparing {len(files)} files, {sum(files.values()) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(lambda n: fetch(n, files[n], cache, local), files), 1):
            if i % 25 == 0:
                print(f"{i}/{len(files)}", flush=True)
    cases = find_mnms_cases(str(local), require_gt=True)
    sig = [[f"{c.dataset}_{c.case_id}", c.vendor, c.centre, c.dataset]
           for c in select_stratified_cases(cases, 20)]
    digest = hashlib.sha256(json.dumps(sig, separators=(",", ":")).encode()).hexdigest()
    if len(cases) != 80 or digest != COHORT:
        raise ValueError(f"Unexpected cohort {len(cases)}, {digest}")
    for case in cases:
        geometry(case)
    print("80/80 geometry and cohort checks passed", digest, flush=True)


if __name__ == "__main__":
    import sys
    stage(*sys.argv[1:])
