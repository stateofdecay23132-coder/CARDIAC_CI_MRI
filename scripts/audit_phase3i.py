"""Read-only decomposition of the Phase 4A.3.9 control. No scan data required."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from scripts import phase439_control as control
from scripts import run_phase3h as h
from scripts.phase3_protocol import resume
from inr4d.recon.sure_harmonic import inner_blocks


SOURCE = "4ce2c5dbd024ac2309b9dd666e746e5671831fcf0bbee1ecab1ed643f5a70404"


def components(metrics):
    """Common complex peak, common projection, fixed spatial ROI over all T."""
    total = 10.0 ** (-metrics["complex_psnr"]/10)
    dyn = 10.0 ** (-metrics["dynamic_complex_psnr"]/10)
    if not (0 < dyn <= total and math.isfinite(total)):
        raise ValueError("Inconsistent complex and dynamic PSNR")
    return total-dyn, dyn


def decompose(harmonic, sure):
    h0, h1 = components(harmonic)
    s0, s1 = components(sure)
    return dict(h0=h0, h1=h1, s0=s0, s1=s1, rho_limit=math.sqrt(h1/s1),
                splice_db=10*math.log10((h0+h1)/(h0+s1)))


def audit(path):
    rows = control.cases()
    expected = dict(source=SOURCE, scans=[r["data_sha256"] for r in rows], acceleration=8)
    raw = resume(path, expected)
    if not raw.get("complete") or set(raw["results"]) != {r["field_group"] for r in rows}:
        raise ValueError("Incomplete three-scan control")
    shapes = h.locked(h.P3D)
    for row in rows:
        field = row["field_group"]
        data = raw["results"][field]
        full, validation = data["full"], data["validation"]
        if any(set(r) != set(control.METHODS) for r in (full, validation)):
            raise ValueError("Missing control method")
        for name in ("fista", "harmonic"):
            for group, key, tol in ((full, "psnr_roi", .05), (validation, "val_k_res", .0005)):
                if not abs(group[name][key] - row["methods"][name][key]) <= tol:
                    raise ValueError("Control baseline drift")
        shape = shapes[row["file"]]["shape"]
        m, _ = h.make_vista_kt_mask(*shape[1:], accel=8, pe_axis=0)
        train, val = h.val_split(m)
        if (h.digest(m) != row["mask_sha256"] or h.digest(train) != row["validation"]["train_sha256"]
                or h.digest(val) != row["validation"]["val_sha256"]):
            raise ValueError("Mask mismatch")
        count = val[:, 0].sum(-1)
        def available(support):
            return sum(int(f[:, 0].any(-1).sum()) for f in inner_blocks(support))
        yield dict(field=field, held=int((count > 0).sum()), repeated=int((count > 1).sum()),
                   contrasts=int((count-1).clip(min=0).sum()), inner_train=available(train),
                   inner_full=available(m),
                   **decompose(full["harmonic"], full["sure"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print("field  H0,Hdyn,S0,Sdyn (x1e4)  splice_db  rho_limit  repeated/held  contrasts  inner_train/full")
    for r in audit(args.control):
        errors = " ".join(f"{1e4*r[k]:6.3f}" for k in ("h0", "h1", "s0", "s1"))
        print(r["field"], errors, f"{r['splice_db']:+.4f}", f"{r['rho_limit']:.4f}",
              f"{r['repeated']}/{r['held']}", r["contrasts"], f"{r['inner_train']}/{r['inner_full']}")
