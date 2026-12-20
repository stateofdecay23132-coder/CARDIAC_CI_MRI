"""Print deterministic CPU fingerprints of small synthetic reconstructions.

Run the same script with each trusted source tree as its argument. Compare
the outputs in the same Python environment, on the same hardware. The
script reads no scans, checkpoints or result files and writes no arrays.
"""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


def main(root):
    root = Path(root).resolve()
    if not all((root / p).is_file() for p in ("src/inr4d/recon/vamp.py", "scripts/run_phase3h.py")):
        raise ValueError("Expected the root of a trusted source tree")
    sys.path[:0] = [str(root), str(root / "src")]
    from scripts import run_phase3h as h
    from scripts import run_phase4a_4a3 as volume
    from inr4d.recon import vamp

    if any(not Path(m.__file__).resolve().is_relative_to(root) for m in (h, volume, vamp)):
        raise RuntimeError("Imported code outside the requested tree")
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    rng = np.random.default_rng(442)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)

    for rows, cols, t, c, accel in [
        (24, 24, 8, 3, 4), (29, 33, 13, 5, 4), (32, 35, 10, 4, 4),
        (64, 35, 9, 3, 8), (60, 32, 8, 4, 12),
    ]:
        k = cn((c, rows, cols, t))
        k[:, rows//2-1:rows//2+1, cols//2-2:cols//2+2, :] *= 21
        noise = cn((c, 128)) * .25 if accel > 4 else None
        m, actual = h.make_vista_kt_mask(rows, cols, t, accel=accel)
        if not np.isclose(rows / round(rows / accel), actual):
            raise RuntimeError("Unexpected acceleration")
        y = np.where(m[None], k, 0)
        yw, w, maps, v = h.measure(k, noise, m, dev)
        sol, _ = h.solve(yw, m, maps, v, dev)
        grids = volume._reconstruct_grids(
            [dict(z_idx=0, k_under=y, mask=m)], "cpu",
            {"uniform": None, "odd": np.arange(0, 2*t, 2) / (2*t-1)})
        outputs = dict(**sol, **grids, W=w, S=maps, kt=vamp.kt_linear_multicoil_recon(y, m, maps))
        if accel > 4:
            val = h.validation(SimpleNamespace(kspace=k, noise_samples=noise), m, dev)
            for key in ("fista", "harmonic"):
                outputs["valK_" + key] = val[key]
        for key, value in outputs.items():
            a = np.ascontiguousarray(value)
            if not np.isfinite(a).all():
                raise FloatingPointError(key)
            print(f"R{actual:.5g} {rows}x{cols}x{t} {key} {a.dtype} {a.shape} {hashlib.sha256(a).hexdigest()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
