"""AI-assisted: L0.8c standalone CPU analyzer for official binary k-t masks (CMRxRecon / OCMR).

Accepts .npy, .npz, .mat, or .h5 binary masks of shape [H, T] or [H, W, T] without loading MRI images.
Computes exact inter-harmonic energy, shift-stable top-K and (K_0, K_nz) PSF concentration,
exact ||Q_K||_op vs EADO l1-tail bound, and structural readiness for spatiotemporal PSF graphs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.verify_l0_8_remediation import analyze_binary_mask_array


def load_binary_mask(path: Path, key: str | None = None) -> np.ndarray:
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.load(path)
    if suf == ".npz":
        z = np.load(path)
        k = key if key is not None else list(z.keys())[0]
        return z[k]
    if suf == ".mat":
        import scipy.io as sio
        d = sio.loadmat(str(path))
        if key is not None:
            return d[key]
        cands = [k for k in d.keys() if not k.startswith("__")]
        return d[cands[0]]
    if suf in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            k = key if key is not None else list(f.keys())[0]
            return np.asarray(f[k])
    raise ValueError(f"Unsupported mask file extension: {suf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze binary k-t MRI sampling masks on CPU (L0.8c).")
    parser.add_argument("masks", nargs="+", type=Path, help="One or more .npy/.npz/.mat/.h5 binary mask files.")
    parser.add_argument("--key", type=str, default=None, help="Dataset/variable key inside .npz/.mat/.h5.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    reports = []
    for p in args.masks:
        arr = load_binary_mask(p, key=args.key)
        reports.append(analyze_binary_mask_array(arr, name=p.name))

    text = json.dumps({"masks": reports}, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
