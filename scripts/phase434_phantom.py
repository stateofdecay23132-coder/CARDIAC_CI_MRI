"""Small, deterministic 3D+t geometry check, no patient data or trained models."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import expit
from scripts import run_phase4a_4a3 as runner

# Same contrast and threshold for every acquisition, reconstruction and time.
BLOOD = 1.0
WALL = 0.22
CUT = (BLOOD + WALL) / 2


def phantom(frames, ef, offset, n=64):
    """Translating, contracting elliptical cavity with a constant-area wall."""
    row, col, sl, t = np.ogrid[:n, :n, :5, :frames]
    y, x, z = row / n - 0.5, col / n - 0.5, sl / 2 - 1
    w = 2 * np.pi * (t - offset) / frames
    beat = (1 - np.cos(w + 0.38 * np.sin(w))) / 2
    dy = y - 0.03 - 0.012 * z + 0.012 * np.cos(w)
    dx = x - 0.025 + 0.02 * beat + 0.04 * z
    scale = 1.10 - 0.08 * beat
    rho = np.hypot(dy * scale, dx / scale)
    radius = 0.155 * np.sqrt((1 - 0.56 * z * z) * (1 - ef * beat))
    outer = np.sqrt(radius**2 + 0.016)
    torso = expit(n * (0.47 - np.hypot(y * 1.15, x)) / 0.6)
    bg = (0.33 + 0.07 * np.cos(26 * y + 6 * x) + 0.03 * np.sin(31 * x)) * torso
    tissue = bg + (WALL - bg) * expit((outer - rho) * n / 0.5)
    return (tissue + (BLOOD - WALL) * expit((radius - rho) * n / 0.5)).astype(np.float32)


def predict(observed, frames, seed):
    """Only three observed slices and every other time point enter this function."""
    obs, hidden = runner._spatial_split(5)
    tau = np.arange(frames) / frames
    t_obs = np.arange(0, frames, 2)
    sim = runner.simulate_observed_slices_zero_leakage(
        observed,
        obs,
        accel=8,
        snr_db=20,
        n_coils=8,
        coil_corr=0.3,
        base_seed=seed,
        t_obs_idx=t_obs,
        T_full=frames,
    )
    acquired = [{k: part[k] for k in ("z_idx", "k_under", "mask")} for part in sim]
    grids = runner._reconstruct_grids(acquired, "cpu", {"physical": tau[t_obs]}, paired_refit=True)
    result = {}
    for name, stack in grids.items():
        full = runner.synthesize_cubic_periodic(stack, tau[t_obs], tau)
        missing = runner.synthesize_volume_4d(
            full,
            obs * 8.0,
            hidden * 8.0,
            (2.0, 2.0),
            method="metamorphosis_magnitude",
            steps=(30, 30),
            device="cpu",
        )["synthesized"]
        result[name] = runner._assemble_full_volume(abs(full), obs, abs(missing), hidden, 5)
    return result


def score(image, truth):
    # The known intensity midpoint defines a digital cavity, not a learned segmentation.
    p, g = image > CUT, truth > CUT
    count = lambda a: a.sum(axis=(0, 1, 2)).astype(float)
    v, ref = count(p), count(g)
    ed, es = ref.argmax(), ref.argmin()
    ef = 100 * (1 - ref[es] / ref[ed])

    def dice(a, b):
        return float(2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b)))

    metrics = runner._metrics_dict(
        image[:, :, 1::2, 1::2], truth[:, :, 1::2, 1::2], (16, 48, 16, 48)
    )
    return {
        "true_ef_pct": float(ef),
        "ef_error_auto_pp": float(abs(100 * (1 - v.min() / v.max()) - ef)) if v.max() > 0 else None,
        "ef_error_fixed_pp": float(abs(100 * (1 - v[es] / v[ed]) - ef)) if v[ed] > 0 else None,
        "ed_bias_pct": float(100 * (v[ed] / ref[ed] - 1)),
        "es_bias_pct": float(100 * (v[es] / ref[es] - 1)),
        "volume_mae_ml": float(abs(v - ref).mean() * 2 * 2 * 8 / 1000),
        "dice_observed_z": dice(p[:, :, ::2], g[:, :, ::2]),
        "dice_hidden_z": dice(p[:, :, 1::2], g[:, :, 1::2]),
        "psnr_joint_db": metrics["psnr_roi"],
        "hfen_joint": metrics["hfen_roi"],
    }


def main():
    for frames, ef, offset, seed in [(24, 0.60, 0, 4340), (25, 0.50, 1, 4341), (30, 0.35, 3, 4342)]:
        truth = phantom(frames, ef, offset)
        outputs = predict(truth[:, :, ::2, ::2].copy(), frames, seed)
        result = {key: score(img, truth) for key, img in outputs.items()}
        print(json.dumps(dict(frames=frames, seed=seed, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
