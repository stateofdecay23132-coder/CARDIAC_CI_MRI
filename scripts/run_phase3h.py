"""Phase 3H. Paired evaluation of harmonic SENSE and the predicted scanner RSS.

No training or model selection. Only evaluation sees the unmasked measurements.
All input caches and outputs must be outside the locked results directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from inr4d.data.ocmr import load_ocmr_h5
from inr4d.recon.harmonic_sense import harmonic_sense, coil_prediction
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh, ifft2c_torch, make_vista_kt_mask, prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts import phase3_protocol as protocol
from scripts.run_phase2_ocmr_benchmark import ensure_ocmr_file, find_dynamic_heart_roi
from scripts.run_phase3a_ocmr_downstream import (
    _compute_anatomical_psnr, _compute_dc_residual, _rss_from_xhat,
)
from scripts.run_phase3d_promptmr_and_prospective import (
    _atomic_write_json, _compute_metrics_rss_from_rss as rss_scores,
)

PILOT = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5")
CHECK = ("fs_0111_0_55T.h5", "fs_0039_3T.h5")
DEV = PILOT + ("fs_0038_3T.h5",)
P3D = ROOT / "results/phase3d_promptmr_prospective/phase3d_retro_raw.json"
P3G = ROOT / "results/phase3g_adaptive_step/phase3g_raw.json"
LOCKS = {
    P3D: "0810b263fc7f517754627e4462d16d18d9c52835ff159c9f0ef8beada8cef958",
    P3G: "267f426f24acc0f56f17ebda3f48fc2075a55f8f76155aba3eb01fe600a7d1b6",
}
PM_SHA = "18db293f0913392e222f5f846fdd90191e918f402ce7bbf8ff5886afab225795"
NN_SHA = "c8985f6e18b7738c2bd6c5c035717d7f8350b80b584d59313fe47658f58d3cd5"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def locked(path):
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != LOCKS[path]:
        raise ValueError(f"Unexpected input file {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = {r["file"]: r for r in raw["records"]}
    if len(rows) != 36 or len(raw["records"]) != 36 or raw["provenance"]["smoke"]:
        raise ValueError("Incomplete locked cohort")
    return rows


def val_split(mask):
    """The Phase 3G seed=0 split. Hold out complete acquired ky histories."""
    h = mask.shape[0]
    outer = np.flatnonzero(mask[:, 0, :].any(-1) & (abs(np.arange(h) - h//2) > 6))
    if not outer.size:
        raise ValueError("No outer lines for valK")
    chosen = outer[np.random.default_rng(123).random(len(outer)) < 0.10]
    val = np.zeros_like(mask)
    lines = chosen if chosen.size else outer[:1]
    val[lines] = mask[lines]
    return mask & ~val, val


def measure(raw, noise, mask, dev):
    """Only these preprocessed observations reach either solver."""
    selected = np.where(mask[None], raw, 0).astype(np.complex64)
    k, w, sigma = prewhiten_multicoil_kspace(selected, noise_samples=noise)
    if sigma <= 0:
        raise ValueError("No thermal noise estimate")
    s = estimate_coil_maps_walsh(k, is_kspace=True, kernel_size=9, device=dev)
    return k, w, s, float(sigma**2)


def tick(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.monotonic()


def solve(k, mask, s, v, dev):
    start = tick(dev)
    x = llr_gd_fista_step_recon(k, mask, s, noise_var=v, step_size=0.50,
                                patch_size=12, max_iter=36, use_g_map=True,
                                device=dev, seed=0)["reconstructed"]
    mid = tick(dev)
    result = harmonic_sense(k, mask, s, x, v, device=dev)
    end = tick(dev)
    u = result.pop("reconstructed")
    if not (np.isfinite(x).all() and np.isfinite(u).all()):
        raise FloatingPointError("Nonfinite complex reconstruction")
    return {"fista": x, "harmonic": u}, dict(result, fista_s=mid-start, refinement_s=end-mid)


def whiten_with(w, raw):
    return np.einsum("ij,jhwt->ihwt", w, raw).astype(np.complex64)


def validation(sl, mask, dev):
    train, val = val_split(mask)
    k, w, s, v = measure(sl.kspace, sl.noise_samples, train, dev)
    xs, _ = solve(k, train, s, v, dev)
    target = whiten_with(w, np.where(val[None], sl.kspace, 0))
    if not np.linalg.norm(target):
        raise ValueError("Empty validation target")
    scores = {n: _compute_dc_residual(x, target, val, s, dev) for n, x in xs.items()}
    return dict(scores, train_sha256=digest(train), val_sha256=digest(val),
                n_val=int(val.sum()), fraction=float(val.sum()/mask.sum()))


def reference(full, s, dev):
    imgs = ifft2c_torch(torch.as_tensor(full, device=dev)).cpu().numpy()
    gt = np.sqrt(np.sum(np.abs(imgs)**2, axis=0)).astype(np.float64)
    # Only for evaluation. Same maps as the estimate for complex comparisons.
    proj = (s.conj()[..., None] * imgs).sum(0)
    gt_maps = estimate_coil_maps_walsh(full, is_kspace=True, kernel_size=9, device=dev)
    sense = np.abs((gt_maps.conj()[..., None] * imgs).sum(0)).astype(np.float64)
    return gt, proj, sense, find_dynamic_heart_roi(gt)


def crop(roi):
    return np.s_[roi[0]:roi[1], roi[2]:roi[3], :]


def signal_scores(x, sense, proj, roi):
    mag = rss_scores(np.abs(x), sense, roi)
    peak = float(np.percentile(np.abs(proj), 99.5))
    error = (x - proj)[crop(roi)].astype(np.complex128)
    def psnr(e):
        return float(10*np.log10(peak**2 / max(np.mean(np.abs(e)**2), 1e-20)))
    return dict(sense_psnr_roi=mag["psnr_roi"], sense_hfen_roi=mag["hfen_roi"],
                sense_xt_ssim=mag["xt_ssim"], complex_psnr=psnr(error),
                dynamic_complex_psnr=psnr(error - error.mean(-1, keepdims=True)))


def score_image(image, gt, roi, weak, pred):
    """Additive MSE partition. Weak signal is not a label for air or myocardium."""
    if not np.isfinite(image).all() or not np.any(image > 0):
        raise FloatingPointError("Invalid magnitude prediction")
    scores = rss_scores(image, gt, roi)
    err2 = ((image[crop(roi)] - gt[crop(roi)]) / np.percentile(gt, 99.5))**2
    scores["weak_nmse_contrib"] = float(err2[weak].sum()/err2.size)
    scores["other_nmse_contrib"] = float(err2[~weak].sum()/err2.size)
    if pred is not None:
        scores.update(_compute_anatomical_psnr(image.astype(np.float32), gt.astype(np.float32), pred))
    return scores


def check_lock(d, g, mask, shape, key):
    for record in (d, g):
        if tuple(record["shape"]) != tuple(shape) or record["runs"][key]["mask_sha256"] != digest(mask):
            raise ValueError("Incompatible shape or mask for paired comparison")
    return d["runs"][key]["methods"]["promptmr_plus"], g["runs"][key]["methods"]


def evaluate(sl, acc, dev, d, g, pred=None, pm=None, plot=None):
    mask, actual = make_vista_kt_mask(*sl.kspace.shape[1:], accel=acc, pe_axis=0)
    key = f"R{acc}x_vista"
    saved_pm, saved_g = check_lock(d, g, mask, sl.kspace.shape, key)
    val = validation(sl, mask, dev)
    k, w, s, v = measure(sl.kspace, sl.noise_samples, mask, dev)
    xs, diagnostic = solve(k, mask, s, v, dev)
    images, dc = {}, {}
    for name, x in xs.items():
        start = tick(dev)
        out = coil_prediction(k, mask, s, x, v, device=dev)
        diagnostic[name+"_readout_s"] = tick(dev) - start
        dc[name] = out["train_residual"]
        images[name] = _rss_from_xhat(x, s)
        images[name+"_dc"] = out["dc_rss"]
        images[name+"_expected"] = out["expected_rss"]
    if pm is not None:
        from inr4d.models.promptmr_plus import reconstruct_2dt_promptmr_plus
        images["prompt_replay"] = reconstruct_2dt_promptmr_plus(
            pm, k, mask, device=dev, periodic=True, compute_sens_per_coil=True)["rss_reconstructed"]
    # Freeze outputs before looking at unmeasured samples or segmentation.
    gt, proj, sense, roi = reference(whiten_with(w, sl.kspace), s, dev)
    weak = np.mean(np.abs(proj[crop(roi)])**2, axis=-1) <= 2*v
    methods = {name: score_image(img, gt, roi, weak, pred) for name, img in images.items()}
    for name, x in xs.items():
        methods[name].update(signal_scores(x, sense, proj, roi), train_residual=dc[name],
                             val_k_res=val[name])
    methods["prompt"] = {k: saved_pm[k] for k in (
        "psnr_roi", "psnr_full", "ssim_roi", "xt_ssim", "hfen_roi",
        "anat_heart_psnr_db", "anat_myo_psnr_db", "anat_lv_psnr_db")}
    diagnostic["fista_psnr_diff"] = methods["fista"]["psnr_roi"] - saved_g["fixed_0.50"]["psnr_roi"]
    diagnostic["val_diff"] = val["fista"] - saved_g["adaptive_step"]["val_k_res"]["0.5"]
    if pm is not None:
        diagnostic["pm_psnr_diff"] = methods["prompt_replay"]["psnr_roi"] - saved_pm["psnr_roi"]
    if pred is not None:
        diagnostic["fista_myo_diff"] = (methods["fista"]["anat_myo_psnr_db"] -
                                        saved_g["fixed_0.50"]["anat_myo_psnr_db"])
    if plot is not None:
        plot(gt, roi, images)
    return dict(regime=key, r_eff=float(actual), mask_sha256=digest(mask), noise_var=v,
                weak_fraction=float(weak.mean()), roi=list(map(int, roi)),
                validation=val, diagnostic=diagnostic, methods=methods)
