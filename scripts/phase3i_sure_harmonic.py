"""Synthetic Phase 3I checks. No input scans, GPU, network or result writes."""
from __future__ import annotations

import json

import numpy as np
import torch

from scripts import phase439_control as control
from scripts import run_phase3h as h
from inr4d.recon.coupled_harmonic import coupled_harmonic
from inr4d.recon.multicoil import fft2c_torch
from inr4d.recon.sure_harmonic import combine, fold_statistics, inner_blocks, robust_alpha


def pilots(raw, noise, support, dev):
    """The Phase 3H and corrected SURE estimators in the very same gauge."""
    y, w, maps, v = h.measure(np.where(support[None], raw, 0), noise, support, dev)
    pair = control.solve_one("harmonic", y, support, maps, v, dev)
    pair.update(control.solve_one("sure", y, support, maps, v, dev))
    return pair, w, maps, y, v


def calibrate(raw, noise, support, dev):
    folds = []
    for held in inner_blocks(support):
        fit = support & ~held
        pair, w, maps, _, _ = pilots(raw, noise, fit, dev)
        target = h.whiten_with(w, np.where(held[None], raw, 0))
        folds.append(fold_statistics(target, held, maps, pair["harmonic"], pair["sure"], dev))
    return robust_alpha(folds)


def reconstruct(raw, noise, support, dev):
    # Only observations in support are accessible to either fit.
    observed = np.where(support[None], raw, 0)
    alpha = calibrate(observed, noise, support, dev)
    images, w, maps, y, v = pilots(observed, noise, support, dev)
    images["hybrid"] = combine(images["harmonic"], images["sure"], alpha)
    solution = coupled_harmonic(y, support, maps, images["fista"], images["sure"],
                                images["harmonic"], v, device=dev)
    images["coupled"] = solution.pop("reconstructed")
    if not all(np.isfinite(x).all() for x in images.values()):
        raise FloatingPointError("Nonfinite reconstruction")
    return images, dict(alpha=alpha, **solution), w, maps


def cine(motion, ny, nx, t, coils, seed):
    """Smooth cardiac ring, a bright pool, a static body and independent complex noise."""
    rng = np.random.default_rng(seed)

    def noise(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(np.complex64)/np.sqrt(2.)

    y, x = np.mgrid[-1:1:complex(ny), -1:1:complex(nx)]
    angle = np.arange(coils)*2*np.pi/coils
    ux, uy = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    maps = np.exp(.92*(ux*x + uy*y) + 1j*1.4*(uy*x - ux*y))
    maps /= np.sqrt(np.sum(abs(maps)**2, 0))
    y, x = y[..., None], x[..., None]
    a = np.arange(t)*2*np.pi/t
    b = np.cos(a)*motion
    r = np.hypot(x-.09*b, (y-.03*np.sin(a)*motion)*1.23)

    def region(z):
        return .5*(1+np.tanh(60*z))

    f = .15*region(.78-np.hypot(x, 1.1*y)) + .34*region(.47+.025*b-r) + .51*region(.31+.055*b-r)
    images = 25*f*np.exp(1j*(x+2*y+motion*.2*np.sin(a)))
    clean = (maps[..., None]*images).astype(np.complex64)
    k = fft2c_torch(torch.as_tensor(clean)).numpy()
    raw = (k+noise(k.shape)).astype(np.complex64)
    prescan = noise((coils, 512)).astype(np.complex64)
    return raw, prescan, clean


def evaluate(raw, noise, clean):
    """Outer valK, Phase 3H metrics and an independent noise-free magnitude reference."""
    dev = torch.device("cpu")
    ny, nx, t = raw.shape[1:]
    mask, _ = h.make_vista_kt_mask(ny, nx, t, accel=8, pe_axis=0)
    train, val = h.val_split(mask)
    pred, validation, w_val, s_val = reconstruct(raw, noise, train, dev)
    images, full, w, maps = reconstruct(raw, noise, mask, dev)
    # From here on, no value can feed back into calibration or an image.
    target = h.whiten_with(w_val, np.where(val[None], raw, 0))
    _, proj, sense, roi = h.reference(h.whiten_with(w, raw), maps, dev)
    fixed = (ny//8, ny-ny//8, nx//8, nx-nx//8, ny//2, nx//2)
    truth = np.linalg.norm(h.whiten_with(w, clean), axis=0)
    scores = {}
    for name, x in images.items():
        known = h.rss_scores(h._rss_from_xhat(x, maps), truth, fixed)
        scores[name] = dict(val_k_res=h._compute_dc_residual(pred[name], target, val, s_val, dev),
                            **h.signal_scores(x, sense, proj, roi),
                            clean_psnr=known["psnr_roi"], clean_hfen=known["hfen_roi"])
    return dict(validation=validation, full=full, scores=scores)


CASES = {
    "moving": (True, 64, 48, 20, 5, 691),
    "static": (False, 64, 48, 20, 5, 691),
    "moving20": (True, 72, 64, 16, 20, 692),
}


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, args in CASES.items():
        result = evaluate(*cine(*args))
        print(json.dumps(dict(case=name, **result), allow_nan=False), flush=True)
