"""AI-assisted: exact AC penalty accounting on a common pilot. No reconstructions or data access."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter


def decompose(pilot, smaps, variance, *, region=None, sigma=1.25):
    """Evaluate D and H on the same pilot, counting directed forward edges touching region."""
    p = np.asarray(pilot, dtype=np.complex128)
    s = np.asarray(smaps, dtype=np.complex128)
    v = float(variance)
    if (
        p.ndim != 3
        or min(p.shape) < 2
        or s.ndim != 3
        or not s.shape[0]
        or s.shape[1:] != p.shape[:2]
    ):
        raise ValueError("Expected [H,W,T] with H,W,T >= 2 and [C,H,W]")
    if not (
        v > 0
        and math.isfinite(v)
        and sigma >= 0
        and math.isfinite(sigma)
        and np.isfinite(p).all()
        and np.isfinite(s).all()
    ):
        raise ValueError("Invalid inputs")
    roi = np.ones(p.shape[:2], bool) if region is None else np.asarray(region, dtype=bool)
    if roi.shape != p.shape[:2]:
        raise ValueError("Expected a fixed spatial support")
    z = np.fft.fft(p, axis=-1, norm="ortho")[..., 1:]
    d = h = j = r = m = c = 0.0
    trace_d = trace_h = 0.0
    for axis in (0, 1):
        overlap = (s.conj() * np.roll(s, -1, axis=axis + 1)).sum(axis=0)
        u = overlap / np.maximum(abs(overlap), 1e-8)
        keep = (abs(overlap) >= 1e-8) & (roi | np.roll(roi, -1, axis=axis))
        power = abs(z - u[..., None] * np.roll(z, -1, axis=axis)) ** 2
        # Reverse the AC subvector to pair k with T-k. No symmetry assumed for the cine.
        x = (power + power[..., ::-1]) / 2
        pooled = gaussian_filter(x, (sigma, sigma, 0.0), mode="wrap")
        x, lcl = x[keep], pooled[keep]
        mean = lcl.mean(axis=-1, keepdims=True)
        # Work on both endpoints of each selected edge. Each active incidence row
        # has squared norm two. The mean D weight repeats once per AC mode.
        trace_d += 2 * x.shape[-1] * np.sum(v / (3 * (v + mean)))
        trace_h += 2 * np.sum(v / (3 * (v + lcl)))
        d += np.sum(x * v / (3 * (v + mean)))
        h += np.sum(x * v / (3 * (v + lcl)))
        # The weighted residual is unchanged if an edgewise constant times (v+L) is subtracted.
        theta = (x - lcl).mean(axis=-1, keepdims=True) / (v + mean)
        a = v * (lcl - mean) / ((v + mean) * np.sqrt(3 * (v + lcl)))
        b = (x - lcl - theta * (v + lcl)) / np.sqrt(3 * (v + lcl))
        j += np.sum(a * a)
        r += np.sum(a * b)
        m += np.sum(b * b)
        c += np.sum(v * (lcl - mean) * x / (3 * (v + mean) * (v + lcl)))
    return {
        key: float(value)
        for key, value in (
            ("D", d),
            ("H", h),
            ("gap", d - h),
            ("trace_D", trace_d),
            ("trace_H", trace_h),
            ("J", j),
            ("R", r),
            ("M", m),
            ("covariance_sum", c),
            ("lower_bound", j - math.sqrt(j * m)),
        )
    }


def example():
    """One coil, real positive 4x4x4 pilot, two distinct AC powers across space."""
    z = np.zeros((4, 4, 4))
    z[..., 0] = 50
    z[1, :, 1] = z[1, :, 3] = 20
    z[1::2, :, 2] = 5
    return np.fft.ifft(z, axis=-1, norm="ortho"), np.ones((1, 4, 4)), 1.0


if __name__ == "__main__":
    p, s, v = example()
    for sigma in (0.0, 1.25):
        result = decompose(p, s, v, sigma=sigma)
        np.testing.assert_allclose(result["gap"], result["J"] + result["R"], atol=1e-12)
        np.testing.assert_allclose(result["gap"], result["covariance_sum"], atol=1e-12)
        np.testing.assert_allclose(
            result["trace_H"] - result["trace_D"], 2 * result["J"] / v, atol=1e-12
        )
        print(
            f"sigma={sigma:g}",
            *(f"{k}={v:.8f}" for k, v in result.items()),
            f"D/H={result['D'] / result['H']:.8f}",
        )
