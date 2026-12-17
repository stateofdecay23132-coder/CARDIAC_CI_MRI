"""Phase 4A.2. Continuous temporal cardiac phase synthesis on complex [H, W, T_obs] volumes."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def synthesize_linear_periodic(
    x_obs: np.ndarray, tau_obs: np.ndarray, tau_query: np.ndarray
) -> np.ndarray:
    """Exact periodic piecewise-linear interpolation along the last axis."""
    x = np.asarray(x_obs, dtype=np.complex64)
    tau_o = np.asarray(tau_obs, dtype=np.float64).reshape(-1)
    tau_q = np.asarray(tau_query, dtype=np.float64).reshape(-1)
    if x.shape[-1] != tau_o.size:
        raise ValueError("tau_obs length must match the last axis of x_obs")
    tau_ext = np.concatenate(([tau_o[-1] - 1.0], tau_o, [tau_o[0] + 1.0]))
    x_ext = np.concatenate((x[..., -1:], x, x[..., :1]), axis=-1)
    hi = np.searchsorted(tau_ext, tau_q, side="right")
    hi = np.clip(hi, 1, tau_ext.size - 1)
    lo = hi - 1
    alpha = (tau_q - tau_ext[lo]) / (tau_ext[hi] - tau_ext[lo])
    out = (1.0 - alpha) * x_ext[..., lo] + alpha * x_ext[..., hi]
    return out.astype(np.complex64)


def synthesize_cubic_periodic(
    x_obs: np.ndarray, tau_obs: np.ndarray, tau_query: np.ndarray
) -> np.ndarray:
    """Periodic cubic-spline interpolation on real and imaginary parts separately."""
    x = np.asarray(x_obs, dtype=np.complex128)
    tau_o = np.asarray(tau_obs, dtype=np.float64).reshape(-1)
    tau_q = np.asarray(tau_query, dtype=np.float64).reshape(-1)
    if x.shape[-1] != tau_o.size:
        raise ValueError("tau_obs length must match the last axis of x_obs")
    tau_ext = np.concatenate((tau_o, [tau_o[0] + 1.0]))
    vals_ext = np.concatenate((x, x[..., :1]), axis=-1)
    tau_eval = np.where(tau_q < tau_o[0], tau_q + 1.0, tau_q)
    real_spline = CubicSpline(tau_ext, vals_ext.real, axis=-1, bc_type="periodic")
    imag_spline = CubicSpline(tau_ext, vals_ext.imag, axis=-1, bc_type="periodic")
    out = real_spline(tau_eval) + 1j * imag_spline(tau_eval)
    return out.astype(np.complex64)


def is_uniform_periodic_grid(tau_obs: np.ndarray, atol: float = 1e-6) -> bool:
    """Return True iff ``tau_obs`` is strictly increasing in [0, 1) and uniformly periodic."""
    tau_o = np.asarray(tau_obs, dtype=np.float64).reshape(-1)
    if tau_o.size == 0:
        return False
    if not (np.all(tau_o >= 0.0) and np.all(tau_o < 1.0)):
        return False
    if tau_o.size > 1 and not np.all(np.diff(tau_o) > 0.0):
        return False
    diffs = np.diff(np.concatenate([tau_o, [tau_o[0] + 1.0]]))
    return bool(np.allclose(diffs, 1.0 / tau_o.size, atol=atol))


def synthesize_fourier_sym_nyquist(
    x_obs: np.ndarray,
    tau_query: np.ndarray,
    tau_obs: np.ndarray | None = None,
) -> np.ndarray:
    """Exact trigonometric synthesis on a uniform grid with symmetric Nyquist handling."""
    if tau_obs is not None and not is_uniform_periodic_grid(tau_obs):
        raise ValueError(
            "synthesize_fourier_sym_nyquist requires a uniform periodic grid; "
            "use synthesize_fourier_ls for odd-T / non-uniform grids"
        )
    x = np.asarray(x_obs, dtype=np.complex128)
    T_obs = x.shape[-1]
    tau_q = np.asarray(tau_query, dtype=np.float64).reshape(-1)
    Z = np.fft.fft(x, axis=-1, norm="ortho")
    freqs = np.rint(np.fft.fftfreq(T_obs) * T_obs).astype(int)
    E = np.zeros((T_obs, tau_q.size), dtype=np.complex128)
    scale = 1.0 / np.sqrt(float(T_obs))
    for idx, k in enumerate(freqs):
        if T_obs % 2 == 0 and idx == T_obs // 2:
            E[idx] = np.cos(np.pi * T_obs * tau_q) * scale
        else:
            E[idx] = np.exp(1j * 2.0 * np.pi * k * tau_q) * scale
    return np.einsum("...t,tq->...q", Z, E).astype(np.complex64)


def synthesize_fourier_ls(
    x_obs: np.ndarray,
    tau_obs: np.ndarray,
    tau_query: np.ndarray,
    reg_lambda: float = 0.0,
) -> np.ndarray:
    """Exact trigonometric least-squares synthesis on arbitrary phase coordinates."""
    x = np.asarray(x_obs, dtype=np.complex128)
    tau_o = np.asarray(tau_obs, dtype=np.float64).reshape(-1)
    tau_q = np.asarray(tau_query, dtype=np.float64).reshape(-1)
    T_obs = x.shape[-1]
    if tau_o.size != T_obs:
        raise ValueError("tau_obs length must match the last axis of x_obs")
    k_max = (T_obs - 1) // 2
    ks = np.arange(-k_max, k_max + 1, dtype=np.float64)
    B_obs = np.exp(1j * 2.0 * np.pi * np.outer(tau_o, ks))
    B_q = np.exp(1j * 2.0 * np.pi * np.outer(tau_q, ks))
    if T_obs % 2 == 0:
        B_obs = np.concatenate(
            (B_obs, np.cos(np.pi * T_obs * tau_o)[:, None]), axis=1
        )
        B_q = np.concatenate(
            (B_q, np.cos(np.pi * T_obs * tau_q)[:, None]), axis=1
        )
        omega = np.concatenate((ks, [T_obs / 2.0]))
    else:
        omega = ks

    leading = x.shape[:-1]
    X_flat = x.reshape(-1, T_obs).T
    if float(reg_lambda) == 0.0:
        C, _, _, _ = np.linalg.lstsq(B_obs, X_flat, rcond=None)
    else:
        normal_mat = B_obs.conj().T @ B_obs + float(reg_lambda) * np.diag(omega ** 2)
        rhs = B_obs.conj().T @ X_flat
        C = np.linalg.solve(normal_mat, rhs)
    X_q = (B_q @ C).T.reshape(*leading, tau_q.size)
    return X_q.astype(np.complex64)


def split_leave50_temporal(
    kspace: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split [C, H, W, T] into even observed and odd hidden phases with exact tau."""
    arr = np.asarray(kspace)
    T = arr.shape[-1]
    t_obs = np.arange(0, T, 2)
    t_hid = np.arange(1, T, 2)
    k_obs = arr[..., t_obs]
    k_hid = arr[..., t_hid]
    tau_obs = t_obs.astype(np.float64) / float(T)
    tau_hid = t_hid.astype(np.float64) / float(T)
    return k_obs, k_hid, tau_obs, tau_hid
