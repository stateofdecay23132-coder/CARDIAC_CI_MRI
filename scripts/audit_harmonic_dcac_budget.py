"""AI-assisted: A2c independent DC/AC WLS and equal-budget classical audit on the two OCMR pilots.

See docs/research/DCAC_BUDGET_PROTOCOL_RU.md.
No downloads, no GPU, no GT hyperparameter tuning, no modification of frozen Phase 3H.
Run from repo root with:
    PYTHONPATH=src:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
        python -m scripts.audit_harmonic_dcac_budget --data data/ocmr
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.ndimage import gaussian_filter

from inr4d.recon import harmonic_sense as h
from inr4d.recon.multicoil import MultiCoilKTOperator
from inr4d.recon.stein_gd import llr_gd_denoise_and_div_torch
from inr4d.recon.vamp import kt_linear_multicoil_recon
from scripts import audit_harmonic_mechanism as mech
from scripts import run_phase3h as bench

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/research/DCAC_BUDGET_PROTOCOL_RU.md"
PROTOCOL_SHA = "19f98fadf73162704a22a1a413980fc7dd1bc48dca78f314d76b10883464008b"
ARCHIVE = mech.ARCHIVE
ARCHIVE_SHA = mech.ARCHIVE_SHA
PILOTS = mech.PILOTS
CPU = torch.device("cpu")

FISTA_CHECKPOINTS = (36, 72, 108)
FISTA_ARMS = ("F36", "F72", "F108")
PCG_ARMS = ("QT_u", "QT", "D1", "D", "H")
ALL_ARMS = FISTA_ARMS + PCG_ARMS
PRIMARY_COMPARATORS = ("D", "D1", "QT", "QT_u", "F72")


class CountedMultiCoilOperator(MultiCoilKTOperator):
    """Exact MultiCoilKTOperator subclass tracking A, A^H, and normal evaluations."""

    def __init__(self, smaps: torch.Tensor, mask: torch.Tensor):
        super().__init__(smaps, mask)
        self.a_calls = 0
        self.ah_calls = 0
        self.normal_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.a_calls += 1
        return super().forward(x)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        self.ah_calls += 1
        return super().adjoint(y)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        self.normal_calls += 1
        return super().normal(x)

    def normal_uncounted(self, x: torch.Tensor) -> torch.Tensor:
        """Diagnostic A^H A(x) evaluation that does NOT mutate a_calls / ah_calls / normal_calls."""
        return MultiCoilKTOperator.adjoint(self, MultiCoilKTOperator.forward(self, x))


def build_temporal_only_components(
    pilot: np.ndarray,
    variance: float,
) -> dict:
    """Build only temporal-FD weights (beta_qt, beta_qtu) without unused spatial edge weights."""
    p = np.asarray(pilot, dtype=np.complex128)
    if p.ndim != 3:
        raise ValueError("Expected 3D pilot [H, W, T]")
    t = p.shape[-1]
    if t < 2 or not math.isfinite(variance) or variance <= 0:
        raise ValueError("Expected T >= 2 and finite positive noise variance")
    p_bar = np.mean(p, axis=-1)
    p_tilde = p - p_bar[..., None]
    dyn_power = _pool_np(np.mean(np.abs(p_tilde) ** 2, axis=-1))
    dyn_power_global = float(np.mean(dyn_power))
    t_scale = float(variance) * (t * t - 1.0) / (12.0 * t)
    beta_qt = t_scale / (dyn_power + float(variance) / t)
    beta_qtu = np.full_like(beta_qt, t_scale / (dyn_power_global + float(variance) / t))
    return {
        "beta_qt": beta_qt,
        "beta_qtu": beta_qtu,
        "t": t,
    }


def _pool_np(arr: np.ndarray) -> np.ndarray:
    """Deterministic cyclic Gaussian spatial pooling matching 3H (sigma = 1.25 px)."""
    if arr.ndim == 2:
        return gaussian_filter(arr, (h.POOL_SIGMA_PX, h.POOL_SIGMA_PX), mode="wrap")
    if arr.ndim == 3:
        return gaussian_filter(arr, (h.POOL_SIGMA_PX, h.POOL_SIGMA_PX, 0.0), mode="wrap")
    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")


def build_image_space_components(
    pilot: np.ndarray,
    smaps: np.ndarray,
    variance: float,
    use_transport: bool = True,
) -> dict:
    """Build independent 2-component DC/AC WLS and cyclic temporal FD weights purely in image space.

    Never reads or depends on Phase 3H per-harmonic weights.
    """
    p = np.asarray(pilot, dtype=np.complex128)
    s = np.asarray(smaps, dtype=np.complex128)
    if p.ndim != 3 or s.ndim != 3 or s.shape[1:] != p.shape[:2]:
        raise ValueError("Incompatible pilot and smaps shapes")
    t = p.shape[-1]
    if t < 2 or not math.isfinite(variance) or variance <= 0:
        raise ValueError("Expected T >= 2 and finite positive noise variance")

    p_bar = np.mean(p, axis=-1)  # [H, W]
    p_tilde = p - p_bar[..., None]  # [H, W, T]
    dyn_power = _pool_np(np.mean(np.abs(p_tilde) ** 2, axis=-1))  # [H, W]
    dyn_power_global = float(np.mean(dyn_power))

    # Cyclic 1st-order temporal difference coefficients (Parseval-exact to 4 sin^2(pi k / T))
    # n_terms=1 for temporal-only (QT, QT_u), n_terms=3 for DC/AC + temporal (D, D1).
    t_scale = float(variance) * (t * t - 1.0) / (12.0 * t)
    beta_qt = t_scale / (dyn_power + float(variance) / t)  # [H, W]
    beta_qtu = np.full_like(beta_qt, t_scale / (dyn_power_global + float(variance) / t))
    beta_dcac = beta_qt / 3.0

    dc_weights = []
    ac_weights = []
    transports = []
    for axis in (0, 1):
        overlap = np.einsum("chw,chw->hw", s.conj(), np.roll(s, -1, axis=axis + 1))
        active = (np.abs(overlap) >= 1e-8).astype(np.float64)
        u = overlap / np.maximum(np.abs(overlap), 1e-8) if use_transport else np.ones_like(overlap)

        diff_dc = p_bar - u * np.roll(p_bar, -1, axis=axis)
        e_dc = float(t) * (np.abs(diff_dc) ** 2)
        l_dc = _pool_np(e_dc)
        w_dc = (active / 2.0) * float(variance) / (float(variance) + l_dc)

        diff_ac = p_tilde - u[..., None] * np.roll(p_tilde, -1, axis=axis)
        e_ac = np.sum(np.abs(diff_ac) ** 2, axis=-1) / float(t - 1)
        l_ac = _pool_np(e_ac)
        w_ac = (active / 3.0) * float(variance) / (float(variance) + l_ac)

        mech.require(
            np.isfinite(w_dc).all() and (w_dc >= 0).all()
            and np.isfinite(w_ac).all() and (w_ac >= 0).all(),
            "Nonfinite or negative DC/AC WLS weights",
        )
        dc_weights.append(w_dc)
        ac_weights.append(w_ac)
        transports.append(u)

    return {
        "beta_qt": beta_qt,
        "beta_qtu": beta_qtu,
        "beta_dcac": beta_dcac,
        "w_dc": dc_weights,
        "w_ac": ac_weights,
        "u": transports,
        "t": t,
    }


def apply_image_space_prior(
    x: np.ndarray,
    beta_t: np.ndarray,
    w_dc: list[np.ndarray] | None = None,
    w_ac: list[np.ndarray] | None = None,
    transports: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Apply the quadratic prior Q(x) directly in image space [H, W, T] without temporal FFT."""
    arr = np.asarray(x, dtype=np.complex128)
    t = arr.shape[-1]
    out = np.zeros_like(arr)

    # Cyclic 1st-order temporal Laplacian: D_t^H D_t x_t = 2 x_t - x_{t+1} - x_{t-1}
    lap_t = 2.0 * arr - np.roll(arr, -1, axis=-1) - np.roll(arr, 1, axis=-1)
    out = out + beta_t[..., None] * lap_t

    if w_dc is not None and w_ac is not None and transports is not None:
        x_bar = np.mean(arr, axis=-1)  # [H, W]
        x_tilde = arr - x_bar[..., None]  # [H, W, T]
        sp_dc = np.zeros_like(x_bar)
        sp_ac = np.zeros_like(x_tilde)
        for axis in (0, 1):
            wd, wa, u = w_dc[axis], w_ac[axis], transports[axis]
            ld, la = wd * u, wa * u
            sp_dc = (
                sp_dc
                + (wd + np.roll(wd, 1, axis=axis)) * x_bar
                - ld * np.roll(x_bar, -1, axis=axis)
                - np.roll(ld.conj() * x_bar, 1, axis=axis)
            )
            sp_ac = (
                sp_ac
                + (wa + np.roll(wa, 1, axis=axis))[..., None] * x_tilde
                - la[..., None] * np.roll(x_tilde, -1, axis=axis)
                - np.roll(la.conj()[..., None] * x_tilde, 1, axis=axis)
            )
        # Note: grad_{x_it} of (T * |x_bar_i - u x_bar_j|^2) = (sp_dc)_i broadcast across t,
        # and grad_{x_it} of (sum_t |x_tilde_it - u x_tilde_jt|^2) = (sp_ac)_it projected to zero-mean!
        sp_ac = sp_ac - np.mean(sp_ac, axis=-1, keepdims=True)
        out = out + sp_dc[..., None] + sp_ac
    return out


def components_to_spectral_precision(
    comp: dict,
    arm: str,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Convert image-space components into exact Parseval-equivalent spectral (diag, links) for PCG."""
    t = comp["t"]
    k = np.arange(t, dtype=np.float64)
    lam = 4.0 * np.sin(math.pi * k / float(t)) ** 2  # [T]

    if arm == "QT_u":
        diag = comp["beta_qtu"][..., None] * lam[None, None, :]
        links = [
            torch.zeros((*comp["beta_qtu"].shape, t), dtype=torch.complex64),
            torch.zeros((*comp["beta_qtu"].shape, t), dtype=torch.complex64),
        ]
        return torch.tensor(diag, dtype=torch.float32), links

    if arm == "QT":
        diag = comp["beta_qt"][..., None] * lam[None, None, :]
        links = [
            torch.zeros((*comp["beta_qt"].shape, t), dtype=torch.complex64),
            torch.zeros((*comp["beta_qt"].shape, t), dtype=torch.complex64),
        ]
        return torch.tensor(diag, dtype=torch.float32), links

    if arm in ("D", "D1"):
        diag = comp["beta_dcac"][..., None] * lam[None, None, :]
        links = []
        for axis in (0, 1):
            w_dc = comp["w_dc"][axis][..., None]  # [H, W, 1]
            w_ac = np.broadcast_to(comp["w_ac"][axis][..., None], (*comp["w_ac"][axis].shape, t - 1))
            w = np.concatenate((w_dc, w_ac), axis=-1)  # [H, W, T]
            u = comp["u"][axis][..., None]
            diag = diag + w + np.roll(w, 1, axis=axis)
            links.append(torch.tensor(w * u, dtype=torch.complex64))
        return torch.tensor(diag, dtype=torch.float32), links

    raise ValueError(f"Unsupported spectral conversion arm: {arm}")


def pilot_ac_energy_diagnostics(pilot: np.ndarray, smaps: np.ndarray, variance: float) -> dict:
    """Measure exact pilot AC penalty energy ratios B/H and D/H (direct Jensen verification)."""
    p = np.asarray(pilot, dtype=np.complex128)
    s = np.asarray(smaps, dtype=np.complex128)
    z = np.fft.fft(p, axis=-1, norm="ortho")
    t = p.shape[-1]
    k = np.arange(t)
    comp_d = build_image_space_components(p, s, variance, use_transport=True)

    b_over_h = []
    d_over_h = []
    jensen_max_violation = 0.0
    for axis in (0, 1):
        overlap = np.einsum("chw,chw->hw", s.conj(), np.roll(s, -1, axis=axis + 1))[..., None]
        active = (np.abs(overlap) >= 1e-8).astype(np.float64)
        u = overlap / np.maximum(np.abs(overlap), 1e-8)
        power = np.abs(z - u * np.roll(z, -1, axis=axis)) ** 2
        local = _pool_np(0.5 * (power + power[..., (-k) % t]))
        w_h = active * float(variance) / (float(variance) + local) / (2.0 + (k != 0))
        w_h_ac = w_h[..., 1:]
        power_ac = power[..., 1:]
        w_b_ac = np.mean(w_h_ac, axis=-1, keepdims=True)
        w_d_ac = comp_d["w_ac"][axis][..., None]

        # Exact Jensen inequality: w_d_ac <= w_b_ac pointwise (up to floating-point tolerance)
        jensen_max_violation = max(jensen_max_violation, float(np.max(w_d_ac - w_b_ac)))
        e_h = float(np.sum(w_h_ac * power_ac))
        e_b = float(np.sum(w_b_ac * power_ac))
        e_d = float(np.sum(w_d_ac * power_ac))
        mech.require(
            e_h > 0 or (e_b == 0 and e_d == 0),
            "Zero AC penalty energy in H with nonzero control energy",
        )
        b_over_h.append(e_b / e_h if e_h > 0 else 1.0)
        d_over_h.append(e_d / e_h if e_h > 0 else 1.0)

    return {
        "ac_energy_b_over_h": b_over_h,
        "ac_energy_d_over_h": d_over_h,
        "jensen_max_violation": jensen_max_violation,
    }


@torch.no_grad()
def run_fista_trajectory(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    checkpoints: tuple[int, ...] = FISTA_CHECKPOINTS,
    step_size: float = 0.50,
    patch_size: int = 12,
    use_g_map: bool = True,
    seed: int = 0,
    device: torch.device = CPU,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Bit-exact instrumented GD-FISTA 0.50 trajectory capturing checkpoints with exact cost."""
    max_iter = max(checkpoints)
    ckpt_set = set(checkpoints)
    t0 = time.perf_counter()

    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=device)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=device)
    op = CountedMultiCoilOperator(s_t, m_t)

    Ahy = op.adjoint(y_t)
    ahy_norm = max(float(torch.linalg.vector_norm(Ahy).item()), 1e-12)
    g_map = (
        op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed)
        if use_g_map
        else None
    )
    gmap_a_calls, gmap_ah_calls, gmap_normal_calls = op.a_calls, op.ah_calls, op.normal_calls

    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    v_eff = max(float(noise_var), 1e-10) / math.sqrt(r_eff)
    x = torch.as_tensor(
        kt_linear_multicoil_recon(k_under, mask, smaps, device=device),
        dtype=torch.complex64,
        device=device,
    )
    # kt_linear_multicoil_recon performs 1 multi-coil adjoint projection (ifft2c + S^H)
    init_ah_calls = 1

    z = x.clone()
    t_f = 1.0
    images: dict[str, np.ndarray] = {}
    costs: dict[str, dict] = {}
    svd_calls = 0

    for it in range(1, max_iter + 1):
        x_prev = x
        u = z - float(step_size) * (op.normal(z) - Ahy)
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next, _, _ = llr_gd_denoise_and_div_torch(
            u,
            noise_var=v_eff,
            patch_size=patch_size,
            shift=sh,
            g_map=g_map,
            use_fp64=False,
            compute_div=False,
        )
        svd_calls += 1
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        z = x_next + ((t_f - 1.0) / t_next) * (x_next - x_prev)
        x = x_next
        t_f = t_next

        if it in ckpt_set:
            elapsed = time.perf_counter() - t0
            arm = f"F{it}"
            rel_step = float(
                torch.linalg.vector_norm(x - x_prev).item()
                / max(float(torch.linalg.vector_norm(x_prev).item()), 1e-12)
            )
            # Compute diagnostic data-normal residual WITHOUT mutating operator counters
            res_vec = op.normal_uncounted(x) - Ahy
            data_normal_res = float(torch.linalg.vector_norm(res_vec).item()) / ahy_norm
            images[arm] = x.detach().cpu().numpy().astype(np.complex64)
            costs[arm] = {
                "iterations": it,
                "stage1_sec": float(elapsed),
                "stage2_sec": 0.0,
                "total_sec": float(elapsed),
                "a_calls_total": int(op.a_calls),
                "ah_calls_total": int(op.ah_calls + init_ah_calls),
                "fft_normal_calls": int(op.normal_calls),
                "gmap_a_calls": int(gmap_a_calls),
                "gmap_ah_calls": int(gmap_ah_calls),
                "gmap_normal_calls": int(gmap_normal_calls),
                "gram_normal_calls": 0,
                "svd_calls": int(svd_calls),
                "rel_step_change": rel_step,
                "data_normal_residual": data_normal_res,
            }

    return images, costs


@torch.no_grad()
def run_pcg_arms(
    k: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    pilot: np.ndarray,
    variance: float,
    f36_cost: dict,
    refine: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, np.ndarray]]:
    """Run all five Stage-2 PCG arms from the shared F36 pilot with exact timing and op counts."""
    y, m, s_t, x0 = h._inputs(k, mask, smaps, pilot, CPU)
    op = CountedMultiCoilOperator(s_t, m)

    t_setup0 = time.perf_counter()
    normal_fn = h._cartesian_normal(op)
    uses_gram = normal_fn != op.normal
    rhs = h._tfft(op.adjoint(y))
    z0 = h._tfft(x0)
    data_diag = s_t.abs().square().sum(0)[..., None] * m.float().mean()
    shared_setup_sec = time.perf_counter() - t_setup0
    shared_ah_calls = int(op.ah_calls)  # 1

    # Build priors independently and time each arm's own prior construction
    prior_specs: dict[str, tuple[tuple[torch.Tensor, list[torch.Tensor]], float]] = {}

    t_qt = time.perf_counter()
    comp_qt = build_temporal_only_components(pilot, variance)
    dt_comp_qt = time.perf_counter() - t_qt
    for arm in ("QT_u", "QT"):
        t_c = time.perf_counter()
        prec = components_to_spectral_precision(comp_qt, arm)
        dt_c = time.perf_counter() - t_c
        prior_specs[arm] = (prec, dt_comp_qt + dt_c)

    t_p = time.perf_counter()
    comp_u = build_image_space_components(pilot, smaps, variance, use_transport=True)
    prec_d = components_to_spectral_precision(comp_u, "D")
    prior_specs["D"] = (prec_d, time.perf_counter() - t_p)

    t_p1 = time.perf_counter()
    comp_u1 = build_image_space_components(pilot, smaps, variance, use_transport=False)
    prec_d1 = components_to_spectral_precision(comp_u1, "D1")
    prior_specs["D1"] = (prec_d1, time.perf_counter() - t_p1)

    t_ph = time.perf_counter()
    prec_h = h._precision(x0, s_t, float(variance))
    prior_specs["H"] = (prec_h, time.perf_counter() - t_ph)

    out: dict[str, np.ndarray] = {}
    costs: dict[str, dict] = {}
    refined: dict[str, np.ndarray] = {}

    for arm in PCG_ARMS:
        (diag, links), prior_sec = prior_specs[arm]
        normal_counter = {"count": 0}

        def counted_normal(z_img: torch.Tensor) -> torch.Tensor:
            normal_counter["count"] += 1
            return normal_fn(z_img)

        def lhs(z_freq: torch.Tensor) -> torch.Tensor:
            return h._tfft(counted_normal(h._tifft(z_freq))) + h._graph(z_freq, diag, links)

        pre = (data_diag + diag).clamp_min(1e-10).reciprocal()
        t_pcg0 = time.perf_counter()
        z_sol, steps, rel_res = h._pcg(lhs, rhs, z0, pre)
        img = h._tifft(z_sol).cpu().numpy().astype(np.complex64)
        pcg_sec = time.perf_counter() - t_pcg0
        main_normal_calls = int(normal_counter["count"])

        mech.require(np.isfinite(img).all(), f"Nonfinite output in {arm}")
        out[arm] = img

        extra_info = {}
        if refine:
            z_ref, extra_steps, ref_res = h._pcg(lhs, rhs, z_sol, pre)
            img_ref = h._tifft(z_ref).cpu().numpy().astype(np.complex64)
            mech.require(np.isfinite(img_ref).all(), f"Nonfinite refined output in {arm}")
            refined[arm] = img_ref
            extra_info = {
                "extra_steps": int(extra_steps),
                "refined_residual": float(ref_res),
            }

        stage2_sec = float(shared_setup_sec + prior_sec + pcg_sec)
        costs[arm] = {
            "steps": int(steps),
            "residual": float(rel_res),
            "stage1_sec": float(f36_cost["stage1_sec"]),
            "stage2_setup_sec": float(shared_setup_sec),
            "stage2_prior_sec": float(prior_sec),
            "stage2_pcg_sec": float(pcg_sec),
            "stage2_sec": stage2_sec,
            "total_sec": float(f36_cost["stage1_sec"] + stage2_sec),
            "a_calls_total": int(f36_cost["a_calls_total"] + (0 if uses_gram else main_normal_calls)),
            "ah_calls_total": int(
                f36_cost["ah_calls_total"] + shared_ah_calls + (0 if uses_gram else main_normal_calls)
            ),
            "fft_normal_calls": int(
                f36_cost["fft_normal_calls"] + (0 if uses_gram else main_normal_calls)
            ),
            "gram_normal_calls": int(main_normal_calls if uses_gram else 0),
            "normal_uses_gram": bool(uses_gram),
            "svd_calls": int(f36_cost["svd_calls"]),
            **extra_info,
        }

    return out, costs, refined


def fit_split(
    raw: np.ndarray,
    noise: np.ndarray | None,
    mask: np.ndarray,
    refine: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, dict], dict[str, np.ndarray], dict]:
    """Run all 8 arms strictly from masked observations (unseen k-space replaced with NaN)."""
    masked = np.where(mask[None], raw, np.nan)
    k, w, s, v = bench.measure(masked, noise, mask, CPU)
    mech.require(np.isfinite(k).all() and not k[:, ~mask].any(), "Mask isolation failed")

    fista_imgs, fista_costs = run_fista_trajectory(
        k,
        mask,
        s,
        noise_var=v,
        checkpoints=FISTA_CHECKPOINTS,
        step_size=0.50,
        patch_size=12,
        use_g_map=True,
        seed=0,
        device=CPU,
    )
    energy_diag = pilot_ac_energy_diagnostics(fista_imgs["F36"], s, v)
    pcg_imgs, pcg_costs, refined = run_pcg_arms(
        k,
        mask,
        s,
        fista_imgs["F36"],
        v,
        fista_costs["F36"],
        refine=refine,
    )
    images = {**fista_imgs, **pcg_imgs}
    costs = {**fista_costs, **pcg_costs}
    return w, s, images, costs, refined, energy_diag


def assess_pilot(
    scores: dict[str, dict[str, float]],
    refined_psnr: dict[str, float],
    obs_costs: dict[str, dict],
    train_costs: dict[str, dict],
) -> dict:
    """Evaluate pre-registered A2c +0.30 dB screen against all simple non-harmonic comparators."""
    mech.require(set(scores) == set(ALL_ARMS), "Missing arm in scores")
    mech.require(set(refined_psnr) == set(PCG_ARMS), "Missing PCG refinement check")

    h_minus = {
        arm: {key: float(val - scores[arm][key]) for key, val in scores["H"].items()}
        for arm in ALL_ARMS
        if arm != "H"
    }
    d_minus_d1 = {
        key: float(scores["D"][key] - scores["D1"][key]) for key in scores["D"]
    }

    pcg_drift_db = {
        arm: float(refined_psnr[arm] - scores[arm]["sense_psnr_roi"])
        for arm in PCG_ARMS
    }
    max_pcg_drift_db = max(abs(x) for x in pcg_drift_db.values())

    unresolved = []
    for split_name, cdict in (("observed", obs_costs), ("train", train_costs)):
        for arm in PCG_ARMS:
            item = cdict[arm]
            if max(item["residual"], item.get("refined_residual", 0.0)) > 1e-3:
                unresolved.append(f"{split_name}/{arm}")

    passes_vs = {}
    for comp in PRIMARY_COMPARATORS:
        diff = h_minus[comp]
        passes_vs[comp] = bool(
            not unresolved
            and max_pcg_drift_db <= 0.01
            and diff["sense_psnr_roi"] >= 0.30
            and diff["dynamic_complex_psnr"] > 0.0
            and diff["sense_hfen_roi"] <= 0.0
            and diff["valK"] <= 0.0
        )

    return {
        "h_minus": h_minus,
        "d_minus_d1": d_minus_d1,
        "pcg_drift_db": pcg_drift_db,
        "max_pcg_drift_db": float(max_pcg_drift_db),
        "unresolved": unresolved,
        "passes_vs": passes_vs,
        "passes_screen": all(passes_vs.values()),
    }


def locked_inputs() -> dict[str, dict]:
    for path, expected in ((PROTOCOL, PROTOCOL_SHA), (ARCHIVE, ARCHIVE_SHA)):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        mech.require(hashlib.sha256(content).hexdigest() == expected, f"Changed input {path.name}")
    records = json.loads(ARCHIVE.read_bytes())["records"]
    rows = [r for r in records if r["file"] in PILOTS and r["regime"] == "R8x_vista"]
    mech.require(len(rows) == 2 and {r["file"] for r in rows} == set(PILOTS), "Pilot mismatch")
    mech.require(h.PCG_STEPS == 28 and h.POOL_SIGMA_PX == 1.25, "Baseline constants changed")
    return {r["file"]: r for r in rows}


def evaluate_pilot(path: Path, row: dict) -> dict:
    scan = bench.load_ocmr_h5(path)
    mask, train, val = mech.split(scan.kspace.shape[1:], row)

    w, s, obs_imgs, obs_costs, obs_refined, energy_diag = fit_split(
        scan.kspace, scan.noise_samples, mask, refine=True
    )
    wt, st, train_imgs, train_costs, _, _ = fit_split(
        scan.kspace, scan.noise_samples, train, refine=False
    )

    # Open reference ONLY after freezing all reconstructed outputs on both splits
    _, projection, sense, roi = bench.reference(bench.whiten_with(w, scan.kspace), s, CPU)
    mech.require(list(roi) == row["roi"], "Reference ROI mismatch")
    target = bench.whiten_with(wt, np.where(val[None], scan.kspace, 0))
    mech.require(np.linalg.norm(target) > 0, "Empty validation target")

    scores: dict[str, dict[str, float]] = {}
    for arm in ALL_ARMS:
        sc = bench.signal_scores(obs_imgs[arm], sense, projection, roi)
        sc["valK"] = float(bench._compute_dc_residual(train_imgs[arm], target, val, st, CPU))
        scores[arm] = {k: float(v) for k, v in sc.items()}

    # Verify strict reproduction of locked Phase 3H archive for H and F36
    for arm_name, ref_key in (("H", "harmonic"), ("F36", "fista")):
        for key in ("sense_psnr_roi", "complex_psnr"):
            mech.require(
                abs(scores[arm_name][key] - row["methods"][ref_key][key]) <= 0.01,
                f"Archive mismatch {arm_name}/{key}",
            )
        mech.require(
            abs(scores[arm_name]["valK"] - row["validation"][ref_key]) <= 0.001,
            f"Archive mismatch {arm_name}/valK",
        )

    refined_psnr = {
        arm: float(bench.signal_scores(img, sense, projection, roi)["sense_psnr_roi"])
        for arm, img in obs_refined.items()
    }
    assessment = assess_pilot(scores, refined_psnr, obs_costs, train_costs)

    result = {
        "scores": scores,
        "refined_sense_psnr": refined_psnr,
        "costs": {"observed": obs_costs, "train": train_costs},
        "energy_diagnostics": energy_diag,
        **assessment,
    }
    json.dumps(result, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Local OCMR directory with 2 pilots")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    torch.set_num_threads(2)
    rows = locked_inputs()
    for name in PILOTS:
        mech.verify_input(args.data / name, rows[name])

    pilots = {name: evaluate_pilot(args.data / name, rows[name]) for name in PILOTS}
    passes_vs_overall = {
        comp: all(pilots[name]["passes_vs"][comp] for name in PILOTS)
        for comp in PRIMARY_COMPARATORS
    }
    report = {
        "protocol_sha256": PROTOCOL_SHA,
        "archive_sha256": ARCHIVE_SHA,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pilots": pilots,
        "passes_vs_overall": passes_vs_overall,
        "passes_screen": all(x["passes_screen"] for x in pilots.values()),
    }
    payload = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
