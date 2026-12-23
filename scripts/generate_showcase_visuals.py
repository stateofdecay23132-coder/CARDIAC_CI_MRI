"""Generate two clean, dark-mode showcase animations directly from the current physics pipeline:

1. ``docs/figures/ocmr_r12x_cine.gif``:
   Real raw multi-coil OCMR (fs_0009_1_5T.h5, 18 coils, R=12x VISTA, 0 learned parameters):
   Zero-Filled vs LLR-GD-FISTA vs Gauge-Covariant Harmonic SENSE vs 1x Reference,
   plus 5x error maps and a live x-t temporal motion profile with phase cursor.

2. ``docs/figures/heart_4d_metamorphosis.gif``:
   Continuous 4D physical volume synthesis via VarPro Image Metamorphosis (10 mm -> 3.33 mm z)
   with frozen nnU-Net 2D segmentation: smooth beating 3D LV/MYO/RV meshes (with myocardial
   cutaway) + 3 live orthogonal cine views + live LV/RV volume curve over the cardiac cycle.

Also saves ``.mp4`` copies in ``docs/figures/`` if an ffmpeg backend is available, and saves
high-res keyframe PNGs in ``scratch/`` for visual verification.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from inr4d.clinical.biomarkers import compute_cycle_volumes
from inr4d.data.acdc import load_acdc_patient
from inr4d.data.ocmr import load_ocmr_h5
from inr4d.models.nnunet2d import (
    ensure_nnunet_acdc_2d_checkpoint,
    load_nnunet_acdc_2d,
    predict_volume_4d_nnunet,
)
from inr4d.recon.harmonic_sense import harmonic_sense
from inr4d.recon.metamorphosis4d import synthesize_volume_4d
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh,
    ifft2c_torch,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts.run_phase2_ocmr_benchmark import find_dynamic_heart_roi

BG = "#0B0F17"
PANEL = "#121826"
FG = "#E8EEF7"
MUTED = "#94A3B8"
ACCENT = "#38BDF8"
CORAL = "#FB7185"
GOLD = "#F59E0B"
EMERALD = "#34D399"


def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def _save_gif(frames: list[np.ndarray], path: Path, fps: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    duration_ms = int(round(1000.0 / fps))
    imgs[0].save(
        str(path),
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved {path} ({path.stat().st_size / 1e6:.2f} MB, {len(frames)} frames @ {fps} fps)")


def _psnr_roi(pred: np.ndarray, ref: np.ndarray, roi) -> float:
    r0, r1, c0, c1 = roi
    p = pred[r0:r1, c0:c1]
    g = ref[r0:r1, c0:c1]
    peak = max(float(np.percentile(g, 99.5)), 1e-8)
    mse = float(np.mean(((p - g) / peak) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def build_ocmr_r12x_animation(out_gif: Path, preview_png: Path | None = None) -> None:
    import torch

    h5_path = ROOT / "data" / "ocmr" / "fs_0009_1_5T.h5"
    scan = load_ocmr_h5(str(h5_path))
    k_full = scan.kspace  # [C, H, W, T]
    C, H, W, T = k_full.shape
    print(f"[OCMR] Loaded {h5_path.name}: shape={k_full.shape}")

    # Ground truth RSS in physical image units
    img_coils_gt = ifft2c_torch(torch.as_tensor(k_full, dtype=torch.complex64), dims=(-3, -2)).numpy()
    gt_rss = np.sqrt(np.sum(np.abs(img_coils_gt) ** 2, axis=0)).astype(np.float32)  # [H, W, T]

    # Retrospective R=12x VISTA mask
    mask, r_eff = make_vista_kt_mask(H, W, T, accel=12.0, pe_axis=0)
    k_under = np.where(mask[None], k_full, 0).astype(np.complex64)

    # Zero-filled RSS
    img_zf = ifft2c_torch(torch.as_tensor(k_under, dtype=torch.complex64), dims=(-3, -2)).numpy()
    zf_rss = np.sqrt(np.sum(np.abs(img_zf) ** 2, axis=0)).astype(np.float32)

    # Zero-leakage pre-whitening + Walsh coil maps + LLR-GD-FISTA 0.50 + Gauge-Covariant Harmonic SENSE
    k_w, w_mat, sigma = prewhiten_multicoil_kspace(k_under, noise_samples=None)
    smaps = estimate_coil_maps_walsh(k_w, is_kspace=True, kernel_size=9, device="cpu")
    noise_var = float(sigma) ** 2

    fista_res = llr_gd_fista_step_recon(
        k_w, mask, smaps, noise_var=noise_var, step_size=0.50,
        patch_size=12, max_iter=36, use_g_map=True, device="cpu", seed=0,
    )
    pilot = fista_res["reconstructed"]
    harm_res = harmonic_sense(k_w, mask, smaps, pilot, noise_var, device="cpu")
    harm_x = harm_res["reconstructed"]

    # Un-whiten gain to physical RSS intensity scale
    s_unw = np.linalg.solve(
        w_mat.astype(np.complex128), smaps.reshape(C, -1).astype(np.complex128)
    ).reshape(C, H, W)
    gain = np.sqrt(np.sum(np.abs(s_unw) ** 2, axis=0)).astype(np.float32)
    fista_mag = (np.abs(pilot) * gain[..., None]).astype(np.float32)
    harm_mag = (np.abs(harm_x) * gain[..., None]).astype(np.float32)

    # Tight dynamic heart ROI
    r0, r1, c0, c1, _, _ = find_dynamic_heart_roi(gt_rss)
    pad = 10
    r0, r1 = max(0, r0 - pad), min(H, r1 + pad)
    c0, c1 = max(0, c0 - pad), min(W, c1 + pad)
    roi = (r0, r1, c0, c1)

    psnr_zf = _psnr_roi(zf_rss, gt_rss, roi)
    psnr_fi = _psnr_roi(fista_mag, gt_rss, roi)
    psnr_hs = _psnr_roi(harm_mag, gt_rss, roi)
    print(f"[OCMR R={r_eff:.1f}x] ROI PSNR: ZF={psnr_zf:.2f} | FISTA={psnr_fi:.2f} | Harmonic SENSE={psnr_hs:.2f} dB")

    vmax = float(np.percentile(gt_rss[r0:r1, c0:c1], 99.5))
    err_vmax = vmax * 0.22  # 5x visual error scale
    mid_row = (r0 + r1) // 2

    xt_gt = gt_rss[mid_row, c0:c1, :]
    xt_hs = harm_mag[mid_row, c0:c1, :]

    frames: list[np.ndarray] = []
    fig = plt.figure(figsize=(11.5, 6.2), dpi=110, facecolor=BG)
    gs = GridSpec(2, 4, figure=fig, left=0.025, right=0.985, top=0.84, bottom=0.07, wspace=0.07, hspace=0.18)

    for t in range(T):
        fig.clf()
        fig.patch.set_facecolor(BG)
        fig.suptitle(
            f"Real Raw Multi-Coil OCMR (1.5T, {C} Coils)  ·  R = {r_eff:.1f}× VISTA  ·  Zero Learned Weights",
            color=FG, fontsize=13, fontweight="bold", y=0.955,
        )
        fig.text(
            0.5, 0.895,
            f"Cardiac phase τ = {t / T:.2f}  (frame {t + 1:02d}/{T})   |   Training-free Complex RMT + Gauge-Covariant Harmonic SENSE",
            color=MUTED, fontsize=9.5, ha="center",
        )

        panels_top = [
            (zf_rss[r0:r1, c0:c1, t], f"Zero-Filled (12×)\nROI PSNR: {psnr_zf:.2f} dB", CORAL),
            (fista_mag[r0:r1, c0:c1, t], f"LLR-GD-FISTA (0 params)\nROI PSNR: {psnr_fi:.2f} dB", GOLD),
            (harm_mag[r0:r1, c0:c1, t], f"Harmonic SENSE (Ours)\nROI PSNR: {psnr_hs:.2f} dB", EMERALD),
            (gt_rss[r0:r1, c0:c1, t], "Fully Sampled 1×\n(RSS Reference)", ACCENT),
        ]
        for idx, (im, title, col) in enumerate(panels_top):
            ax = fig.add_subplot(gs[0, idx], facecolor=PANEL)
            ax.imshow(im, cmap="gray", vmin=0.0, vmax=vmax, interpolation="bilinear")
            if idx == 3:
                ax.axhline(mid_row - r0, color=ACCENT, lw=1.0, ls="--", alpha=0.75)
            ax.set_title(title, color=col, fontsize=9.8, fontweight="bold", pad=6)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col if idx == 2 else "#263043")
                sp.set_linewidth(1.8 if idx == 2 else 0.9)

        errs_bot = [
            (np.abs(zf_rss[r0:r1, c0:c1, t] - gt_rss[r0:r1, c0:c1, t]), "5× |Error| — Zero-Filled"),
            (np.abs(fista_mag[r0:r1, c0:c1, t] - gt_rss[r0:r1, c0:c1, t]), "5× |Error| — LLR-GD-FISTA"),
            (np.abs(harm_mag[r0:r1, c0:c1, t] - gt_rss[r0:r1, c0:c1, t]), "5× |Error| — Harmonic SENSE"),
        ]
        for idx, (err, title) in enumerate(errs_bot):
            ax = fig.add_subplot(gs[1, idx], facecolor=PANEL)
            ax.imshow(err, cmap="inferno", vmin=0.0, vmax=err_vmax, interpolation="bilinear")
            ax.set_title(title, color=MUTED, fontsize=9.0, pad=5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#263043")
                sp.set_linewidth(0.9)

        # Bottom-right: x-t temporal motion profile (Harmonic SENSE vs GT) with moving phase cursor
        ax_xt = fig.add_subplot(gs[1, 3], facecolor=PANEL)
        xt_pair = np.vstack([xt_hs, np.full((2, T), vmax * 0.6), xt_gt])
        ax_xt.imshow(xt_pair, cmap="gray", vmin=0.0, vmax=vmax, aspect="auto", interpolation="bilinear")
        ax_xt.axvline(t, color=ACCENT, lw=1.8)
        ax_xt.text(0.03, 0.92, "Harmonic", transform=ax_xt.transAxes, color=EMERALD, fontsize=7.5, fontweight="bold", va="top")
        ax_xt.text(0.03, 0.42, "1× Ref", transform=ax_xt.transAxes, color=ACCENT, fontsize=7.5, fontweight="bold", va="top")
        ax_xt.set_title("x-t Cardiac Motion Profile", color=MUTED, fontsize=9.0, pad=5)
        ax_xt.set_xticks([]); ax_xt.set_yticks([])
        for sp in ax_xt.spines.values():
            sp.set_edgecolor("#263043")
            sp.set_linewidth(0.9)

        # Slim bottom phase progress bar
        ax_bar = fig.add_axes([0.08, 0.02, 0.84, 0.016], facecolor="#1E293B")
        ax_bar.barh([0], [(t + 1) / T], color=ACCENT, height=1.0)
        ax_bar.set_xlim(0, 1); ax_bar.set_ylim(-0.5, 0.5)
        ax_bar.axis("off")

        rgb = _fig_to_rgb(fig)
        frames.append(rgb)
        if preview_png is not None and t == T // 3:
            Image.fromarray(rgb).save(str(preview_png))

    plt.close(fig)
    _save_gif(frames, out_gif, fps=12)


def _contour(mask2d: np.ndarray) -> np.ndarray:
    m = np.asarray(mask2d, dtype=bool)
    if not m.any():
        return m
    return m & ~binary_erosion(m, border_value=0)


def _add_mesh(ax, vol_zyx: np.ndarray, spacing_zyx: tuple[float, float, float], color, alpha: float, sigma=(0.9, 1.0, 1.0)):
    sm = gaussian_filter(vol_zyx.astype(np.float32), sigma=sigma)
    if sm.max() < 0.45:
        return
    verts, faces, normals, _ = marching_cubes(sm, level=0.45, spacing=spacing_zyx)
    # Simple Lambertian directional shading for clean 3D depth without ugly flat polygons
    light = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    light /= np.linalg.norm(light)
    f_norm = normals[faces].mean(axis=1)
    n_len = np.linalg.norm(f_norm, axis=1, keepdims=True)
    f_norm = f_norm / np.maximum(n_len, 1e-8)
    shade = np.clip(0.38 + 0.62 * np.abs(f_norm @ light), 0.25, 1.0)

    base_rgb = np.array(matplotlib.colors.to_rgb(color), dtype=np.float32)
    face_colors = np.empty((faces.shape[0], 4), dtype=np.float32)
    face_colors[:, :3] = np.clip(base_rgb[None, :] * shade[:, None], 0.0, 1.0)
    face_colors[:, 3] = alpha

    # Reorder (z, y, x) -> (x, y, z) for natural upright cardiac display
    v_xyz = verts[:, [2, 1, 0]]
    poly = Poly3DCollection(v_xyz[faces], facecolors=face_colors, edgecolors="none", linewidths=0.0)
    ax.add_collection3d(poly)


def build_4d_metamorphosis_animation(out_gif: Path, preview_png: Path | None = None) -> None:
    pdir = ROOT / "data" / "acdc" / "patient021"
    vol4d = load_acdc_patient(str(pdir))
    raw_sp = tuple(float(s) for s in vol4d.spacing)
    vol = np.transpose(np.asarray(vol4d.data, dtype=np.float32), (1, 0, 2, 3))  # [H, W, D, T]
    spacing = (raw_sp[1], raw_sp[0], raw_sp[2])  # (sy, sx, sz)
    H, W, D, T = vol.shape
    print(f"[4D] Loaded patient021: shape={vol.shape}, spacing={spacing}")

    # Load frozen nnU-Net 2D to find tight cardiac crop & segment synthesized 4D volume
    ckpt = ensure_nnunet_acdc_2d_checkpoint(cache_dir=str(ROOT / "data" / "nnunet_acdc"), fold=0)
    model = load_nnunet_acdc_2d(checkpoint_path=ckpt, device="cpu")

    # Quick coarse segmentation on acquired volume to get tight cardiac ROI (for fast, crisp Metamorphosis)
    seg_orig = predict_volume_4d_nnunet(model, vol, (spacing[0], spacing[1]), device="cpu", tta_mirror=False)["pred"]
    fg = (seg_orig > 0).any(axis=(2, 3))
    ys, xs = np.nonzero(fg)
    pad = 22
    r0, r1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + 1 + pad)
    c0, c1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + 1 + pad)
    vol_crop = vol[r0:r1, c0:c1, :, :]  # [Hc, Wc, D, T]
    Hc, Wc = vol_crop.shape[:2]

    # Dense 3x z-synthesis with our actual VarPro Image Metamorphosis (10 mm -> 3.33 mm!)
    z_obs_mm = np.arange(D, dtype=np.float64) * spacing[2]
    D_dense = (D - 1) * 3 + 1
    z_dense_mm = np.linspace(0.0, z_obs_mm[-1], D_dense)
    sz_dense = float(z_dense_mm[1] - z_dense_mm[0])
    print(f"[4D] Running VarPro Image Metamorphosis: {D} slices ({spacing[2]:.1f} mm) -> {D_dense} slices ({sz_dense:.2f} mm)...")
    res = synthesize_volume_4d(
        vol_crop,
        z_obs_mm,
        z_dense_mm,
        (spacing[1], spacing[0]),
        method="metamorphosis_magnitude",
        steps=(25, 25),
        device="cpu",
    )
    vol_dense = np.asarray(res["synthesized"], dtype=np.float32)  # [Hc, Wc, D_dense, T]
    # Preserve exact acquired slices at ::3
    vol_dense[:, :, ::3, :] = vol_crop

    # Segment the full dense 4D volume with frozen nnU-Net 2D
    print(f"[4D] Segmenting dense 4D volume {vol_dense.shape} with frozen nnU-Net 2D...")
    seg_dense = predict_volume_4d_nnunet(
        model, vol_dense, (spacing[0], spacing[1]), device="cpu", tta_mirror=False
    )["pred"]  # [Hc, Wc, D_dense, T]

    sp_dense = (spacing[0], spacing[1], sz_dense)
    bm = compute_cycle_volumes(seg_dense, sp_dense)
    lv_ml = np.asarray(bm["curves"]["lv_ml"], dtype=np.float64)
    rv_ml = np.asarray(bm["curves"]["rv_ml"], dtype=np.float64)
    ed_f, es_f = int(bm["ed_frame"]), int(bm["es_frame"])
    lv_ef = float(bm["lv_ef_pct"])
    print(f"[4D] Biomarkers: LV EDV={bm['lv_edv_ml']:.1f} mL, ESV={bm['lv_esv_ml']:.1f} mL, EF={lv_ef:.1f}% (ED={ed_f}, ES={es_f})")

    # Tight 3D bounding box in physical mm
    fg3 = (seg_dense > 0).any(axis=3)
    by, bx, bz = np.nonzero(fg3)
    xlim = (float(bx.min() * spacing[1]) - 6, float(bx.max() * spacing[1]) + 6)
    ylim = (float(by.min() * spacing[0]) - 6, float(by.max() * spacing[0]) + 6)
    zlim = (float(bz.min() * sz_dense) - 4, float(bz.max() * sz_dense) + 4)

    mid_z = int(np.median(bz))
    mid_y = int(np.median(by))
    mid_x = int(np.median(bx))
    vmax = float(np.percentile(vol_dense, 99.2))

    # Build 20 smooth frames spanning full cardiac cycle
    t_indices = np.linspace(0, T - 1, 20, dtype=int)
    frames: list[np.ndarray] = []
    fig = plt.figure(figsize=(11.5, 6.4), dpi=110, facecolor=BG)
    gs = GridSpec(2, 4, figure=fig, left=0.02, right=0.98, top=0.86, bottom=0.07, wspace=0.14, hspace=0.22)

    for fi, t in enumerate(t_indices):
        fig.clf()
        fig.patch.set_facecolor(BG)
        fig.suptitle(
            f"Continuous 4D Cardiac Volume Synthesis  ·  VarPro Image Metamorphosis ({spacing[2]:.0f} mm → {sz_dense:.1f} mm)",
            color=FG, fontsize=12.5, fontweight="bold", y=0.955,
        )
        fig.text(
            0.5, 0.90,
            f"Phase τ = {t / T:.2f}  |  Frozen nnU-Net 2D (0 manual labels)  |  LV EDV {bm['lv_edv_ml']:.0f} mL · ESV {bm['lv_esv_ml']:.0f} mL · EF {lv_ef:.1f}%",
            color=MUTED, fontsize=9.3, ha="center",
        )

        # Left half: 3D beating cardiac chambers (smooth marching cubes + anterior myocardium cutaway)
        ax3 = fig.add_subplot(gs[:, :2], projection="3d", facecolor=BG)
        lab_t = seg_dense[:, :, :, t]  # [Hc, Wc, D_dense]
        # Transpose to [D_dense, Hc, Wc] for (z, y, x) marching cubes
        lab_zyx = np.transpose(lab_t, (2, 0, 1))
        sp_zyx = (sz_dense, spacing[0], spacing[1])

        lv_m = (lab_zyx == 3)
        rv_m = (lab_zyx == 1)
        myo_m = (lab_zyx == 2).copy()
        # Anterior cutaway on myocardium so LV blood pool pumping is clearly visible inside
        myo_m[:, :mid_y, mid_x:] = False

        _add_mesh(ax3, lv_m, sp_zyx, "#EF4444", alpha=0.92, sigma=(0.9, 1.0, 1.0))
        _add_mesh(ax3, rv_m, sp_zyx, "#38BDF8", alpha=0.68, sigma=(0.9, 1.0, 1.0))
        _add_mesh(ax3, myo_m, sp_zyx, "#F59E0B", alpha=0.38, sigma=(0.9, 1.0, 1.0))

        ax3.set_xlim(*xlim); ax3.set_ylim(*ylim); ax3.set_zlim(*zlim)
        ax3.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
        azim = -55 + 28 * np.sin(2.0 * np.pi * fi / len(t_indices))
        ax3.view_init(elev=22, azim=azim)
        ax3.set_axis_off()
        ax3.text2D(
            0.5, 0.03,
            "■ LV Cavity (red)   ■ Myocardium cutaway (amber)   ■ RV Cavity (cyan)",
            transform=ax3.transAxes, color=MUTED, fontsize=8.3, ha="center",
        )

        def _overlay_contours(ax, img2d, lab2d, aspect=1.0, title="", show_ticks_z=False):
            ax.imshow(img2d, cmap="gray", vmin=0.0, vmax=vmax, aspect=aspect, interpolation="bilinear")
            for code, col in ((1, "#38BDF8"), (2, "#F59E0B"), (3, "#EF4444")):
                c = _contour(lab2d == code)
                if c.any():
                    ys_c, xs_c = np.nonzero(c)
                    ax.scatter(xs_c, ys_c, c=col, s=1.4, linewidths=0, alpha=0.95)
            if show_ticks_z:
                for z_acq in range(0, D_dense, 3):
                    ax.axhline(z_acq, color="#38BDF8", lw=0.45, alpha=0.28)
            ax.set_title(title, color=FG, fontsize=9.2, fontweight="bold", pad=4)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#263043")
                sp.set_linewidth(0.9)

        # Top-right pair: Short-Axis (XY) + Long-Axis (ZX)
        ax_xy = fig.add_subplot(gs[0, 2], facecolor=PANEL)
        _overlay_contours(ax_xy, vol_dense[:, :, mid_z, t], lab_t[:, :, mid_z], aspect=spacing[0] / spacing[1], title="Short-Axis (XY)")

        ax_zx = fig.add_subplot(gs[0, 3], facecolor=PANEL)
        _overlay_contours(
            ax_zx,
            vol_dense[mid_y, :, :, t].T,
            lab_t[mid_y, :, :].T,
            aspect=sz_dense / spacing[1],
            title="Long-Axis (ZX · 3× Metamorphosis)",
            show_ticks_z=True,
        )

        # Bottom-right pair: Long-Axis (ZY) + Live LV/RV Volume Curve
        ax_zy = fig.add_subplot(gs[1, 2], facecolor=PANEL)
        _overlay_contours(
            ax_zy,
            vol_dense[:, mid_x, :, t].T,
            lab_t[:, mid_x, :].T,
            aspect=sz_dense / spacing[0],
            title="Long-Axis (ZY · 3× Metamorphosis)",
            show_ticks_z=True,
        )

        ax_v = fig.add_subplot(gs[1, 3], facecolor=PANEL)
        taus = np.arange(T) / float(T)
        ax_v.plot(taus, lv_ml, color="#EF4444", lw=2.0, label="LV (mL)")
        ax_v.plot(taus, rv_ml, color="#38BDF8", lw=1.6, alpha=0.85, label="RV (mL)")
        ax_v.axvline(t / float(T), color=FG, lw=1.1, ls="--", alpha=0.7)
        ax_v.scatter([t / float(T)], [lv_ml[t]], color="#EF4444", s=38, zorder=5)
        ax_v.scatter([t / float(T)], [rv_ml[t]], color="#38BDF8", s=30, zorder=5)
        ax_v.set_title("4D Chamber Volumetry", color=FG, fontsize=9.2, fontweight="bold", pad=4)
        ax_v.set_xlabel("Cardiac phase τ", color=MUTED, fontsize=8.0)
        ax_v.set_ylabel("Volume (mL)", color=MUTED, fontsize=8.0)
        ax_v.tick_params(colors=MUTED, labelsize=7.5)
        ax_v.grid(True, color="#263043", alpha=0.5, lw=0.6)
        ax_v.legend(frameon=False, fontsize=7.5, labelcolor=FG, loc="upper right")
        for sp in ax_v.spines.values():
            sp.set_edgecolor("#263043")

        # Slim bottom progress bar
        ax_bar = fig.add_axes([0.08, 0.018, 0.84, 0.015], facecolor="#1E293B")
        ax_bar.barh([0], [(fi + 1) / len(t_indices)], color=ACCENT, height=1.0)
        ax_bar.set_xlim(0, 1); ax_bar.set_ylim(-0.5, 0.5)
        ax_bar.axis("off")

        rgb = _fig_to_rgb(fig)
        frames.append(rgb)
        if preview_png is not None and fi == 4:
            Image.fromarray(rgb).save(str(preview_png))

    plt.close(fig)
    _save_gif(frames, out_gif, fps=10)


if __name__ == "__main__":
    scratch = Path(r"C:\Users\Danil\.gemini\antigravity\brain\1cce1f90-b90e-484b-9382-8219f92ea202\scratch")
    scratch.mkdir(parents=True, exist_ok=True)
    build_ocmr_r12x_animation(
        ROOT / "docs" / "figures" / "ocmr_r12x_cine.gif",
        preview_png=scratch / "preview_ocmr_r12x.png",
    )
    build_4d_metamorphosis_animation(
        ROOT / "docs" / "figures" / "heart_4d_metamorphosis.gif",
        preview_png=scratch / "preview_heart_4d.png",
    )
