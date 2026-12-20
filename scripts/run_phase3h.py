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
import subprocess
import tempfile
import shutil
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_laplace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from inr4d.data.ocmr import load_ocmr_h5
from inr4d.recon.harmonic_sense import harmonic_sense, coil_prediction
from inr4d.recon.multicoil import (
    estimate_coil_maps_walsh, ifft2c_torch, make_vista_kt_mask, prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import llr_gd_fista_step_recon
from scripts import phase3_protocol as protocol
from scripts import phase3h_report as report
from scripts.run_phase2_ocmr_benchmark import ensure_ocmr_file, find_dynamic_heart_roi
from scripts.run_phase3a_ocmr_downstream import (
    _compute_anatomical_psnr, _compute_dc_residual, _rss_from_xhat,
    _extract_gt_reference, _evaluate_downstream_method,
)
from scripts.run_phase3d_promptmr_and_prospective import (
    _atomic_write_json, _compute_metrics_rss_from_rss as rss_scores,
)

PILOT = ("fs_0151_0_55T.h5", "fs_0009_1_5T.h5")
CHECK = ("fs_0111_0_55T.h5", "fs_0039_3T.h5")
AUDIT = (CHECK[0], "fs_0089_1_5T.h5", CHECK[1])
DEV = PILOT + ("fs_0038_3T.h5",)
# Other fs/sym/sax/ind/noa files in the OCMR manifest, excluding prior dev.
# Three have been used for validation in Phase 2. Never pool with the 34.
EXTRA = ("fs_0055_1_5T.h5", "fs_0146_0_55T.h5", "fs_0150_0_55T.h5",
         "fs_0025_3T.h5", "fs_0026_3T.h5", "fs_0027_3T.h5", "fs_0028_3T.h5")
PM_REV = "934eeda6d4d18cd39e406fa1eee9e1f70603cb5e"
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
    k, w, sigma = prewhiten_multicoil_kspace(np.asarray(raw, dtype=np.complex64),
                                            noise_samples=noise, mask=mask)
    if sigma <= 0:
        raise ValueError("No thermal noise estimate")
    s = estimate_coil_maps_walsh(k, is_kspace=True, kernel_size=9, device=dev, mask=mask)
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


def myo_hfen(image, reference, myo):
    """Compute spatial derivatives before restricting to myocardium."""
    def lap(u):
        arr = u.astype(np.float64)
        return np.stack([gaussian_laplace(arr[..., i], 1.5)
                         for i in range(arr.shape[-1])], axis=-1)[myo]
    target = lap(reference)
    norm = np.linalg.norm(target)
    return float(np.linalg.norm(lap(image)-target)/norm) if norm > 0 else None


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
        myo = pred == 2
        if myo.sum() >= 20:
            scores["myo_hfen"] = myo_hfen(image, gt, myo)
            local_myo = myo[crop(roi)]
            scores["myo_nmse_contrib"] = float(err2[local_myo].sum()/err2.size)
            scores["nonmyo_nmse_contrib"] = float(err2[~local_myo].sum()/err2.size)
    return scores


def check_lock(d, g, mask, shape, key):
    for record in (d, g):
        if tuple(record["shape"]) != tuple(shape) or record["runs"][key]["mask_sha256"] != digest(mask):
            raise ValueError("Incompatible shape or mask for paired comparison")
    return d["runs"][key]["methods"]["promptmr_plus"], g["runs"][key]["methods"]


def evaluate(sl, acc, dev, d, g, pred=None, pm=None, plot=None, vamp=False, clinical=None):
    mask, actual = make_vista_kt_mask(*sl.kspace.shape[1:], accel=acc, pe_axis=0)
    key = f"R{acc}x_vista"
    if d is None:
        if pm is None or g is not None:
            raise ValueError("Additional scans require live PromptMR+")
        saved_pm = saved_g = None
    else:
        saved_pm, saved_g = check_lock(d, g, mask, sl.kspace.shape, key)
    val = validation(sl, mask, dev)
    k, w, s, v = measure(sl.kspace, sl.noise_samples, mask, dev)
    xs, diagnostic = solve(k, mask, s, v, dev)
    if vamp:
        from inr4d.recon.vamp import llr_gd_vamp_recon
        vres = llr_gd_vamp_recon(k, mask, s, noise_var=v, patch_size=12, max_iter=16,
                                 cg_iters=6, n_hutch_probes=2, use_g_map=True, device=dev, seed=0)
        xs["vamp"] = vres["reconstructed"]
        diagnostic["vamp_s"] = vres["seconds"]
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
        name = "prompt_replay" if saved_pm is not None else "prompt"
        images[name] = reconstruct_2dt_promptmr_plus(
            pm, k, mask, device=dev, periodic=True, compute_sens_per_coil=True)["rss_reconstructed"]
    # Freeze outputs before looking at unmeasured samples or segmentation.
    gt, proj, sense, roi = reference(whiten_with(w, sl.kspace), s, dev)
    weak = np.mean(np.abs(proj[crop(roi)])**2, axis=-1) <= 2*v
    methods = {name: score_image(img, gt, roi, weak, pred) for name, img in images.items()}
    for name, x in xs.items():
        methods[name].update(signal_scores(x, sense, proj, roi), train_residual=dc[name])
        if name in val:
            methods[name]["val_k_res"] = val[name]
    if pred is not None:
        myo = pred == 2
        diagnostic["myo_voxels"] = int(myo.sum())
        diagnostic["myo_fraction_in_roi"] = (float(myo[crop(roi)].sum()/myo.sum()) if myo.any() else None)
        if myo.sum() >= 20:
            for name, x in xs.items():
                methods[name]["myo_sense_psnr"] = _compute_anatomical_psnr(
                    np.abs(x), sense, pred)["anat_myo_psnr_db"]
                methods[name]["myo_sense_hfen"] = myo_hfen(np.abs(x), sense, myo)
    if saved_pm is not None:
        methods["prompt"] = {k: saved_pm[k] for k in (
            "psnr_roi", "psnr_full", "ssim_roi", "xt_ssim", "hfen_roi")}
        diagnostic["fista_psnr_diff"] = methods["fista"]["psnr_roi"] - saved_g["fixed_0.50"]["psnr_roi"]
        diagnostic["val_diff"] = val["fista"] - saved_g["adaptive_step"]["val_k_res"]["0.5"]
        if pm is not None:
            diagnostic["pm_psnr_diff"] = methods["prompt_replay"]["psnr_roi"] - saved_pm["psnr_roi"]
        if pred is not None:
            old_myo = saved_g["fixed_0.50"]["anat_myo_psnr_db"]
            new_myo = methods["fista"]["anat_myo_psnr_db"]
            if np.isfinite(old_myo) or np.isfinite(new_myo):
                diagnostic["fista_myo_diff"] = new_myo - old_myo
    if clinical is not None:
        model, ref = clinical
        spacing = tuple(sl.meta["spacing_yx_mm"])
        diagnostic["clinical_reference"] = ref
        if saved_pm is not None:
            old = d["gt_ref"]
            methods["prompt"], agreement = report.archived_prompt(saved_pm, old, ref)
            diagnostic["reference_agreement"] = agreement
            diagnostic["ref_edes_area_mismatch"] = int(not agreement["edes_areas_match"])
            diagnostic["ref_frame_diff"] = max(abs(ref[k]-old[k]) for k in ("ed_frame", "es_frame"))
            diagnostic["ref_fac_diff"] = ref["lv_fac_pct"] - old["lv_fac_pct"]
        for name in (*xs, "prompt_replay", "prompt"):
            if name in images:
                methods[name].update(clinical_scores(model, images[name], gt, pred, ref, spacing, dev))
        if saved_pm is not None and pm is not None:
            diagnostic["pm_dice_diff"] = methods["prompt_replay"]["mean_dice_edes"] - saved_pm["mean_dice_edes"]
    if plot is not None:
        plot(gt, roi, images)
    return dict(regime=key, r_eff=float(actual), mask_sha256=digest(mask), noise_var=v,
                weak_fraction=float(weak.mean()), roi=list(map(int, roi)),
                validation=val, diagnostic=diagnostic, methods=methods)


def _check_weights(path, expected):
    if protocol.file_sha256(path) != expected:
        raise ValueError(f"Unexpected weights at {path}. Restore the Phase 3D cache.")


def _models(args, dev):
    """No inference networks are needed for the CPU check."""
    nn = pm = None
    if (args.anatomy or args.replay) and dev.type != "cuda":
        raise ValueError("Use CUDA for --anatomy or --replay")
    if args.anatomy:
        from inr4d.models.nnunet2d import ensure_nnunet_acdc_2d_checkpoint, load_nnunet_acdc_2d
        path = ensure_nnunet_acdc_2d_checkpoint(str(args.nnunet_cache), fold=0)
        _check_weights(path, NN_SHA)
        nn = load_nnunet_acdc_2d(checkpoint_path=path, device=dev)
    if args.replay:
        from inr4d.models.promptmr_plus import (
            PROMPTMR_PLUS_REPO_URL, ensure_promptmr_plus_assets, load_promptmr_plus_cmr24,
        )
        # Do not modify a shared upstream checkout. Only use its cached weights.
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)/"PromptMR-plus"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            subprocess.run(["git", "fetch", "-q", "--depth=1", PROMPTMR_PLUS_REPO_URL, PM_REV],
                           cwd=checkout, check=True)
            subprocess.run(["git", "checkout", "-q", "--detach", PM_REV], cwd=checkout, check=True)
            args.promptmr_cache.mkdir(parents=True, exist_ok=True)
            cached = args.promptmr_cache/"promptmr-plus-cmr24.ckpt"
            if cached.exists():
                shutil.copyfile(cached, Path(tmp)/cached.name)
            _, local = ensure_promptmr_plus_assets(tmp)
            _check_weights(local, PM_SHA)
            if not cached.exists():
                shutil.copyfile(local, cached.with_suffix(".part"))
                cached.with_suffix(".part").replace(cached)
            pm = load_promptmr_plus_cmr24(tmp, device=dev)
    return nn, pm


def reference_mask(sl, model, dev):
    """Reproduce Phase 3A/3D/3G reference segmentation for scoring only."""
    from inr4d.models.nnunet2d import predict_slice_2dt_nnunet
    full = prewhiten_multicoil_kspace(sl.kspace, noise_samples=sl.noise_samples)[0]
    coils = ifft2c_torch(torch.as_tensor(full, device=dev)).cpu().numpy()
    ref = np.sqrt((np.abs(coils)**2).sum(0) + 1e-12).astype(np.float32)
    spacing = tuple(sl.meta["spacing_yx_mm"])
    seg = predict_slice_2dt_nnunet(model, ref, spacing_yx_mm=spacing, device=dev)
    return seg["pred"], _extract_gt_reference(seg["pred"], seg["probs"], spacing)


def clinical_scores(model, image, gt, pred, ref, spacing, dev):
    """Segment only the uncorrected reconstruction. Match the locked Phase 3D evaluator."""
    from inr4d.models.nnunet2d import predict_slice_2dt_nnunet
    image = np.asarray(image, dtype=np.float32)
    seg = predict_slice_2dt_nnunet(model, image, spacing_yx_mm=spacing, device=dev)
    metrics = _evaluate_downstream_method(
        seg["pred"], seg["probs"], pred, ref, image, gt.astype(np.float32), spacing,
        dc_residual=np.nan, recon_seconds=np.nan, seg_seconds=np.nan)
    return {k: metrics[k] for k in report.CLINICAL}


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def manifest(args, g):
    if args.cohort == "extra":
        if not args.replay or set(EXTRA) & set(g):
            raise ValueError("Additional cases require --replay and disjoint scan IDs")
        files = EXTRA
    elif args.cohort == "audit":
        files = AUDIT
    elif args.cohort == "locked":
        files = tuple(g)
    elif args.cohort == "pilot":
        files = PILOT + CHECK
    else:
        files = CHECK
    if len(set(args.accel)) != len(args.accel):
        raise ValueError("Duplicate acceleration")
    return [(name, acc) for name in files for acc in args.accel]


def provenance(args, tasks, dev):
    import scipy
    import skimage
    return dict(git=protocol.source_revision(),
                sources=[protocol._python_digest(ROOT/p) for p in ("src/inr4d", "scripts")],
                data_locks={p.name: sha for p, sha in LOCKS.items()},
                version=[str(torch.__version__), np.__version__, scipy.__version__, skimage.__version__],
                cohort=args.cohort, tasks=tasks, device=str(dev), seed=0, vamp=args.vamp,
                figures=args.figures,
                prompt_code=PM_REV if args.replay else None,
                prompt_ckpt=PM_SHA if args.replay else None,
                nnunet_ckpt=NN_SHA if args.anatomy else None)


def write_outputs(out, records, complete):
    groups = report.summarize(records, DEV, CHECK)
    alerts = report.parity_alerts(records)
    report.write_table(out, records)
    _atomic_write_json(str(out/"phase3h_summary.json"),
                       dict(groups=groups, complete=complete, parity_alerts=alerts))
    md = report.markdown(groups, alerts, complete)
    (out/"PHASE3H_REPORT.md").write_text(md, encoding="utf-8")
    for regime, group in groups.items():
        cohort = group.get("unseen_by_3h", group["all"])
        print(regime, "n =", cohort["n"])
        for pair in ("harmonic-fista", "harmonic-prompt"):
            for key in ("sense_psnr_roi", "complex_psnr", "sense_hfen_roi", "val_k_res",
                        "mean_dice_edes", "lv_myo_hd95_mm", "abs_lv_fac_err_auto_pp"):
                stats = cohort[pair].get(key)
                if stats and stats["n"]:
                    print(pair, key, stats)
    if alerts:
        print("WARNING: paired reference discrepancies", alerts)


def run(args):
    dev = torch.device(args.device)
    out = args.out_dir.resolve()
    results = ROOT/"results"
    protected = [p for p in results.glob("phase[23]*")
                 if not p.name.startswith("phase3h") or p.name == "phase3h_harmonic_sense"]
    if out == results or any(out.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Choose a new directory outside the locked results")
    out.mkdir(parents=True, exist_ok=True)
    d, g = locked(P3D), locked(P3G)
    if d.keys() != g.keys():
        raise ValueError("Mismatched Phase 3D and Phase 3G files")
    tasks = manifest(args, g)
    prov = provenance(args, tasks, dev)
    path = out/"phase3h_raw.json"
    records = protocol.resume(path, prov).get("records", [])
    completed = [(r["file"], r["acceleration"]) for r in records]
    if completed != tasks[:len(completed)]:
        raise ValueError("Invalid order or repeated records in checkpoint")
    todo = tasks[len(records):]
    if args.first_only:
        todo = todo[:1]
    nn, pm = _models(args, dev) if todo else (None, None)
    last = None
    for fn, accel in todo:
        print(f"[{len(records)+1}/{len(tasks)}] {fn} R{accel}", flush=True)
        if fn != last:
            f = ensure_ocmr_file(fn, str(args.ocmr_cache))
            sha = protocol.file_sha256(f)
            sl = load_ocmr_h5(f)
            last = fn
            if records and records[-1]["file"] == fn and records[-1]["data_sha256"] != sha:
                raise ValueError(f"Input changed during resume: {fn}")
            ref_pred, ref = reference_mask(sl, nn, dev) if nn is not None else (None, None)
        plot = None
        if args.figures and fn in (*AUDIT, *PILOT, EXTRA[0]):
            def plot(gt, roi, images):
                report.figure(out, fn, accel, gt, roi, images)
        row = evaluate(sl, accel, dev, d.get(fn), g.get(fn), ref_pred, pm, plot, args.vamp,
                       (nn, ref) if nn is not None else None)
        field = float(sl.meta["field_T"])
        field_group = g[fn]["field_group"] if fn in g else (
            "0.55T" if field < 1 else "1.5T" if field < 2.2 else "3.0T")
        row.update(file=fn, acceleration=accel, field_group=field_group, data_sha256=sha)
        records.append(finite_json(row))
        payload = protocol.seal(dict(provenance=prov, records=records,
                                     n_completed=len(records), n_total=len(tasks)))
        _atomic_write_json(str(path), payload)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    write_outputs(out, records, len(tasks) == len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("check", "pilot", "audit", "locked", "extra"), default="check")
    parser.add_argument("--accel", nargs="+", type=int, choices=(8, 12), default=[8])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ocmr-cache", type=Path, default=ROOT/"data/ocmr")
    parser.add_argument("--nnunet-cache", type=Path, default=ROOT/"data/nnunet")
    parser.add_argument("--promptmr-cache", type=Path, default=ROOT/"data/promptmr")
    parser.add_argument("--first-only", action="store_true", help="Check one case, then resume in place")
    parser.add_argument("--replay", action="store_true", help="Rerun the pinned PromptMR+ on CUDA")
    parser.add_argument("--anatomy", action="store_true", help="Score inside nnU-Net reference masks")
    parser.add_argument("--vamp", action="store_true", help="Include VAMP with identical RSS readouts")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu" and (args.cohort in ("locked", "extra", "audit") or args.vamp):
        parser.error("Use the GPU notebook for large cohorts or VAMP")
    run(args)


if __name__ == "__main__":
    main()
