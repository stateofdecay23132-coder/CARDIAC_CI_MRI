"""Exploratory paired Phase 3F on previously examined OCMR cases. No training."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_phase3e_dmoco_benchmark as e
from scripts import run_phase3d_promptmr_and_prospective as d
from scripts.phase3_protocol import provenance, resume, seal
from inr4d.recon.vamp import kt_linear_multicoil_recon


US_FILES = ["us_0107_1_5T.h5", "us_0119_1_5T.h5", "us_0098_1_5T.h5", "us_0113_1_5T.h5",
            "us_0006_3T.h5", "us_0040_3T.h5", "us_0001_3T.h5", "us_0002_3T.h5"]
VARIANTS = {
    "euler": dict(mode="euler_zero_motion"),
    "frozen": {},
    "centered_euler": dict(mode="euler_zero_motion", centered=True),
    "centered_frozen": dict(centered=True),
    "spectral": dict(centered=True, spectral_weight=0.01),
}
GUARDED = dict(**VARIANTS["spectral"], fallback_on_rejection=True)


def digest(mask):
    return hashlib.sha256(mask.tobytes()).hexdigest()


def white(raw, sl):
    return e.prewhiten_multicoil_kspace(raw, noise_samples=sl.noise_samples)


def transform(w, raw):
    return np.einsum("ij,jhwt->ihwt", w, raw).astype(np.complex64)


def images(k, dev):
    return e.ifft2c_torch(torch.as_tensor(k, device=dev), dims=(-3, -2)).cpu().numpy()


def segment(net, rss, spacing, dev):
    if not np.isfinite(rss).all() or not np.any(rss > 0):
        raise FloatingPointError("Empty or nonfinite reconstruction")
    return e.predict_slice_2dt_nnunet(net, rss.astype(np.float32), spacing_yx_mm=spacing, device=dev)


def info(res):
    return {key: res[key] for key in (
        "seconds", "jac", "ranks_t5", "step_history", "data_backtracks", "train_k_res",
        "L_v", "centered", "fallback_used", "acs_ky_by_frame") if key in res}


def variants(k, mask, s, v, roi, dev, seed):
    schedules = {}
    for name, opts in VARIANTS.items():
        res = e.dmoco_fwd_gd_recon(k, mask, s, v, roi_box=roi, device=dev, seed=seed, **opts)
        if name in ("spectral", "frozen"):
            schedules[name] = res["step_history"]
        yield name, res
    for name, schedule in schedules.items():
        control = e.dmoco_fwd_gd_recon(k, mask, s, v, roi_box=roi, device=dev, seed=seed,
                                       mode="euler_zero_motion", centered=name == "spectral",
                                       step_schedule=schedule)
        yield "replay_" + name, control


def retrospective(sl, accel, dev, seed, net, prompt, validation=False):
    mask, _ = e.make_vista_kt_mask(*sl.kspace.shape[1:], accel=accel, pe_axis=0)
    record = {"base_mask_sha256": digest(mask)}
    if validation:
        mask, val = e._build_val_mask(mask, seed)
        raw = np.where(mask[None], sl.kspace, 0)
        k, w, sigma = white(raw, sl)
        s = e.estimate_coil_maps_walsh(k, device=dev)
        v, roi = float(sigma**2), None
        record["val_mask_sha256"] = digest(val)
        target = transform(w, np.where(val[None], sl.kspace, 0))
    else:
        k, s, gt, coils, roi, v = e.prepare_case_whitened(sl.kspace, sl.noise_samples, mask, device=str(dev))
        ref = np.sqrt((np.abs(coils)**2).sum(0)).astype(np.float64)
        sp = tuple(sl.meta["spacing_yx_mm"])
        full = images(white(sl.kspace, sl)[0], dev)
        gt_seg = segment(net, np.sqrt((np.abs(full)**2).sum(0) + 1e-12), sp, dev)
        gt_ref = e._extract_gt_reference(gt_seg["pred"], gt_seg["probs"], sp)
        del full, coils

    def candidates():
        yield from variants(k, mask, s, v, roi, dev, seed)
        yield "gd_fista", e.llr_gd_fista_recon(k, mask, s, v, use_g_map=False, seed=seed, device=dev)
        if not validation:
            yield "promptmr_plus", e.reconstruct_2dt_promptmr_plus(prompt, k, mask, device=dev)

    methods, choices = {}, {}
    for name, res in candidates():
        if name in ("frozen", "spectral"):
            choices[name + "_guarded"] = "euler" if res["jac"]["rejected_updates"] else name
        m = methods[name] = info(res)
        x = res.get("reconstructed")
        if validation:
            m["val_k_res"] = e._compute_dc_residual(x, target, val, s, dev)
            continue
        if x is None:
            rss, dc = res["rss_reconstructed"], None
        else:
            rss = e._rss_from_xhat(x, s)
            dc = e._compute_dc_residual(x, k, mask, s, dev)
            m.update(e._sense_mets(x, None, np.abs(gt).astype(np.float64), roi))
        m.update(e._compute_metrics_rss_from_rss(rss.astype(np.float64), ref, roi))
        start = time.perf_counter()
        seg = segment(net, rss, sp, dev)
        down = e._evaluate_downstream_method(
            pred=seg["pred"], probs=seg["probs"], gt_pred=gt_seg["pred"], gt_ref=gt_ref,
            rss_hat=rss.astype(np.float32), rss_gt=ref.astype(np.float32), spacing_yx_mm=sp,
            dc_residual=dc if dc is not None else float("nan"), recon_seconds=res["seconds"],
            seg_seconds=time.perf_counter() - start)
        m.update(down)
        m["dc_residual"] = dc
    # Reuse exact selected scores. Do not attribute their runtimes to a gated estimator.
    return dict(record, mask_sha256=digest(mask), methods=methods, choices=choices,
                r_eff=1 / float(mask.mean()),
                replay_exact={n: methods["replay_"+n]["step_history"] == methods[n]["step_history"]
                              for n in ("spectral", "frozen")})


def leave50(sl, dev, seed):
    _, h, w, t = sl.kspace.shape
    even, odd = np.arange(0, t, 2), np.arange(1, t, 2)
    raw = sl.kspace[..., even]
    mask, _ = e.make_vista_kt_mask(h, w, len(even), accel=8., pe_axis=0)
    k, s, _, _, roi, v = e.prepare_case_whitened(raw, sl.noise_samples, mask, device=str(dev))
    baseline = e.llr_gd_fista_recon(k, mask, s, v, use_g_map=False, device=dev, seed=seed)
    estimates = {"linear": e._interp_temporal_complex(
        baseline["reconstructed"], even, odd, t, "linear", periodic=True)}
    methods = {"linear": {}}
    for name, opts in [("frozen", {}), ("spectral_guarded", GUARDED)]:
        res = e.dmoco_fwd_gd_recon(k, mask, s, v, device=dev, seed=seed, **opts)
        diag = {}
        estimates[name] = e.synthesize_continuous_phases(res, even, odd, t, device=dev, diagnostics=diag)
        methods[name] = dict(info(res), query_jac=diag)
    wmat = white(np.where(mask[None], raw, 0), sl)[1]
    held = transform(wmat, sl.kspace[..., odd])
    coils = images(held, dev)
    ref = np.sqrt((np.abs(coils)**2).sum(0)).astype(np.float64)
    sense = e._reference_sense(held, coils, dev)
    for name, x in estimates.items():
        rss = e._rss_from_xhat(x, s).astype(np.float64)
        methods[name].update(e._eval_leave50_method(rss, ref, sense, x, roi))
    return dict(mask_sha256=digest(mask), r_eff=t / (len(even)*float(mask.mean())), methods=methods)


def prospective(sl, dev, seed, net, prompt):
    k, _, sigma = white(sl.kspace, sl)
    mask = np.sum(np.abs(k)**2, axis=0) > 1e-24
    if not mask.any() or mask.mean() > 1 / 1.5 or mask.shape[-1] < 10:
        raise ValueError("Unexpected prospective sampling")
    k = np.where(mask[None], k, 0)
    s = e.estimate_coil_maps_walsh(k, device=dev)
    sp = tuple(sl.meta["spacing_yx_mm"])
    v = float(sigma**2) if sigma > 0 else 1.0

    def candidates():
        warm = kt_linear_multicoil_recon(k, mask, s, device=dev, periodic=False)
        yield "gd_fista", e.llr_gd_fista_recon(k, mask, s, v, device=dev, seed=seed,
                                               use_g_map=False, warm_start=torch.as_tensor(warm))
        for name, opts in [("euler", VARIANTS["euler"]), ("spectral_guarded", GUARDED)]:
            yield name, e.dmoco_fwd_gd_recon(k, mask, s, v, device=dev, seed=seed, periodic=False, **opts)
        yield "promptmr_plus_walsh", e.reconstruct_2dt_promptmr_plus(
            prompt, k, mask, device=dev, periodic=False, external_smaps=s)

    methods, scans = {}, {}
    union = np.zeros_like(mask)
    for name, res in candidates():
        x = res.get("reconstructed")
        scans[name] = res["rss_reconstructed"] if x is None else e._rss_from_xhat(x, s)
        seg = segment(net, scans[name], sp, dev)
        union |= seg["pred"] > 0
        dc = None if x is None else e._compute_dc_residual(x, k, mask, s, dev)
        methods[name] = dict(info(res), dc_residual=dc,
                             **d._prospective_label_free_metrics(seg["pred"], seg["probs"], sp))
    roi = ndimage.binary_dilation(union, structure=np.ones((5, 5, 1), bool))
    for name, rss in scans.items():
        methods[name]["tenengrad_heart"] = d._tenengrad_heart(rss, roi) if roi.any() else None
    return dict(mask_sha256=digest(mask), r_eff=1 / float(mask.mean()), methods=methods,
                empty_union=not bool(roi.any()))


def clean(obj):
    """Keep missing segmentation measures explicit in standard JSON."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    return None if isinstance(obj, float) and not np.isfinite(obj) else obj


def paired(records, key, candidate, baseline):
    def score(r, name):
        return r["methods"][r.get("choices", {}).get(name, name)].get(key)
    pairs = [(score(r, candidate), score(r, baseline)) for r in records]
    differences = np.array([a-b for a, b in pairs if a is not None and b is not None])
    if not differences.size:
        return {"n": 0}
    return dict(n=len(differences), delta=float(differences.mean()),
                ci95=d._bootstrap_ci(differences) if len(differences) > 1 else None,
                wins=int(((differences if key != "val_k_res" else -differences) > 0).sum()))


def summarize(records):
    summary = {}
    for part in sorted({r["part"] for r in records}):
        group = [r for r in records if r["part"] == part]
        if part == "prospective":
            summary[part] = {"n": len(group), "no_ground_truth": True}
            for name in group[0]["methods"]:
                means = {}
                for metric in ("fg_entropy", "tenengrad_heart", "r_myo", "empty_lv_frac", "dc_residual"):
                    vals = [r["methods"][name][metric] for r in group if r["methods"][name][metric] is not None]
                    means[metric] = dict(n=len(vals), mean=float(np.mean(vals)) if vals else None)
                summary[part][name] = means
            continue
        if part == "leave50":
            summary[part] = {name: paired(group, "psnr_roi", name, "linear")
                             for name in ("frozen", "spectral_guarded")}
            continue
        validation = part.startswith("val")
        cohorts = {"all": group}
        if not validation:
            nondev = [r for r in group if r["file"] not in e.DEV_SCANS]
            cohorts["nondev"] = nondev
            for field in sorted({r["field_T"] for r in nondev}):
                cohorts[f"nondev_{field}T"] = [r for r in nondev if r["field_T"] == field]
        for label, rows in cohorts.items():
            if not rows:
                continue
            exact = {"replay_"+n: [r for r in rows if r["replay_exact"][n]]
                     for n in ("spectral", "frozen")}
            out = summary[f"{part}_{label}"] = dict(n=len(rows), replay_exact={k: len(v) for k, v in exact.items()})
            for name in ("frozen", "spectral"):
                out[name+"_fallbacks"] = sum(r["choices"][name+"_guarded"] == "euler" for r in rows)
                if not validation:
                    ranks = [r["methods"][name]["ranks_t5"] for r in rows]
                    out[name+"_dyn_rank_change"] = float(np.mean(
                        [z["lag"]["dyn_eff_rank"] - z["eul"]["dyn_eff_rank"] for z in ranks]))
            comparisons = [(n, "euler") for n in ("frozen", "centered_euler", "frozen_guarded",
                                                   "spectral", "spectral_guarded")]
            comparisons += [("centered_frozen", "frozen"), ("spectral", "centered_frozen"),
                            ("frozen", "replay_frozen"), ("spectral", "replay_spectral"), ("spectral_guarded", "gd_fista")]
            if not validation:
                comparisons += [("spectral_guarded", "promptmr_plus"), ("gd_fista", "promptmr_plus")]
            for metric in (["val_k_res"] if validation else ["psnr_roi", "ssim_roi", "mean_dice_edes"]):
                out[metric] = {f"{a}-{b}": paired(exact.get(b, rows), metric, a, b)
                               for a, b in comparisons}
    return summary


def jobs(a):
    main = [i["file"] for i in d._load_records(json.loads(Path(a.retro_raw_json).read_text()))]
    if len(set(main)) != len(main) or not main:
        raise ValueError("Invalid retrospective manifest")
    tasks = []
    for part, files in [("main", main), ("val", e.PREREG_9_SCANS),
                        ("leave50", e.PREREG_9_SCANS), ("prospective", US_FILES)]:
        for fn in files[:1] if a.smoke else files:
            for accel in ([8, 12] if part in ("main", "val") else [None]):
                tasks.append((fn, part, accel))
    return tasks


def run(a):
    dev = torch.device(a.device)
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "phase3f_raw.json"
    tasks = jobs(a)
    a.nnunet_ckpt = e.ensure_nnunet_acdc_2d_checkpoint(cache_dir=a.nnunet_cache, fold=0)
    prompt = e.load_promptmr_plus_cmr24(a.promptmr_cache, device=dev)
    net = e.load_nnunet_acdc_2d(checkpoint_path=a.nnunet_ckpt, device=dev)
    prov = provenance(a, dev, "phase3f", dict(tasks=tasks, variants=VARIANTS, dev=e.DEV_SCANS,
                      dmoco=e.DMOCO_FROZEN_CFG, exploratory=True), promptmr=True, nnunet=True)
    prior = resume(path, prov)
    records = prior.get("records", [])
    done = {(r["file"], r["part"]) for r in records}
    loaded = None
    for fn, part, accel in tasks:
        label = f"{part}_R{accel}" if accel else part
        if (fn, label) in done:
            continue
        print(f"[{len(records)+1}/{len(tasks)}] {fn} {label}", flush=True)
        if loaded != fn:
            sl = e.load_ocmr_h5(e.ensure_ocmr_file(fn, a.ocmr_cache))
            loaded = fn
        if accel:
            row = retrospective(sl, accel, dev, a.seed, net, prompt, validation=part == "val")
        elif part == "leave50":
            row = leave50(sl, dev, a.seed)
        else:
            row = prospective(sl, dev, a.seed, net, prompt)
        primary = {"prospective": "fg_entropy", "val": "val_k_res"}.get(part, "psnr_roi")
        if any(not np.isfinite(m[primary]) for m in row["methods"].values()):
            raise FloatingPointError(f"{fn} {label}: invalid {primary}")
        for name, m in row["methods"].items():
            for key in ("jac", "query_jac"):
                if key in m and not (m[key]["min_det_j"] > 0 and m[key]["fold_pct"] == 0):
                    raise FloatingPointError(f"{fn} {name}: invalid deformation")
        records.append(clean(dict(row, file=fn, part=label, field_T=float(sl.meta["field_T"]))))
        payload = seal(dict(provenance=prior.get("provenance", prov), records=records,
                            n_total=len(tasks), n_completed=len(records)))
        d._atomic_write_json(str(path), payload)
        e._empty_cache_if_cuda(dev)
    if len(records) != len(tasks):
        raise RuntimeError("Incomplete Phase 3F run")
    report = dict(exploratory=True, delta="candidate minus reference, lower val_k_res is better",
                  n_completed=len(records), groups=summarize(records))
    d._atomic_write_json(str(out / "phase3f_summary.json"), report)
    print(f"Completed {len(records)}/{len(tasks)}. Results in {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="results/phase3f_dynamics")
    p.add_argument("--ocmr-cache", default="data/ocmr")
    p.add_argument("--promptmr-cache", default="data/promptmr_cache")
    p.add_argument("--nnunet-cache", default="data/nnunet_acdc")
    p.add_argument("--retro-raw-json", default=str(ROOT / "results/phase2_ocmr_multifield/phase2_ocmr_raw.json"))
    p.add_argument("--downstream-raw-json", default=str(ROOT / "results/phase3a_ocmr_downstream/phase3a_ocmr_downstream_raw.json"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
