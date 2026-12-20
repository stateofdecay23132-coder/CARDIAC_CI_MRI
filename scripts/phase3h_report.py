"""Paired Phase 3H summaries. The unit is a scan, not a frame or a patient."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

IMAGE_METRICS = ("psnr_roi", "psnr_full", "ssim_roi", "xt_ssim", "hfen_roi",
                 "anat_heart_psnr_db", "anat_myo_psnr_db", "anat_lv_psnr_db",
                 "weak_nmse_contrib", "other_nmse_contrib",
                 "myo_hfen", "myo_nmse_contrib", "nonmyo_nmse_contrib")
SIGNAL_METRICS = ("sense_psnr_roi", "sense_hfen_roi", "sense_xt_ssim",
                  "complex_psnr", "dynamic_complex_psnr", "val_k_res", "train_residual",
                  "myo_sense_psnr", "myo_sense_hfen")
CLINICAL = ("mean_dice_edes", "lv_dice_edes", "myo_dice_edes", "rv_dice_edes",
            "lv_myo_hd95_mm", "lv_hd95_mm", "myo_hd95_mm", "rv_hd95_mm",
            "abs_lv_fac_err_auto_pp", "abs_lv_fac_err_oracle_pp")
COMPARISONS = (
    ("harmonic", "prompt_replay"),
    ("prompt_replay", "prompt"),
    ("harmonic_expected", "prompt"),
    ("fista_expected", "prompt"),
    ("harmonic_expected", "fista_expected"),
    ("harmonic_dc", "fista_dc"),
    ("harmonic", "fista"),
    ("fista", "prompt"),
    ("fista_dc", "fista"),
    ("fista_expected", "fista_dc"),
    ("harmonic_dc", "prompt"),
    ("harmonic", "prompt"),
    ("harmonic_expected", "prompt_replay"),
    ("fista", "prompt_replay"),
    ("vamp", "prompt_replay"),
    ("vamp_expected", "prompt"),
    ("harmonic", "vamp"),
    ("harmonic_expected", "vamp_expected"),
)


def reference_agreement(old, current):
    """Compare the saved references. Equal areas do not certify identical masks."""
    frames = [current[k] for k in ("ed_frame", "es_frame")]
    same_frames = frames == [old[k] for k in ("ed_frame", "es_frame")]

    def curves(ref):
        return np.asarray([ref[k + "_curve_cm2"] for k in ("lv", "myo", "rv")], dtype=float)

    a, b = curves(old), curves(current)
    if (a.ndim != 2 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all()
            or any(f < 0 or f >= b.shape[1] for f in frames)):
        raise ValueError("Invalid clinical reference curves or frame indices")
    same_areas = np.isclose(a, b, rtol=0, atol=1.e-8)
    digest = old.get("mask_grid_sha256")
    return dict(frames_match=same_frames,
                edes_areas_match=same_frames and bool(same_areas[:, frames].all()),
                curves_match=bool(same_areas.all()),
                masks_verified=bool(same_frames and same_areas.all() and digest
                                    and digest == current.get("mask_grid_sha256")))


def archived_prompt(saved, old, current):
    """Score only quantities recoverable under the current reference.

    A stored automatic FAC is independent of reference frame choice. Oracle
    FAC requires the same two frames. Geometry and anatomical PSNR require
    the same spatial labels. Replay is reported separately.
    """
    agreement = reference_agreement(old, current)
    values = {k: saved.get(k) for k in (*IMAGE_METRICS, *CLINICAL) if k in saved}
    if not agreement["masks_verified"]:
        for k in values:
            if k.startswith("anat_") or k in CLINICAL:
                values[k] = None
    for mode in ("auto", "oracle"):
        key = f"abs_lv_fac_err_{mode}_pp"
        fac = saved.get(f"lv_fac_{mode}_pct")
        target = current.get("lv_fac_pct")
        if mode == "oracle" and not agreement["frames_match"]:
            values[key] = None
        elif fac is not None and target is not None and np.isfinite([fac, target]).all():
            values[key] = abs(float(fac) - float(target))
    return values, agreement


def paired(records, first, second, metric):
    """Raw delta with paired bootstrap. A negative error delta is an improvement."""
    pairs = []
    for rec in records:
        m = rec["methods"]
        values = [m.get(n, {}).get(metric) for n in (first, second)]
        if all(x is not None and np.isfinite(x) for x in values):
            pairs.append(values)
    if not pairs:
        return {"n": 0, "missing": len(records)}
    a, b = np.asarray(pairs).T
    diff = a-b
    sign = -1 if metric.endswith(("_res", "_residual", "_contrib", "hd95_mm", "_err_auto_pp", "_err_oracle_pp")) or "hfen" in metric else 1
    ci = None
    if len(diff) >= 5:
        boot = np.random.default_rng(42).choice(diff, (10000, len(diff))).mean(axis=1)
        ci = np.percentile(boot, [2.5, 97.5]).tolist()
    return dict(n=len(diff), missing=len(records)-len(diff), mean_first=float(a.mean()),
                mean_second=float(b.mean()), delta=float(diff.mean()), median=float(np.median(diff)),
                wins=int((sign*diff > 0).sum()), ties=int((diff == 0).sum()), ci95=ci)


def summarize(records, dev, check):
    out = {}
    for regime in sorted({r["regime"] for r in records}):
        all_cases = [r for r in records if r["regime"] == regime]
        nondev = [r for r in all_cases if r["file"] not in dev]
        subsets = dict(all=all_cases, nondev=nondev,
                       unseen_by_3h=[r for r in nondev if r["file"] not in check],
                       pilot=[r for r in all_cases if r["file"] in dev],
                       check=[r for r in nondev if r["file"] in check])
        for f in sorted({r["field_group"] for r in nondev}):
            subsets[f] = [r for r in nondev if r["field_group"] == f]
        out[regime] = {}
        for name, subset in subsets.items():
            if not subset:
                continue
            rows = {"n": len(subset)}
            out[regime][name] = rows
            for first, second in COMPARISONS:
                if not any({first, second}.issubset(r["methods"]) for r in subset):
                    continue
                keys = IMAGE_METRICS + (SIGNAL_METRICS if first == "harmonic" and second in {"fista", "vamp"} else ())
                if all("_expected" not in m and "_dc" not in m for m in (first, second)):
                    keys += CLINICAL
                rows[f"{first}-{second}"] = {k: paired(subset, first, second, k) for k in keys}
    return out


def write_table(out: Path, records):
    with (out / "phase3h_cases.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ["file", "regime", "field_group", "method", "weak_fraction",
                "myo_fraction_in_roi", *IMAGE_METRICS, *SIGNAL_METRICS, *CLINICAL]
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            for name, vals in r["methods"].items():
                writer.writerow(dict(file=r["file"], field_group=r["field_group"],
                                     regime=r["regime"], method=name, weak_fraction=r["weak_fraction"],
                                     myo_fraction_in_roi=r["diagnostic"].get("myo_fraction_in_roi"), **vals))


def parity_alerts(records):
    """Flag discrepancies without removing scans."""
    limits = dict(ref_frame_diff=0, ref_fac_diff=.1, ref_edes_area_mismatch=0,
                  pm_dice_diff=.005, fista_psnr_diff=.05, val_diff=.0005,
                  pm_psnr_diff=.05, fista_myo_diff=.05)
    return [f"{r['file']} {r['regime']} {k}={v}" for r in records
            for k, v in r["diagnostic"].items() if k in limits and (v is None or not np.isfinite(v) or abs(v) > limits[k])]


def markdown(groups, alerts, complete):
    lines = ["# Phase 3H", "",
             "Разность равна первому методу минус второй. Для HFEN и valK меньше лучше.",
             "Единица сравнения — скан. Интервалы 95% рассчитаны по 10 000 парных бутстрэп-выборок при n ≥ 5.",
             "Разные сканы могут принадлежать одному человеку. R8× — основная проверка. Остальные сравнения исследовательские.",
             "С PromptMR+ сравниваются RSS и согласие сегментаций nnU-Net. Комплексная проекция и valK сравнивают два решения SENSE.",
             "Для архивного PromptMR+ ошибка FAC рассчитана по текущему эталону. Oracle требует совпадения кадров.",
             "Архивные Dice, HD95 и анатомический PSNR требуют совпадения хешей масок и сетки. Для прямой проверки служит prompt_replay.",
             "Методы с суффиксом expected предсказывают средний зашумлённый RSS по модели пропущенных отсчётов.",
             "Суффикс dc обозначает прямой RSS после подстановки измеренных линий. Без суффикса показан модуль решения.",
             "Используйте phase3h_cases.csv для проверки покрытия миокарда ROI и пропущенных метрик.",
             "Низкий сигнал определяется по временной мощности комплексной проекции ≤ 2v и не является маской лёгких.", ""]
    if not complete or alerts:
        lines += ["**Неполный прогон или расхождение контрольных метрик. Вывод об общем превосходстве не делается.**",
                  *alerts]
    lines += ["## Сигнал и согласие с nnU-Net полного RSS", "",
              "Основная группа unseen_by_3h. Δ = Harmonic SENSE минус указанный метод, без коррекции RSS.",
              "Для HD95 (мм) и |ΔFAC| (п.п.) лучше меньше. В скобках число валидных пар.",
              "Маски автоматические. Отсутствие фазы сети исключает прямое сравнение комплексного сигнала с ней.", "",
              "|Режим|Группа|Метод|SENSE|Complex|HFEN SENSE|valK|Dice ED/ES|HD95 LV+MYO|Ошибка FAC Auto|Ошибка FAC Oracle|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for regime, group in groups.items():
        for label, data in group.items():
            for other in ("fista", "prompt", "prompt_replay", "vamp"):
                pair = data.get("harmonic-"+other)
                if not pair:
                    continue
                cells = []
                for k in ("sense_psnr_roi", "complex_psnr", "sense_hfen_roi", "val_k_res",
                          "mean_dice_edes", "lv_myo_hd95_mm", "abs_lv_fac_err_auto_pp", "abs_lv_fac_err_oracle_pp"):
                    p = pair.get(k)
                    cells.append(f"{p['delta']:+.5f} ({p['n']})" if p and p["n"] else "—")
                lines.append("|"+"|".join([regime, label, other, *cells])+"|")
    lines += ["", "## Диагностика ожидаемого RSS", "",
              "|Режим|Группа|n|RSS PSNR против PromptMR+, дБ|95% ДИ|Побед|Δ миокард, дБ|Δ SENSE к FISTA, дБ|Δ valK к FISTA|",
              "|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for regime, group in groups.items():
        for label, data in group.items():
            p = data["harmonic_expected-prompt"]["psnr_roi"]
            if not p["n"]:
                continue
            ci = "—" if p["ci95"] is None else "[%.3f, %.3f]" % tuple(p["ci95"])
            m = data["harmonic_expected-prompt"]["anat_myo_psnr_db"]
            myo = f"{m['delta']:+.3f} (n={m['n']})" if m["n"] else "—"
            signal = data["harmonic-fista"]
            def change(k):
                return f"{signal[k]['delta']:+.5f}" if signal[k]["n"] else "—"
            lines.append(f"|{regime}|{label}|{p['n']}|{p['delta']:+.3f}|{ci}|{p['wins']}|{myo}|"
                         f"{change('sense_psnr_roi')}|{change('val_k_res')}|")
    lines.append("")
    for regime, group in groups.items():
        lines += [f"## {regime}", ""]
        for cohort, data in group.items():
            lines += [f"### {cohort} (n={data['n']})", "",
                      "|Сравнение|Метрика|n|Δ|95% ДИ|Медиана Δ|Побед|", "|---|---|---:|---:|---|---:|---:|"]
            for pair, stats in data.items():
                if pair == "n":
                    continue
                for key, p in stats.items():
                    if not p["n"]:
                        continue
                    ci = "—" if p["ci95"] is None else "[%.5g, %.5g]" % tuple(p["ci95"])
                    lines.append(f"|{pair}|{key}|{p['n']}|{p['delta']:+.5g}|{ci}|{p['median']:+.5g}|{p['wins']}|")
            lines.append("")
    return "\n".join(lines)


def figure(out, fn, accel, gt, roi, images):
    """Fixed heart crop, phase and x-t line for all outputs. No per-method scaling."""
    import matplotlib.pyplot as plt
    a, b, c, d, cy, _ = roi
    phase = 0
    peak = float(np.percentile(gt, 99.5))
    names = [("GT RSS", gt)]
    for key, label in (("fista", "|FISTA|"), ("harmonic", "|Harmonic|"),
                       ("fista_expected", "FISTA / E[RSS]"),
                       ("harmonic_expected", "Harmonic / E[RSS]"),
                       ("vamp_expected", "VAMP / E[RSS]"), ("prompt_replay", "PromptMR+"),
                       ("prompt", "PromptMR+")):
        if key in images:
            names.append((label, images[key]))
    fig, axes = plt.subplots(3, len(names), figsize=(2.75*len(names), 5.9),
                             gridspec_kw={"height_ratios": [1, 1, .65]}, layout="constrained")
    fig.suptitle(f"{fn}    R{accel}×    t = 0    •    common range [0, GT p99.5]")
    for col, (name, x) in enumerate(names):
        axes[0, col].set_title(name, fontsize=10)
        error = np.abs(gt[a:b, c:d, phase]-x[a:b, c:d, phase])
        panels = (x[a:b, c:d, phase], error*5, x[cy, c:d, :].T)
        for row, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel / peak, cmap="inferno" if row == 1 else "gray",
                      vmin=0, vmax=1, aspect="auto" if row == 2 else "equal",
                      interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if col == 0:
                ax.set_ylabel(["ROI", "5 × |error|", "time ↓"][row])
    fig.savefig(Path(out)/f"{Path(fn).stem}_R{accel}.png", dpi=155)
    plt.close(fig)
