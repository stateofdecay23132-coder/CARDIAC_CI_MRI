"""Non-Circular Zero-Label Physics QC Audit & Exact DeLong Statistical Inference (Stage 3C).

Implements strictly leakage-free, single-solver failure detection evaluation for accelerated
cardiac cine-MRI reconstruction + segmentation pipelines:
  1. Exact DeLong (1988) / Sun & Xu (2014) AUROC variance, 95% CI, and paired two-sided z-test.
  2. Exact Average Precision (AUPRC), Sensitivity @ 95%/90% Specificity, PPV, NPV, and ECE.
  3. Leakage-free Nested Stratified K-Fold Cross-Validation (standardizing features and fitting
     L2 logistic regression strictly inside each training fold) for the 3-signal orthogonal
     physics QC composite:
       - `r_myo`      : periodic 2nd-difference temporal roughness of normalized MYO volume curve
       - `fg_entropy` : mean normalized Shannon predictive entropy over 2-px dilated foreground
       - `dc_residual`: normalized multi-coil k-space data-consistency residual ||M(FSx)-y||/||y||
  4. Targeted Ablation: Raw `myo_cv_pct` (confounded by systolic thickening) and `lv_rv_sv_mismatch`
     on congenital shunt/regurgitation pathologies (M&Ms-2 ToF / TR / CIA) vs non-shunt cohorts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, spearmanr


def _delong_placements(scores: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact DeLong placement components (theta, V10 [m], V01 [k])."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    pos = s[y]
    neg = s[~y]
    m, k = len(pos), len(neg)
    if m == 0 or k == 0:
        return float("nan"), np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    # Pairwise indicator matrix psi(pos_i, neg_j) = 1 if pos > neg, 0.5 if tie, 0 if pos < neg
    diff = pos[:, None] - neg[None, :]
    psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    v10 = psi.mean(axis=1)  # [m]
    v01 = psi.mean(axis=0)  # [k]
    theta = float(v10.mean())
    return theta, v10, v01


def delong_roc_ci(scores: np.ndarray, labels: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Exact single-curve DeLong AUROC, standard error, and (1-alpha) CI."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    theta, v10, v01 = _delong_placements(s, y)
    m, k = len(v10), len(v01)
    if m < 2 or k < 2 or not np.isfinite(theta):
        return {"auroc": theta, "se": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    s10 = float(np.var(v10, ddof=1))
    s01 = float(np.var(v01, ddof=1))
    var = s10 / float(m) + s01 / float(k)
    se = math.sqrt(max(var, 0.0))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    return {
        "auroc": theta,
        "se": se,
        "ci_lo": float(max(0.0, theta - z * se)),
        "ci_hi": float(min(1.0, theta + z * se)),
    }


def delong_paired_test(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Exact paired two-sided DeLong test for H0: AUROC(A) == AUROC(B) on the same subjects."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(sa) & np.isfinite(sb)
    sa, sb, y = sa[ok], sb[ok], y[ok]
    th_a, v10_a, v01_a = _delong_placements(sa, y)
    th_b, v10_b, v01_b = _delong_placements(sb, y)
    m, k = len(v10_a), len(v01_a)
    if m < 2 or k < 2 or not np.isfinite(th_a) or not np.isfinite(th_b):
        return {"auroc_a": th_a, "auroc_b": th_b, "delta": float("nan"), "z": float("nan"), "p_value": 1.0}
    c10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    c01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    S = c10 / float(m) + c01 / float(k)
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    delta = th_a - th_b
    if var_diff <= 1e-18:
        return {"auroc_a": th_a, "auroc_b": th_b, "delta": delta, "z": 0.0, "p_value": 1.0}
    z = delta / math.sqrt(var_diff)
    p = float(2.0 * norm.sf(abs(z)))
    return {"auroc_a": th_a, "auroc_b": th_b, "delta": delta, "z": float(z), "p_value": p}


def compute_auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-safe step-wise Average Precision (AUPRC, matching sklearn)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n_pos = int(y.sum())
    if n_pos == 0 or len(y) == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Group tied scores so AUPRC is strictly invariant to input row order on ties
    distinct_idx = np.where(np.diff(s_sorted))[0]
    thr_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted, dtype=np.float64)[thr_idx]
    prec = tps / (thr_idx + 1).astype(np.float64)
    rec = tps / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def operating_point_metrics(scores: np.ndarray, labels: np.ndarray, target_spec: float = 0.95) -> dict[str, float]:
    """Compute Sensitivity, Specificity, PPV, NPV at the threshold achieving >= target_spec."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return {"threshold": float("nan"), "sens": float("nan"), "spec": float("nan"), "ppv": float("nan"), "npv": float("nan")}
    # Candidate thresholds: all unique scores + inf
    thrs = np.concatenate([np.unique(s), [np.inf]])
    best = None
    for thr in thrs:
        pred = s >= thr
        tp = int(np.sum(pred & y))
        fp = int(np.sum(pred & (~y)))
        tn = int(np.sum((~pred) & (~y)))
        fn = int(np.sum((~pred) & y))
        spec = tn / float(n_neg)
        sens = tp / float(n_pos)
        if spec >= target_spec - 1e-12:
            if best is None or sens > best["sens"] or (sens == best["sens"] and spec > best["spec"]):
                ppv = tp / float(tp + fp) if (tp + fp) > 0 else float("nan")
                npv = tn / float(tn + fn) if (tn + fn) > 0 else float("nan")
                best = {"threshold": float(thr), "sens": float(sens), "spec": float(spec), "ppv": float(ppv), "npv": float(npv)}
    if best is None:
        return {"threshold": float("inf"), "sens": 0.0, "spec": 1.0, "ppv": float("nan"), "npv": float(n_neg / (n_pos + n_neg))}
    return best


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 8) -> tuple[float, list[dict]]:
    """Expected Calibration Error (ECE) + reliability curve bins for predicted failure probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = np.clip(p[ok], 0.0, 1.0), y[ok]
    if len(p) == 0:
        return float("nan"), []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        conf = float(p[m].mean())
        acc = float(y[m].mean())
        ece += (cnt / float(len(p))) * abs(acc - conf)
        bins_out.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "mean_pred": conf, "emp_rate": acc})
    return float(ece), bins_out


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, c_reg: float = 1.0, balanced: bool = True) -> tuple[np.ndarray, float]:
    """Fit L2-regularized binary logistic regression via L-BFGS-B (no sklearn dependency)."""
    n, d = X.shape
    yb = y.astype(np.float64)
    if balanced:
        n_pos = max(float(yb.sum()), 1.0)
        n_neg = max(float(n - yb.sum()), 1.0)
        w = np.where(yb > 0.5, 0.5 * n / n_pos, 0.5 * n / n_neg)
    else:
        w = np.ones(n, dtype=np.float64)
    lam = 1.0 / max(float(c_reg) * float(n), 1e-8)

    def _loss_and_grad(params: np.ndarray):
        beta = params[:d]
        b0 = params[d]
        logits = X @ beta + b0
        p = expit(logits)
        # Numerically stable log-loss: log(1 + exp(z)) - y*z
        ll = np.logaddexp(0.0, logits) - yb * logits
        loss = float(np.mean(w * ll) + 0.5 * lam * np.dot(beta, beta))
        err = w * (p - yb) / float(n)
        g_beta = X.T @ err + lam * beta
        g_b0 = float(np.sum(err))
        return loss, np.concatenate([g_beta, [g_b0]])

    init = np.zeros(d + 1, dtype=np.float64)
    pos_rate = float(np.clip(yb.mean(), 1e-4, 1.0 - 1e-4))
    init[d] = math.log(pos_rate / (1.0 - pos_rate))
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def _stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pos = np.where(y > 0)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    k = min(n_splits, max(2, len(pos)), max(2, len(neg)))
    folds = [np.concatenate([p_ch, n_ch]) for p_ch, n_ch in zip(np.array_split(pos, k), np.array_split(neg, k))]
    return [np.sort(f) for f in folds if len(f) > 0]


def nested_cv_qc_audit(
    X: np.ndarray,
    y_fail: np.ndarray,
    feature_names: list[str],
    n_outer: int = 5,
    c_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Leakage-free Nested Stratified K-Fold CV for multi-signal zero-label QC logistic classifier.

    Inside each outer fold:
      - Imputes rare NaNs with training-fold median
      - Standardizes features using ONLY training-fold mean/std
      - Selects L2 regularization C via inner 3-fold stratified CV maximizing AUROC
      - Predicts out-of-fold failure probability on the held-out outer fold (unweighted calibration)
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y = np.asarray(y_fail, dtype=bool)
    n, d = X_arr.shape
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos < 3 or n_neg < 3:
        return {
            "oof_probs": np.full(n, float("nan")).tolist(),
            "oof_zscore_equal": np.full(n, float("nan")).tolist(),
            "delong": {"auroc": float("nan"), "se": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")},
            "auprc": float("nan"),
            "op_spec95": operating_point_metrics(np.array([]), np.array([]), 0.95),
            "op_spec90": operating_point_metrics(np.array([]), np.array([]), 0.90),
            "ece": float("nan"),
            "calibration_bins": [],
            "mean_weights": {},
            "note": f"Insufficient events for nested CV (pos={n_pos}, neg={n_neg})",
        }

    outer_folds = _stratified_kfold_indices(y, n_splits=n_outer, seed=seed)
    oof_probs = np.full(n, float("nan"), dtype=np.float64)
    oof_eq = np.full(n, float("nan"), dtype=np.float64)
    oof_pred95 = np.zeros(n, dtype=bool)
    oof_pred90 = np.zeros(n, dtype=bool)
    thrs_95: list[float] = []
    thrs_90: list[float] = []
    fold_weights = []

    def _standardize_pair(X_tr_in: np.ndarray, X_va_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        med_in = np.nanmedian(X_tr_in, axis=0)
        med_in = np.where(np.isfinite(med_in), med_in, 0.0)
        tr_imp = np.where(np.isfinite(X_tr_in), X_tr_in, med_in[None, :])
        va_imp = np.where(np.isfinite(X_va_in), X_va_in, med_in[None, :])
        mu_in = tr_imp.mean(axis=0)
        sd_in = np.maximum(tr_imp.std(axis=0), 1e-8)
        return (tr_imp - mu_in) / sd_in, (va_imp - mu_in) / sd_in

    for f_i, val_idx in enumerate(outer_folds):
        trn_mask = np.ones(n, dtype=bool)
        trn_mask[val_idx] = False
        trn_idx = np.where(trn_mask)[0]

        X_tr_raw, y_tr = X_arr[trn_idx], y[trn_idx]
        X_va_raw = X_arr[val_idx]

        # Strict training-fold imputation & standardization
        Z_tr, Z_va = _standardize_pair(X_tr_raw, X_va_raw)

        # Equal-weight z-score baseline (strictly standardized on training fold!)
        oof_eq[val_idx] = Z_va.mean(axis=1)

        # Inner CV to pick C (strictly standardizing inside each inner training split!)
        best_c = 0.5
        if int(y_tr.sum()) >= 3 and int((~y_tr).sum()) >= 3:
            in_folds = _stratified_kfold_indices(y_tr, n_splits=3, seed=seed + 100 + f_i)
            best_auc = -1.0
            for c_val in c_grid:
                in_oof = np.full(len(y_tr), float("nan"), dtype=np.float64)
                for iv in in_folds:
                    im = np.ones(len(y_tr), dtype=bool)
                    im[iv] = False
                    Z_in_tr, Z_in_va = _standardize_pair(X_tr_raw[im], X_tr_raw[iv])
                    b_in, b0_in = _fit_l2_logistic(Z_in_tr, y_tr[im], c_reg=c_val, balanced=False)
                    in_oof[iv] = expit(Z_in_va @ b_in + b0_in)
                auc_c = delong_roc_ci(in_oof, y_tr)["auroc"]
                if np.isfinite(auc_c) and auc_c > best_auc:
                    best_auc = auc_c
                    best_c = c_val

        # Fit unweighted logistic regression so predicted probabilities are calibrated to true base rate
        beta, b0 = _fit_l2_logistic(Z_tr, y_tr, c_reg=best_c, balanced=False)
        p_tr = expit(Z_tr @ beta + b0)
        p_va = expit(Z_va @ beta + b0)
        oof_probs[val_idx] = p_va
        fold_weights.append(beta)

        # Select operating thresholds STRICTLY on training fold (zero OOF threshold leakage!)
        t95 = operating_point_metrics(p_tr, y_tr, target_spec=0.95)["threshold"]
        t90 = operating_point_metrics(p_tr, y_tr, target_spec=0.90)["threshold"]
        thrs_95.append(float(t95))
        thrs_90.append(float(t90))
        oof_pred95[val_idx] = p_va >= t95
        oof_pred90[val_idx] = p_va >= t90

    def _agg_op(preds: np.ndarray, thrs: list[float]) -> dict[str, Any]:
        tp = int(np.sum(preds & y))
        fp = int(np.sum(preds & (~y)))
        tn = int(np.sum((~preds) & (~y)))
        fn = int(np.sum((~preds) & y))
        return {
            "threshold": float(np.nanmedian(thrs)) if thrs else float("nan"),
            "thresholds": thrs,
            "sens": float(tp / float(max(tp + fn, 1))),
            "spec": float(tn / float(max(tn + fp, 1))),
            "ppv": float(tp / float(tp + fp)) if (tp + fp) > 0 else float("nan"),
            "npv": float(tn / float(tn + fn)) if (tn + fn) > 0 else float("nan"),
        }

    dl = delong_roc_ci(oof_probs, y)
    dl_eq = delong_roc_ci(oof_eq, y)
    ece, cal_bins = compute_ece(oof_probs, y, n_bins=6)
    mean_w = np.mean(np.stack(fold_weights, axis=0), axis=0)

    return {
        "n_total": int(n),
        "n_fail": int(n_pos),
        "n_outer_used": len(outer_folds),
        "fail_rate_pct": round(100.0 * n_pos / float(n), 2),
        "oof_probs": oof_probs.tolist(),
        "oof_zscore_equal": oof_eq.tolist(),
        "delong": dl,
        "delong_equal_zscore": dl_eq,
        "auprc": compute_auprc(oof_probs, y),
        "auprc_equal_zscore": compute_auprc(oof_eq, y),
        "op_spec95": _agg_op(oof_pred95, thrs_95),
        "op_spec90": _agg_op(oof_pred90, thrs_90),
        "ece": ece,
        "calibration_bins": cal_bins,
        "mean_weights": {fn: round(float(w), 4) for fn, w in zip(feature_names, mean_w)},
    }


def evaluate_single_signal_qc(
    scores: np.ndarray,
    y_fail: np.ndarray,
    cont_error: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full evaluation of one zero-label QC signal (DeLong AUROC+CI, AUPRC, Sens@95%Spec, Spearman)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_fail, dtype=bool)
    dl = delong_roc_ci(s, y)
    auprc = compute_auprc(s, y)
    op95 = operating_point_metrics(s, y, target_spec=0.95)
    op90 = operating_point_metrics(s, y, target_spec=0.90)
    rho, p_rho = float("nan"), float("nan")
    if cont_error is not None:
        ce = np.asarray(cont_error, dtype=np.float64)
        ok = np.isfinite(s) & np.isfinite(ce)
        if int(ok.sum()) >= 5:
            r_val, p_val = spearmanr(s[ok], ce[ok])
            rho, p_rho = float(r_val), float(p_val)
    return {
        "delong": dl,
        "auprc": auprc,
        "op_spec95": op95,
        "op_spec90": op90,
        "spearman_rho": rho,
        "spearman_p": p_rho,
    }


__all__ = [
    "delong_roc_ci",
    "delong_paired_test",
    "compute_auprc",
    "operating_point_metrics",
    "compute_ece",
    "nested_cv_qc_audit",
    "evaluate_single_signal_qc",
]
