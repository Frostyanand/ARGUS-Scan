"""Clinical evaluation metrics, calibration scores, and bootstrap/Wilson CIs (Part J.5)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def decode_grade(scores: np.ndarray, cutpoints: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5)) -> np.ndarray:
    """Decode continuous grade score into integer 0..4."""
    return np.digitize(scores, bins=list(cutpoints)).astype(np.int64)


def qwk(y_true: np.ndarray, y_pred_int: np.ndarray) -> float:
    return float(cohen_kappa_score(y_true, y_pred_int, weights="quadratic"))


def lwk(y_true: np.ndarray, y_pred_int: np.ndarray) -> float:
    return float(cohen_kappa_score(y_true, y_pred_int, weights="linear"))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (point_est, low, high) Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / n
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def expected_calibration_error(y_bin: np.ndarray, p_pred: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    """Compute equal-width ECE and adaptive (equal-mass) ECE."""
    y_bin = np.asarray(y_bin, dtype=np.float64)
    p_pred = np.asarray(p_pred, dtype=np.float64)
    n = len(y_bin)
    if n == 0:
        return 0.0, 0.0

    # Equal-width ECE
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (p_pred >= bins[i]) & (p_pred <= bins[i + 1])
        else:
            m = (p_pred >= bins[i]) & (p_pred < bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(y_bin[m].mean() - p_pred[m].mean())

    # Adaptive ECE
    order = np.argsort(p_pred)
    y_sorted = y_bin[order]
    p_sorted = p_pred[order]
    aece = 0.0
    for chunk in np.array_split(np.arange(n), min(n_bins, n)):
        if len(chunk) > 0:
            aece += (len(chunk) / n) * abs(y_sorted[chunk].mean() - p_sorted[chunk].mean())
    return float(ece), float(aece)


def sens_at_spec(y_bin: np.ndarray, scores: np.ndarray, target_spec: float) -> float:
    from sklearn.metrics import roc_curve
    if len(np.unique(y_bin)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_bin, scores)
    spec = 1.0 - fpr
    ok = tpr[spec >= target_spec]
    return float(ok.max()) if len(ok) > 0 else 0.0


def ppv_npv_at_prevalence(sens: float, spec: float, prev: float) -> tuple[float, float]:
    tp = sens * prev
    fp = (1.0 - spec) * (1.0 - prev)
    tn = spec * (1.0 - prev)
    fn = (1.0 - sens) * prev
    ppv = tp / max(tp + fp, 1e-12)
    npv = tn / max(tn + fn, 1e-12)
    return float(ppv), float(npv)


def binary_metrics_at_threshold(y_bin: np.ndarray, p_pred: np.ndarray, thr: float) -> dict[str, float]:
    y_bin = np.asarray(y_bin, dtype=np.int64)
    p_pred = np.asarray(p_pred, dtype=np.float64)
    pred = (p_pred >= thr).astype(np.int64)
    tp = int(((y_bin == 1) & (pred == 1)).sum())
    fn = int(((y_bin == 1) & (pred == 0)).sum())
    tn = int(((y_bin == 0) & (pred == 0)).sum())
    fp = int(((y_bin == 0) & (pred == 1)).sum())

    sens, sens_lo, sens_hi = wilson_ci(tp, tp + fn)
    spec, spec_lo, spec_hi = wilson_ci(tn, tn + fp)
    auroc = float(roc_auc_score(y_bin, p_pred)) if len(np.unique(y_bin)) == 2 else float("nan")
    auprc = float(average_precision_score(y_bin, p_pred)) if len(np.unique(y_bin)) == 2 else float("nan")
    ece, aece = expected_calibration_error(y_bin, p_pred)
    brier = float(brier_score_loss(y_bin, p_pred))

    obs_prev = float(y_bin.mean()) if len(y_bin) else 0.0
    ppv_obs, npv_obs = ppv_npv_at_prevalence(sens, spec, obs_prev)
    ppv_5, npv_5 = ppv_npv_at_prevalence(sens, spec, 0.05)
    ppv_10, npv_10 = ppv_npv_at_prevalence(sens, spec, 0.10)
    ppv_20, npv_20 = ppv_npv_at_prevalence(sens, spec, 0.20)

    return {
        "n": int(len(y_bin)),
        "pos": int(tp + fn),
        "neg": int(tn + fp),
        "auroc": auroc,
        "auprc": auprc,
        "sens": sens,
        "sens_lo": sens_lo,
        "sens_hi": sens_hi,
        "spec": spec,
        "spec_lo": spec_lo,
        "spec_hi": spec_hi,
        "sens_at_90spec": sens_at_spec(y_bin, p_pred, 0.90),
        "sens_at_95spec": sens_at_spec(y_bin, p_pred, 0.95),
        "ece": ece,
        "aece": aece,
        "brier": brier,
        "ppv_obs": ppv_obs,
        "npv_obs": npv_obs,
        "ppv_5pct": ppv_5,
        "npv_5pct": npv_5,
        "ppv_10pct": ppv_10,
        "npv_10pct": npv_10,
        "ppv_20pct": ppv_20,
        "npv_20pct": npv_20,
    }


def grading_metrics(y_true: np.ndarray, scores: np.ndarray, cutpoints=(0.5, 1.5, 2.5, 3.5)) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = decode_grade(scores, cutpoints)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3, 4])
    prec, rec, f1, sup = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2, 3, 4], zero_division=0)
    sev_fn_mask = yt >= 3
    sev_fp_mask = yt == 0
    sev_fn_rate = float((yp[sev_fn_mask] <= 1).mean()) if sev_fn_mask.any() else 0.0
    sev_fp_rate = float((yp[sev_fp_mask] >= 3).mean()) if sev_fp_mask.any() else 0.0
    return {
        "qwk": qwk(yt, yp),
        "lwk": lwk(yt, yp),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(yt, yp)),
        "cm": cm.tolist(),
        "per_class_prec": prec.tolist(),
        "per_class_rec": rec.tolist(),
        "per_class_f1": f1.tolist(),
        "per_class_support": sup.tolist(),
        "severe_fn_rate": sev_fn_rate,
        "severe_fn_count": int((yp[sev_fn_mask] <= 1).sum()) if sev_fn_mask.any() else 0,
        "severe_fp_rate": sev_fp_rate,
    }


def patient_cluster_bootstrap(
    patient_ids: np.ndarray,
    y_grade: np.ndarray,
    y_rdr: np.ndarray,
    scores: np.ndarray,
    p_ref: np.ndarray,
    t_ref: float,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Patient-level cluster bootstrap CIs for QWK, rDR AUROC, sens, spec (Part J.5)."""
    rng = np.random.default_rng(seed)
    pids = np.asarray(patient_ids)
    uniq_pids, inv = np.unique(pids, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(uniq_pids))]
    n_g = len(groups)

    qwks, aurocs, senss, specs = [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([groups[g] for g in pick])
        yt_g = y_grade[idx]
        yt_r = y_rdr[idx]
        sc = scores[idx]
        pr = p_ref[idx]

        qwks.append(qwk(yt_g, decode_grade(sc)))
        if len(np.unique(yt_r)) == 2:
            aurocs.append(float(roc_auc_score(yt_r, pr)))
        pred = (pr >= t_ref).astype(np.int64)
        pos = yt_r == 1
        neg = yt_r == 0
        if pos.any():
            senss.append(float(pred[pos].mean()))
        if neg.any():
            specs.append(float((1 - pred[neg]).mean()))

    def _summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        return float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    return {
        "qwk": _summarize(qwks),
        "rdr_auroc": _summarize(aurocs) if aurocs else (float("nan"), float("nan"), float("nan")),
        "rdr_sens": _summarize(senss) if senss else (float("nan"), float("nan"), float("nan")),
        "rdr_spec": _summarize(specs) if specs else (float("nan"), float("nan"), float("nan")),
    }
