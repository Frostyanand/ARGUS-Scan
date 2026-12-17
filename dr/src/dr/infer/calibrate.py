"""Calibration (temperature scaling, Platt scaling, referral thresholds), Conformal APS, OOD, and Decision Rules (Part J.3 & J.4)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from dr.eval.metrics import decode_grade, wilson_ci


def np_sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def calibrated_corn_from_logits8(ord_logits8: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply temperature T BEFORE averaging probabilities across 8 TTA views (Part J.1 & J.3).

    Args:
        ord_logits8: [N, 8, 4] raw CORN logits.
        temperature: positive scalar T_ord.

    Returns:
        cum_probs: [N, 4] P(y > k)
        class_probs: [N, 5] P(y == c)
        expected_grade: [N] E[y]
    """
    z = ord_logits8.astype(np.float64) / max(float(temperature), 1e-4)
    p_cond = np_sigmoid(z)  # [N, 8, 4]
    cum_views = np.cumprod(p_cond, axis=-1)  # [N, 8, 4]
    cum = cum_views.mean(axis=1)  # average probabilities over views -> [N, 4]

    p0 = 1.0 - cum[:, 0]
    p1 = cum[:, 0] - cum[:, 1]
    p2 = cum[:, 1] - cum[:, 2]
    p3 = cum[:, 2] - cum[:, 3]
    p4 = cum[:, 3]
    class_probs = np.clip(np.stack([p0, p1, p2, p3, p4], axis=-1), 1e-7, 1.0)
    class_probs /= class_probs.sum(axis=-1, keepdims=True)
    expected_grade = cum.sum(axis=-1)
    return cum.astype(np.float32), class_probs.astype(np.float32), expected_grade.astype(np.float32)


def fit_temperature_corn(ord_logits8: np.ndarray, y_int: np.ndarray) -> float:
    """Fit scalar T_ord minimizing 5-class NLL on Set C (Part J.3)."""
    idx = np.arange(len(y_int))

    def nll_fn(t: float) -> float:
        _, probs, _ = calibrated_corn_from_logits8(ord_logits8, t)
        p_y = np.clip(probs[idx, y_int], 1e-7, 1.0)
        return float(-np.log(p_y).mean())

    res = minimize_scalar(nll_fn, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def fit_platt_scaler(raw_p: np.ndarray, y_bin: np.ndarray) -> LogisticRegression:
    """Fit Platt logistic calibration on logit(raw_p) using Set C."""
    eps = 1e-5
    p_clip = np.clip(raw_p, eps, 1.0 - eps)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, y_bin.astype(int))
    return lr


def apply_temperature_probs(class_probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply softmax temperature scaling to an ensemble probability matrix."""
    t = max(float(temperature), 1e-3)
    log_p = np.log(np.clip(class_probs.astype(np.float64), 1e-7, 1.0)) / t
    log_p -= log_p.max(axis=-1, keepdims=True)
    probs = np.exp(log_p)
    probs /= np.clip(probs.sum(axis=-1, keepdims=True), 1e-12, None)
    return probs.astype(np.float32)


def fit_ensemble_temperature(class_probs: np.ndarray, y_int: np.ndarray) -> float:
    """Fit post-ensemble scalar T_ens minimizing 5-class NLL on Set C before Conformal APS."""
    idx = np.arange(len(y_int))

    def nll_fn(t: float) -> float:
        p = apply_temperature_probs(class_probs, t)
        return float(-np.log(np.clip(p[idx, y_int], 1e-7, 1.0)).mean())

    res = minimize_scalar(nll_fn, bounds=(0.25, 3.0), method="bounded")
    return float(res.x)


def apply_platt_scaler(lr: LogisticRegression, raw_p: np.ndarray) -> np.ndarray:
    eps = 1e-5
    p_clip = np.clip(raw_p, eps, 1.0 - eps)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    return lr.predict_proba(logits)[:, 1].astype(np.float32)


def choose_iqa_threshold(p_reject: np.ndarray, gradable: np.ndarray, max_gradable_rej_frac: float = 0.02) -> float:
    """Choose tau_q on Set C so <= 2% of gradable Set C images are rejected (Part E)."""
    g_probs = p_reject[gradable == 1]
    tau = float(np.quantile(g_probs, 1.0 - max_gradable_rej_frac))
    return float(np.clip(tau, 0.05, 0.999))


def choose_referral_threshold(
    p_scores: np.ndarray,
    y_bin: np.ndarray,
    min_sens: float = 0.90,
    min_wilson_lb: float = 0.85,
    sample_weights: np.ndarray | None = None,
) -> float:
    """Choose largest threshold t meeting sensitivity >= min_sens and Wilson 95% LB >= min_wilson_lb (Part J.4)."""
    pos = y_bin == 1
    n_pos = int(pos.sum())
    if n_pos == 0:
        return 0.5
    p_pos = p_scores[pos]
    w_pos = sample_weights[pos].astype(np.float64) if sample_weights is not None else np.ones(n_pos, dtype=np.float64)
    w_pos = w_pos / max(float(w_pos.sum()), 1e-12) * float(n_pos)
    cands = np.unique(np.round(p_pos, 6))
    best_t = 0.0
    for t in sorted(cands, reverse=True):
        tp_eff = float(w_pos[p_pos >= t].sum())
        sens = tp_eff / float(n_pos)
        _, lb, _ = wilson_ci(int(round(tp_eff)), n_pos)
        if sens >= min_sens and lb >= min_wilson_lb:
            best_t = float(t)
            break
    if best_t == 0.0:
        # Fallback to max threshold meeting min_sens
        for t in sorted(cands, reverse=True):
            if float(w_pos[p_pos >= t].sum() / float(n_pos)) >= min_sens:
                best_t = float(t)
                break
    return best_t


def fit_conformal_aps_quantile(class_probs: np.ndarray, y_int: np.ndarray, alpha: float = 0.10) -> float:
    """Split-conformal Adaptive Prediction Sets (APS) quantile on Set C (Part J.4)."""
    n = len(y_int)
    order = np.argsort(-class_probs, axis=1)  # descending probabilities
    sorted_p = np.take_along_axis(class_probs, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    # Position of true label in sorted order
    rank_mask = order == y_int[:, None]
    scores = cum_p[rank_mask]
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, q_level))


def predict_conformal_aps_sets(class_probs: np.ndarray, q_hat: float) -> list[list[int]]:
    """Return conformal grade set per image at threshold q_hat."""
    order = np.argsort(-class_probs, axis=1)
    sorted_p = np.take_along_axis(class_probs, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    # Include all classes up to the first one exceeding q_hat (or cumulative <= q_hat, ensuring >=1 class)
    sets = []
    for i in range(len(class_probs)):
        prev_cum = np.concatenate([[0.0], cum_p[i, :-1]])
        keep = prev_cum < q_hat
        if not keep.any():
            keep[0] = True
        cls_set = sorted(order[i, keep].tolist())
        sets.append(cls_set)
    return sets


class MahalanobisOOD:
    """Class-conditional Mahalanobis distance on M1 embeddings using Ledoit-Wolf shrinkage (Part J.4)."""

    def __init__(self) -> None:
        self.means: np.ndarray | None = None
        self.precision: np.ndarray | None = None

    def fit(self, train_embs: np.ndarray, train_grades: np.ndarray) -> "MahalanobisOOD":
        X = np.asarray(train_embs, dtype=np.float64)
        y = np.asarray(train_grades, dtype=np.int64)
        means = []
        centered = []
        for c in range(5):
            mc = X[y == c].mean(axis=0)
            means.append(mc)
            centered.append(X[y == c] - mc)
        self.means = np.stack(means, axis=0)  # [5, D]
        lw = LedoitWolf(assume_centered=True).fit(np.concatenate(centered, axis=0))
        self.precision = lw.precision_
        return self

    def score(self, embs: np.ndarray) -> np.ndarray:
        """Return min class-conditional squared Mahalanobis distance (normalized by dim)."""
        assert self.means is not None and self.precision is not None
        X = np.asarray(embs, dtype=np.float64)
        d_sq = np.full(len(X), np.inf, dtype=np.float64)
        for c in range(5):
            diff = X - self.means[c]
            m_c = np.einsum("nd,dd,nd->n", diff, self.precision, diff)
            d_sq = np.minimum(d_sq, m_c)
        return np.sqrt(np.maximum(d_sq, 0.0) / float(X.shape[1])).astype(np.float32)


def apply_decision_rules(
    s_star: np.ndarray,
    p_ref: np.ndarray,
    p_vt: np.ndarray,
    class_probs: np.ndarray,
    sigma_s: np.ndarray,
    ood_scores: np.ndarray,
    member_p_gt2: np.ndarray,
    iqa_p_reject: np.ndarray,
    tau_q: float,
    t_ref: float,
    t_vt: float,
    aps_q_hat: float,
    sigma_thr: float,
    ood_thr: float,
) -> dict[str, np.ndarray | list]:
    """Apply Gate 1 (IQA), consistency rules, severe-error guard, and Gate 2 abstention (Part J.4)."""
    n = len(s_star)
    grades = decode_grade(s_star)
    conformal_sets = predict_conformal_aps_sets(class_probs, aps_q_hat)

    status = np.full(n, "graded", dtype=object)
    triage = np.full(n, "rescreen_12m", dtype=object)
    grade_flagged = np.zeros(n, dtype=bool)
    abstain_reasons: list[list[str]] = [[] for _ in range(n)]

    referable = p_ref >= t_ref
    vtdr = p_vt >= t_vt

    for i in range(n):
        if iqa_p_reject[i] >= tau_q:
            status[i] = "ungradable"
            triage[i] = "recapture"
            continue

        # Gate 2 checks
        cset = conformal_sets[i]
        straddles = any(c <= 1 for c in cset) and any(c >= 2 for c in cset)
        high_disagree = float(sigma_s[i]) > sigma_thr
        is_ood = float(ood_scores[i]) > ood_thr
        # Severe-error guard: any single model P_cal(y > 2) >= 0.5 while decoded grade <= 1
        sev_guard = bool((member_p_gt2[i] >= 0.5).any()) and (grades[i] <= 1)
        # Consistency rule part 2: p_ref < t_ref and grade >= 2 -> abstain
        inconsistent_neg = (not referable[i]) and (grades[i] >= 2)

        reasons = []
        if straddles:
            reasons.append("conformal_boundary")
        if high_disagree:
            reasons.append("ensemble_disagreement")
        if is_ood:
            reasons.append("ood")
        if sev_guard:
            reasons.append("severe_error_guard")
        if inconsistent_neg:
            reasons.append("inconsistent_low_pref_high_grade")
        abstain_reasons[i] = reasons

        # Consistency rule part 1: p_ref >= t_ref and grade <= 1 -> show grade "2 (flagged)"
        if referable[i] and grades[i] <= 1:
            grade_flagged[i] = True

        if reasons:
            status[i] = "abstain"
            triage[i] = "human_grader"
        elif vtdr[i]:
            triage[i] = "urgent_refer"
        elif referable[i]:
            triage[i] = "refer"
        else:
            triage[i] = "rescreen_12m"

    return {
        "status": status,
        "triage": triage,
        "grade": grades,
        "grade_flagged": grade_flagged,
        "referable": referable,
        "vtdr": vtdr,
        "conformal_sets": conformal_sets,
        "abstain_reasons": abstain_reasons,
    }
