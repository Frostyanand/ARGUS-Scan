"""Stage C LightGBM Eye-Fusion Stacker (Part J.2)."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from dr.eval.metrics import decode_grade, qwk


STACKER_FEATURE_COLS = [
    "s",
    "p_gt0",
    "p_gt1",
    "p_gt2",
    "p_gt3",
    "sigma_s",
    "iqa_p_good",
    "iqa_p_usable",
    "iqa_p_reject",
    "fellow_s",
    "fellow_p_gt0",
    "fellow_p_gt1",
    "fellow_p_gt2",
    "fellow_p_gt3",
    "fellow_iqa_p_reject",
    "abs_s_diff",
    "eye_is_left",
    "eye_is_right",
]


def build_stacker_features(df_eyes: pd.DataFrame) -> pd.DataFrame:
    """Build per-eye feature matrix joining fellow eye within same patient_id when present."""
    df = df_eyes.copy().reset_index(drop=True)
    # Build fellow lookup keyed by (patient_id, opposite_eye)
    # Only pair patients that have distinct L and R eyes
    eye_upper = df["eye"].astype(str).str.upper()
    has_lr = eye_upper.isin(["L", "R"])

    fellow_cols = ["s", "p_gt0", "p_gt1", "p_gt2", "p_gt3", "iqa_p_reject"]
    lr_df = df[has_lr][["patient_id", "eye", *fellow_cols]].copy()
    lr_df["eye_u"] = lr_df["eye"].astype(str).str.upper()
    # Aggregate by (patient_id, eye_u) in case of multiple images per eye (e.g., DeepDRiD macula+disc)
    lr_agg = lr_df.groupby(["patient_id", "eye_u"], as_index=False)[fellow_cols].mean()

    opp = np.where(eye_upper == "L", "R", np.where(eye_upper == "R", "L", "NONE"))
    key_df = pd.DataFrame({"patient_id": df["patient_id"].astype(str), "eye_u": opp})
    joined = key_df.merge(lr_agg, on=["patient_id", "eye_u"], how="left")

    feat = pd.DataFrame(
        {
            "s": df["s"].to_numpy(dtype=np.float32),
            "p_gt0": df["p_gt0"].to_numpy(dtype=np.float32),
            "p_gt1": df["p_gt1"].to_numpy(dtype=np.float32),
            "p_gt2": df["p_gt2"].to_numpy(dtype=np.float32),
            "p_gt3": df["p_gt3"].to_numpy(dtype=np.float32),
            "sigma_s": df["sigma_s"].to_numpy(dtype=np.float32),
            "iqa_p_good": df["iqa_p_good"].to_numpy(dtype=np.float32),
            "iqa_p_usable": df["iqa_p_usable"].to_numpy(dtype=np.float32),
            "iqa_p_reject": df["iqa_p_reject"].to_numpy(dtype=np.float32),
            "fellow_s": joined["s"].to_numpy(dtype=np.float32),
            "fellow_p_gt0": joined["p_gt0"].to_numpy(dtype=np.float32),
            "fellow_p_gt1": joined["p_gt1"].to_numpy(dtype=np.float32),
            "fellow_p_gt2": joined["p_gt2"].to_numpy(dtype=np.float32),
            "fellow_p_gt3": joined["p_gt3"].to_numpy(dtype=np.float32),
            "fellow_iqa_p_reject": joined["iqa_p_reject"].to_numpy(dtype=np.float32),
        }
    )
    feat["abs_s_diff"] = np.abs(feat["s"] - feat["fellow_s"]).astype(np.float32)
    feat["eye_is_left"] = (eye_upper == "L").astype(np.float32)
    feat["eye_is_right"] = (eye_upper == "R").astype(np.float32)
    return feat[STACKER_FEATURE_COLS]


def fit_and_gate_stacker(oof_df: pd.DataFrame, seed: int = 42) -> tuple[bool, list, list, dict]:
    """Fit LightGBM reg & rDR models with inner 5-fold CV on Fold-0 OOF and apply Part J.2 gate."""
    df = oof_df[oof_df["gradable"] == 1].copy().reset_index(drop=True)
    X = build_stacker_features(df)
    y_grade = df["grade"].to_numpy(dtype=np.float32)
    y_int = df["grade"].astype(int).to_numpy()
    y_rdr = (y_int >= 2).astype(np.int64)
    groups = df["patient_id"].astype(str).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_s_star = np.zeros(len(df), dtype=np.float32)
    oof_p_star = np.zeros(len(df), dtype=np.float32)
    reg_models = []
    cls_models = []

    lgb_common = dict(
        num_leaves=15,
        learning_rate=0.03,
        n_estimators=600,
        min_child_samples=50,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    for fold_i, (tr_i, va_i) in enumerate(sgkf.split(X, y_int, groups=groups)):
        m_reg = lgb.LGBMRegressor(objective="regression", **lgb_common)
        m_reg.fit(
            X.iloc[tr_i],
            y_grade[tr_i],
            eval_set=[(X.iloc[va_i], y_grade[va_i])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_s_star[va_i] = m_reg.predict(X.iloc[va_i])
        reg_models.append(m_reg)

        m_cls = lgb.LGBMClassifier(objective="binary", **lgb_common)
        m_cls.fit(
            X.iloc[tr_i],
            y_rdr[tr_i],
            eval_set=[(X.iloc[va_i], y_rdr[va_i])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_p_star[va_i] = m_cls.predict_proba(X.iloc[va_i])[:, 1]
        cls_models.append(m_cls)

    # Check Part J.2 Gate: paired datasets (EyePACS, DeepDRiD) vs single-eye (DDR, APTOS)
    paired_mask = df["dataset"].isin(["EyePACS", "DeepDRiD"]).to_numpy()
    single_mask = df["dataset"].isin(["DDR", "APTOS"]).to_numpy()

    base_s = df["s"].to_numpy()
    base_p = df["p_gt1"].to_numpy()  # P(y >= 2) = P(y > 1)

    qwk_base_pair = qwk(y_int[paired_mask], decode_grade(base_s[paired_mask]))
    qwk_st_pair = qwk(y_int[paired_mask], decode_grade(oof_s_star[paired_mask]))
    auc_base_pair = float(roc_auc_score(y_rdr[paired_mask], base_p[paired_mask]))
    auc_st_pair = float(roc_auc_score(y_rdr[paired_mask], oof_p_star[paired_mask]))

    qwk_base_sing = qwk(y_int[single_mask], decode_grade(base_s[single_mask]))
    qwk_st_sing = qwk(y_int[single_mask], decode_grade(oof_s_star[single_mask]))
    auc_base_sing = float(roc_auc_score(y_rdr[single_mask], base_p[single_mask]))
    auc_st_sing = float(roc_auc_score(y_rdr[single_mask], oof_p_star[single_mask]))

    dq_pair = qwk_st_pair - qwk_base_pair
    da_pair = auc_st_pair - auc_base_pair
    dq_sing = qwk_st_sing - qwk_base_sing
    da_sing = auc_st_sing - auc_base_sing

    passed = (dq_pair >= 0.005) and (da_pair >= 0.003) and (dq_sing >= -0.002) and (da_sing >= -0.002)
    diag = {
        "passed": bool(passed),
        "paired_qwk_base": qwk_base_pair,
        "paired_qwk_stacker": qwk_st_pair,
        "paired_qwk_delta": dq_pair,
        "paired_auc_base": auc_base_pair,
        "paired_auc_stacker": auc_st_pair,
        "paired_auc_delta": da_pair,
        "single_qwk_base": qwk_base_sing,
        "single_qwk_stacker": qwk_st_sing,
        "single_auc_base": auc_base_sing,
        "single_auc_stacker": auc_st_sing,
    }
    print(f"Stage C Stacker Gate: passed={passed} | paired dQWK={dq_pair:+.4f}, dAUC={da_pair:+.4f} | single dQWK={dq_sing:+.4f}, dAUC={da_sing:+.4f}")
    return passed, reg_models, cls_models, diag


def predict_stacker(df_eyes: pd.DataFrame, reg_models: list, cls_models: list) -> tuple[np.ndarray, np.ndarray]:
    X = build_stacker_features(df_eyes)
    s_star = np.mean([m.predict(X) for m in reg_models], axis=0).astype(np.float32)
    p_star = np.mean([m.predict_proba(X)[:, 1] for m in cls_models], axis=0).astype(np.float32)
    return s_star, p_star
