"""Strict leakage-free patient-grouped splits & 5-fold StratifiedGroupKFold (Part C.6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit


def assign_splits_and_folds(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign splits (ext_test, C, int_test, train) and 5-fold StratifiedGroupKFold."""
    out = df.copy().reset_index(drop=True)

    # 1) Assign dup:<dup_group_id> as patient_id where missing (APTOS, DDR)
    missing_pid = out["patient_id"].isna() | (out["patient_id"].astype(str) == "None")
    out.loc[missing_pid, "patient_id"] = "dup:" + out.loc[missing_pid, "dup_group_id"].astype(str)
    out["patient_id"] = out["patient_id"].astype(str)

    # 2) Initial split assignment in strict Part C.6 order
    split = np.full(len(out), "train", dtype=object)

    # External tests (read-only)
    ext_mask = out["dataset"].isin(["Messidor-2", "IDRiD"])
    split[ext_mask] = "ext_test"

    # Calibration / tuning set C: DDR official valid + DeepDRiD official val
    c_mask = ((out["dataset"] == "DDR") & (out["official_split"] == "valid")) | (
        (out["dataset"] == "DeepDRiD") & (out["official_split"] == "valid")
    )
    split[c_mask] = "C"

    # Internal test: DDR test + DeepDRiD test + 10% EyePACS test patients + 15% APTOS dup-groups
    int_fixed = ((out["dataset"] == "DDR") & (out["official_split"] == "test")) | (
        (out["dataset"] == "DeepDRiD") & (out["official_split"] == "test")
    )
    split[int_fixed] = "int_test"

    # 10% of EyePACS test-pool patients (stratified by patient max grade)
    ep_test_sub = out[(out["dataset"] == "EyePACS") & (out["official_split"] == "test_pool")]
    ep_pts = (
        ep_test_sub.groupby("patient_id")["raw_grade"]
        .max()
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    sss_ep = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    _, ep_int_idx = next(sss_ep.split(ep_pts, ep_pts["raw_grade"]))
    ep_int_pids = set(ep_pts.iloc[ep_int_idx]["patient_id"])
    split[(out["dataset"] == "EyePACS") & (out["patient_id"].isin(ep_int_pids))] = "int_test"

    # 15% of APTOS dup_group_ids (stratified by group max grade)
    ap_sub = out[out["dataset"] == "APTOS"]
    ap_grps = (
        ap_sub.groupby("dup_group_id")["raw_grade"]
        .max()
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    sss_ap = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    _, ap_int_idx = next(sss_ap.split(ap_grps, ap_grps["raw_grade"]))
    ap_int_gids = set(ap_grps.iloc[ap_int_idx]["dup_group_id"])
    split[(out["dataset"] == "APTOS") & (out["dup_group_id"].isin(ap_int_gids))] = "int_test"

    out["split"] = split

    # 3) Leakage purge (Part C.5): any dup_group_id or patient_id in non-train split must NEVER stay in train
    non_train = out["split"].isin(["ext_test", "C", "int_test"])
    protected_gids = set(out.loc[non_train, "dup_group_id"])
    protected_pids = set(out.loc[non_train, "patient_id"])

    leak_mask = (out["split"] == "train") & (
        out["dup_group_id"].isin(protected_gids) | out["patient_id"].isin(protected_pids)
    )
    n_leak = int(leak_mask.sum())
    if n_leak > 0:
        out.loc[leak_mask, "split"] = "dropped_leak"
    print(f"Splits: dropped {n_leak} train rows touching non-train dup_group_id/patient_id")

    # 3b) Enforce strict non-overlap across ext_test > int_test > C (if any genuine dup spans splits)
    ext_gids = set(out.loc[out["split"] == "ext_test", "dup_group_id"])
    ext_pids = set(out.loc[out["split"] == "ext_test", "patient_id"])
    m_ext_overlap = out["split"].isin(["int_test", "C"]) & (
        out["dup_group_id"].isin(ext_gids) | out["patient_id"].isin(ext_pids)
    )
    if m_ext_overlap.any():
        out.loc[m_ext_overlap, "split"] = "dropped_leak"
    int_gids = set(out.loc[out["split"] == "int_test", "dup_group_id"])
    int_pids = set(out.loc[out["split"] == "int_test", "patient_id"])
    m_int_overlap = (out["split"] == "C") & (
        out["dup_group_id"].isin(int_gids) | out["patient_id"].isin(int_pids)
    )
    if m_int_overlap.any():
        out.loc[m_int_overlap, "split"] = "dropped_leak"
    if m_ext_overlap.any() or m_int_overlap.any():
        print(f"Splits: dropped {int(m_ext_overlap.sum() + m_int_overlap.sum())} C/int_test rows overlapping higher-priority split")

    # Also ensure no dup_group spans across ext_test / C / int_test (log if any exist)
    # 4) Resolve duplicate groups INSIDE train (Part C.5):
    #    - identical / confirmed duplicates with conflicting gradable grades:
    #      diff == 1 -> keep 1 copy with max grade; diff >= 2 -> drop whole group
    train_idx = out.index[out["split"] == "train"].to_numpy()
    train_sub = out.loc[train_idx]
    gid_counts = train_sub.groupby("dup_group_id").size()
    multi_train_gids = gid_counts[gid_counts > 1].index

    n_dup_resolved = 0
    n_dup_conflict = 0
    for gid in multi_train_gids:
        g_rows = out[(out["split"] == "train") & (out["dup_group_id"] == gid)]
        valid_grades = g_rows["grade"].dropna()
        if len(valid_grades) <= 1:
            continue
        g_min, g_max = float(valid_grades.min()), float(valid_grades.max())
        diff = g_max - g_min
        if diff >= 2.0:
            out.loc[g_rows.index, "split"] = "dropped_conflict"
            n_dup_conflict += len(g_rows)
        elif diff == 1.0:
            # Keep the copy with the higher grade (prefer non-NA quality), drop extras
            keep_i = valid_grades.idxmax()
            drop_i = [idx for idx in g_rows.index if idx != keep_i]
            out.loc[drop_i, "split"] = "dropped_dup"
            n_dup_resolved += len(drop_i)
        else:
            # Same grade: keep first copy to avoid overweighting duplicates
            keep_i = g_rows.index[0]
            drop_i = [idx for idx in g_rows.index if idx != keep_i]
            out.loc[drop_i, "split"] = "dropped_dup"
            n_dup_resolved += len(drop_i)
    print(f"Train internal dedup: dropped {n_dup_resolved} redundant copies, {n_dup_conflict} high-conflict rows")

    # 5) 5-fold StratifiedGroupKFold on train (includes gradable + Reject so IQA uses identical folds)
    out["fold"] = -1
    tr_mask = out["split"] == "train"
    tr_df = out[tr_mask].copy()

    # Patient-max grade (or -1 if all ungradable) for stratification
    p_grade = tr_df["grade"].fillna(-1).groupby(tr_df["patient_id"]).transform("max").astype(int)
    strat_key = tr_df["dataset"].astype(str) + "_" + p_grade.astype(str)
    # Merge ultra-rare strata if < 5 groups so StratifiedGroupKFold stays clean
    grp_strat = tr_df.assign(_sk=strat_key).groupby("patient_id")["_sk"].first()
    sk_counts = grp_strat.value_counts()
    rare_sk = set(sk_counts[sk_counts < 5].index)
    if rare_sk:
        strat_key = np.where(strat_key.isin(rare_sk), tr_df["dataset"].astype(str) + "_rare", strat_key)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.full(len(tr_df), -1, dtype=np.int32)
    for fold_id, (_, val_idx) in enumerate(sgkf.split(tr_df, strat_key, groups=tr_df["patient_id"])):
        folds[val_idx] = fold_id
    out.loc[tr_mask, "fold"] = folds
    out["noise_weight"] = 1.0

    print("=== Final Split Summary ===")
    for sp, sub in out.groupby("split"):
        print(f"  {sp:16s}: total={len(sub):6d}, gradable={int(sub['gradable'].sum()):6d}, datasets={sub['dataset'].value_counts().to_dict()}")
    print("=== Train Fold Counts (gradable) ===")
    tr_g = out[(out["split"] == "train") & (out["gradable"] == 1)]
    for f, sub in tr_g.groupby("fold"):
        print(f"  fold {f}: n={len(sub):5d}, ds={sub['dataset'].value_counts().to_dict()}, grades={sub['grade'].astype(int).value_counts().sort_index().to_dict()}")
    return out
