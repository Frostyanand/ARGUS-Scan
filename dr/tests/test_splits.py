"""Unit tests verifying zero patient/duplicate leakage across splits and folds (Part C.6)."""
import sys
from pathlib import Path
import pandas as pd

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "cache_512" / "manifest.parquet"


def test_splits_no_leakage():
    if not MANIFEST_PATH.is_file():
        return
    df = pd.read_parquet(MANIFEST_PATH)
    active = df[df["split"].isin(["train", "C", "int_test", "ext_test"])].copy()

    # 1) No patient_id or dup_group_id in more than one split
    pid_splits = active.groupby("patient_id")["split"].nunique()
    assert (pid_splits == 1).all(), f"Patient spans multiple splits: {pid_splits[pid_splits > 1].head()}"

    gid_splits = active.groupby("dup_group_id")["split"].nunique()
    assert (gid_splits == 1).all(), f"Dup group spans multiple splits: {gid_splits[gid_splits > 1].head()}"

    # 2) No patient spans folds
    tr = active[active["split"] == "train"]
    pid_folds = tr.groupby("patient_id")["fold"].nunique()
    assert (pid_folds == 1).all(), "Patient spans multiple train folds!"
    assert set(tr["fold"].unique()) == {0, 1, 2, 3, 4}

    # 3) Every fold contains every train dataset
    expected_ds = {"EyePACS", "DDR", "APTOS", "DeepDRiD"}
    for f, sub in tr[tr["gradable"] == 1].groupby("fold"):
        assert expected_ds.issubset(set(sub["dataset"].unique())), f"Fold {f} missing datasets!"
