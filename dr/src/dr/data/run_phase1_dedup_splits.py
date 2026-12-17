"""Run dedup and splits on preprocessed_manifest.parquet -> manifest.parquet."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.data.dedup import find_duplicate_groups
from dr.data.splits import assign_splits_and_folds


def main() -> None:
    t0 = time.time()
    cache_dir = ROOT / "cache_512"
    qa_dir = ROOT / "outputs" / "qa"

    prep_p = cache_dir / "preprocessed_manifest.parquet"
    if not prep_p.is_file():
        prep_p = qa_dir / "preprocessed_manifest.parquet"
    feat_p = cache_dir / "dedup_features.npz"
    if not feat_p.is_file():
        feat_p = qa_dir / "dedup_features.npz"

    df = pd.read_parquet(prep_p)
    feats = np.load(feat_p)
    phashes = feats["phashes"]
    thumbs = feats["thumbs"]

    df_dedup = find_duplicate_groups(df, phashes=phashes, thumbs=thumbs, qa_dir=qa_dir, cache_dir=cache_dir)
    manifest = assign_splits_and_folds(df_dedup, seed=42)
    manifest.to_parquet(cache_dir / "manifest.parquet", index=False)
    print(f"Saved final manifest.parquet ({len(manifest)} rows) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
