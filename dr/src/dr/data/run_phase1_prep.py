"""Phase 1 runner: ingest -> preprocess & 512px shard -> DDR seg masks."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.data.ingest import ingest_all
from dr.data.preprocess import build_ddr_seg_masks, run_preprocess_and_shard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    proj_root = ROOT.parent
    data_root = proj_root / "data"
    t0 = time.time()
    df = ingest_all(data_root)

    if args.smoke:
        df = (
            df.groupby("dataset", group_keys=False)
            .apply(lambda x: x.sample(min(15, len(x)), random_state=0), include_groups=True)
            .reset_index(drop=True)
        )
        cache_dir = ROOT / "outputs" / "qa" / "_smoke_cache"
        n_shards = 2
        workers = 8
    else:
        cache_dir = ROOT / "cache_512"
        n_shards = 6
        workers = args.workers

    out_df, phashes, thumbs = run_preprocess_and_shard(
        df,
        cache_dir=cache_dir,
        qa_dir=ROOT / "outputs" / "qa",
        out_size=512,
        jpeg_quality=90,
        n_shards=n_shards,
        max_workers=workers,
    )
    out_df.to_parquet(cache_dir / "preprocessed_manifest.parquet", index=False)
    if not args.smoke:
        build_ddr_seg_masks(out_df, data_root=data_root, cache_dir=cache_dir, mask_size=256)
    print(f"Done in {time.time() - t0:.2f}s | rows={len(out_df)} | phashes={phashes.shape}")


if __name__ == "__main__":
    main()
