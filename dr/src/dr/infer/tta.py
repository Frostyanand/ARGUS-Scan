"""DDP-distributed 8-view dihedral TTA inference and M1 embedding extraction (Part J.1)."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from dr.data.shard_dataset import ShardImageDataset
from dr.models.corn import corn_cum_probs, corn_expected_grade


@torch.no_grad()
def run_tta_inference(
    model: torch.nn.Module,
    df: pd.DataFrame,
    cache_dir: Path,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
    out_tmp_dir: Path,
    tag: str,
    batch_size: int = 8,
    tta_views: int = 8,
    blur_sigma: float = 0.0,
    extract_feat: bool = False,
    num_workers: int = 4,
    rank: int = 0,
    world_size: int = 1,
    channels_last: bool = False,
) -> dict[str, np.ndarray] | None:
    """Run 8-view dihedral TTA distributed across DDP ranks and gather on rank 0."""
    model.eval()
    n = len(df)
    local_indices = np.arange(rank, n, world_size)
    sub_df = df.iloc[local_indices].reset_index(drop=True)

    ds = ShardImageDataset(
        sub_df,
        cache_dir=cache_dir,
        img_size=img_size,
        mean=mean,
        std=std,
        train=False,
        for_iqa=False,
        graham=bool(getattr(model, "member_key", "") == "m3_effnet"),
        blur_sigma=blur_sigma,
        tta_views=tta_views,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    m_local = len(sub_df)
    s_hat_all = np.zeros(m_local, dtype=np.float32)
    ord_logits_all = np.zeros((m_local, tta_views, 4), dtype=np.float16)
    score_raw_all = np.zeros(m_local, dtype=np.float32)
    feat_dim = int(getattr(model, "feat_dim", 0))
    feats_all = np.zeros((m_local, feat_dim), dtype=np.float16) if (extract_feat and feat_dim > 0) else None

    for x, _, _, idxs in loader:
        # x: [B, V, 3, H, W] or [B, 3, H, W] if tta_views == 1
        if tta_views > 1:
            bsz, v_cnt, c, h, w = x.shape
            x_flat = x.view(bsz * v_cnt, c, h, w).to(device, non_blocking=True)
        else:
            bsz, c, h, w = x.shape
            v_cnt = 1
            x_flat = x.to(device, non_blocking=True)

        if channels_last and device.type == "cuda":
            x_flat = x_flat.to(memory_format=torch.channels_last)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x_flat, return_feat=extract_feat)

        s_h = out["s_hat"].float().view(bsz, v_cnt)
        z = out["ord_logits"].float().view(bsz, v_cnt, 4)
        cum = corn_cum_probs(z.view(-1, 4), temperature=1.0).view(bsz, v_cnt, 4)
        ey = corn_expected_grade(cum)
        sc = (0.5 * s_h + 0.5 * ey).mean(dim=1)

        idx_np = idxs.numpy()
        s_hat_all[idx_np] = s_h.mean(dim=1).cpu().numpy()
        ord_logits_all[idx_np] = z.cpu().numpy().astype(np.float16)
        score_raw_all[idx_np] = sc.cpu().numpy()
        if feats_all is not None:
            f_mean = out["feat"].float().view(bsz, v_cnt, -1).mean(dim=1)
            feats_all[idx_np] = f_mean.cpu().numpy().astype(np.float16)

    out_tmp_dir.mkdir(parents=True, exist_ok=True)
    part_path = out_tmp_dir / f"_tta_{tag}_r{rank}.npz"
    save_dict = {
        "indices": local_indices,
        "s_hat": s_hat_all,
        "ord_logits8": ord_logits_all,
        "score_raw": score_raw_all,
    }
    if feats_all is not None:
        save_dict["feats"] = feats_all
    np.savez(part_path, **save_dict)

    if world_size > 1:
        dist.barrier()

    if rank != 0:
        return None

    full_s_hat = np.zeros(n, dtype=np.float32)
    full_ord8 = np.zeros((n, tta_views, 4), dtype=np.float16)
    full_score = np.zeros(n, dtype=np.float32)
    full_feats = np.zeros((n, feat_dim), dtype=np.float16) if (extract_feat and feat_dim > 0) else None

    for r in range(world_size):
        p = out_tmp_dir / f"_tta_{tag}_r{r}.npz"
        d = np.load(p)
        idx = d["indices"]
        full_s_hat[idx] = d["s_hat"]
        full_ord8[idx] = d["ord_logits8"]
        full_score[idx] = d["score_raw"]
        if full_feats is not None:
            full_feats[idx] = d["feats"]
        p.unlink(missing_ok=True)

    res = {
        "image_uid": df["image_uid"].to_numpy(),
        "s_hat": full_s_hat,
        "ord_logits8": full_ord8,
        "score_raw": full_score,
    }
    if full_feats is not None:
        res["feats"] = full_feats
    return res
