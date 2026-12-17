"""Gate 1 IQA model trainer and evaluator (Part E) using 2x T4 DDP."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, recall_score
from timm.utils import ModelEmaV2
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.data.shard_dataset import ShardImageDataset
from dr.models.backbones import IQAModel


def setup_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def build_iqa_df(manifest: pd.DataFrame) -> pd.DataFrame:
    """Select samples with quality annotations (EyeQ, DDR, DeepDRiD) and assign 3-class soft targets."""
    df = manifest.copy()
    is_eyeq = (df["dataset"] == "EyePACS") & (df["quality_label"].isin(["Good", "Usable", "Reject"]))
    is_ddr = (df["dataset"] == "DDR") & (df["quality_label"].isin(["Adequate", "Reject"]))
    is_dd = (df["dataset"] == "DeepDRiD") & (df["quality_label"].isin(["Good", "Usable"]))
    sub = df[is_eyeq | is_ddr | is_dd].copy().reset_index(drop=True)

    targets = np.zeros((len(sub), 3), dtype=np.float32)
    q = sub["quality_label"].to_numpy()
    targets[q == "Good"] = [1.0, 0.0, 0.0]
    targets[q == "Usable"] = [0.0, 1.0, 0.0]
    targets[q == "Reject"] = [0.0, 0.0, 1.0]
    targets[q == "Adequate"] = [0.5, 0.5, 0.0]
    sub["iqa_target"] = list(targets)
    return sub


@torch.no_grad()
def predict_iqa(
    model: nn.Module,
    df: pd.DataFrame,
    cache_dir: Path,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
    batch_size: int = 32,
    blur_sigma: float = 0.0,
    num_workers: int = 4,
) -> np.ndarray:
    ds = ShardImageDataset(
        df,
        cache_dir=cache_dir,
        img_size=512,
        mean=mean,
        std=std,
        train=False,
        for_iqa=True,
        blur_sigma=blur_sigma,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    probs = np.zeros((len(df), 3), dtype=np.float32)
    model.eval()
    for x, _, idxs in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs[idxs.numpy()] = p
    return probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_ddp()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(args.cache_dir / "manifest.parquet")
    iqa_all = build_iqa_df(manifest)

    train_df = iqa_all[(iqa_all["split"] == "train") & (iqa_all["fold"] != 0)].reset_index(drop=True)
    val_df = iqa_all[(iqa_all["split"] == "train") & (iqa_all["fold"] == 0)].reset_index(drop=True)
    eyeq_unseen_df = iqa_all[
        (iqa_all["dataset"] == "EyePACS")
        & (((iqa_all["split"] == "train") & (iqa_all["fold"] == 0)) | (iqa_all["split"] == "int_test"))
    ].reset_index(drop=True)

    if rank == 0:
        print(f"IQA train={len(train_df)}, val(fold0)={len(val_df)}, unseen EyeQ={len(eyeq_unseen_df)}")

    base_model = IQAModel(pretrained=True).to(device)
    if device.type == "cuda":
        base_model = base_model.to(memory_format=torch.channels_last)
    mean, std = base_model.mean, base_model.std

    ema = ModelEmaV2(base_model, decay=0.999)
    model = DDP(base_model, device_ids=[local_rank]) if world_size > 1 else base_model

    train_ds = ShardImageDataset(
        train_df, cache_dir=args.cache_dir, img_size=512, mean=mean, std=std, train=True, for_iqa=True
    )
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    per_gpu_bs = max(4, args.batch_size // world_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=per_gpu_bs,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.5 * len(train_loader)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-3, step / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    step = 0
    t_start = time.time()
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        n_steps = 0
        for x, target, _ in train_loader:
            x = x.to(device, non_blocking=True)
            if device.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            target = target.to(device, non_blocking=True)
            # Label smoothing 0.05 (Part E)
            target_smooth = 0.95 * target + (0.05 / 3.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                log_p = F.log_softmax(logits.float(), dim=-1)
                loss = -(target_smooth * log_p).sum(dim=-1).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(base_model)
            loss_sum += float(loss.item())
            n_steps += 1
            step += 1

        if rank == 0:
            p_val = predict_iqa(ema.module, val_df, args.cache_dir, mean, std, device, batch_size=32, num_workers=args.num_workers)
            hard_mask = val_df["quality_label"].isin(["Good", "Usable", "Reject"]).to_numpy()
            if hard_mask.any():
                y_true = val_df.loc[hard_mask, "quality_label"].map({"Good": 0, "Usable": 1, "Reject": 2}).to_numpy()
                y_pred = p_val[hard_mask].argmax(axis=1)
                acc = accuracy_score(y_true, y_pred)
                rej_rec = recall_score((y_true == 2).astype(int), (y_pred == 2).astype(int), zero_division=0)
            else:
                acc, rej_rec = 0.0, 0.0
            print(f"[IQA Ep {epoch+1}/{args.epochs}] loss={loss_sum/max(1,n_steps):.4f} val_acc={acc:.4f} val_rej_rec={rej_rec:.4f} elapsed={time.time()-t_start:.0f}s", flush=True)

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        torch.save({"model": ema.module.state_dict(), "mean": mean, "std": std}, args.out_dir / "iqa_ema.pt")

        # Gate G2 evaluation on unseen EyeQ
        p_eyeq = predict_iqa(ema.module, eyeq_unseen_df, args.cache_dir, mean, std, device, batch_size=32, num_workers=args.num_workers)
        y_eyeq = eyeq_unseen_df["quality_label"].map({"Good": 0, "Usable": 1, "Reject": 2}).to_numpy()
        y_pred_eyeq = p_eyeq.argmax(axis=1)
        g2_acc = float(accuracy_score(y_eyeq, y_pred_eyeq))
        g2_rej = float(recall_score((y_eyeq == 2).astype(int), (y_pred_eyeq == 2).astype(int), zero_division=0))
        metrics = {"eyeq_unseen_n": int(len(y_eyeq)), "eyeq_acc": g2_acc, "eyeq_reject_recall": g2_rej}
        with open(args.out_dir / "iqa_gate_g2.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Gate G2 Unseen EyeQ: acc={g2_acc:.4f} (gate>=0.85), reject_recall={g2_rej:.4f} (gate>=0.85)")

        # Predict IQA probs for all relevant splits
        pred_mask = (
            ((manifest["split"] == "train") & (manifest["fold"] == 0))
            | (manifest["split"].isin(["C", "int_test", "ext_test"]))
        )
        pred_df = manifest[pred_mask].copy().reset_index(drop=True)
        probs = predict_iqa(ema.module, pred_df, args.cache_dir, mean, std, device, batch_size=32, num_workers=args.num_workers)
        out_tbl = pd.DataFrame(
            {
                "image_uid": pred_df["image_uid"],
                "iqa_p_good": probs[:, 0],
                "iqa_p_usable": probs[:, 1],
                "iqa_p_reject": probs[:, 2],
            }
        )
        out_tbl.to_parquet(args.out_dir / "iqa_preds.parquet", index=False)

        # Synthetic cataract blur stress test on 500 stratified gradable internal test images (Part J.5)
        int_grad = manifest[(manifest["split"] == "int_test") & (manifest["gradable"] == 1)].copy()
        rng = np.random.default_rng(42)
        picks = rng.choice(len(int_grad), size=min(500, len(int_grad)), replace=False)
        blur_df = int_grad.iloc[picks].reset_index(drop=True)
        blur_rows = []
        for sigma in (0.0, 2.0, 4.0, 8.0):
            bp = predict_iqa(ema.module, blur_df, args.cache_dir, mean, std, device, batch_size=32, blur_sigma=sigma, num_workers=args.num_workers)
            blur_rows.append(
                pd.DataFrame(
                    {
                        "image_uid": blur_df["image_uid"],
                        "blur_sigma": sigma,
                        "iqa_p_good": bp[:, 0],
                        "iqa_p_usable": bp[:, 1],
                        "iqa_p_reject": bp[:, 2],
                    }
                )
            )
        pd.concat(blur_rows, ignore_index=True).to_parquet(args.out_dir / "iqa_blur.parquet", index=False)
        print("Saved iqa_ema.pt, iqa_preds.parquet, iqa_blur.parquet")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
