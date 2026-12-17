"""Stage A -> Noise Audit -> Stage B -> 8-view TTA trainer for M1/M2/M3 on 2x T4 DDP."""
from __future__ import annotations

import argparse
import copy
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
from sklearn.metrics import roc_auc_score
from timm.utils import ModelEmaV2
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.data.shard_dataset import QuotaBalancedDDPSampler, ShardImageDataset
from dr.eval.gradcam_audit import run_gradcam_audit
from dr.eval.metrics import decode_grade, qwk
from dr.infer.tta import run_tta_inference
from dr.models.backbones import DRGraderModel, MEMBER_SPECS
from dr.models.corn import corn_loss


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


class WarmupModelEma(nn.Module):
    """EMA wrapper with step-based decay warmup (avoids cold-start averaging early in training)."""

    def __init__(self, model: nn.Module, decay: float = 0.999, init_updates: int = 0) -> None:
        super().__init__()
        self.module = copy.deepcopy(model)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = int(init_updates)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_sd = self.module.state_dict()
        mod_sd = model.state_dict()
        for k, ema_v in ema_sd.items():
            mod_v = mod_sd[k].detach()
            if torch.is_floating_point(ema_v):
                ema_v.mul_(d).add_(mod_v, alpha=1.0 - d)
            else:
                ema_v.copy_(mod_v)


def build_optimizer(
    model: DRGraderModel,
    member_key: str,
    lr_scale: float = 1.0,
    layer_decay: float = 0.65,
) -> torch.optim.AdamW:
    no_decay_tokens = ("bias", "norm", "cls_token", "reg_token", "storage_tokens", "pos_embed", "gamma")
    if member_key == "m1_dinov3":
        peak_lr = 1.0e-3 * lr_scale
        wd = 0.05
        n_blocks = len(getattr(model.backbone, "blocks", [])) or 24
        groups: dict[tuple[float, float], list[nn.Parameter]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_nd = (p.ndim <= 1) or any(tok in name.lower() for tok in no_decay_tokens)
            cur_wd = 0.0 if is_nd else wd
            if name.startswith("head.") or name.startswith("pool.") or name.startswith("backbone.norm."):
                lr = peak_lr
            elif "backbone.blocks." in name:
                try:
                    blk_id = int(name.split("backbone.blocks.")[1].split(".")[0])
                except ValueError:
                    blk_id = 0
                lr = peak_lr * (layer_decay ** (n_blocks - blk_id))
            else:
                lr = peak_lr * (layer_decay ** (n_blocks + 1))
            key = (lr, cur_wd)
            groups.setdefault(key, []).append(p)

        param_groups = [{"params": ps, "lr": lr, "weight_decay": cur_wd} for (lr, cur_wd), ps in groups.items()]
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    # CNN members (M2 ConvNeXt-B, M3 EfficientNetV2-M)
    backbone_lr = (1.0e-4 if member_key == "m2_convnext" else 2.0e-4) * lr_scale
    head_lr = 1.0e-3 * lr_scale
    wd = 0.05 if member_key == "m2_convnext" else 0.02

    groups_cnn: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = (p.ndim <= 1) or any(tok in name.lower() for tok in no_decay_tokens)
        cur_wd = 0.0 if is_nd else wd
        lr = head_lr if (name.startswith("head.") or name.startswith("pool.")) else backbone_lr
        groups_cnn.setdefault((lr, cur_wd), []).append(p)
    param_groups = [{"params": ps, "lr": lr, "weight_decay": cur_wd} for (lr, cur_wd), ps in groups_cnn.items()]
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def evaluate_val_table(val_df: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    y_true = val_df["grade"].astype(int).to_numpy()
    y_pred = decode_grade(scores)
    per_ds = {}
    for ds, sub in val_df.groupby("dataset"):
        idx = sub.index.to_numpy()
        per_ds[ds] = qwk(y_true[idx], y_pred[idx])
    macro_qwk = float(np.mean(list(per_ds.values()))) if per_ds else 0.0
    pooled_qwk = qwk(y_true, y_pred)
    y_rdr = (y_true >= 2).astype(int)
    rdr_auroc = float(roc_auc_score(y_rdr, scores)) if len(np.unique(y_rdr)) == 2 else float("nan")
    sev = y_true >= 3
    sev_fn = float((y_pred[sev] <= 1).mean()) if sev.any() else 0.0
    out = {"macro_qwk": macro_qwk, "pooled_qwk": pooled_qwk, "rdr_auroc": rdr_auroc, "sev_fn": sev_fn}
    for ds, v in per_ds.items():
        out[f"qwk_{ds}"] = v
    return out


def compute_noise_weights(train_df: pd.DataFrame, s_oof: np.ndarray) -> np.ndarray:
    """Part H.3 single-grader label noise down-weighting with severe-grade floor."""
    y = train_df["grade"].to_numpy(dtype=np.float32)
    ds = train_df["dataset"].to_numpy()
    w = np.ones(len(train_df), dtype=np.float32)
    single_grader = np.isin(ds, ["EyePACS", "APTOS"])
    diff = np.abs(s_oof - y)

    m1 = single_grader & (diff >= 1.0) & (diff < 2.0)
    m2 = single_grader & (diff >= 2.0)
    w[m1] = 0.5
    w[m2] = 0.2
    # Safety floor >= 0.5 for severe cases y in {3, 4}
    severe = y >= 3.0
    w[severe] = np.maximum(w[severe], 0.5)
    return w


def broadcast_stop(flag: bool, device: torch.device, world_size: int) -> bool:
    if world_size <= 1:
        return flag
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


def create_model_with_oom_guard(member_key: str, device: torch.device, micro_bs: int, grad_accum: int, rank: int):
    spec = MEMBER_SPECS[member_key]
    candidates = [(spec["model_name"], spec["img_size"], micro_bs, grad_accum)]
    if member_key == "m1_dinov3":
        candidates.extend(
            [
                (spec["model_name"], spec["img_size"], max(4, micro_bs // 2), grad_accum * 2),
                (spec["fallback_name"], spec["fallback_img_size"], max(4, micro_bs // 2), grad_accum * 2),
            ]
        )

    last_err = None
    for m_name, img_sz, m_bs, g_acc in candidates:
        try:
            grad_ckpt = member_key == "m1_dinov3"
            model = DRGraderModel(
                member_key=member_key,
                pretrained=True,
                grad_checkpointing=grad_ckpt,
                override_model_name=m_name,
            ).to(device)
            if spec["family"] == "cnn" and device.type == "cuda":
                model = model.to(memory_format=torch.channels_last)
            # 1-step forward/backward smoke test
            x = torch.randn(m_bs, 3, img_sz, img_sz, device=device)
            if spec["family"] == "cnn" and device.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
                loss = out["s_hat"].square().mean() + out["ord_logits"].square().mean()
            loss.backward()
            model.zero_grad(set_to_none=True)
            del x, out, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if rank == 0:
                print(f"Selected model={m_name} @ {img_sz}px | micro_bs={m_bs} | grad_accum={g_acc}", flush=True)
            return model, img_sz, m_bs, g_acc
        except Exception as exc:
            last_err = exc
            if rank == 0:
                print(f"Candidate {m_name} @ {img_sz} (bs={m_bs}) failed: {exc}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    raise RuntimeError(f"All model candidates failed for {member_key}: {last_err}")


def run_stage(
    stage_name: str,
    base_model: DRGraderModel,
    ddp_model: nn.Module,
    ema: WarmupModelEma,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    sampler: QuotaBalancedDDPSampler,
    train_loader: DataLoader,
    epochs: int,
    warmup_epochs: float,
    lr_scale: float,
    alpha_schedule: list[float],
    grad_accum: int,
    cache_dir: Path,
    img_size: int,
    device: torch.device,
    rank: int,
    world_size: int,
    out_dir: Path,
    channels_last: bool,
    t_global_start: float,
    max_train_minutes: float,
    reserve_minutes: float,
    layer_decay: float = 0.65,
) -> tuple[float, list[dict]]:
    optimizer = build_optimizer(base_model, base_model.member_key, lr_scale=lr_scale, layer_decay=layer_decay)
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_opt_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(warmup_epochs * steps_per_epoch)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-3, step / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 1e-3 + 0.999 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    last_macro_qwk = -1.0
    est_epoch_min = 6.0 if base_model.family == "cnn" else 11.0

    for ep in range(epochs):
        elapsed_min = (time.time() - t_global_start) / 60.0
        should_stop = (ep >= 1) and (elapsed_min + est_epoch_min > max_train_minutes - reserve_minutes)
        if broadcast_stop(should_stop, device, world_size):
            if rank == 0:
                print(f"[{stage_name}] Budget guard reached at ep {ep} ({elapsed_min:.1f}m elapsed). Stopping cleanly.", flush=True)
            break

        ep_t0 = time.time()
        sampler.set_epoch_and_alpha(ep if stage_name == "StageA" else (100 + ep), alpha_schedule[ep])
        # Refresh dataset weights cleanly on every worker via persistent_workers=False
        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)

        loss_sum = 0.0
        reg_sum = 0.0
        ord_sum = 0.0
        n_batches = 0

        for step_idx, (x, y, w, _) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            if channels_last and device.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)

            is_sync = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
            ctx = ddp_model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()

            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    out = ddp_model(x)
                    l_reg = (w * F.smooth_l1_loss(out["s_hat"].float(), y, beta=1.0, reduction="none")).sum() / w.sum().clamp_min(1e-6)
                    l_ord = corn_loss(out["ord_logits"].float(), y, w)
                    loss = (l_reg + l_ord) / float(grad_accum)
                scaler.scale(loss).backward()

            if is_sync:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(base_model)

            loss_sum += float((l_reg + l_ord).item())
            reg_sum += float(l_reg.item())
            ord_sum += float(l_ord.item())
            n_batches += 1

        # Single-view DDP validation using EMA weights
        val_res = run_tta_inference(
            ema.module,
            val_df,
            cache_dir=cache_dir,
            img_size=img_size,
            mean=base_model.mean,
            std=base_model.std,
            device=device,
            out_tmp_dir=out_dir / "_tmp",
            tag=f"{stage_name}_ep{ep}_val",
            batch_size=32 if base_model.family == "cnn" else 16,
            tta_views=1,
            num_workers=train_loader.num_workers,
            rank=rank,
            world_size=world_size,
            channels_last=channels_last,
        )
        ep_min = (time.time() - ep_t0) / 60.0
        est_epoch_min = 0.5 * est_epoch_min + 0.5 * ep_min

        if rank == 0 and val_res is not None:
            m = evaluate_val_table(val_df, val_res["score_raw"])
            last_macro_qwk = m["macro_qwk"]
            rec = {
                "stage": stage_name,
                "epoch": ep + 1,
                "alpha": alpha_schedule[ep],
                "loss": loss_sum / max(1, n_batches),
                "l_reg": reg_sum / max(1, n_batches),
                "l_ord": ord_sum / max(1, n_batches),
                "ep_min": ep_min,
                **m,
            }
            history.append(rec)
            ds_str = " ".join(f"{k[4:]}={v:.3f}" for k, v in m.items() if k.startswith("qwk_"))
            print(
                f"[{stage_name} Ep {ep+1}/{epochs}] loss={rec['loss']:.4f} macroQWK={m['macro_qwk']:.4f} "
                f"poolQWK={m['pooled_qwk']:.4f} rDR_AUC={m['rdr_auroc']:.4f} sevFN={m['sev_fn']:.3f} | {ds_str} ({ep_min:.1f}m)",
                flush=True,
            )
            if m.get("qwk_APTOS", 0.0) > 0.95:
                print("WARNING Gate G3: APTOS val QWK > 0.95! Check deduplication.", flush=True)

        if world_size > 1:
            dist.barrier()

    return last_macro_qwk, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--member", choices=list(MEMBER_SPECS.keys()), required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--stage_a_epochs", type=int, default=10)
    parser.add_argument("--stage_b_epochs", type=int, default=3)
    parser.add_argument("--epoch_size", type=int, default=40000)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_minutes", type=float, default=165.0)
    parser.add_argument("--reserve_tta_minutes", type=float, default=30.0)
    parser.add_argument("--save_embs", action="store_true")
    parser.add_argument("--run_blur_test", action="store_true")
    parser.add_argument("--run_gradcam", action="store_true")
    parser.add_argument("--resume_ckpt", type=Path, default=None)
    parser.add_argument("--resume_lr_scale", type=float, default=0.5)
    parser.add_argument("--freeze_bottom_blocks", type=int, default=0)
    parser.add_argument("--layer_decay", type=float, default=0.65)
    args = parser.parse_args()

    t_global_start = time.time()
    rank, world_size, local_rank, device = setup_ddp()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = MEMBER_SPECS[args.member]
    channels_last = spec["family"] == "cnn"

    manifest = pd.read_parquet(args.cache_dir / "manifest.parquet")
    train_df = manifest[(manifest["split"] == "train") & (manifest["gradable"] == 1) & (manifest["fold"] != args.fold)].reset_index(drop=True)
    val_df = manifest[(manifest["split"] == "train") & (manifest["gradable"] == 1) & (manifest["fold"] == args.fold)].reset_index(drop=True)
    eval_df = manifest[manifest["split"].isin(["C", "int_test", "ext_test"])].reset_index(drop=True)

    init_micro_bs = 8 if args.member == "m1_dinov3" else 16
    init_accum = 4 if args.member == "m1_dinov3" else 1
    base_model, img_size, micro_bs, grad_accum = create_model_with_oom_guard(
        args.member, device, init_micro_bs, init_accum, rank
    )

    if args.resume_ckpt is not None:
        ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ck["model"], strict=True)
        if rank == 0:
            print(f"Resumed weights from {args.resume_ckpt} (resume_lr_scale={args.resume_lr_scale})", flush=True)

    if args.freeze_bottom_blocks > 0 and args.member == "m1_dinov3":
        frozen_cnt = 0
        for name, p in base_model.named_parameters():
            freeze = name.startswith((
                "backbone.patch_embed.",
                "backbone.cls_token",
                "backbone.reg_token",
                "backbone.storage_tokens",
                "backbone.pos_embed",
            ))
            if not freeze and "backbone.blocks." in name:
                try:
                    blk_id = int(name.split("backbone.blocks.")[1].split(".")[0])
                    freeze = blk_id < args.freeze_bottom_blocks
                except ValueError:
                    pass
            if freeze:
                p.requires_grad_(False)
                frozen_cnt += 1
        if rank == 0:
            trainable_cnt = sum(1 for p in base_model.parameters() if p.requires_grad)
            print(f"Froze {frozen_cnt} bottom tensors on {args.member}; {trainable_cnt} tensors remain trainable", flush=True)

    ema = WarmupModelEma(
        base_model,
        decay=spec["ema_decay"],
        init_updates=10000 if args.resume_ckpt is not None else 0,
    )
    ddp_model = DDP(base_model, device_ids=[local_rank]) if world_size > 1 else base_model

    if rank == 0:
        print(f"Starting {args.member} fold={args.fold} | train={len(train_df)} | val={len(val_df)} | eval={len(eval_df)}", flush=True)

    train_ds = ShardImageDataset(
        train_df,
        cache_dir=args.cache_dir,
        img_size=img_size,
        mean=base_model.mean,
        std=base_model.std,
        train=True,
        for_iqa=False,
        graham=spec["graham"],
        random_erasing=spec["random_erasing"],
    )
    sampler = QuotaBalancedDDPSampler(
        train_df,
        epoch_size=args.epoch_size,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=micro_bs,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
    )

    # Stage A alpha schedule: 0.5 for first 50%, linear decay to 0.0
    n_a = args.stage_a_epochs
    half_a = n_a // 2
    alpha_a = []
    for ep in range(n_a):
        if ep < half_a:
            alpha_a.append(0.5)
        else:
            alpha_a.append(max(0.0, 0.5 * (1.0 - (ep - half_a + 1) / max(1, n_a - half_a))))

    stage_a_lr_scale = args.resume_lr_scale if args.resume_ckpt is not None else 1.0
    qwk_a, hist_a = run_stage(
        "StageA",
        base_model,
        ddp_model,
        ema,
        train_df,
        val_df,
        sampler,
        train_loader,
        epochs=n_a,
        warmup_epochs=1.0,
        lr_scale=stage_a_lr_scale,
        alpha_schedule=alpha_a,
        grad_accum=grad_accum,
        cache_dir=args.cache_dir,
        img_size=img_size,
        device=device,
        rank=rank,
        world_size=world_size,
        out_dir=args.out_dir,
        channels_last=channels_last,
        t_global_start=t_global_start,
        max_train_minutes=args.max_train_minutes,
        reserve_minutes=args.reserve_tta_minutes + 15.0,
        layer_decay=args.layer_decay,
    )

    stage_a_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
    if rank == 0:
        torch.save({"model": stage_a_state, "model_name": base_model.model_name, "img_size": img_size, "mean": base_model.mean, "std": base_model.std}, args.out_dir / "ckpt_stage_a_ema.pt")

    # Noise Audit (Part H.3) on train_df
    nw_path = args.out_dir / "_tmp" / "noise_weights.npy"
    tr_preds = run_tta_inference(
        ema.module,
        train_df,
        cache_dir=args.cache_dir,
        img_size=img_size,
        mean=base_model.mean,
        std=base_model.std,
        device=device,
        out_tmp_dir=args.out_dir / "_tmp",
        tag="noise_audit",
        batch_size=32 if base_model.family == "cnn" else 16,
        tta_views=1,
        num_workers=args.num_workers,
        rank=rank,
        world_size=world_size,
        channels_last=channels_last,
    )
    if rank == 0 and tr_preds is not None:
        nw = compute_noise_weights(train_df, tr_preds["score_raw"])
        np.save(nw_path, nw)
        for ds_n in ["EyePACS", "APTOS"]:
            m_ds = train_df["dataset"].to_numpy() == ds_n
            if m_ds.any():
                dw_frac = float((nw[m_ds] <= 0.5).mean())
                print(f"Noise Audit {ds_n}: down-weighted (w<=0.5) = {dw_frac*100:.2f}%", flush=True)
    if world_size > 1:
        dist.barrier()
    train_ds.weights = np.load(nw_path)

    # Load Stage A EMA weights into base_model before Stage B (Part I.1)
    base_model.load_state_dict(stage_a_state)
    ema.module.load_state_dict(stage_a_state)

    qwk_b = -1.0
    hist_b: list[dict] = []
    if args.stage_b_epochs > 0:
        elapsed_min = (time.time() - t_global_start) / 60.0
        can_b = (elapsed_min + 8.0) < (args.max_train_minutes - args.reserve_tta_minutes)
        if not broadcast_stop(not can_b, device, world_size):
            qwk_b, hist_b = run_stage(
                "StageB",
                base_model,
                ddp_model,
                ema,
                train_df,
                val_df,
                sampler,
                train_loader,
                epochs=args.stage_b_epochs,
                warmup_epochs=0.3,
                lr_scale=0.3 * (args.resume_lr_scale if args.resume_ckpt is not None else 1.0),
                alpha_schedule=[0.0] * args.stage_b_epochs,
                grad_accum=grad_accum,
                cache_dir=args.cache_dir,
                img_size=img_size,
                device=device,
                rank=rank,
                world_size=world_size,
                out_dir=args.out_dir,
                channels_last=channels_last,
                t_global_start=t_global_start,
                max_train_minutes=args.max_train_minutes,
                reserve_minutes=args.reserve_tta_minutes,
                layer_decay=args.layer_decay,
            )

    # Gate 4 policy: decide on rank 0, broadcast across ranks, and sync EMA state before TTA
    use_stage_a = (qwk_b < 0) or (qwk_b < qwk_a) if rank == 0 else False
    if world_size > 1:
        flag_t = torch.tensor([1 if use_stage_a else 0], dtype=torch.int32, device=device)
        dist.broadcast(flag_t, src=0)
        use_stage_a = bool(flag_t.item() > 0)

    if use_stage_a:
        if rank == 0:
            print(f"Gate 4 check: Stage B ({qwk_b:.4f}) < Stage A ({qwk_a:.4f}) -> keeping Stage A EMA weights.", flush=True)
        ema.module.load_state_dict(stage_a_state)
    elif rank == 0:
        print(f"Gate 4 check PASSED: Stage B ({qwk_b:.4f}) >= Stage A ({qwk_a:.4f})", flush=True)

    if world_size > 1:
        for t in ema.module.state_dict().values():
            if torch.is_tensor(t):
                dist.broadcast(t, src=0)
        dist.barrier()

    tag = f"{args.member}_f{args.fold}"
    if rank == 0:
        torch.save(
            {
                "model": ema.module.state_dict(),
                "member_key": args.member,
                "model_name": base_model.model_name,
                "img_size": img_size,
                "mean": base_model.mean,
                "std": base_model.std,
            },
            args.out_dir / f"{tag}_ema.pt",
        )
        pd.DataFrame(hist_a + hist_b).to_csv(args.out_dir / f"{tag}_metrics.csv", index=False)

    # Final 8-view Dihedral TTA Inference
    tta_bs = 8 if base_model.family == "cnn" else 4
    oof_res = run_tta_inference(
        ema.module,
        val_df,
        cache_dir=args.cache_dir,
        img_size=img_size,
        mean=base_model.mean,
        std=base_model.std,
        device=device,
        out_tmp_dir=args.out_dir / "_tmp",
        tag=f"{tag}_oof",
        batch_size=tta_bs,
        tta_views=8,
        extract_feat=args.save_embs,
        num_workers=args.num_workers,
        rank=rank,
        world_size=world_size,
        channels_last=channels_last,
    )
    eval_res = run_tta_inference(
        ema.module,
        eval_df,
        cache_dir=args.cache_dir,
        img_size=img_size,
        mean=base_model.mean,
        std=base_model.std,
        device=device,
        out_tmp_dir=args.out_dir / "_tmp",
        tag=f"{tag}_eval",
        batch_size=tta_bs,
        tta_views=8,
        extract_feat=args.save_embs,
        num_workers=args.num_workers,
        rank=rank,
        world_size=world_size,
        channels_last=channels_last,
    )

    tr_emb_res = None
    if args.save_embs:
        tr_sub = train_df.sample(n=min(10000, len(train_df)), random_state=42).reset_index(drop=True)
        tr_emb_res = run_tta_inference(
            ema.module,
            tr_sub,
            cache_dir=args.cache_dir,
            img_size=img_size,
            mean=base_model.mean,
            std=base_model.std,
            device=device,
            out_tmp_dir=args.out_dir / "_tmp",
            tag=f"{tag}_tremb",
            batch_size=16,
            tta_views=1,
            extract_feat=True,
            num_workers=args.num_workers,
            rank=rank,
            world_size=world_size,
            channels_last=channels_last,
        )

    if rank == 0 and oof_res is not None and eval_res is not None:
        pd.DataFrame(
            {"image_uid": oof_res["image_uid"], "s_hat": oof_res["s_hat"], "score_raw": oof_res["score_raw"]}
        ).to_parquet(args.out_dir / f"{tag}_oof_preds.parquet", index=False)
        np.savez_compressed(args.out_dir / f"{tag}_oof_logits8.npz", image_uid=oof_res["image_uid"], ord_logits8=oof_res["ord_logits8"])

        pd.DataFrame(
            {"image_uid": eval_res["image_uid"], "s_hat": eval_res["s_hat"], "score_raw": eval_res["score_raw"]}
        ).to_parquet(args.out_dir / f"{tag}_eval_preds.parquet", index=False)
        np.savez_compressed(args.out_dir / f"{tag}_eval_logits8.npz", image_uid=eval_res["image_uid"], ord_logits8=eval_res["ord_logits8"])

        if args.save_embs and tr_emb_res is not None:
            np.savez_compressed(
                args.out_dir / f"{tag}_embs.npz",
                train_uids=tr_emb_res["image_uid"],
                train_grades=tr_sub["grade"].to_numpy(dtype=np.int64),
                train_datasets=tr_sub["dataset"].to_numpy(),
                train_embs=tr_emb_res["feats"],
                oof_uids=oof_res["image_uid"],
                oof_embs=oof_res["feats"],
                eval_uids=eval_res["image_uid"],
                eval_embs=eval_res["feats"],
            )

        # Print final 8-view TTA val metrics
        m_final = evaluate_val_table(val_df, oof_res["score_raw"])
        print(f"=== FINAL 8-view TTA {tag} OOF === macroQWK={m_final['macro_qwk']:.4f} poolQWK={m_final['pooled_qwk']:.4f} rDR_AUC={m_final['rdr_auroc']:.4f}", flush=True)

    # Synthetic cataract blur stress test (for M2-f0)
    if args.run_blur_test:
        int_grad = manifest[(manifest["split"] == "int_test") & (manifest["gradable"] == 1)].copy()
        rng = np.random.default_rng(42)
        picks = rng.choice(len(int_grad), size=min(500, len(int_grad)), replace=False)
        blur_df = int_grad.iloc[picks].reset_index(drop=True)
        blur_frames = []
        for sigma in (0.0, 2.0, 4.0, 8.0):
            bres = run_tta_inference(
                ema.module,
                blur_df,
                cache_dir=args.cache_dir,
                img_size=img_size,
                mean=base_model.mean,
                std=base_model.std,
                device=device,
                out_tmp_dir=args.out_dir / "_tmp",
                tag=f"{tag}_blur_{sigma}",
                batch_size=tta_bs,
                tta_views=8,
                blur_sigma=sigma,
                num_workers=args.num_workers,
                rank=rank,
                world_size=world_size,
                channels_last=channels_last,
            )
            if rank == 0 and bres is not None:
                blur_frames.append(
                    pd.DataFrame(
                        {
                            "image_uid": bres["image_uid"],
                            "blur_sigma": sigma,
                            "s_hat": bres["s_hat"],
                            "score_raw": bres["score_raw"],
                        }
                    )
                )
        if rank == 0 and blur_frames:
            pd.concat(blur_frames, ignore_index=True).to_parquet(args.out_dir / f"{tag}_blur.parquet", index=False)

    # Grad-CAM Audit on rank 0 (for M2-f0)
    if args.run_gradcam and rank == 0 and eval_res is not None:
        eval_pred_df = pd.DataFrame({"image_uid": eval_res["image_uid"], "score_raw": eval_res["score_raw"]})
        run_gradcam_audit(ema.module, manifest, eval_pred_df, args.cache_dir, args.out_dir, device)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
