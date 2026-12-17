"""Grad-CAM explainability and DDR lesion-mask energy audit for M2 ConvNeXt-B (Part J.5)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dr.data.shard_dataset import ShardImageDataset


def compute_convnext_gradcam(model, x: torch.Tensor) -> np.ndarray:
    """Compute Grad-CAM maps [B, H_cam, W_cam] w.r.t. final ConvNeXt spatial stage."""
    activations = []
    gradients = []

    target_layer = model.backbone.stages[-1]

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        x = x.detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = model(x)
            target = out["score"].sum()
            target.backward()
        act = activations[0].float()
        grad = gradients[0].float()
        weights = grad.mean(dim=(-2, -1), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1))
        # Normalize each map to [0, 1]
        cam_flat = cam.view(cam.shape[0], -1)
        maxv = cam_flat.max(dim=1, keepdim=True).values.view(-1, 1, 1).clamp_min(1e-8)
        cam = cam / maxv
        return cam.detach().cpu().numpy()
    finally:
        h1.remove()
        h2.remove()


def run_gradcam_audit(
    model,
    manifest: pd.DataFrame,
    pred_df: pd.DataFrame,
    cache_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Run Grad-CAM energy audit on DDR lesion masks + save 20 worst FPs and 20 worst FNs."""
    model.eval()
    # Disable inplace or grad_ckpt if enabled
    if hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(False)

    mean, std = model.mean, model.std

    # 1) DDR lesion-mask energy ratio + Part J.5 lesion occlusion test
    seg_path = cache_dir / "ddr_seg_masks.npz"
    energy_ratios = []
    area_baselines = []
    seg_examples = []
    occ_drops_lesion = []
    occ_drops_rand = []
    mean_arr = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.array(std, dtype=np.float32).reshape(3, 1, 1)
    if seg_path.is_file():
        seg = np.load(seg_path)
        seg_uids = list(seg["image_uids"])
        seg_masks = seg["masks"]
        uid_to_mask = {u: m for u, m in zip(seg_uids, seg_masks)}

        seg_df = manifest[manifest["image_uid"].isin(seg_uids)].reset_index(drop=True)
        ds = ShardImageDataset(seg_df, cache_dir=cache_dir, img_size=512, mean=mean, std=std, train=False)
        for i in range(0, len(ds), 8):
            batch_items = [ds[j] for j in range(i, min(i + 8, len(ds)))]
            xb = torch.stack([b[0] for b in batch_items]).to(device)
            cams = compute_convnext_gradcam(model, xb)
            for b_i, cam in enumerate(cams):
                uid = str(seg_df.iloc[i + b_i]["image_uid"])
                grade_val = float(seg_df.iloc[i + b_i]["grade"])
                gt_m = uid_to_mask[uid]
                cam_256 = cv2.resize(cam, (gt_m.shape[1], gt_m.shape[0]), interpolation=cv2.INTER_LINEAR)
                total_e = float(cam_256.sum())
                if total_e > 1e-8:
                    inside_e = float(cam_256[gt_m > 0].sum()) / total_e
                    energy_ratios.append(inside_e)
                    area_baselines.append(float((gt_m > 0).mean()))
                rgb = None
                if len(seg_examples) < 8 and grade_val >= 2:
                    rgb = ds._read_rgb(i + b_i)
                    seg_examples.append((uid, grade_val, rgb, cam_256, gt_m))
                if grade_val >= 2 and (gt_m > 0).any():
                    if rgb is None:
                        rgb = ds._read_rgb(i + b_i)
                    les_512 = cv2.resize((gt_m > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                    rand_512 = np.rot90(les_512, 2)
                    fov_pix = rgb[rgb.max(axis=2) > 10]
                    fill_rgb = fov_pix.mean(axis=0).astype(np.uint8) if len(fov_pix) > 0 else np.array([128, 128, 128], dtype=np.uint8)
                    rgb_les = rgb.copy()
                    rgb_les[les_512] = fill_rgb
                    rgb_rnd = rgb.copy()
                    rgb_rnd[rand_512] = fill_rgb
                    imgs3 = np.stack([rgb, rgb_les, rgb_rnd], axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
                    imgs3 = (imgs3 - mean_arr) / std_arr
                    with torch.no_grad():
                        sc3 = model(torch.from_numpy(imgs3).to(device))["score"].float().cpu().numpy()
                    occ_drops_lesion.append(float(sc3[0] - sc3[1]))
                    occ_drops_rand.append(float(sc3[0] - sc3[2]))

    # 2) Worst 20 FPs (true grade == 0, highest score) & 20 FNs (true grade >= 3, lowest score) on int_test + C
    sub = manifest[manifest["split"].isin(["int_test", "C"]) & (manifest["gradable"] == 1)].merge(
        pred_df[["image_uid", "score_raw"]], on="image_uid", how="inner"
    )
    fps = sub[sub["grade"] == 0].sort_values("score_raw", ascending=False).head(20).reset_index(drop=True)
    fns = sub[sub["grade"] >= 3].sort_values("score_raw", ascending=True).head(20).reset_index(drop=True)

    def _collect_cams(df_err: pd.DataFrame):
        if len(df_err) == 0:
            return [], [], [], []
        ds_e = ShardImageDataset(df_err, cache_dir=cache_dir, img_size=512, mean=mean, std=std, train=False)
        rgbs, cams_out = [], []
        for i in range(0, len(ds_e), 8):
            xb = torch.stack([ds_e[j][0] for j in range(i, min(i + 8, len(ds_e)))]).to(device)
            cams = compute_convnext_gradcam(model, xb)
            for b_i, cam in enumerate(cams):
                rgbs.append(ds_e._read_rgb(i + b_i))
                cams_out.append(cv2.resize(cam, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float16))
        return (
            df_err["image_uid"].to_numpy(),
            df_err["grade"].to_numpy(dtype=np.float32),
            df_err["score_raw"].to_numpy(dtype=np.float32),
            np.stack([cv2.resize(r, (256, 256), interpolation=cv2.INTER_AREA) for r in rgbs]),
            np.stack(cams_out),
        )

    fp_pack = _collect_cams(fps)
    fn_pack = _collect_cams(fns)

    mean_e = float(np.mean(energy_ratios)) if energy_ratios else 0.0
    mean_base = float(np.mean(area_baselines)) if area_baselines else 0.0
    enrichment = mean_e / max(mean_base, 1e-6)
    occ_les = float(np.mean(occ_drops_lesion)) if occ_drops_lesion else 0.0
    occ_rnd = float(np.mean(occ_drops_rand)) if occ_drops_rand else 0.0
    summary = {
        "n_ddr_seg": int(len(energy_ratios)),
        "mean_lesion_energy_ratio": mean_e,
        "mean_random_mask_baseline": mean_base,
        "lesion_enrichment_x": float(enrichment),
        "occlusion_n": int(len(occ_drops_lesion)),
        "occlusion_mean_drop_lesion": occ_les,
        "occlusion_mean_drop_random": occ_rnd,
        "occlusion_ratio": float(occ_les / max(abs(occ_rnd), 1e-4)),
    }
    with open(out_dir / "gradcam_audit.json", "w") as f:
        json.dump(summary, f, indent=2)

    save_npz = {}
    if seg_examples:
        save_npz["seg_uids"] = np.array([x[0] for x in seg_examples])
        save_npz["seg_grades"] = np.array([x[1] for x in seg_examples], dtype=np.float32)
        save_npz["seg_rgbs"] = np.stack([cv2.resize(x[2], (256, 256), interpolation=cv2.INTER_AREA) for x in seg_examples])
        save_npz["seg_cams"] = np.stack([x[3].astype(np.float16) for x in seg_examples])
        save_npz["seg_masks"] = np.stack([x[4] for x in seg_examples])
    if len(fp_pack) == 5:
        save_npz["fp_uids"], save_npz["fp_grades"], save_npz["fp_scores"], save_npz["fp_rgbs"], save_npz["fp_cams"] = fp_pack
    if len(fn_pack) == 5:
        save_npz["fn_uids"], save_npz["fn_grades"], save_npz["fn_scores"], save_npz["fn_rgbs"], save_npz["fn_cams"] = fn_pack
    np.savez_compressed(out_dir / "gradcam_examples.npz", **save_npz)
    print(
        f"Grad-CAM Audit: n={summary['n_ddr_seg']}, lesion_energy={mean_e:.4f} vs random={mean_base:.4f} ({enrichment:.2f}x) | "
        f"Occlusion (n={summary['occlusion_n']}): lesion_drop={occ_les:+.4f} vs ctrl_drop={occ_rnd:+.4f}"
    )
    return summary
