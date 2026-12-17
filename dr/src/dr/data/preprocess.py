"""Offline FOV crop, dataset fixes, 512px binary sharding, and hash extraction (Part D.1 & C.5)."""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps


def apply_dataset_fixes(img_rgb: np.ndarray, dataset: str) -> np.ndarray:
    """Apply GDRBench dataset-specific fixes (Part D.1)."""
    if dataset == "DeepDRiD":
        # Blank pure-white corners/borders connected to outer frame if present
        h, w = img_rgb.shape[:2]
        corners = np.concatenate(
            [
                img_rgb[:10, :10].reshape(-1, 3),
                img_rgb[:10, -10:].reshape(-1, 3),
                img_rgb[-10:, :10].reshape(-1, 3),
                img_rgb[-10:, -10:].reshape(-1, 3),
            ]
        )
        if corners.mean() > 235:
            white = (img_rgb[:, :, 0] >= 250) & (img_rgb[:, :, 1] >= 250) & (img_rgb[:, :, 2] >= 250)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
            for lbl in (lab[0, 0], lab[0, w - 1], lab[h - 1, 0], lab[h - 1, w - 1]):
                if lbl > 0:
                    img_rgb[lab == lbl] = 0
        # Blank red overlay text in the top-left corner if present
        tl_h, tl_w = max(1, int(0.08 * h)), max(1, int(0.22 * w))
        tl = img_rgb[:tl_h, :tl_w]
        red_mask = (tl[:, :, 0].astype(np.int16) - np.maximum(tl[:, :, 1], tl[:, :, 2]).astype(np.int16)) > 90
        if red_mask.any():
            tl[red_mask] = 0
    elif dataset == "DDR":
        near_black = img_rgb.max(axis=2) <= 10
        if near_black.any():
            img_rgb[near_black] = 0
    return img_rgb


def fov_crop_square(img_rgb: np.ndarray, thr: int = 10, out: int = 512) -> tuple[np.ndarray, float, float]:
    """Crop circular fundus FOV, zero outside background, pad symmetrically to square, and resize."""
    h_full, w_full = img_rgb.shape[:2]
    max_side = max(h_full, w_full)

    # Compute CC mask at <= 512px for speed, then map precisely back to full resolution
    if max_side > 512:
        scale = 512.0 / max_side
        small = cv2.resize(img_rgb, (max(1, int(round(w_full * scale))), max(1, int(round(h_full * scale)))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = img_rgb

    g = small.max(axis=2)
    m = (g > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        raise ValueError("no FOV")

    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    xs, ys, ws, hs, area_s = stats[k]
    if ws < 16 or hs < 16:
        raise ValueError("FOV too small")

    x0 = max(0, int(np.floor(xs / scale)))
    y0 = max(0, int(np.floor(ys / scale)))
    x1 = min(w_full, int(np.ceil((xs + ws) / scale)))
    y1 = min(h_full, int(np.ceil((ys + hs) / scale)))
    w0, h0 = x1 - x0, y1 - y0
    if w0 < 16 or h0 < 16:
        raise ValueError("FOV bbox collapsed")

    crop = img_rgb[y0:y1, x0:x1].copy()
    mask_small = (lab[ys : ys + hs, xs : xs + ws] == k).astype(np.uint8)
    mask_full = cv2.resize(mask_small, (w0, h0), interpolation=cv2.INTER_NEAREST)
    crop[mask_full == 0] = 0

    s = max(h0, w0)
    fov_area_frac = float(mask_full.sum()) / float(s * s)
    if fov_area_frac < 0.30:
        raise ValueError(f"FOV area fraction too low: {fov_area_frac:.3f}")

    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    oy, ox = (s - h0) // 2, (s - w0) // 2
    canvas[oy : oy + h0, ox : ox + w0] = crop
    radius_frac = (w0 / 2.0) / float(s)

    resized = cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA)
    return resized, float(radius_frac), float(fov_area_frac)


def dihedral_views(arr: np.ndarray) -> list[np.ndarray]:
    """Return all 8 dihedral views (identity, hflip, vflip, hvflip) x (rot0, rot90)."""
    views = []
    for base in (arr, np.fliplr(arr), np.flipud(arr), np.flipud(np.fliplr(arr))):
        views.append(base)
        views.append(np.rot90(base, 1))
    return views


def compute_hashes_and_thumb(out_rgb: np.ndarray) -> tuple[str, list[int], str, bytes]:
    """Compute sha256 of RGB bytes, 8-view phash64 uint64s, canonical dhash256 hex, and 32x32 thumb bytes."""
    sha = hashlib.sha256(out_rgb.tobytes()).hexdigest()
    gray256 = cv2.resize(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA)

    phashes: list[int] = []
    for v in dihedral_views(gray256):
        h = imagehash.phash(Image.fromarray(v), hash_size=8)
        phashes.append(int(str(h), 16))

    dh = imagehash.dhash(Image.fromarray(gray256), hash_size=16)
    dhash_hex = str(dh)

    g32 = cv2.resize(gray256, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g32 -= g32.mean()
    norm = float(np.linalg.norm(g32))
    if norm > 1e-6:
        g32 /= norm
    thumb_bytes = g32.astype(np.float16).tobytes()
    return sha, phashes, dhash_hex, thumb_bytes


def _load_rgb_fast(path: str, min_target: int = 512) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg") and os.path.getsize(path) > 400_000:
        im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
        if im is not None and min(im.shape[:2]) >= min_target:
            return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        with Image.open(path) as pil_im:
            pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
            return np.asarray(pil_im, dtype=np.uint8)
    if im.dtype != np.uint8:
        im = (im / 256.0).clip(0, 255).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    elif im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGB)
    else:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im


def _worker_process(task: tuple[int, str, str, str, int, int]) -> dict[str, Any]:
    idx, image_uid, dataset, orig_path, out_size, jpeg_quality = task
    try:
        rgb = _load_rgb_fast(orig_path, min_target=out_size)
        orig_h, orig_w = rgb.shape[:2]
        rgb = apply_dataset_fixes(rgb, dataset)
        cropped, radius_frac, fov_area_frac = fov_crop_square(rgb, thr=10, out=out_size)
        sha, phashes, dhash_hex, thumb_bytes = compute_hashes_and_thumb(cropped)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            raise ValueError("imencode failed")
        return {
            "idx": idx,
            "ok": True,
            "orig_h": orig_h,
            "orig_w": orig_w,
            "radius_frac": radius_frac,
            "fov_area_frac": fov_area_frac,
            "sha256": sha,
            "phash0": phashes[0],
            "phashes": phashes,
            "dhash256": dhash_hex,
            "thumb_bytes": thumb_bytes,
            "jpg_bytes": enc.tobytes(),
            "error": "",
        }
    except Exception as exc:
        return {
            "idx": idx,
            "ok": False,
            "error": repr(exc),
        }


def run_preprocess_and_shard(
    df,
    cache_dir: Path,
    qa_dir: Path,
    out_size: int = 512,
    jpeg_quality: int = 90,
    n_shards: int = 6,
    max_workers: int = 16,
):
    """Preprocess all rows in df into binary shards and return updated df + aux dedup arrays."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    n = len(df)
    shard_files = [open(cache_dir / f"shard_{s:02d}.bin", "wb") for s in range(n_shards)]
    shard_offsets = [0] * n_shards

    tasks = [
        (i, str(r.image_uid), str(r.dataset), str(r.orig_path), out_size, jpeg_quality)
        for i, r in enumerate(df.itertuples(index=False))
    ]

    ok_flags = np.zeros(n, dtype=bool)
    shard_ids = np.full(n, -1, dtype=np.int16)
    byte_offsets = np.full(n, -1, dtype=np.int64)
    byte_lens = np.full(n, -1, dtype=np.int32)
    radius_fracs = np.full(n, np.nan, dtype=np.float32)
    fov_area_fracs = np.full(n, np.nan, dtype=np.float32)
    orig_sizes = [""] * n
    sha256s = [""] * n
    dhashes = [""] * n
    phashes_arr = np.zeros((n, 8), dtype=np.uint64)
    thumbs_arr = np.zeros((n, 32, 32), dtype=np.float16)
    errors: list[tuple[str, str, str]] = []

    try:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            done = 0
            for res in pool.map(_worker_process, tasks, chunksize=64):
                i = res["idx"]
                done += 1
                if res["ok"]:
                    s_id = i % n_shards
                    jb = res["jpg_bytes"]
                    off = shard_offsets[s_id]
                    shard_files[s_id].write(jb)
                    shard_offsets[s_id] += len(jb)

                    ok_flags[i] = True
                    shard_ids[i] = s_id
                    byte_offsets[i] = off
                    byte_lens[i] = len(jb)
                    radius_fracs[i] = res["radius_frac"]
                    fov_area_fracs[i] = res["fov_area_frac"]
                    orig_sizes[i] = f"{res['orig_w']}x{res['orig_h']}"
                    sha256s[i] = res["sha256"]
                    dhashes[i] = res["dhash256"]
                    phashes_arr[i] = np.array(res["phashes"], dtype=np.uint64)
                    thumbs_arr[i] = np.frombuffer(res["thumb_bytes"], dtype=np.float16).reshape(32, 32)
                else:
                    errors.append((str(df.iloc[i]["image_uid"]), str(df.iloc[i]["dataset"]), res["error"]))
                if done % 10000 == 0 or done == n:
                    print(f"Preprocessed {done}/{n} ({len(errors)} failed)...")
    finally:
        for f in shard_files:
            f.close()

    fail_rate = len(errors) / max(1, n)
    print(f"Preprocessing complete: {n - len(errors)}/{n} succeeded, {len(errors)} failed ({fail_rate*100:.3f}%)")
    if errors:
        print("  Sample failures:", errors[:10])
    if fail_rate >= 0.005:
        raise RuntimeError(f"Preprocessing failure rate {fail_rate:.4f} >= 0.005!")

    out_df = df.copy()
    out_df["preprocess_ok"] = ok_flags
    out_df["shard_id"] = shard_ids
    out_df["byte_offset"] = byte_offsets
    out_df["byte_len"] = byte_lens
    out_df["radius_frac"] = radius_fracs
    out_df["fov_area_frac"] = fov_area_fracs
    out_df["orig_size"] = orig_sizes
    out_df["sha256"] = sha256s
    out_df["phash64"] = [f"{int(x):016x}" for x in phashes_arr[:, 0]]
    out_df["dhash256"] = dhashes

    # Keep only preprocess_ok rows for shards/dedup, log dropped
    out_df = out_df[out_df["preprocess_ok"]].reset_index(drop=True)
    keep_idx = np.where(ok_flags)[0]
    phashes_arr = phashes_arr[keep_idx]
    thumbs_arr = thumbs_arr[keep_idx]

    np.savez_compressed(cache_dir / "dedup_features.npz", phashes=phashes_arr, thumbs=thumbs_arr)
    _save_qa_contact_sheet(out_df, cache_dir, qa_dir / "preprocess_qa.png")
    return out_df, phashes_arr, thumbs_arr


def _save_qa_contact_sheet(df, cache_dir: Path, out_path: Path, n_samples: int = 16) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    sample_rows = []
    datasets = sorted(df["dataset"].unique())
    per_ds = max(1, n_samples // len(datasets))
    for ds in datasets:
        sub = df[df["dataset"] == ds]
        picks = rng.choice(len(sub), size=min(per_ds, len(sub)), replace=False)
        for p in picks:
            sample_rows.append(sub.iloc[int(p)])
    sample_rows = sample_rows[:n_samples]

    fig, axes = plt.subplots(len(sample_rows), 2, figsize=(6, 2.2 * len(sample_rows)))
    if len(sample_rows) == 1:
        axes = np.expand_dims(axes, 0)
    for r_i, row in enumerate(sample_rows):
        orig = _load_rgb_fast(row["orig_path"], min_target=512)
        orig_small = cv2.resize(orig, (256, 256), interpolation=cv2.INTER_AREA)
        with open(cache_dir / f"shard_{int(row['shard_id']):02d}.bin", "rb") as f:
            f.seek(int(row["byte_offset"]))
            buf = f.read(int(row["byte_len"]))
        proc = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        proc_small = cv2.resize(proc, (256, 256), interpolation=cv2.INTER_AREA)

        axes[r_i, 0].imshow(orig_small)
        axes[r_i, 0].set_title(f"{row['dataset']} raw ({row['image_uid']})", fontsize=7)
        axes[r_i, 0].axis("off")
        axes[r_i, 1].imshow(proc_small)
        axes[r_i, 1].set_title(f"FOV crop r={row['radius_frac']:.2f} g={row['grade']}", fontsize=7)
        axes[r_i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def build_ddr_seg_masks(df, data_root: Path, cache_dir: Path, mask_size: int = 256) -> Path:
    """Create union lesion masks (EX, HE, MA, SE) for DDR segmentation test set aligned with FOV crop."""
    seg_dir = data_root / "raw" / "DDR" / "DDR-dataset" / "lesion_segmentation" / "test"
    img_dir = seg_dir / "image"
    lbl_dir = seg_dir / "label"
    lesion_types = ["EX", "HE", "MA", "SE"]

    ddr_rows = df[df["dataset"] == "DDR"].set_index("image_uid")
    uids = []
    masks = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(".jpg"):
            continue
        stem = fn.rsplit(".", 1)[0]
        uid = f"ddr_{stem}"
        if uid not in ddr_rows.index:
            continue
        orig_path = str(img_dir / fn)
        rgb = _load_rgb_fast(orig_path, min_target=512)
        h_full, w_full = rgb.shape[:2]
        rgb = apply_dataset_fixes(rgb, "DDR")
        # Recompute exact bbox using same logic
        max_side = max(h_full, w_full)
        scale = 512.0 / max_side if max_side > 512 else 1.0
        small = cv2.resize(rgb, (max(1, int(round(w_full * scale))), max(1, int(round(h_full * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        m = (small.max(axis=2) > 10).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            continue
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        xs, ys, ws, hs, _ = stats[k]
        x0 = max(0, int(np.floor(xs / scale)))
        y0 = max(0, int(np.floor(ys / scale)))
        x1 = min(w_full, int(np.ceil((xs + ws) / scale)))
        y1 = min(h_full, int(np.ceil((ys + hs) / scale)))
        w0, h0 = x1 - x0, y1 - y0

        union_full = np.zeros((h_full, w_full), dtype=np.uint8)
        for lt in lesion_types:
            mp = lbl_dir / lt / f"{stem}.tif"
            if mp.is_file():
                lm = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if lm is not None:
                    if lm.shape[:2] != (h_full, w_full):
                        lm = cv2.resize(lm, (w_full, h_full), interpolation=cv2.INTER_NEAREST)
                    union_full |= (lm > 0).astype(np.uint8)

        crop_m = union_full[y0:y1, x0:x1]
        s = max(h0, w0)
        canvas = np.zeros((s, s), dtype=np.uint8)
        oy, ox = (s - h0) // 2, (s - w0) // 2
        canvas[oy : oy + h0, ox : ox + w0] = crop_m
        m256 = cv2.resize(canvas, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)
        if m256.sum() > 0:
            uids.append(uid)
            masks.append(m256.astype(np.uint8))

    out_path = cache_dir / "ddr_seg_masks.npz"
    np.savez_compressed(out_path, image_uids=np.array(uids), masks=np.stack(masks, axis=0))
    print(f"Saved {len(uids)} DDR lesion segmentation masks to {out_path}")
    return out_path
