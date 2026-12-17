"""Cross-dataset perceptual deduplication (Part C.5): 5-band MIH + dHash256 + DINOv2-B confirmation."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image


POPCOUNT_U16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def _strided_5bands(hashes: np.ndarray) -> np.ndarray:
    """Extract 5 disjoint strided bands (13,13,13,13,12 bits = 64 bits) -> [5, len(hashes)] uint16."""
    h = np.asarray(hashes, dtype=np.uint64)
    bands = np.zeros((5, len(h)), dtype=np.uint16)
    for b in range(5):
        acc = np.zeros(len(h), dtype=np.uint16)
        nb = 13 if b < 4 else 12
        for j in range(nb):
            bit = b + 5 * j
            acc |= (((h >> np.uint64(bit)) & np.uint64(1)).astype(np.uint16) << np.uint16(j))
        bands[b] = acc
    return bands


def _popcount_u64(x: np.ndarray) -> np.ndarray:
    return (
        POPCOUNT_U16[x & np.uint64(0xFFFF)]
        + POPCOUNT_U16[(x >> np.uint64(16)) & np.uint64(0xFFFF)]
        + POPCOUNT_U16[(x >> np.uint64(32)) & np.uint64(0xFFFF)]
        + POPCOUNT_U16[(x >> np.uint64(48)) & np.uint64(0xFFFF)]
    )


def _highpass_thumbs(thumbs: np.ndarray) -> np.ndarray:
    """Compute zero-border high-pass vessel/disc 32x32 thumbnails to avoid global disc glow false positives."""
    hp = np.zeros((len(thumbs), 32, 32), dtype=np.float32)
    for i in range(len(thumbs)):
        t = thumbs[i].astype(np.float32)
        b = cv2.GaussianBlur(t, (5, 5), 1.5)
        d = t - b
        d[:4, :] = 0.0
        d[-4:, :] = 0.0
        d[:, :4] = 0.0
        d[:, -4:] = 0.0
        nrm = float(np.linalg.norm(d))
        if nrm > 1e-6:
            hp[i] = d / nrm
    return hp


def _dihedral_thumbs(thumbs: np.ndarray) -> np.ndarray:
    """Generate all 8 dihedral normalized 1024-d views of [K, 32, 32] thumbs -> [K, 8, 1024]."""
    k = thumbs.shape[0]
    views = []
    for base in (thumbs, thumbs[:, :, ::-1], thumbs[:, ::-1, :], thumbs[:, ::-1, ::-1]):
        views.append(base.reshape(k, 1024))
        views.append(np.rot90(base, k=1, axes=(1, 2)).reshape(k, 1024))
    return np.stack(views, axis=1).astype(np.float32)


def _apply_view(img: np.ndarray, view_idx: int) -> np.ndarray:
    flip_idx = view_idx // 2
    rot90 = view_idx % 2
    out = img
    if flip_idx == 1:
        out = np.fliplr(out)
    elif flip_idx == 2:
        out = np.flipud(out)
    elif flip_idx == 3:
        out = np.flipud(np.fliplr(out))
    if rot90:
        out = np.rot90(out, 1)
    return np.ascontiguousarray(out)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _read_shard_rgb(row, cache_dir: Path) -> np.ndarray:
    with open(Path(cache_dir) / f"shard_{int(row['shard_id']):02d}.bin", "rb") as f:
        f.seek(int(row["byte_offset"]))
        buf = f.read(int(row["byte_len"]))
    bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def find_duplicate_groups(
    df: pd.DataFrame,
    phashes: np.ndarray,
    thumbs: np.ndarray,
    qa_dir: Path,
    cache_dir: Path,
    max_hamming: int = 4,
    min_hp_cos: float = 0.94,
    max_dhash256: int = 20,
    min_dinov2_cos: float = 0.955,
) -> pd.DataFrame:
    """Find confirmed duplicate groups across all datasets & 8 dihedral orientations."""
    assert max_hamming <= 4, "5-band exact MIH guarantees zero false negatives for max_hamming <= 4"
    n = len(df)
    uf = UnionFind(n)

    # 1) Exact pixel sha256 matches
    sha_groups: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(df["sha256"].astype(str)):
        sha_groups[s].append(idx)
    confirmed_set: set[tuple[int, int]] = set()
    confirmed: list[tuple[int, int, float]] = []
    rejected: list[tuple[int, int, float]] = []

    n_sha_pairs = 0
    for idxs in sha_groups.values():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                uf.union(base, other)
                pair = (min(base, other), max(base, other))
                if pair not in confirmed_set:
                    confirmed_set.add(pair)
                    confirmed.append((pair[0], pair[1], 1.0))
                n_sha_pairs += 1
    print(f"Dedup: {n_sha_pairs} exact sha256 duplicate links", flush=True)

    # 2) Precompute high-pass vessel/disc thumbnails and run 5-band MIH
    hp_thumbs = _highpass_thumbs(thumbs)
    hp_canon = hp_thumbs.reshape(n, 1024)
    canon_h = phashes[:, 0]
    canon_bands = _strided_5bands(canon_h)

    csr_offsets = []
    csr_items = []
    for b in range(5):
        keys = canon_bands[b]
        order = np.argsort(keys, kind="mergesort")
        counts = np.bincount(keys[order], minlength=8192)
        offs = np.zeros(8193, dtype=np.int32)
        np.cumsum(counts, out=offs[1:])
        csr_offsets.append(offs)
        csr_items.append(order.astype(np.int32))

    # Map unordered pair (min, max) -> best (src, tgt, view_idx, hp_sim)
    cand_best: dict[tuple[int, int], tuple[int, int, int, float]] = {}
    batch_size = 256
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        m_cur = end - start
        q_idx = np.arange(start, end, dtype=np.int32)
        q_h = phashes[start:end].reshape(-1)
        q_src = np.repeat(q_idx, 8)
        q_view = np.tile(np.arange(8, dtype=np.int32), m_cur)
        q_bands = _strided_5bands(q_h)
        batch_views = _dihedral_thumbs(hp_thumbs[start:end])

        for b in range(5):
            keys = q_bands[b]
            st = csr_offsets[b][keys]
            en = csr_offsets[b][keys + 1]
            cn = en - st
            val = (cn > 0) & (cn <= 2500)
            if not val.any():
                continue

            vs, vc = st[val], cn[val]
            tot = int(vc.sum())
            if tot == 0:
                continue
            cum = np.cumsum(vc)
            tgt = csr_items[b][np.repeat(vs, vc) + (np.arange(tot, dtype=np.int32) - np.repeat(cum - vc, vc))]
            src = np.repeat(q_src[val], vc)
            vw = np.repeat(q_view[val], vc)
            qh = np.repeat(q_h[val], vc)

            diff_mask = src != tgt
            if not diff_mask.any():
                continue
            src, tgt, vw, qh = src[diff_mask], tgt[diff_mask], vw[diff_mask], qh[diff_mask]

            ham = _popcount_u64(qh ^ canon_h[tgt])
            hit = ham <= max_hamming
            if not hit.any():
                continue

            sh, th, vh = src[hit], tgt[hit], vw[hit]
            sims = np.einsum("nd,nd->n", batch_views[sh - start, vh], hp_canon[th])
            pass_m = sims >= min_hp_cos
            if pass_m.any():
                for s_i, t_i, v_i, sim in zip(sh[pass_m].tolist(), th[pass_m].tolist(), vh[pass_m].tolist(), sims[pass_m].tolist()):
                    pair = (s_i, t_i) if s_i < t_i else (t_i, s_i)
                    if pair in confirmed_set:
                        continue
                    prev = cand_best.get(pair)
                    if prev is None or sim > prev[3]:
                        cand_best[pair] = (s_i, t_i, v_i, float(sim))

    print(f"Dedup stage-1 candidates (pHash <= {max_hamming}, hp_cos >= {min_hp_cos}): {len(cand_best)}", flush=True)

    # 3) Stage-2 verification: dHash256 <= 20 across matched view -> DINOv2-B CLS cos >= 0.955
    if cand_best:
        dhash_cands = []
        # Pre-compute dhash256 on unique (idx, view) keys needed
        needed_views = set()
        for s_i, t_i, v_i, _ in cand_best.values():
            needed_views.add((s_i, v_i))
            needed_views.add((t_i, 0))

        # Group by image index to decode each shard JPEG only once
        views_by_idx: dict[int, set[int]] = defaultdict(set)
        for idx, v_i in needed_views:
            views_by_idx[idx].add(v_i)

        dhash_cache: dict[tuple[int, int], imagehash.ImageHash] = {}
        for idx, v_set in views_by_idx.items():
            rgb = _read_shard_rgb(df.iloc[idx], cache_dir)
            g256 = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA)
            for v_i in v_set:
                gv = _apply_view(g256, v_i) if v_i != 0 else g256
                dhash_cache[(idx, v_i)] = imagehash.dhash(Image.fromarray(gv), hash_size=16)

        for pair, (s_i, t_i, v_i, hp_sim) in cand_best.items():
            dd = dhash_cache[(s_i, v_i)] - dhash_cache[(t_i, 0)]
            if dd <= max_dhash256:
                dhash_cands.append((pair, s_i, t_i, v_i, int(dd)))
            elif len(rejected) < 40:
                rejected.append((pair[0], pair[1], hp_sim))

        print(f"Dedup stage-2 candidates (dHash256 <= {max_dhash256}): {len(dhash_cands)}", flush=True)

        if dhash_cands:
            torch.set_num_threads(min(24, torch.get_num_threads() * 2 or 16))
            m_dino = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
            cfg = timm.data.resolve_model_data_config(m_dino)
            mean = np.array(cfg["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
            std = np.array(cfg["std"], dtype=np.float32).reshape(1, 3, 1, 1)

            # Collect unique (idx, view) pairs to embed with DINOv2-B
            dino_needed = sorted({(s_i, v_i) for _, s_i, _, v_i, _ in dhash_cands} | {(t_i, 0) for _, _, t_i, _, _ in dhash_cands})
            by_idx_dino: dict[int, list[int]] = defaultdict(list)
            for idx, v_i in dino_needed:
                by_idx_dino[idx].append(v_i)

            img_list = []
            key_list = []
            for idx, v_list in by_idx_dino.items():
                rgb = _read_shard_rgb(df.iloc[idx], cache_dir)
                r224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                for v_i in v_list:
                    rv = _apply_view(r224, v_i) if v_i != 0 else r224
                    img_list.append(rv.transpose(2, 0, 1).astype(np.float32) / 255.0)
                    key_list.append((idx, v_i))

            emb_map: dict[tuple[int, int], np.ndarray] = {}
            with torch.no_grad():
                for bs_i in range(0, len(img_list), 64):
                    arr = (np.stack(img_list[bs_i : bs_i + 64]) - mean) / std
                    e = m_dino(torch.from_numpy(arr)).numpy()
                    e /= np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-8, None)
                    for k_i, emb in zip(key_list[bs_i : bs_i + 64], e):
                        emb_map[k_i] = emb

            for pair, s_i, t_i, v_i, dd in dhash_cands:
                cos_sim = float(np.dot(emb_map[(s_i, v_i)], emb_map[(t_i, 0)]))
                if cos_sim >= min_dinov2_cos:
                    uf.union(pair[0], pair[1])
                    confirmed_set.add(pair)
                    confirmed.append((pair[0], pair[1], cos_sim))
                elif len(rejected) < 40:
                    rejected.append((pair[0], pair[1], cos_sim))

    print(f"Dedup FINAL confirmed pairs (DINOv2-B cos >= {min_dinov2_cos}): {len(confirmed)}", flush=True)

    roots = [uf.find(i) for i in range(n)]
    root_to_gid: dict[int, str] = {}
    gids = []
    for r in roots:
        if r not in root_to_gid:
            root_to_gid[r] = f"g{len(root_to_gid):06d}"
        gids.append(root_to_gid[r])

    out_df = df.copy()
    out_df["dup_group_id"] = gids

    grp_sizes = out_df.groupby("dup_group_id").size()
    multi_gids = set(grp_sizes[grp_sizes > 1].index)
    multi_df = out_df[out_df["dup_group_id"].isin(multi_gids)]
    print("=== Duplicate Summary by Dataset ===", flush=True)
    for ds, sub in multi_df.groupby("dataset"):
        n_groups = sub["dup_group_id"].nunique()
        print(f"  {ds:10s}: {len(sub)} rows in {n_groups} duplicate groups (max size={sub['dup_group_id'].value_counts().max()})", flush=True)

    _save_dedup_spotcheck(out_df, confirmed, rejected, cache_dir, qa_dir)
    return out_df


def _save_dedup_spotcheck(
    df: pd.DataFrame,
    confirmed: list[tuple[int, int, float]],
    rejected: list[tuple[int, int, float]],
    cache_dir: Path,
    qa_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qa_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    for label, pairs, fname in (
        ("Confirmed Duplicates", confirmed, "dedup_confirmed.png"),
        ("Rejected Candidates", rejected, "dedup_rejected.png"),
    ):
        if not pairs:
            continue
        k = min(24, len(pairs))
        picks = rng.choice(len(pairs), size=k, replace=False)
        fig, axes = plt.subplots(k, 2, figsize=(5.5, 2.0 * k))
        if k == 1:
            axes = np.expand_dims(axes, 0)
        for row_i, p_idx in enumerate(picks):
            ia, ib, sim = pairs[int(p_idx)]
            ra, rb = df.iloc[ia], df.iloc[ib]
            ima = cv2.resize(_read_shard_rgb(ra, cache_dir), (192, 192), interpolation=cv2.INTER_AREA)
            imb = cv2.resize(_read_shard_rgb(rb, cache_dir), (192, 192), interpolation=cv2.INTER_AREA)
            axes[row_i, 0].imshow(ima)
            axes[row_i, 0].set_title(f"{ra['dataset']} g={ra['grade']}", fontsize=7)
            axes[row_i, 0].axis("off")
            axes[row_i, 1].imshow(imb)
            axes[row_i, 1].set_title(f"{rb['dataset']} g={rb['grade']} cos={sim:.3f}", fontsize=7)
            axes[row_i, 1].axis("off")
        plt.suptitle(f"{label} (showing {k}/{len(pairs)})", fontsize=10)
        plt.tight_layout()
        plt.savefig(qa_dir / fname, dpi=110)
        plt.close(fig)
