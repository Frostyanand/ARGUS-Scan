"""PyTorch Dataset reading from 512px binary shards and Sampler (Part H.2)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from .augment import apply_ben_graham, build_fundus_aug, make_fov_mask


def apply_dihedral_view(img: np.ndarray, view_idx: int) -> np.ndarray:
    """Apply one of the 8 dihedral transforms (Part J.1): {id, hflip, vflip, hvflip} x {rot0, rot90}."""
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


class ShardImageDataset(Dataset):
    """Thread/worker-safe binary shard Dataset with FundusAug-v1, Graham, blur stress, and TTA support."""

    def __init__(
        self,
        df: pd.DataFrame,
        cache_dir: Path,
        img_size: int = 512,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        train: bool = False,
        for_iqa: bool = False,
        graham: bool = False,
        random_erasing: bool = False,
        blur_sigma: float = 0.0,
        tta_views: int = 1,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.img_size = int(img_size)
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
        self.train = bool(train)
        self.for_iqa = bool(for_iqa)
        self.graham = bool(graham)
        self.random_erasing = bool(random_erasing and train)
        self.blur_sigma = float(blur_sigma)
        self.tta_views = int(tta_views)

        self.shard_ids = self.df["shard_id"].to_numpy(dtype=np.int16)
        self.byte_offsets = self.df["byte_offset"].to_numpy(dtype=np.int64)
        self.byte_lens = self.df["byte_len"].to_numpy(dtype=np.int32)
        self.radius_fracs = self.df["radius_frac"].fillna(0.49).to_numpy(dtype=np.float32)

        if "grade" in self.df.columns:
            self.grades = self.df["grade"].fillna(-1).to_numpy(dtype=np.float32)
        else:
            self.grades = np.full(len(self.df), -1.0, dtype=np.float32)

        if "noise_weight" in self.df.columns:
            self.weights = self.df["noise_weight"].fillna(1.0).to_numpy(dtype=np.float32)
        else:
            self.weights = np.ones(len(self.df), dtype=np.float32)

        if "iqa_target" in self.df.columns:
            self.iqa_targets = np.stack(self.df["iqa_target"].to_list()).astype(np.float32)
        else:
            self.iqa_targets = None

        self.aug = build_fundus_aug(self.img_size, for_iqa=self.for_iqa) if self.train else None
        self._handles: dict[int, object] = {}

        if self.random_erasing:
            import torchvision.transforms.v2 as T2
            self._erasing = T2.RandomErasing(p=0.25, scale=(0.02, 0.25), ratio=(0.3, 3.3), value="random")
        else:
            self._erasing = None

    def _read_rgb(self, idx: int) -> np.ndarray:
        sid = int(self.shard_ids[idx])
        if sid not in self._handles:
            self._handles[sid] = open(self.cache_dir / f"shard_{sid:02d}.bin", "rb")
        f = self._handles[sid]
        f.seek(int(self.byte_offsets[idx]))
        buf = f.read(int(self.byte_lens[idx]))
        bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode shard={sid} idx={idx}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.img_size or rgb.shape[1] != self.img_size:
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return rgb

    def _to_tensor(self, rgb: np.ndarray, mask: np.ndarray, r_frac: float) -> torch.Tensor:
        if self.graham:
            proc = apply_ben_graham(rgb, mask, r_frac)
        else:
            proc = rgb.copy()
            proc[mask == 0] = 0
        arr = proc.transpose(2, 0, 1).astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        t = torch.from_numpy(arr)
        if self._erasing is not None:
            t = self._erasing(t)
        return t

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        rgb = self._read_rgb(idx)
        r_frac = float(self.radius_fracs[idx])
        mask = make_fov_mask(self.img_size, r_frac)

        if self.blur_sigma > 0:
            # Synthetic cataract stress test at 512px reference scale
            sigma_scaled = self.blur_sigma * (self.img_size / 512.0)
            rgb = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma_scaled, sigmaY=sigma_scaled)
            rgb[mask == 0] = 0

        if self.aug is not None:
            res = self.aug(image=rgb, mask=mask)
            rgb_aug, mask_aug = res["image"], res["mask"]
            x = self._to_tensor(rgb_aug, mask_aug, r_frac)
        elif self.tta_views > 1:
            views = []
            for v in range(self.tta_views):
                rv = apply_dihedral_view(rgb, v)
                mv = apply_dihedral_view(mask, v)
                views.append(self._to_tensor(rv, mv, r_frac))
            x = torch.stack(views, dim=0)  # [V, 3, H, W]
        else:
            x = self._to_tensor(rgb, mask, r_frac)

        if self.for_iqa:
            target = torch.tensor(self.iqa_targets[idx], dtype=torch.float32) if self.iqa_targets is not None else torch.zeros(3)
            return x, target, int(idx)

        y = torch.tensor(self.grades[idx], dtype=torch.float32)
        w = torch.tensor(self.weights[idx], dtype=torch.float32)
        return x, y, w, int(idx)


class QuotaBalancedDDPSampler(Sampler[int]):
    """Dataset-quota + decaying sqrt-inverse class balanced sampler supporting DDP (Part H.2)."""

    def __init__(
        self,
        df: pd.DataFrame,
        epoch_size: int = 40000,
        quotas: dict[str, float] | None = None,
        alpha: float = 0.5,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        self.epoch_size = int(epoch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = 0
        self.alpha = float(alpha)

        if quotas is None:
            quotas = {"EyePACS": 0.45, "DDR": 0.25, "APTOS": 0.15, "DeepDRiD": 0.15}
        self.quotas = quotas
        self.datasets = df["dataset"].to_numpy()
        self.grades = df["grade"].astype(int).to_numpy()
        self.n = len(df)
        self.per_rank = int(math.ceil(self.epoch_size / self.world_size))

    def set_epoch_and_alpha(self, epoch: int, alpha: float) -> None:
        self.epoch = int(epoch)
        self.alpha = float(alpha)

    def _compute_probs(self) -> np.ndarray:
        weights = np.zeros(self.n, dtype=np.float64)
        present_ds = [d for d in self.quotas if (self.datasets == d).any()]
        q_sum = sum(self.quotas[d] for d in present_ds)
        for d in present_ds:
            qd = self.quotas[d] / q_sum
            d_mask = self.datasets == d
            d_grades = self.grades[d_mask]
            counts = np.bincount(d_grades, minlength=5).astype(np.float64)
            # Class probability within dataset d proportional to n_{d,c}^{1 - alpha} total -> per sample n_{d,c}^{-alpha}
            inv = np.where(counts > 0, np.power(np.maximum(counts, 1.0), -self.alpha), 0.0)
            denom = float((counts * inv).sum())
            sample_w = qd * inv[d_grades] / max(denom, 1e-12)
            weights[d_mask] = sample_w
        weights /= weights.sum()
        return weights

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        probs = self._compute_probs()
        total = self.per_rank * self.world_size
        indices = rng.choice(self.n, size=total, replace=True, p=probs)
        shard = indices[self.rank : total : self.world_size]
        return iter(shard.tolist())

    def __len__(self) -> int:
        return self.per_rank
