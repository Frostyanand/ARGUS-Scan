"""FundusAug-v1 (Part F) and Ben Graham transform (Part D.2) for Albumentations 2.x."""
from __future__ import annotations

import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np


class IlluminationField(A.ImageOnlyTransform):
    """Multiply image by 1 + a * G where G is a smooth Gaussian bump at random center (Part F)."""

    def __init__(self, sigma_frac: float = 0.5, alpha_range: tuple[float, float] = (-0.25, 0.25), p: float = 0.3):
        super().__init__(p=p)
        self.sigma_frac = float(sigma_frac)
        self.alpha_range = alpha_range

    def apply(self, img: np.ndarray, cx: float = 0.5, cy: float = 0.5, alpha: float = 0.0, **params) -> np.ndarray:
        h, w = img.shape[:2]
        sigma = self.sigma_frac * float(max(h, w))
        ys = np.arange(h, dtype=np.float32)[:, None] - cy * h
        xs = np.arange(w, dtype=np.float32)[None, :] - cx * w
        g = np.exp(-(xs * xs + ys * ys) / (2.0 * sigma * sigma))
        field = (1.0 + alpha * g)[..., None]
        out = img.astype(np.float32) * field
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def get_params(self) -> dict[str, float]:
        return {
            "cx": float(np.random.uniform(0.0, 1.0)),
            "cy": float(np.random.uniform(0.0, 1.0)),
            "alpha": float(np.random.uniform(self.alpha_range[0], self.alpha_range[1])),
        }

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("sigma_frac", "alpha_range")


def make_fov_mask(size: int, radius_frac: float) -> np.ndarray:
    """Create binary FOV mask [size, size] inside circular retina disc."""
    r = max(4.0, float(radius_frac) * float(size))
    c = (size - 1) / 2.0
    yy, xx = np.ogrid[:size, :size]
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (r * r)
    return mask.astype(np.uint8)


def apply_ben_graham(img_rgb: np.ndarray, fov_mask: np.ndarray, radius_frac: float) -> np.ndarray:
    """Apply Ben Graham local color normalization (Part D.2) after augmentation."""
    s = img_rgb.shape[0]
    r = max(8.0, float(radius_frac) * float(s))
    sigma = r / 30.0
    blur = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = cv2.addWeighted(img_rgb, 4.0, blur, -4.0, 128.0)

    # Set pixels outside 0.9 * r (using distance from non-FOV border) to 128 to suppress edge ring
    erode_px = max(2, int(round(0.10 * r)))
    k_sz = 2 * min(erode_px, max(2, s // 10)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    inner_mask = cv2.erode(fov_mask, kernel, iterations=1)
    if inner_mask.sum() < 0.05 * s * s:
        inner_mask = fov_mask
    out[inner_mask == 0] = 128
    return out


def build_fundus_aug(img_size: int, for_iqa: bool = False) -> A.Compose:
    """Build Albumentations 2.x pipeline matching FundusAug-v1 (Part F & Part E)."""
    transforms = [
        A.Affine(
            scale=(0.90, 1.10),
            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            rotate=(-180, 180),
            shear=(-8, 8),
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            fill=0,
            fill_mask=0,
            p=1.0,
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.10, hue=0.02, p=0.8),
        A.RandomGamma(gamma_limit=(70, 150), p=0.3),
        IlluminationField(sigma_frac=0.5, alpha_range=(-0.25, 0.25), p=0.3),
    ]
    if not for_iqa:
        transforms.extend(
            [
                A.GaussianBlur(blur_limit=0, sigma_limit=(0.1, 1.2), p=0.2),
                A.ImageCompression(quality_range=(40, 95), p=0.3),
                A.GaussNoise(std_range=(0.01, 0.03), p=0.1),
            ]
        )
    return A.Compose(transforms)
