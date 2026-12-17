"""Unit tests for FOV cropping on truncated synthetic discs and background zeroing."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.augment import apply_ben_graham, make_fov_mask
from dr.data.preprocess import fov_crop_square


def test_fov_crop_truncated_disc():
    # Synthetic 1000x1200 image with disc truncated at top and bottom
    img = np.zeros((1000, 1200, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:1000, :1200]
    disc = ((xx - 600) ** 2 + (yy - 500) ** 2) <= (550 ** 2)
    img[disc] = [180, 90, 40]
    # Add corner noise below thr=10
    img[:20, :20] = 5

    out, r_frac, area_frac = fov_crop_square(img, thr=10, out=512)
    assert out.shape == (512, 512, 3)
    assert 0.40 <= r_frac <= 0.55
    assert area_frac >= 0.30
    assert out[0, 0].sum() == 0


def test_mask_and_graham_background():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    m = make_fov_mask(512, 0.48)
    img[m == 1] = [150, 80, 40]
    g = apply_ben_graham(img, m, 0.48)
    assert np.all(g[0, 0] == 128)
    assert np.all(g[511, 511] == 128)
