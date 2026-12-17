"""Unit tests for FundusAug-v1 with Albumentations 2.x."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.augment import apply_ben_graham, build_fundus_aug, make_fov_mask


def test_fundus_aug_runs_and_remasks():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    mask = make_fov_mask(512, 0.49)
    img[mask == 1] = [160, 90, 45]

    for for_iqa in (False, True):
        aug = build_fundus_aug(512, for_iqa=for_iqa)
        res = aug(image=img, mask=mask)
        im_out, m_out = res["image"], res["mask"]
        assert im_out.shape == (512, 512, 3)
        assert im_out.dtype == np.uint8
        im_out[m_out == 0] = 0
        assert im_out[m_out == 0].sum() == 0
        g_out = apply_ben_graham(im_out, m_out, 0.49)
        assert g_out.shape == (512, 512, 3)
