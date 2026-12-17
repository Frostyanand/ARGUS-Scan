"""Backbone builders for IQA, M1 (DINOv3/DINOv2), M2 (ConvNeXt-B), and M3 (EfficientNetV2-M)."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from .corn import corn_cum_probs, corn_expected_grade
from .heads import DRMultiHead, GeM, ViTCLSPatchPool

MEMBER_SPECS = {
    "m1_dinov3": {
        "model_name": "vit_large_patch16_dinov3.lvd1689m",
        "fallback_name": "vit_large_patch14_reg4_dinov2.lvd142m",
        "family": "vit",
        "img_size": 384,
        "fallback_img_size": 392,
        "drop_path": 0.2,
        "head_dropout": 0.2,
        "graham": False,
        "random_erasing": True,
        "ema_decay": 0.9995,
    },
    "m2_convnext": {
        "model_name": "convnext_base.fb_in22k_ft_in1k_384",
        "family": "cnn",
        "img_size": 512,
        "drop_path": 0.2,
        "head_dropout": 0.3,
        "graham": False,
        "random_erasing": False,
        "ema_decay": 0.999,
    },
    "m3_effnet": {
        "model_name": "tf_efficientnetv2_m.in21k_ft_in1k",
        "family": "cnn",
        "img_size": 512,
        "drop_path": 0.2,
        "head_dropout": 0.3,
        "graham": True,
        "random_erasing": False,
        "ema_decay": 0.999,
    },
}


class DRGraderModel(nn.Module):
    """Unified wrapper around M1/M2/M3 backbones with shared reg + CORN heads."""

    def __init__(
        self,
        member_key: str,
        pretrained: bool = True,
        grad_checkpointing: bool = False,
        override_model_name: str | None = None,
    ) -> None:
        super().__init__()
        spec = MEMBER_SPECS[member_key]
        self.member_key = member_key
        self.family = spec["family"]
        model_name = override_model_name or spec["model_name"]

        create_kwargs = {
            "pretrained": pretrained,
            "num_classes": 0,
            "drop_path_rate": spec["drop_path"],
        }
        if self.family == "vit":
            create_kwargs["img_size"] = spec["img_size"] if override_model_name is None else spec.get("fallback_img_size", 392)
        self.backbone = timm.create_model(model_name, **create_kwargs)
        if self.family == "cnn" and hasattr(self.backbone, "head"):
            self.backbone.head = nn.Identity()
        self.model_name = model_name
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        data_cfg = timm.data.resolve_model_data_config(self.backbone)
        self.mean = tuple(float(x) for x in data_cfg["mean"])
        self.std = tuple(float(x) for x in data_cfg["std"])

        if self.family == "vit":
            prefix = getattr(self.backbone, "num_prefix_tokens", 1) or 1
            self.pool = ViTCLSPatchPool(self.backbone.num_features, num_prefix_tokens=prefix)
            feat_dim = self.backbone.num_features * 2
        else:
            self.pool = GeM(p=3.0)
            feat_dim = self.backbone.num_features

        self.feat_dim = feat_dim
        self.head = DRMultiHead(feat_dim, dropout=spec["head_dropout"])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        return self.pool(feats)

    def forward(self, x: torch.Tensor, return_feat: bool = False) -> dict[str, torch.Tensor]:
        f = self.extract_features(x)
        s_hat, ord_logits = self.head(f)
        cum_probs = corn_cum_probs(ord_logits.float(), temperature=1.0)
        e_y = corn_expected_grade(cum_probs)
        score = 0.5 * s_hat.float() + 0.5 * e_y
        out = {
            "s_hat": s_hat,
            "ord_logits": ord_logits,
            "cum_probs": cum_probs,
            "score": score,
        }
        if return_feat:
            out["feat"] = f
        return out


class IQAModel(nn.Module):
    """Gate 1 3-class image quality model (Good / Usable / Reject)."""

    def __init__(
        self,
        model_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=3,
            drop_rate=drop_rate,
            drop_path_rate=0.1,
        )
        data_cfg = timm.data.resolve_model_data_config(self.backbone)
        self.mean = tuple(float(x) for x in data_cfg["mean"])
        self.std = tuple(float(x) for x in data_cfg["std"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
