"""Pooling and multi-task heads (Part G.1 & G.2)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM(nn.Module):
    """Generalized Mean Pooling shifted safely above per-channel spatial minimum."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for numerical stability in fp16/bf16 AMP
        xf = x.float()
        p = self.p.float().clamp(1.0, 6.0)
        x_min = xf.amin(dim=(-2, -1), keepdim=True)
        shifted = (xf - x_min).clamp_min(self.eps)
        pooled = shifted.pow(p).mean(dim=(-2, -1)).pow(1.0 / p) + x_min.squeeze(-1).squeeze(-1)
        return pooled.to(dtype=x.dtype)


class ViTCLSPatchPool(nn.Module):
    """Concatenate [CLS, mean(patch tokens)] -> LayerNorm (Part G.1)."""

    def __init__(self, embed_dim: int, num_prefix_tokens: int = 1) -> None:
        super().__init__()
        self.num_prefix_tokens = max(1, int(num_prefix_tokens))
        self.norm = nn.LayerNorm(embed_dim * 2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        cls_tok = tokens[:, 0]
        patch_toks = tokens[:, self.num_prefix_tokens :]
        pooled = torch.cat([cls_tok, patch_toks.mean(dim=1)], dim=-1)
        return self.norm(pooled)


class DRMultiHead(nn.Module):
    """Regression + CORN ordinal heads on pooled feature f (Part G.2)."""

    def __init__(self, in_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.reg = nn.Linear(in_dim, 1)
        self.ord = nn.Linear(in_dim, 4)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.drop(feat)
        s_hat = self.reg(h).squeeze(-1)
        ord_logits = self.ord(h)
        return s_hat, ord_logits
