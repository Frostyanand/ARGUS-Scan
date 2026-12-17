"""CORN ordinal regression loss and probability utilities (Shi et al. 2021, Part G.2 & H.1)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def corn_loss(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """Compute sample-weighted CORN conditional binary cross-entropy loss.

    Args:
        z: Logits of shape [B, 4] corresponding to tasks k in {0, 1, 2, 3}.
        y: Ground-truth ICDR grades in {0, 1, 2, 3, 4} of shape [B].
        w: Optional sample weights of shape [B].
    """
    if w is None:
        w = torch.ones(z.shape[0], dtype=z.dtype, device=z.device)
    num = z.new_zeros(())
    den = z.new_zeros(())
    for k in range(4):
        sel = y >= k
        if sel.any():
            t = (y[sel] > k).to(dtype=z.dtype)
            bce = F.binary_cross_entropy_with_logits(z[sel, k], t, reduction="none")
            wk = w[sel].to(dtype=z.dtype)
            num = num + (wk * bce).sum()
            den = den + wk.sum()
    return num / den.clamp_min(1e-6)


def corn_cum_probs(z: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return rank-consistent cumulative probabilities P(y > k) for k=0..3, shape [B, 4]."""
    p_cond = torch.sigmoid(z / float(temperature))
    return torch.cumprod(p_cond, dim=-1)


def corn_class_probs(cum_probs: torch.Tensor) -> torch.Tensor:
    """Convert cumulative P(y > 0..3) of shape [B, 4] into 5-class probs [B, 5]."""
    p0 = 1.0 - cum_probs[:, 0]
    p1 = cum_probs[:, 0] - cum_probs[:, 1]
    p2 = cum_probs[:, 1] - cum_probs[:, 2]
    p3 = cum_probs[:, 2] - cum_probs[:, 3]
    p4 = cum_probs[:, 3]
    probs = torch.stack([p0, p1, p2, p3, p4], dim=-1).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def corn_expected_grade(cum_probs: torch.Tensor) -> torch.Tensor:
    """Expected ordinal grade E[y] = sum_{k=0..3} P(y > k) in [0, 4]."""
    return cum_probs.sum(dim=-1)
