"""Unit tests for CORN loss and ordinal probability properties."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.models.corn import corn_class_probs, corn_cum_probs, corn_expected_grade, corn_loss


def test_corn_monotonic_and_range():
    torch.manual_seed(0)
    z = torch.randn(32, 4) * 2.0
    cum = corn_cum_probs(z, temperature=1.0)
    # P(y > k) must be non-increasing in k
    assert (cum[:, :-1] >= cum[:, 1:] - 1e-6).all()
    ey = corn_expected_grade(cum)
    assert (ey >= 0.0).all() and (ey <= 4.0).all()
    probs = corn_class_probs(cum)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(32), atol=1e-5)
    assert (probs >= 0.0).all()


def test_corn_loss_decreases_on_toy():
    torch.manual_seed(0)
    y = torch.tensor([0, 1, 2, 3, 4, 0, 2, 4], dtype=torch.float32)
    z = torch.nn.Parameter(torch.zeros(8, 4))
    opt = torch.optim.SGD([z], lr=2.0)
    loss0 = float(corn_loss(z, y).item())
    for _ in range(100):
        opt.zero_grad()
        l = corn_loss(z, y)
        l.backward()
        opt.step()
    loss1 = float(corn_loss(z, y).item())
    assert loss1 < loss0 * 0.5
