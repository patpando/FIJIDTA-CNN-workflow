"""The Learn GIFs on backpropagation: their hand-written backward pass is what PyTorch does when CNN1 trains."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import backprop_net as bn  # noqa: E402

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("truth", [0, 1])
def test_nudges_are_what_pytorch_calculates(truth):
    """Same layers in PyTorch, with CNN1's two scores and cross-entropy loss (one score fixed at 0)."""
    F = torch.nn.functional
    net, x = bn.start(5166), bn.patches(4, np.random.default_rng(1))[0][1]
    t = {k: torch.tensor(v, requires_grad=True) for k, v in net.items()}
    maps = F.max_pool2d(F.relu(F.conv2d(torch.tensor(x)[None, None], t["f"][:, None], t["fb"])), 2)
    score = (maps[0] * t["w"]).sum() + t["b"]
    two = torch.cat([torch.zeros(1, dtype=score.dtype), score])[None]
    loss = F.cross_entropy(two, torch.tensor([truth]))
    loss.backward()
    s = bn.forward(net, x)
    assert s["p"] == pytest.approx(float(torch.softmax(two.detach(), 1)[0, 1]))
    assert bn.loss(s["p"], truth) == pytest.approx(float(loss.detach()))
    nudges = bn.backward(net, s, truth)
    for k in net:
        np.testing.assert_allclose(nudges[k], -t[k].grad.numpy(), atol=1e-12)
    assert bn.check(net, x, truth) < 1e-8


def test_numbers_quoted_in_the_gif():
    from ebmn.detect_cnn import SimplePatchClassifier

    assert sum(p.numel() for p in SimplePatchClassifier(50).parameters()) == 318818
    assert sum(v.size for v in bn.start(0).values()) == 71
