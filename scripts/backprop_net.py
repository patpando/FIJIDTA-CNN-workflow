"""A CNN small enough to draw every number of: one 12 x 12 patch, 2 filters (3 x 3), ReLU, 2 x 2 max pooling,
50 weights and one score. Used by ``backprop_gifs.py``. Everything is MADE UP, no microscopy data.

``backward`` is written out by hand, one line per layer, because those lines are what the GIF explains. It gives
the *nudge* of every number, i.e. minus the gradient of the loss: the direction that makes the mistake smaller.
"""

from __future__ import annotations

import numpy as np

P, F, K = 12, 2, 3  # patch size, filters, filter size
M = P - K + 1  # size of a filter's map
Q = M // 2  # after pooling
UM_PER_PX = 0.5  # made-up pixel size: the EB is then about 1.5 µm across


def patches(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``n`` made-up patches, half with an EB (1), half without (0: the edge of a macronucleus, or empty)."""
    yy, xx = np.mgrid[:P, :P].astype(float)
    x, y = np.zeros((n, P, P)), np.arange(n) % 2
    for i in range(n):
        img = 0.1 + 0.04 * rng.standard_normal((P, P))
        if y[i]:
            cx, cy = rng.uniform(3.5, 7.5, 2)
            img += rng.uniform(0.65, 0.9) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.0 ** 2))
        elif rng.random() < 0.75:
            a, d = rng.uniform(0, 2 * np.pi), rng.uniform(5.5, 8.5)
            r = np.hypot(xx - 5.5 - d * np.cos(a), yy - 5.5 - d * np.sin(a))
            img += rng.uniform(0.55, 0.85) / (1 + np.exp((r - 5) / 0.6))
        x[i] = np.clip(img, 0, 1)
    return x, y


def start(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"f": rng.normal(0, 0.35, (F, K, K)), "fb": np.zeros(F), "w": rng.normal(0, 0.25, (F, Q, Q)), "b": np.zeros(1)}


def forward(net, x) -> dict[str, np.ndarray]:
    win = np.lib.stride_tricks.sliding_window_view(x, (K, K))  # every 3 x 3 window of the patch
    conv = np.einsum("yxij,fij->fyx", win, net["f"]) + net["fb"][:, None, None]
    relu = np.maximum(conv, 0)
    blocks = relu.reshape(F, Q, 2, Q, 2).transpose(0, 1, 3, 2, 4).reshape(F, Q, Q, 4)
    pool = blocks.max(-1)
    z = float((pool * net["w"]).sum() + net["b"][0])
    return {"x": x, "win": win, "conv": conv, "relu": relu, "blocks": blocks, "pool": pool, "z": z, "p": 1 / (1 + np.exp(-z))}


def loss(p: float, truth: int) -> float:
    return float(-np.log(p if truth else 1 - p))


def backward(net, s, truth: int) -> dict[str, np.ndarray]:
    score = truth - s["p"]  # 1. the score: truth minus guess
    w = score * s["pool"]  # 2. each of the 50 weights: score nudge x what came in
    pool = score * net["w"]  # 3. each pooled pixel: score nudge x its weight
    win = np.zeros_like(s["blocks"])  # 4. pooling: only the brightest pixel of each 2 x 2 block was used
    np.put_along_axis(win, s["blocks"].argmax(-1)[..., None], pool[..., None], -1)
    unpool = win.reshape(F, Q, Q, 2, 2).transpose(0, 1, 3, 2, 4).reshape(F, M, M)
    conv = unpool * (s["conv"] > 0)  # 5. ReLU: a pixel that was cut to 0 passes nothing back
    f = np.einsum("fyx,yxij->fij", conv, s["win"])  # 6. each filter weight: sum over every window position
    return {"score": score, "w": w, "b": np.array([score]), "pool": pool, "conv": conv, "f": f, "fb": conv.sum((1, 2))}


def step(net, nudges: list[dict], rate: float) -> dict[str, np.ndarray]:
    return {k: v + rate * np.mean([n[k] for n in nudges], 0) for k, v in net.items()}


def check(net, x, truth) -> float:
    """Largest difference between ``backward`` and just trying: change one weight a little, look at the loss."""
    g, eps, worst = backward(net, forward(net, x), truth), 1e-5, 0.0
    for k, v in net.items():
        for i in np.ndindex(v.shape):
            up, dn = ({**net, k: v.copy()} for _ in range(2))
            up[k][i] += eps
            dn[k][i] -= eps
            slope = (loss(forward(up, x)["p"], truth) - loss(forward(dn, x)["p"], truth)) / (2 * eps)
            worst = max(worst, abs(-slope - g[k][i]))
    return worst
