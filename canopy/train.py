import numpy as np
import torch
import torch.nn.functional as F
from .model import UNet
from .adapt import augment


def dice_bce(logits, y):
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice


def train(X, Y, epochs=12, bs=16, aug=False, seed=0, lr=2e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = UNet(); opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(X)
    for ep in range(epochs):
        m.train(); perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb = X[idx]
            if aug:
                xb = augment(xb, rng)
            loss = dice_bce(m(torch.from_numpy(xb)), torch.from_numpy(Y[idx]))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def predict(m, X, bs=64):
    return np.concatenate([torch.sigmoid(m(torch.from_numpy(X[i:i + bs]))).numpy() for i in range(0, len(X), bs)])


def iou(P, Y, thr=0.5):
    p = P > thr; y = Y > 0.5
    return float((p & y).sum() / max((p | y).sum(), 1))


def calib_ece(P, Y, bins=10):
    p = P.ravel(); y = Y.ravel(); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (p >= a) & (p < b) if b < 1 else (p >= a)
        if s.any():
            e += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(e)
