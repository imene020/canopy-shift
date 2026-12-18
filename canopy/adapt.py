"""Ways to make a canopy model trained on one acquisition work on another.

- photometric augmentation during training (random gain/offset/blur/noise/hue)
- histogram matching of target tiles to the source distribution (no training)
- AdaBN: re-estimate BatchNorm statistics on unlabelled target tiles (no labels)
- few-shot fine-tuning on k labelled target tiles
"""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.exposure import match_histograms


def augment(xb, rng):
    """Random radiometric + blur + noise perturbation of a batch (N,3,H,W) numpy."""
    out = xb.copy()
    for i in range(len(out)):
        g = rng.uniform(0.75, 1.25, 3)[:, None, None]
        out[i] = out[i] * g + rng.uniform(-0.08, 0.08)
        if rng.random() < 0.5:
            out[i] = ndi.gaussian_filter(out[i], (0, rng.uniform(0.3, 1.3), rng.uniform(0.3, 1.3)))
        out[i] += rng.normal(0, rng.uniform(0.0, 0.04), out[i].shape)
    return np.clip(out, 0, 1).astype(np.float32)


def hist_match(X, ref):
    """Match each target tile's per-channel histogram to a pooled source reference image."""
    r = ref.transpose(0, 2, 3, 1).reshape(-1, 1, 3)
    out = np.empty_like(X)
    for i in range(len(X)):
        m = match_histograms(X[i].transpose(1, 2, 0).reshape(-1, 1, 3), r, channel_axis=-1)
        out[i] = m.reshape(X.shape[2], X.shape[3], 3).transpose(2, 0, 1)
    return out


@torch.no_grad()
def adabn(model, X, bs=32):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.reset_running_stats(); mod.momentum = None   # cumulative average
    m.train()
    for i in range(0, len(X), bs):
        m(torch.from_numpy(X[i:i + bs]))
    m.eval()
    return m


def finetune(model, X, Y, steps=150, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    m = copy.deepcopy(model); m.train()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    x, y = torch.from_numpy(X), torch.from_numpy(Y)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m
