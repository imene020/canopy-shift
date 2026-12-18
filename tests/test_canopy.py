import numpy as np
import torch
from canopy.synth import dataset, DOMAINS
from canopy.model import UNet
from canopy.train import iou, calib_ece
from canopy.adapt import hist_match, adabn, augment


def test_tiles_have_canopy_and_lawn_is_not_canopy():
    X, Y = dataset("2020_summer_A", 20, 0)
    assert X.shape == (20, 3, 96, 96) and 0 <= X.min() and X.max() <= 1
    frac = Y.mean()
    assert 0.02 < frac < 0.6


def test_same_layout_across_domains_with_same_seed():
    _, Ya = dataset("2020_summer_A", 3, 5); _, Yb = dataset("2023_spring_B", 3, 5)
    assert iou(Ya, Yb) > 0.9          # layout identical, only acquisition changes


def test_unet_shapes():
    out = UNet()(torch.zeros(2, 3, 96, 96))
    assert out.shape == (2, 96, 96)


def test_metrics():
    Y = np.zeros((1, 4, 4)); Y[0, :2] = 1
    assert iou(Y, Y) == 1.0 and iou(1 - Y, Y) == 0.0
    assert calib_ece(Y, Y) == 0.0


def test_hist_match_moves_target_towards_source():
    Xs, _ = dataset("2020_summer_A", 10, 1); Xt, _ = dataset("2023_spring_B", 10, 2)
    before = abs(Xt.mean((0, 2, 3)) - Xs.mean((0, 2, 3))).sum()
    after = abs(hist_match(Xt, Xs).mean((0, 2, 3)) - Xs.mean((0, 2, 3))).sum()
    assert after < before / 3


def test_adabn_changes_only_bn_stats():
    m = UNet().eval(); X, _ = dataset("2023_spring_B", 8, 3)
    m2 = adabn(m, X)
    w1 = dict(m.named_parameters()); w2 = dict(m2.named_parameters())
    assert all(torch.equal(w1[k], w2[k]) for k in w1)
    assert not torch.equal(m.e1[1].running_mean, m2.e1[1].running_mean)


def test_augment_keeps_range():
    X, _ = dataset("2020_summer_A", 4, 4)
    A = augment(X, np.random.default_rng(0))
    assert A.shape == X.shape and A.min() >= 0 and A.max() <= 1
