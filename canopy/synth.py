"""Procedural very-high-resolution (VHR) aerial tiles with a pixel-exact canopy mask.

Urban scene: soil/grass background, roads, building roofs, lawns (green but NOT canopy) and tree
crowns (clusters of textured discs with cast shadows). A `Domain` changes what a new acquisition
date or sensor changes: illumination and colour balance, phenology (leaf colour), sun azimuth
(shadow direction), ground sampling distance (blur) and sensor noise.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi


@dataclass
class Domain:
    name: str
    gain: tuple = (1.0, 1.0, 1.0)      # per-channel radiometric gain (R, G, B)
    offset: float = 0.0
    leaf: tuple = (0.18, 0.36, 0.14)    # mean canopy colour
    lawn: tuple = (0.36, 0.52, 0.26)    # mean lawn colour
    sun: float = 135.0                  # sun azimuth (deg) -> shadow direction
    blur: float = 0.0                   # extra Gaussian blur (coarser GSD)
    noise: float = 0.02
    extras: dict = field(default_factory=dict)


DOMAINS = {
    "2020_summer_A": Domain("2020_summer_A"),
    "2023_spring_B": Domain("2023_spring_B", gain=(1.18, 1.05, 0.9), offset=0.05, leaf=(0.26, 0.42, 0.16),
                            lawn=(0.42, 0.55, 0.28), sun=225.0, blur=1.0, noise=0.035),
    "2017_autumn_C": Domain("2017_autumn_C", gain=(0.8, 0.85, 1.05), offset=-0.03, leaf=(0.40, 0.33, 0.14),
                            lawn=(0.38, 0.46, 0.25), sun=160.0, blur=0.6, noise=0.03),
}


def _texture(rng, size, scale, amp):
    t = ndi.gaussian_filter(rng.normal(size=(size, size)), scale)
    return amp * t / (t.std() + 1e-8)


def tile(rng, dom: Domain, size=96):
    img = np.zeros((size, size, 3)); mask = np.zeros((size, size), bool)
    soil = np.array([0.45, 0.40, 0.33])
    img[:] = soil + _texture(rng, size, 6, 0.04)[..., None]
    yy, xx = np.mgrid[:size, :size]
    # lawns (green distractor)
    for _ in range(rng.integers(1, 4)):
        y0, x0 = rng.integers(0, size, 2); h, w = rng.integers(15, 45, 2)
        m = (yy >= y0) & (yy < y0 + h) & (xx >= x0) & (xx < x0 + w)
        img[m] = np.array(dom.lawn) + _texture(rng, size, 1.5, 0.02)[m][:, None]
    # roads
    for _ in range(rng.integers(0, 3)):
        if rng.random() < 0.5:
            y0 = rng.integers(0, size); m = np.abs(yy - y0) < rng.integers(3, 7)
        else:
            x0 = rng.integers(0, size); m = np.abs(xx - x0) < rng.integers(3, 7)
        img[m] = 0.30 + _texture(rng, size, 1, 0.01)[m][:, None]
    # buildings
    for _ in range(rng.integers(0, 4)):
        y0, x0 = rng.integers(0, size, 2); h, w = rng.integers(8, 25, 2)
        m = (yy >= y0) & (yy < y0 + h) & (xx >= x0) & (xx < x0 + w)
        roof = rng.choice([np.array([0.55, 0.30, 0.25]), np.array([0.6, 0.6, 0.62]), np.array([0.35, 0.35, 0.38])])
        img[m] = roof
    # tree crowns
    n_clusters = rng.integers(1, 6)
    crown = np.zeros((size, size), bool)
    for _ in range(n_clusters):
        cy, cx = rng.integers(0, size, 2)
        for _ in range(rng.integers(1, 8)):
            r = rng.uniform(3, 9)
            y, x = cy + rng.normal(0, 7), cx + rng.normal(0, 7)
            d = np.hypot(yy - y + rng.normal(0, 0.5, (size, size)), xx - x + rng.normal(0, 0.5, (size, size)))
            crown |= d < r
    # cast shadows (before crowns so crowns sit on top)
    az = np.deg2rad(dom.sun)
    sh = ndi.shift(crown.astype(float), (5 * np.cos(az), 5 * np.sin(az)), order=0) > 0.5
    img[sh & ~crown] *= 0.45
    leaf_tex = _texture(rng, size, 0.8, 0.07)
    img[crown] = np.array(dom.leaf) + leaf_tex[crown][:, None] * np.array([0.6, 1.0, 0.5])
    mask |= crown
    # acquisition: radiometry, blur, noise
    img = img * np.array(dom.gain) + dom.offset
    if dom.blur > 0:
        img = ndi.gaussian_filter(img, (dom.blur, dom.blur, 0))
    img = img + rng.normal(0, dom.noise, img.shape)
    return np.clip(img, 0, 1).astype(np.float32), mask


def dataset(domain, n, seed, size=96):
    rng = np.random.default_rng(seed)
    dom = DOMAINS[domain] if isinstance(domain, str) else domain
    X = np.empty((n, 3, size, size), np.float32); Y = np.empty((n, size, size), np.float32)
    for i in range(n):
        x, y = tile(rng, dom, size)
        X[i] = x.transpose(2, 0, 1); Y[i] = y
    return X, Y
