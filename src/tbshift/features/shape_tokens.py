"""Thoracic edge points as tokens for the Shape-Context Transformer.

Each image becomes a SET of n_points tokens, one per sampled thoracic edge point:

    [ shape-context histogram (n_r * n_theta)  |  row/size, col/size  |  cos 2phi, sin 2phi ]

where phi is the local edge orientation (gradient direction of the Gaussian-smoothed image, doubled
so that opposite gradients give the same token). The points and histograms are exactly those of the
hand-crafted shape-context features (same edge map, same per-image seed), so the transformer and
the shape-context SVM see the same shape information. No pixel intensity enters a token.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy import ndimage

from tbshift.features import shape_context as sc

N_EXTRA = 4   # position (2) + doubled-angle orientation (2)


def token_dim(p: sc.ShapeContextParams) -> int:
    return p.n_bins + N_EXTRA


def image_seed(image_id: str) -> int:
    """Same per-image seed as scripts/extract_features.py, so the sampled points match."""
    return zlib.crc32(image_id.encode())


def edge_orientation(img: np.ndarray, points: np.ndarray, sigma: float) -> np.ndarray:
    """(n, 2) cos 2phi, sin 2phi of the gradient direction at each point."""
    g = ndimage.gaussian_filter(img, sigma)
    gy = ndimage.sobel(g, axis=0)
    gx = ndimage.sobel(g, axis=1)
    r, c = points[:, 0].astype(int), points[:, 1].astype(int)
    phi = np.arctan2(gy[r, c], gx[r, c])
    return np.stack([np.cos(2 * phi), np.sin(2 * phi)], axis=1)


def tokens(img: np.ndarray, mask: np.ndarray | None, image_id: str,
           p: sc.ShapeContextParams = sc.ShapeContextParams()) -> dict:
    """Tokens (n_points, token_dim) for one image, plus the shape-context pooled vector.

    Raises if the thoracic edge map has fewer than n_points edge pixels: a short set would need
    padding, and a silent pad would change what the model sees.
    """
    out = sc.extract(img, mask, p, image_seed(image_id))
    pts, desc = out["points"], out["descriptors"]
    if len(pts) < p.n_points:
        raise ValueError(f"{image_id}: only {len(pts)} edge points (< {p.n_points})")
    size = np.array(img.shape, dtype=float)
    tok = np.concatenate([desc, pts / size, edge_orientation(img, pts, p.canny_sigma)], axis=1)
    return {"tokens": tok.astype(np.float32), "sc_pooled": out["pooled"].astype(np.float32),
            "edge_density": out["edge_density"]}
