"""Per-dataset cache of shape tokens for the evaluation datasets.

Tokens are deterministic per image and computed without labels, so caching them before any split is
not leakage. Images whose lung mask is empty or that have fewer edge points than required cannot be
tokenised; with skip_invalid=True they are left out and listed in the cache (key "skipped"), so every
model in a comparison is evaluated on exactly the same images.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed

from tbshift.data import images
from tbshift.features import shape_tokens as st
from tbshift.provenance import DATA_ROOT

TOKEN_ROOT = DATA_ROOT / "shape_tokens"


def _one(dataset: str, image_id: str, size: int):
    img = images.read_prepared(dataset, image_id, size)
    mask = images.read_mask(dataset, image_id, size)
    if mask is None:
        raise ValueError(f"empty lung mask for {dataset}/{image_id}")
    return st.tokens(img, mask, image_id)


def _one_or_none(dataset: str, image_id: str, size: int):
    try:
        return _one(dataset, image_id, size)
    except ValueError as e:
        return str(e)


def cached_tokens(dataset: str, size: int, jobs: int = -1, skip_invalid: bool = False) -> dict:
    """{"image_id", "label", "tokens" (N, T, D), "sc_pooled" (N, F), "skipped" (ids)} for a dataset."""
    tag = "_skip" if skip_invalid else ""
    path = TOKEN_ROOT / f"{dataset}_mask-lung_s{size}{tag}.npz"
    df = images.manifest(dataset)
    ids_all = list(df.image_id.astype(str))
    if path.exists():
        z = dict(np.load(path))
        kept = list(z["image_id"]) + list(z.get("skipped", []))
        if sorted(kept) == sorted(ids_all):
            return z
    fn = _one_or_none if skip_invalid else _one
    out = Parallel(n_jobs=jobs, verbose=2)(delayed(fn)(dataset, i, size) for i in df.image_id)
    ok = np.array([isinstance(o, dict) for o in out])
    if not ok.any():
        raise RuntimeError(f"{dataset}: no image could be tokenised")
    arrs = {"image_id": df.image_id.to_numpy().astype("U")[ok],
            "label": df.label.to_numpy().astype(int)[ok],
            "tokens": np.stack([o["tokens"] for o, k in zip(out, ok) if k]),
            "sc_pooled": np.stack([o["sc_pooled"] for o, k in zip(out, ok) if k]),
            "skipped": df.image_id.to_numpy().astype("U")[~ok],
            "skip_reason": np.array([o for o, k in zip(out, ok) if not k], dtype="U")}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    return arrs
