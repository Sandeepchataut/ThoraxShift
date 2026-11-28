"""The duplicate audit flags re-encoded / rescaled copies and leaves distinct images alone."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_duplicates", ROOT / "scripts" / "audit_duplicates.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def _image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((512, 512)), (0, 0), 12)
    return (255 * (img - img.min()) / np.ptp(img)).astype(np.uint8)


def _frame(imgs: dict) -> pd.DataFrame:
    return pd.DataFrame([{"dataset": d, "image_id": i, "label": 0, "sha256": str(hash(im.tobytes())),
                          "hash": audit.phash(im), "thumb": audit.thumb(im)}
                         for (d, i), im in imgs.items()])


def test_near_copy_is_flagged_and_distinct_images_are_not():
    base = _image(0)
    copy = cv2.resize(cv2.resize(base, (300, 300)), (512, 512))        # down/up-sampled copy
    copy = np.clip(copy.astype(int) + 6, 0, 255).astype(np.uint8)     # slight brightness change
    df = _frame({("a", "x"): base, ("b", "x_copy"): copy, ("b", "other"): _image(1), ("a", "other2"): _image(2)})
    pairs = audit.flag_pairs(df, max_hamming=10, min_corr=0.95)
    flagged = {frozenset([r.image_a, r.image_b]) for r in pairs.itertuples()}
    assert flagged == {frozenset(["x", "x_copy"])}


def test_phash_is_63_bits_and_deterministic():
    img = _image(3)
    h1, h2 = audit.phash(img), audit.phash(img.copy())
    assert h1.shape == (63,) and (h1 == h2).all()
