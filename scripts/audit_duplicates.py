"""Duplicate and near-duplicate images within and across datasets.

An image that appears in two datasets (or twice in one) leaks between training and test data.
Every image is compared on the shared prepared grid (data/prepared/<dataset>_s512), so different
file formats and sizes of the same radiograph still match. Two checks, fixed in advance:

  * exact:     identical prepared pixels (sha256);
  * near:      perceptual hash (64-bit DCT hash) Hamming distance <= --max-hamming, AND Pearson
               correlation of 64 x 64 thumbnails >= --min-corr. Both must hold.

Output: outputs/runs/<id>/ with pairs.csv (every flagged pair, with both scores) and
summary.json (counts within and across datasets). Flagged pairs are candidates for visual review;
nothing is removed automatically.

    python scripts/audit_duplicates.py --datasets montgomery shenzhen
"""
import argparse
import hashlib
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.fft import dctn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbshift.provenance import DATA_ROOT, new_run, write_json  # noqa: E402


def phash(img: np.ndarray) -> np.ndarray:
    """64-bit perceptual hash: low 8 x 8 DCT coefficients of a 32 x 32 image vs their median."""
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)
    low = dctn(small, norm="ortho")[:8, :8].ravel()
    return low[1:] > np.median(low[1:])       # skip DC: 63 bits, brightness-invariant


def thumb(img: np.ndarray) -> np.ndarray:
    t = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    t -= t.mean()
    n = np.linalg.norm(t)
    return t / n if n > 0 else t


def load(datasets: list[str], size: int) -> pd.DataFrame:
    rows = []
    for name in datasets:
        df = pd.read_csv(DATA_ROOT / "manifests" / f"{name}.csv")
        folder = DATA_ROOT / "prepared" / f"{name}_s{size}"
        for r in tqdm(df.to_dict("records"), desc=name):
            img = cv2.imread(str(folder / f"{r['image_id']}.png"), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(folder / f"{r['image_id']}.png")
            rows.append({"dataset": name, "image_id": r["image_id"], "label": int(r["label"]),
                         "sha256": hashlib.sha256(img.tobytes()).hexdigest(),
                         "hash": phash(img), "thumb": thumb(img)})
    return pd.DataFrame(rows)


def flag_pairs(df: pd.DataFrame, max_hamming: int, min_corr: float) -> pd.DataFrame:
    H = np.stack(df.hash.to_numpy()).astype(np.uint8)
    T = np.stack(df.thumb.to_numpy())
    out = []
    for i in tqdm(range(len(df) - 1), desc="pairs"):
        ham = (H[i + 1:] != H[i]).sum(1)
        cand = np.nonzero(ham <= max_hamming)[0] + i + 1
        if not len(cand):
            continue
        corr = T[cand] @ T[i]
        for j, c, h in zip(cand, corr, ham[cand - i - 1]):
            exact = df.sha256.iat[i] == df.sha256.iat[j]
            if exact or c >= min_corr:
                a, b = df.iloc[i], df.iloc[j]
                out.append({"dataset_a": a.dataset, "image_a": a.image_id, "label_a": a.label,
                            "dataset_b": b.dataset, "image_b": b.image_id, "label_b": b.label,
                            "hamming": int(h), "corr": float(c), "exact": bool(exact)})
    return pd.DataFrame(out, columns=["dataset_a", "image_a", "label_a", "dataset_b", "image_b",
                                      "label_b", "hamming", "corr", "exact"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--min-corr", type=float, default=0.95)
    args = ap.parse_args()

    df = load(args.datasets, args.size)
    pairs = flag_pairs(df, args.max_hamming, args.min_corr)
    run = new_run("duplicates_" + "-".join(args.datasets), vars(args))
    pairs.to_csv(run / "pairs.csv", index=False)

    summary = {"n_images": {k: int(v) for k, v in df.dataset.value_counts().items()},
               "rule": {"max_hamming": args.max_hamming, "min_corr": args.min_corr},
               "pairs": {}}
    for a, b in [(d, d) for d in args.datasets] + list(combinations(args.datasets, 2)):
        sel = pairs[((pairs.dataset_a == a) & (pairs.dataset_b == b)) |
                    ((pairs.dataset_a == b) & (pairs.dataset_b == a))]
        imgs = set(zip(sel.dataset_a, sel.image_a)) | set(zip(sel.dataset_b, sel.image_b))
        summary["pairs"][f"{a}|{b}"] = {"n_pairs": len(sel), "n_exact": int(sel.exact.sum()),
                                        "n_images_involved": len(imgs),
                                        "n_label_conflicts": int((sel.label_a != sel.label_b).sum())}
    write_json(run / "summary.json", summary)
    for k, v in summary["pairs"].items():
        print(k, v)
    print(f"-> {run}")


if __name__ == "__main__":
    main()
