"""Prove that no evaluation image (Shenzhen, Montgomery, TBX11K) is in the pretraining set.

Compares every pretraining image (perceptual hash + 32 x 32 thumbnail stored by
build_pretrain_tokens.py) with every evaluation image on the same prepared grid. Same rule as
scripts/audit_duplicates.py: Hamming distance <= --max-hamming AND thumbnail correlation
>= --min-corr. Any match must be removed from the pretraining set before pretraining
(--write-exclude writes the list that pretrain_shape_mpm.py --exclude reads).

    python scripts/check_pretrain_overlap.py --pretrain $TBSHIFT_DATA/pretrain/nih14 \
        --datasets shenzhen montgomery tbx11k --write-exclude
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_duplicates import phash  # noqa: E402
from tbshift.provenance import DATA_ROOT, new_run, write_json  # noqa: E402


def _norm(t: np.ndarray) -> np.ndarray:
    t = t.reshape(len(t), -1).astype(np.float64)
    t -= t.mean(1, keepdims=True)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    return t / np.where(n > 0, n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--min-corr", type=float, default=0.95)
    ap.add_argument("--write-exclude", action="store_true")
    args = ap.parse_args()

    ev_ids, ev_h, ev_t = [], [], []
    for name in args.datasets:
        df = pd.read_csv(DATA_ROOT / "manifests" / f"{name}.csv")
        folder = DATA_ROOT / "prepared" / f"{name}_s{args.size}"
        for i in tqdm(df.image_id, desc=name):
            u8 = cv2.imread(str(folder / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
            if u8 is None:
                raise FileNotFoundError(folder / f"{i}.png")
            ev_ids.append(f"{name}/{i}")
            ev_h.append(phash(u8))
            ev_t.append(cv2.resize(u8, (32, 32), interpolation=cv2.INTER_AREA))
    EH, ET = np.stack(ev_h).astype(np.uint8), _norm(np.stack(ev_t))

    matches = []
    chunks = sorted(d for d in args.pretrain.glob("chunk_*") if (d / "meta.json").exists())
    for d in tqdm(chunks, desc="pretrain chunks"):
        H = np.load(d / "phash.npy").astype(np.uint8)
        T = _norm(np.load(d / "thumb.npy"))
        ids = np.load(d / "image_id.npy")
        for s in range(0, len(H), 256):                            # bounded memory
            ham = (H[s:s + 256, None, :] != EH[None, :, :]).sum(-1)   # (<=256, n_eval)
            pi, ei = np.nonzero(ham <= args.max_hamming)
            for a, b in zip(pi, ei):
                c = float(T[s + a] @ ET[b])
                if c >= args.min_corr:
                    matches.append({"pretrain_image": str(ids[s + a]), "eval_image": ev_ids[b],
                                    "hamming": int(ham[a, b]), "corr": c})

    run = new_run("pretrain_overlap", {**vars(args), "pretrain": str(args.pretrain)})
    pd.DataFrame(matches, columns=["pretrain_image", "eval_image", "hamming", "corr"]).to_csv(
        run / "matches.csv", index=False)
    write_json(run / "summary.json", {"n_eval": len(ev_ids), "n_chunks": len(chunks),
                                      "n_matches": len(matches),
                                      "n_pretrain_images_to_exclude": len({m["pretrain_image"] for m in matches})})
    if args.write_exclude:
        (args.pretrain / "exclude.json").write_text(json.dumps(sorted({m["pretrain_image"] for m in matches})))
    print(f"{len(matches)} matches -> {run}")


if __name__ == "__main__":
    main()
