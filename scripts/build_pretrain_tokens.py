"""Shape tokens for self-supervised pretraining, from a large UNLABELLED chest X-ray collection.

Streams every image through exactly the evaluation pipeline (percentile window -> pad -> 512 ->
lung segmentation on the pre-CLAHE image -> CLAHE -> thoracic edge points -> tokens), and stores
only what pretraining needs, in resumable chunks:

    <out>/chunk_00000/ tokens.npy (n, 400, 64) float16 | image_id.npy | phash.npy (n, 63) bool
                       thumb.npy (n, 32, 32) uint8 | meta.json
    <out>/manifest.json   source folder, filters, counts, skipped images and reasons

No label is read or stored. The perceptual hash and thumbnail are kept so that
scripts/check_pretrain_overlap.py can prove no evaluation image is in the pretraining set.

NIH ChestX-ray14 (frontal views, ~112k images), e.g. from the Kaggle copy "nih-chest-xrays/data":
    python scripts/build_pretrain_tokens.py --images /kaggle/input/data --out $TBSHIFT_DATA/pretrain/nih14 \
        --metadata /kaggle/input/data/Data_Entry_2017.csv --device cuda
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbshift import preprocess  # noqa: E402
from tbshift.features import shape_context as sc  # noqa: E402
from tbshift.features import shape_tokens as st  # noqa: E402
from tbshift.provenance import _git  # noqa: E402
from tbshift.segmentation import LungSegmenter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_duplicates import phash  # noqa: E402


def list_images(root: Path, metadata: Path | None, views: list[str]) -> list[Path]:
    paths = sorted(p for p in root.rglob("*.png"))
    if metadata is None:
        return paths
    meta = pd.read_csv(metadata)
    keep = set(meta.loc[meta["View Position"].isin(views), "Image Index"])
    return [p for p in paths if p.name in keep]


def _load(path: Path, size: int):
    img = preprocess.resize(preprocess.normalise(preprocess.load_gray(path)), size)
    return img


def _tokens(image_id: str, seg_in: np.ndarray, mask: np.ndarray, p: sc.ShapeContextParams):
    if not mask.any():
        return image_id, None, "empty lung mask"
    prepared = preprocess.clahe(seg_in)
    try:
        out = st.tokens(prepared, mask, image_id, p)
    except ValueError as e:
        return image_id, None, str(e)
    u8 = (prepared * 255).astype(np.uint8)
    return image_id, (out["tokens"].astype(np.float16), phash(u8),
                      cv2.resize(u8, (32, 32), interpolation=cv2.INTER_AREA)), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True, help="folder searched recursively for *.png")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, help="NIH Data_Entry_2017.csv, to keep frontal views")
    ap.add_argument("--views", nargs="+", default=["PA", "AP"])
    ap.add_argument("--size", type=int, default=preprocess.DEFAULT_SIZE)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=32, help="segmentation batch on the GPU")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th chunk starting at i")
    args = ap.parse_args()

    paths = list_images(args.images, args.metadata, args.views)
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise SystemExit(f"no images found under {args.images}")
    p = sc.ShapeContextParams()
    seg = LungSegmenter(device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    chunks = [paths[i:i + args.chunk] for i in range(0, len(paths), args.chunk)]
    skipped = []
    for c, chunk in enumerate(tqdm(chunks, desc="chunks")):
        if c % shard_n != shard_i:
            continue
        d = args.out / f"chunk_{c:05d}"
        if (d / "meta.json").exists():
            continue                                    # resumable: finished chunks are kept
        results = []
        for b in range(0, len(chunk), args.batch):
            batch = chunk[b:b + args.batch]
            imgs = Parallel(n_jobs=args.jobs)(delayed(_load)(q, args.size) for q in batch)
            masks = seg.batch(imgs)
            results += Parallel(n_jobs=args.jobs)(
                delayed(_tokens)(q.stem, im, m, p) for q, im, m in zip(batch, imgs, masks))
        ok = [(i, r) for i, r, why in results if r is not None]
        skipped += [{"image_id": i, "reason": why} for i, r, why in results if r is None]
        d.mkdir(exist_ok=True)
        np.save(d / "tokens.npy", np.stack([r[0] for _, r in ok]))
        np.save(d / "phash.npy", np.stack([r[1] for _, r in ok]))
        np.save(d / "thumb.npy", np.stack([r[2] for _, r in ok]))
        np.save(d / "image_id.npy", np.array([i for i, _ in ok]))
        (d / "meta.json").write_text(json.dumps({"n": len(ok), "skipped": len(results) - len(ok)}))

    (args.out / f"manifest_shard{shard_i}of{shard_n}.json").write_text(json.dumps({
        "images_root": str(args.images), "metadata": str(args.metadata), "views": args.views,
        "n_listed": len(paths), "size": args.size, "shape_context": asdict(p),
        "segmenter_weights_sha256": seg.weights_sha256, "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")), "skipped": skipped}, indent=1, default=str))
    print(f"done; skipped {len(skipped)} images -> {args.out}")


if __name__ == "__main__":
    main()
