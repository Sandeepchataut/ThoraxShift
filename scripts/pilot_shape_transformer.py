"""EXPLORATORY PILOT: Shape-Context Transformer vs the shape-context SVM, same edge points.

Not part of the analysis plan; its numbers are for deciding whether the approach is worth a
pre-specified study and must never be reported as results. The run directory is named *_PILOT
and its metrics carry "exploratory": true.

Both models see only shape: the SVM gets the 2x2-pooled shape-context vector (the hand-crafted SC
feature), the transformer gets the 400 point tokens it was pooled from. Lung-masked thoracic
region, Shenzhen and Montgomery.

    python scripts/pilot_shape_transformer.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbshift import preprocess  # noqa: E402
from tbshift.data import images  # noqa: E402
from tbshift.eval.protocol import nested_cv_oof, source_to_target  # noqa: E402
from tbshift.features import shape_tokens as st  # noqa: E402
from tbshift.models.classical import svm_grid, svm_rbf  # noqa: E402
from tbshift.models.shape_transformer import ShapeTransformerHead  # noqa: E402
from tbshift.provenance import DATA_ROOT, new_run, write_json  # noqa: E402
from tbshift.runs import summarise  # noqa: E402

TOKEN_ROOT = DATA_ROOT / "shape_tokens"


def _one(dataset: str, image_id: str, size: int):
    img = images.read_prepared(dataset, image_id, size)
    mask = images.read_mask(dataset, image_id, size)
    if mask is None:
        raise ValueError(f"empty lung mask for {dataset}/{image_id}")
    return st.tokens(img, mask, image_id)


def build(dataset: str, size: int, jobs: int) -> dict:
    """Cache tokens per dataset (deterministic per image, unsupervised, so caching is not leakage)."""
    path = TOKEN_ROOT / f"{dataset}_mask-lung_s{size}.npz"
    df = images.manifest(dataset)
    if path.exists():
        z = np.load(path)
        if list(z["image_id"]) == list(df.image_id.astype(str)):
            return dict(z)
    out = Parallel(n_jobs=jobs, verbose=2)(delayed(_one)(dataset, i, size) for i in df.image_id)
    arrs = {"image_id": df.image_id.to_numpy().astype("U"), "label": df.label.to_numpy().astype(int),
            "tokens": np.stack([o["tokens"] for o in out]),
            "sc_pooled": np.stack([o["sc_pooled"] for o in out])}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    return arrs


def models(seed: int, device: str, pretrained: str | None):
    out = {
        "sc_svm": ("sc_pooled", svm_rbf(seed), None),
        # CPU pilot: shorter schedule than the default; the GPU study will fix its own in the plan.
        "sc_transformer": ("tokens", ShapeTransformerHead(seed=seed, device=device, max_epochs=60, patience=10),
                           {"seed": [seed]}),
    }
    if pretrained:
        out["sc_transformer_pretrained"] = (
            "tokens", ShapeTransformerHead(seed=seed, device=device, max_epochs=60, patience=10,
                                           pretrained=pretrained), {"seed": [seed]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=preprocess.DEFAULT_SIZE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pretrained", help="encoder.pt from scripts/pretrain_shape_mpm.py (adds a model)")
    ap.add_argument("--only", nargs="+", help="run only these models")
    args = ap.parse_args()

    data = {d: build(d, args.size, args.jobs) for d in ("shenzhen", "montgomery")}
    run = new_run("pilot_shape_transformer_PILOT", vars(args))
    results, preds = {"exploratory": True, "note": "pilot only; not a reportable result"}, []

    chosen = models(args.seed, args.device, args.pretrained)
    for name, (kind, est, grid) in chosen.items():
        if args.only and name not in args.only:
            continue
        for d in ("shenzhen", "montgomery"):
            X, y = data[d][kind], data[d]["label"]
            g = grid or svm_grid(X.shape[1])
            r = nested_cv_oof(X, y, est, g, seed=args.seed, n_jobs=1 if grid else -1)
            results[f"{name}|in-{d}"] = summarise(y, r["scores"])
            preds.append(pd.DataFrame({"model": name, "setting": f"in-{d}", "image_id": data[d]["image_id"],
                                       "label": y, "score": r["scores"]}))
            print(name, f"in-{d}", results[f"{name}|in-{d}"]["auc_delong"])
        for s, t in (("shenzhen", "montgomery"), ("montgomery", "shenzhen")):
            Xs, ys, Xt, yt = data[s][kind], data[s]["label"], data[t][kind], data[t]["label"]
            g = grid or svm_grid(Xs.shape[1])
            r = source_to_target(Xs, ys, Xt, est, g, seed=args.seed, n_jobs=1 if grid else -1)
            results[f"{name}|{s}->{t}"] = summarise(yt, r["target_scores"], r["threshold"])
            preds.append(pd.DataFrame({"model": name, "setting": f"{s}->{t}", "image_id": data[t]["image_id"],
                                       "label": yt, "score": r["target_scores"]}))
            print(name, f"{s}->{t}", results[f"{name}|{s}->{t}"]["auc_delong"])

    pd.concat(preds).to_csv(run / "predictions.csv", index=False)
    write_json(run / "metrics.json", results)
    print(f"-> {run}")


if __name__ == "__main__":
    main()
