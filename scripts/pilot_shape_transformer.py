"""EXPLORATORY PILOT (already run; do not run for the study, use scripts/shape_study.py): Shape-Context Transformer vs the shape-context SVM, same edge points.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbshift import preprocess  # noqa: E402
from tbshift.eval.protocol import nested_cv_oof, source_to_target  # noqa: E402
from tbshift.features.token_cache import cached_tokens  # noqa: E402
from tbshift.models.classical import svm_grid, svm_rbf  # noqa: E402
from tbshift.models.shape_transformer import ShapeTransformerHead  # noqa: E402
from tbshift.provenance import new_run, write_json  # noqa: E402
from tbshift.runs import summarise  # noqa: E402

def build(dataset: str, size: int, jobs: int) -> dict:
    return cached_tokens(dataset, size, jobs)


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
            r = nested_cv_oof(X, y, est, g, seed=args.seed, n_jobs=1 if grid else -1,
                              calibrate=False)  # as run for the pilot reported in analysis_plan_v3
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
