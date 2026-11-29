"""Shape-Context Transformer study (pre-specified in docs/analysis_plan_v3.md).

Three models on exactly the same thoracic edge points of exactly the same images:
    sc_svm                     2x2-pooled shape-context vector, RBF-SVM (nested grid search)
    sc_transformer             Shape-Context Transformer trained from scratch on the 400 point tokens
    sc_transformer_pretrained  same network, encoder initialised by masked point pretraining

Settings: in-domain (5-fold nested CV) on every dataset, and every ordered source->target pair
(fit on the whole source, decision threshold fixed on the source). Each model is run with seeds
0..4; the primary score of an image is the mean of its five seed scores.

Resumable: every (model, setting, seed) is saved under <run>/parts/ as soon as it finishes; rerun
with --resume <run dir> to continue.

    python scripts/shape_study.py --pretrained <encoder.pt> --device cuda
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbshift import preprocess  # noqa: E402
from tbshift.eval import metrics as M  # noqa: E402
from tbshift.eval.protocol import nested_cv_oof, source_to_target  # noqa: E402
from tbshift.features.token_cache import cached_tokens  # noqa: E402
from tbshift.models.classical import svm_grid, svm_rbf  # noqa: E402
from tbshift.models.shape_transformer import ShapeTransformerHead  # noqa: E402
from tbshift.provenance import file_sha256, new_run, write_json  # noqa: E402
from tbshift.runs import summarise  # noqa: E402

MODELS = ("sc_svm", "sc_transformer", "sc_transformer_pretrained")
CONTRASTS = (("sc_transformer_pretrained", "sc_transformer"),
             ("sc_transformer_pretrained", "sc_svm"),
             ("sc_transformer", "sc_svm"))


def estimator(name: str, seed: int, device: str, pretrained: str):
    """(input kind, estimator, grid or None for the SVM grid)."""
    if name == "sc_svm":
        return "sc_pooled", svm_rbf(seed), None
    kw = {"seed": seed, "device": device}
    if name == "sc_transformer_pretrained":
        kw["pretrained"] = pretrained
    return "tokens", ShapeTransformerHead(**kw), {"seed": [seed]}


def settings(datasets):
    return [(d, d) for d in datasets] + list(itertools.permutations(datasets, 2))


def label(s, t):
    return f"in-{s}" if s == t else f"{s}->{t}"


def run_part(name, seed, s, t, data, args):
    kind, est, grid = estimator(name, seed, args.device, args.pretrained)
    Xs, ys = data[s][kind], data[s]["label"]
    g = grid or svm_grid(Xs.shape[1])
    jobs = 1 if grid else args.jobs
    if s == t:
        # Raw pooled scores, as frozen in analysis_plan_v3 (tag plan-v3); the OOF calibration
        # used by the v2 benchmark postdates that plan and would be a deviation.
        r = nested_cv_oof(Xs, ys, est, g, seed=seed, n_jobs=jobs, calibrate=False)
        return {"scores": r["scores"]}
    r = source_to_target(Xs, ys, data[t][kind], est, g, seed=seed, n_jobs=jobs)
    return {"scores": r["target_scores"], "source_oof": r["source_oof_scores"]}


def analyse(run: Path, data, datasets, seeds) -> dict:
    out = {"per_model": {}, "contrasts": {}, "per_seed_auc": {}}
    mean_scores, preds = {}, []
    for name in MODELS:
        for s, t in settings(datasets):
            parts = [np.load(run / "parts" / f"{name}__{label(s, t).replace('->', '_to_')}__seed{k}.npz") for k in seeds]
            y = data[t]["label"]
            sc = np.mean([p["scores"] for p in parts], 0)
            mean_scores[name, s, t] = sc
            thr = None
            if s != t:
                thr = M.youden_threshold(data[s]["label"], np.mean([p["source_oof"] for p in parts], 0))
            out["per_model"][f"{name}|{label(s, t)}"] = summarise(y, sc, thr)
            out["per_seed_auc"][f"{name}|{label(s, t)}"] = [M.auc_delong_ci(y, p["scores"]).as_dict()["auc"]
                                                           for p in parts]
            preds.append(pd.DataFrame({"model": name, "setting": label(s, t), "image_id": data[t]["image_id"],
                                       "label": y, "score_mean": sc,
                                       **{f"score_seed{k}": p["scores"] for k, p in zip(seeds, parts)}}))
    pd.concat(preds).to_csv(run / "predictions.csv", index=False)

    families = {
        **{f"cross|{a}-vs-{b}": [(s, t) for s, t in settings(datasets) if s != t] for a, b in CONTRASTS},
        "in_domain|all_contrasts": None,
    }
    for fam, pairs in families.items():
        rows = []
        if pairs is None:
            rows = [(a, b, d, d) for a, b in CONTRASTS for d in datasets]
        else:
            a, b = fam.split("|")[1].split("-vs-")
            rows = [(a, b, s, t) for s, t in pairs]
        res = [{"a": a, "b": b, "setting": label(s, t),
                **M.auc_difference(data[t]["label"], mean_scores[a, s, t], mean_scores[b, s, t])}
               for a, b, s, t in rows]
        for r, adj in zip(res, M.holm([r["delong_p"] for r in res])):
            r["delong_p_holm"] = float(adj)
            r["significant"] = bool(adj < 0.05 and (r["boot_ci_low"] > 0 or r["boot_ci_high"] < 0))
        out["contrasts"][fam] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", required=True, help="encoder.pt from scripts/pretrain_shape_mpm.py")
    ap.add_argument("--datasets", nargs="+", default=["shenzhen", "montgomery", "tbx11k"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--size", type=int, default=preprocess.DEFAULT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--jobs", type=int, default=-1, help="CPU workers for tokens and the SVM grid search")
    ap.add_argument("--resume", type=Path, help="run directory of an interrupted run")
    args = ap.parse_args()

    data = {d: cached_tokens(d, args.size, args.jobs, skip_invalid=True) for d in args.datasets}
    cfg = {k: v for k, v in vars(args).items() if k not in ("resume", "jobs")}
    if args.resume:
        run = args.resume
        old = json.loads((run / "study_config.json").read_text())
        if old != {**cfg, "pretrained_sha256": file_sha256(args.pretrained)}:
            raise SystemExit("--resume: configuration or encoder differs from the original run")
    else:
        run = new_run("shape_study", vars(args))
        write_json(run / "study_config.json", {**cfg, "pretrained_sha256": file_sha256(args.pretrained)})
        write_json(run / "images.json", {d: {"n_used": int(len(data[d]["label"])),
                                             "n_pos": int(data[d]["label"].sum()),
                                             "skipped": [str(x) for x in data[d]["skipped"]],
                                             "skip_reason": [str(x) for x in data[d]["skip_reason"]]}
                                         for d in args.datasets})
    (run / "parts").mkdir(exist_ok=True)

    todo = [(n, k, s, t) for n in MODELS for s, t in settings(args.datasets) for k in args.seeds]
    for i, (name, seed, s, t) in enumerate(todo, 1):
        f = run / "parts" / f"{name}__{label(s, t).replace('->', '_to_')}__seed{seed}.npz"
        if f.exists():
            continue
        part = run_part(name, seed, s, t, data, args)
        np.savez(f.with_suffix(".tmp.npz"), **part)
        f.with_suffix(".tmp.npz").replace(f)
        auc = M.auc_delong_ci(data[t]["label"], part["scores"]).as_dict()["auc"]
        print(f"[{i}/{len(todo)}] {name} {label(s, t)} seed {seed}: AUC {auc:.3f}", flush=True)

    write_json(run / "metrics.json", analyse(run, data, args.datasets, args.seeds))
    print(f"DONE -> {run}")


if __name__ == "__main__":
    main()
