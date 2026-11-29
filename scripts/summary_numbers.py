"""Every number in docs/results_summary.md, recomputed from one aggregation run.

usage: python scripts/summary_numbers.py <repo> <runs_root> <aggregate_run_dir> <out.json>

The aggregation (scripts/aggregate_benchmark.py) tests only cross-dataset comparisons. This script adds
the in-domain paired tests of sections 3 and 4.2 (same method: auc_difference on repeat 0, Holm within
each head) and collects the other numbers of the summary from results.json of the aggregation run.
"""
import json
import sys
from pathlib import Path

import numpy as np

repo, runs_root, agg, out = map(Path, sys.argv[1:5])
sys.path.insert(0, str(repo / "src"))
from tbshift.eval import metrics as M  # noqa: E402
from tbshift.eval.compare import aligned  # noqa: E402
from tbshift.models.backbones import CONTRASTS  # noqa: E402

R = json.loads((agg / "results.json").read_text())
DS = ("shenzhen", "montgomery", "tbx11k")
HEADS = ("svm_rbf", "logreg", "mlp", "attn_mil")
BACKBONES = ["resnet18", "resnet50", "densenet121", "efficientnet_b0", "convnext_tiny", "swin_tiny",
             "vit_small", "vit_base", "dinov2_vits14", "dinov2_vitb14", "xrv_densenet121", "rad_dino"]
GROUPS = {"cnn_in1k": BACKBONES[:5], "vit_in1k": BACKBONES[5:8], "ssl_natural": BACKBONES[8:10],
          "cxr": BACKBONES[10:]}
FUSION = "sc+lbp+glcm+gabor+hog"
SINGLE = ["gabor", "lbp", "hog", "glcm", "sc"]

ind = {}
for x in R["indomain"]:
    ind[(x["model"], x["dataset"], x["mask"])] = x


def I(model, ds, mask="lung"):
    return ind[(model, ds, mask)]


def deep(b, h, hyb=False):
    return f"{b}{'+fusion' if hyb else ''}/{h}"


res = {"aggregate_run": agg.name}

# ------------------------------------------------------------ in-domain paired tests (sections 3, 4.2)
def paired(a_run, b_run):
    y, (sa, sb) = aligned(runs_root / a_run, runs_root / b_run)
    return M.auc_difference(y, sa, sb, n_boot=2000, seed=0)


def holm_sig(rows):
    p = M.holm([r["delong_p"] for r in rows])
    for r, ph in zip(rows, p):
        r["p_holm"] = float(ph)
        r["significant"] = bool(ph < 0.05 and (r["boot_ci_low"] > 0 or r["boot_ci_high"] < 0))
    return rows


fusion_tests = {}
for h in HEADS:
    rows = []
    for ds in DS:
        for b in BACKBONES:
            t = paired(I(deep(b, h), ds)["run"], I(FUSION, ds)["run"])
            rows.append({"head": h, "dataset": ds, "backbone": b, "auc_deep": t["auc_a"],
                         "auc_fusion": t["auc_b"], "diff": t["diff"], "delong_p": t["delong_p"],
                         "boot_ci_low": t["boot_ci_low"], "boot_ci_high": t["boot_ci_high"]})
    holm_sig(rows)
    fusion_tests[h] = rows
res["fusion_tests"] = fusion_tests
res["fusion_counts"] = {h: {"deep_better": sum(r["significant"] and r["diff"] > 0 for r in rows),
                            "fusion_better": sum(r["significant"] and r["diff"] < 0 for r in rows),
                            "ns": sum(not r["significant"] for r in rows)} for h, rows in fusion_tests.items()}
res["fusion_rep0"] = {ds: I(FUSION, ds)["auc"] for ds in DS}

contrast_tests = {}
for h in ("svm_rbf", "attn_mil"):
    rows = []
    for cid, q, a, b in CONTRASTS:
        for ds in DS:
            t = paired(I(deep(a, h), ds)["run"], I(deep(b, h), ds)["run"])
            rows.append({"contrast": cid, "a": a, "b": b, "head": h, "dataset": ds, "diff": t["diff"],
                         "delong_p": t["delong_p"], "boot_ci_low": t["boot_ci_low"],
                         "boot_ci_high": t["boot_ci_high"]})
    holm_sig(rows)
    contrast_tests[h] = rows
res["contrast_sig"] = [r for h in contrast_tests for r in contrast_tests[h] if r["significant"]]
res["contrast_n_sig"] = {cid: sum(r["significant"] for h in contrast_tests for r in contrast_tests[h]
                                  if r["contrast"] == cid) for cid, *_ in CONTRASTS}
res["contrast_vitS_vitB_montgomery_svm"] = next(r["diff"] for r in contrast_tests["svm_rbf"]
                                                 if r["contrast"] == "scale_vit" and r["dataset"] == "montgomery")

# ------------------------------------------------------------ 3.2 best model, FUSION rank (mean over repeats)
lung = [x for x in R["indomain"] if x["mask"] == "lung"]
res["best"] = {}
for ds in DS:
    c = sorted([x for x in lung if x["dataset"] == ds], key=lambda x: (-x["auc_mean_repeats"], -x["auc"]))
    rank = [x["model"] for x in c].index(FUSION) + 1
    res["best"][ds] = {"model": c[0]["display"], "mean": c[0]["auc_mean_repeats"], "sd": c[0]["auc_sd_repeats"],
                       "fusion_rank": rank, "n": len(c), "fusion_mean": I(FUSION, ds)["auc_mean_repeats"],
                       "fusion_sd": I(FUSION, ds)["auc_sd_repeats"],
                       "n_at_or_above_099": sum(x["auc_mean_repeats"] >= 0.99 for x in c)}

# ------------------------------------------------------------ 4.1 group means, 5 heads
res["groups"] = {}
for g, bs in GROUPS.items():
    res["groups"][g] = {ds: {"mean": float(np.mean([I(deep(b, h), ds)["auc_mean_repeats"] for b in bs for h in HEADS])),
                             "max": float(max(I(deep(b, h), ds)["auc_mean_repeats"] for b in bs for h in HEADS))}
                        for ds in DS}
    res["groups"][g]["heads"] = {h: float(np.mean([I(deep(b, h), ds)["auc_mean_repeats"] for b in bs for ds in DS]))
                                 for h in HEADS}
res["fusion_mean"] = {ds: I(FUSION, ds)["auc_mean_repeats"] for ds in DS}
res["xrv_vs_imagenet_densenet"] = {ds: {h: [I(deep("densenet121", h), ds)["auc_mean_repeats"],
                                            I(deep("xrv_densenet121", h), ds)["auc_mean_repeats"]] for h in HEADS} for ds in DS}

# ------------------------------------------------------------ 6 single hand-crafted features
res["single"] = {f: {ds: I(f, ds)["auc_mean_repeats"] for ds in DS} for f in SINGLE + [FUSION]}

# ------------------------------------------------------------ 7 hybrids
res["hybrid"] = {}
for ds in DS:
    g = [I(deep(b, "svm_rbf", True), ds)["auc_mean_repeats"] - I(deep(b, "svm_rbf"), ds)["auc_mean_repeats"] for b in BACKBONES]
    f = [I(deep(b, "svm_rbf", True), ds)["auc_mean_repeats"] - I(FUSION, ds)["auc_mean_repeats"] for b in BACKBONES]
    res["hybrid"][ds] = {"better": int(sum(v > 0 for v in g)), "mean_gain": float(np.mean(g)), "mean_vs_fusion": float(np.mean(f))}

# ------------------------------------------------------------ 8 mask (in-domain, RBF-SVM + FUSION, mean over repeats)
res["mask"] = {}
for ds in DS:
    d = [I(m, ds)["auc_mean_repeats"] - I(m, ds, "none")["auc_mean_repeats"]
         for m in [deep(b, "svm_rbf") for b in BACKBONES] + [FUSION]]
    res["mask"][ds] = [float(min(d)), float(max(d))]

# ------------------------------------------------------------ 9 cross-dataset
pe = [r for r in R["primary_endpoint"] if r["role"] == "primary"]
res["primary"] = {"n": len(pe), "sig": sum(r["significant"] for r in pe),
                  "deep_better": sum(r["significant"] and r["diff"] < 0 for r in pe),
                  "fusion_better": sum(r["significant"] and r["diff"] > 0 for r in pe)}
cross = [x for x in R["cross"] if x["mask"] == "lung" and not x.get("source_subsample")]
C = {(x["model"], x["source"], x["target"]): x for x in cross}
pairs = sorted({(x["source"], x["target"]) for x in cross})
res["fusion_cross_mean"] = float(np.mean([C[(FUSION, s, t)]["auc"] for s, t in pairs]))
res["fusion_cross"] = {f"{s}->{t}": C[(FUSION, s, t)]["auc"] for s, t in pairs}
res["single_cross"] = {f: {f"{s}->{t}": C[(f, s, t)]["auc"] for s, t in pairs} for f in SINGLE}
res["single_cross_mean"] = {f: float(np.mean(list(v.values()))) for f, v in res["single_cross"].items()}
lb = sorted(R["leaderboard"], key=lambda r: -r["mean_cross_auc"])
res["leader"] = {"model": lb[0]["display"], "mean_cross": lb[0]["mean_cross_auc"]}
res["fusion_all_tb"] = [f"{s}->{t}" for s, t in pairs
                        if C[(FUSION, s, t)]["sens_at_src_thr"] == 1.0 and C[(FUSION, s, t)]["spec_at_src_thr"] == 0.0]
dc = [x for x in cross if x["model_family"] == "frozen" and not x["hybrid"]]
res["deep_thr_fail"] = {"n": len(dc), "fail": sum(min(x["sens_at_src_thr"], x["spec_at_src_thr"]) < 0.5 for x in dc)}

# ------------------------------------------------------------ size-matched (all models, repeat 0)
cs = {(x["model"], x["source"], x["target"], int(x.get("source_subsample") or 0)): x
      for x in R["cross"] if x["mask"] == "lung"}
res["size_matched"] = {}
for s, t in (("tbx11k", "shenzhen"), ("shenzhen", "montgomery"), ("tbx11k", "montgomery")):
    rows = [r for r in R["transfer_gap_size_matched"] if (r["source"], r["target"]) == (s, t)]
    n = int(rows[0]["source_subsample"])
    d = []
    for r in rows:
        f, m = cs[(r["model"], s, t, 0)], cs[(r["model"], s, t, n)]
        d.append((m["auc"] - f["auc"], f["auc"], m["auc"], m["ci_low"] <= f["auc"] <= m["ci_high"], r["model"]))
    dd = np.array([x[0] for x in d])
    best = max(d, key=lambda x: x[2])
    res["size_matched"][f"{s}->{t}"] = {
        "n_sub": n, "models": len(d), "status_ok": sum(r["status"] == "ok" for r in rows),
        "mean_full": float(np.mean([x[1] for x in d])), "mean_sub": float(np.mean([x[2] for x in d])),
        "mean_change": float(dd.mean()), "lower": int((dd < 0).sum()), "full_in_ci": int(sum(x[3] for x in d)),
        "fusion": [x[1:3] for x in d if x[4] == FUSION][0], "best": [best[4], best[2], best[1]]}

# ------------------------------------------------------------ 10 cautions, 11 conclusions
pr = R["shortcut_probe"]
res["probe"] = {"n": len(pr), "ba_ge_095": sum(r["balanced_accuracy_mean"] >= 0.95 for r in pr),
                "max_perm_p": max(r["perm_p"] for r in pr), "n_perm": pr[0]["n_perm"]}
win = {}
for ds in DS:
    for h in HEADS:
        win[f"{ds}/{h}"] = max(BACKBONES, key=lambda b: I(deep(b, h), ds)["auc_mean_repeats"])
res["best_backbone"] = win
res["rad_dino_wins"] = sum(v == "rad_dino" for v in win.values())
res["rad_dino_montgomery_svm"] = [I("rad_dino/svm_rbf", "montgomery")["auc_mean_repeats"],
                                  I("rad_dino/svm_rbf", "montgomery")["auc_sd_repeats"]]
res["rad_dino_vs_fusion_sig"] = [r for h in fusion_tests for r in fusion_tests[h]
                                 if r["backbone"] == "rad_dino" and r["significant"]]
inputs = json.loads((agg / "inputs.json").read_text())
res["n_inputs"] = len(inputs)
res["n_frozen_runs"] = sum("_fz_" in n for n in inputs)
res["n_hc_runs"] = sum("_hc_" in n for n in inputs)
res["n_ckpt"] = sum(1 for p in runs_root.rglob("*") if p.suffix in (".pt", ".pth", ".ckpt"))
res["finetune_rows"] = len(R["finetune_reference"])

Path(out).write_text(json.dumps(res, indent=1, default=float))
print("wrote", out)
