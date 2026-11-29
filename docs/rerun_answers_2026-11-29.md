# Answers on the benchmark run: clean rerun of 28–29 November 2026

These answers cover the six points raised about the 11 October run. They use the clean rerun of
28–29 November 2026 and compare it with the 11 October run. The 11 October run is archived on the
HPC in `/home/gnimpieba_lab/shared/CS_Team/Anup/ThoraxShift_archive_run20261011/`.

Summary: every cross-dataset number is identical to the 11 October run. Only some in-domain AUCs
changed, because of the fix described in point 5.

## 1. Run folders

> **Question 1.** The run folders. Please send the complete outputs/runs/ from the 2026-10-11 run, plus outputs/figures/. This includes the aggregation run, all the individual runs it read, the shortcut probe and the segmentation run.

**Answer.**

The new run replaces the 11 October run.

- `outputs/runs/` holds 862 folders (108 MB):
  - Aggregation: `20261129T070011Z_aggregate_benchmark`. It is complete and reads 858 runs, all
    present.
  - Shortcut probe: `20261129T053541Z_shortcut_probe_shenzhen-montgomery-tbx11k`.
  - Segmentation: `20261128T083214Z_segmentation_dice_montgomery`. There is now one segmentation
    run. Its values are the same as before: mean Dice 0.867, median 0.868, minimum 0.794,
    recall 0.954, precision 0.795, no empty masks.
  - Dataset audit: `20261128T095314Z_audit_shenzhen-montgomery-tbx11k`.
- `outputs/figures/` (616 KB) holds figures B1–B8 as PDF and SVG. The pipeline does not produce
  `fig1_pipeline`, so it is not included.

## 2. Clean rerun

> **Question 2.** A clean rerun. The aggregation records uncommitted changes at 3440d14. Once the code fixes are merged, could you rerun from that clean commit so the numbers can be reproduced?

**Answer.**

The clean rerun is done.

- All 862 runs, all 72 feature caches and the aggregation record commit `51bb4cc` with no
  uncommitted changes.
- The earlier "uncommitted changes" flag came only from untracked files: the job scripts and the
  Slurm logs in the repository root. The HPC checkout had no edits to tracked files.
- The job scripts for this run, and their logs, are outside the repository, in
  `/home/gnimpieba_lab/shared/CS_Team/Anup/ThoraxShift_jobs/`.

The rerun reproduces the 11 October run:

- All 621 cross-dataset AUCs are identical, to the last digit. This includes the MLP and
  attention-pooling heads.
- All 147 size-matched AUCs are identical.
- The 72 primary-endpoint comparisons and the 48 contrasts have identical differences and
  identical significance.
- Only the in-domain AUCs of the grid-searched heads changed (see point 5).

Caveats:

- Commit `51bb4cc` is on the fork's `newModels` branch. Pull request
  [Sandeepchataut/ThoraxShift#2](https://github.com/Sandeepchataut/ThoraxShift/pull/2), which
  brings it into upstream, is not merged yet.
- The `nan_to_num` fix is not merged and is not in this run. Point 4 explains why it should not
  change the numbers.

## 3. Size-matched runs

> **Question 3.** The size-matched runs. Did the size-matched cross-dataset runs happen? They aren't in the summary.

**Answer.**

The size-matched runs were done: 147 runs (49 models × 3 pairs), all with status OK. They are in
`tables/transfer_gap_size_matched.csv`. The summary now includes them in section 9.1 of
`docs/results_summary.md`. The averages below cover all 49 models.

| Pair | Source size (size-matched) | Mean AUC, full source | Mean AUC, size-matched | Mean change | Models that got worse |
|---|---|---|---|---|---|
| TBX11K → Shenzhen | 529 | 0.749 | 0.745 | −0.004 | 27 of 49 |
| Shenzhen → Montgomery | 110 | 0.798 | 0.738 | −0.059 | 44 of 49 |
| TBX11K → Montgomery | 110 | 0.755 | 0.698 | −0.056 | 39 of 49 |

- With Shenzhen as the target, reducing the TBX11K source to 529 images makes almost no difference.
- With Montgomery as the target, reducing the source to 110 images costs about 0.06 AUC. So part of
  the advantage of a large source is its size.
- The full-source AUC is inside the size-matched 95% CI for 33, 37 and 30 of the 49 models,
  respectively.
- FUSION, full source → size-matched: 0.685 → 0.720 (TBX11K → Shenzhen), 0.482 → 0.511
  (Shenzhen → Montgomery), 0.637 → 0.444 (TBX11K → Montgomery).
- The best size-matched model is RAD-DINO + attention pooling: 0.917 for TBX11K → Shenzhen and
  0.920 for Shenzhen → Montgomery.

## 4. `--amp`

> **Question 4.** --amp. Did any feature-extraction job use --amp? There's a bug where nan_to_num hides non-finite values, so I need to know.

**Answer.**

No feature-extraction job used `--amp`.

- None of the 12 extraction commands used it.
- All 72 caches record `amp: false`, that is, full fp32 on CUDA.
- The fine-tuning stage, which uses AMP by default, was not run.
- All 72 pooled-feature caches were scanned for values that `nan_to_num` would leave. There are no
  values above 1e30 (a replaced infinity) and no all-zero rows (a fully replaced NaN vector).
- A single NaN replaced by 0 cannot be ruled out completely, but in fp32 it is very unlikely.

## 5. RAD-DINO on Montgomery

> **Question 5.** RAD-DINO on Montgomery. With the RBF-SVM head it shows 0.834 ± 0.107 across repeats but 0.919 on repeat 0. Do you know why the spread is that wide?

**Answer.**

The wide spread was an artefact of how scores from different folds were combined. It is now fixed.

**Cause.** The in-domain AUC is computed on the out-of-fold scores of all five folds, pooled
together. In some folds, the inner search chose C = 0.01. With that value, the RBF-SVM gives
nearly the same score to every image in the fold (spread about 0.002). That fold then lands as a
block at the bottom or top of the pooled ranking, although its own AUC is 0.82–0.84.

**Fix.** Each fold's scores are rescaled by a logistic (Platt) fit learned on that fold's own
training data. The rescaling never reorders images within a fold, and the pre-registered search
grid is unchanged. The fix is recorded as a dated amendment in `analysis_plan.md`.

The results with the largest change:

| Model (Montgomery) | Before: mean ± SD (repeat 0) | After: mean ± SD (repeat 0) |
|---|---|---|
| RAD-DINO / RBF-SVM, lung mask | 0.834 ± 0.107 (0.919) | **0.879 ± 0.045** (0.914) |
| RAD-DINO / RBF-SVM, no mask | 0.787 ± 0.076 (0.908) | 0.868 ± 0.040 (0.898) |
| ViT-S + FUSION / RBF-SVM | 0.819 ± 0.050 (0.853) | 0.843 ± 0.010 (0.833) |
| EfficientNet-B0 + FUSION / RBF-SVM | 0.818 ± 0.056 (0.861) | 0.838 ± 0.021 (0.837) |
| ResNet-50 / RBF-SVM | 0.765 ± 0.048 (0.804) | 0.787 ± 0.015 (0.803) |
| Swin-T / RBF-SVM | 0.656 ± 0.052 (0.731) | 0.697 ± 0.022 (0.726) |

Scope of the change:

- Montgomery, grid-searched heads (48 results): the mean SD across repeats dropped from 0.033 to
  0.022. The mean AUC rose by 0.009 on average and by 0.081 at most. Repeat 0 moved by up to 0.068.
- Shenzhen and TBX11K: changes of 0.004 or less.
- MLP and attention-pooling heads: unchanged.

Effects on later analyses:

- Primary endpoint and contrasts: unchanged.
- TBX11K model selection: the model selected by in-domain AUC changed from RAD-DINO + logistic
  regression to RAD-DINO + RBF-SVM. Their in-domain AUCs are effectively tied (0.99806 and
  0.99807).
  - TBX11K → Shenzhen: the deep model's AUC changes from 0.881 to 0.875, and its difference from
    FUSION from −0.196 to −0.190. The difference is still significant.
  - TBX11K → Montgomery: the difference changes from −0.199 to −0.197. This pair is descriptive
    only.
- Transfer gaps (in-domain AUC minus cross-dataset AUC) shift by up to 0.068. The number of
  significant FUSION-versus-deep gap differences (bootstrap p < 0.05) drops from 57 to 55. These
  two are no longer significant:
  - XRV-DenseNet-121, Shenzhen → Montgomery: p changes from 0.04 to 0.07.
  - ResNet-18, TBX11K → Montgomery: p changes from 0.044 to 0.096.

## 6. Extra runs

> **Question 6.** Extra runs, if you have GPU time:
> - the full fine-tuning ablation (--with-finetune, DenseNet-121);
> - DINOv2 and RAD-DINO at 224 px, to match the input resolution of the other models.

**Answer.**

The extra runs are not done yet.

- Fine-tuning ablation (`--with-finetune`, DenseNet-121): it can run as is. It needs
  `--stages finetune --with-finetune` in a GPU job, about 4–7 T4-hours per configuration.
- DINOv2 and RAD-DINO at 224 px: a small code change is needed first. The backbone list fixes their
  input size at 518 px, and for RAD-DINO a check rejects any other size. The change is to add
  separate 224 px entries for these models.
