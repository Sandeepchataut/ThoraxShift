# ThoraxShift: summary of the experiment results

This document gives the results of the full clean run that completed on 2026-11-29 (commit `51bb4cc`).
The text uses ASD-STE100 Simplified Technical English.

## 1. Purpose of the comparison

The study compares three types of image features for tuberculosis (TB) screening on chest X-rays:

- Hand-crafted features.
- Features from convolutional neural networks (CNNs).
- Features from newer architectures: transformers and self-supervised models.

Each model learns and is tested on the same dataset (in-domain).
This summary gives the in-domain results first.
Section 9 gives the cross-dataset results as secondary data.

### 1.1 Models

| Group (code name) | Models |
|---|---|
| Hand-crafted | Shape context (SC), LBP, GLCM, Gabor, HOG, and FUSION (all five together) |
| ImageNet CNN (`cnn_in1k`) | ResNet-18, ResNet-50, DenseNet-121, EfficientNet-B0, ConvNeXt-T |
| ImageNet transformer (`vit_in1k`) | Swin-T, ViT-S, ViT-B |
| Self-supervised, natural images (`ssl_natural`) | DINOv2 ViT-S/14, DINOv2 ViT-B/14 |
| Chest X-ray pretrained (`cxr`) | DenseNet-121 (TorchXRayVision), RAD-DINO ViT-B/14 |

All deep backbones are frozen. Only a classifier head learns from the data. This is the usual method of transfer learning for small medical datasets.
There are four heads: RBF-SVM, logistic regression, MLP, and attention pooling.
The hand-crafted models use an RBF-SVM. This is the same classifier and the same search grid as the deep RBF-SVM head.

### 1.2 Datasets

| Dataset | Images | TB | Normal | Note |
|---|---|---|---|---|
| Shenzhen | 662 | 336 | 326 | NLM set |
| Montgomery | 138 | 58 | 80 | NLM set. Small set, so the confidence intervals are wide. |
| TBX11K | 4600 | 800 | 3800 | Train and validation splits only. TB = active and latent TB. Healthy = normal. Sick but not TB = removed. |

### 1.3 Method of evaluation

- The inputs are lung-masked unless this document gives a different mask.
- In-domain evaluation uses stratified 5-fold cross-validation. Shenzhen and Montgomery have 5 repeats. TBX11K has 2 repeats.
- The metric is the area under the ROC curve (AUC). The in-domain AUC uses the out-of-fold scores of all 5 folds together.
- Heads with a hyperparameter search (RBF-SVM, logistic regression, and the hand-crafted models) get one more step. Before the folds are put together, the scores of each fold are calibrated with a Platt fit on the training part of that fold. This step does not change the order of the images in a fold. It puts all folds on the same scale. Section 13 gives the reason for this step. The MLP and attention-pooling heads have no search, so they do not have this step.
- Tables with "mean ± SD" give the mean and standard deviation over the repeats.
- Paired tests use repeat 0. They use the out-of-fold scores of the same images.
- The paired test is a DeLong test and a paired stratified bootstrap with 2000 resamples. The tests use Holm correction.
- In this document, "significant" means two conditions: the Holm-corrected DeLong p is less than 0.05, and the bootstrap 95% CI does not include 0.

## 2. Status of the run

All jobs completed. No job stopped because of an error. All runs started from a clean commit.

| Job | Result |
|---|---|
| `prep.sh` (job 1338962) | Data check, image preparation, lung segmentation, audit, the 6 hand-crafted feature caches, and weight download completed in 3.6 h. |
| `handcrafted.sh` (job 1338963) | 66 of 66 hand-crafted runs completed in 1.3 h. |
| `deep.sh` (job 1338964) | 805 of 805 jobs completed in 18.9 h: 12 deep feature extractions, 792 frozen-backbone runs, and the shortcut probe. |
| `aggregate.sh` (job 1338965) | The aggregation and the figures completed. |

- The final aggregation uses 858 runs: `outputs/runs/20261129T070011Z_aggregate_benchmark/`. The result is complete.
- The figures are in `outputs/figures/`.
- Lung segmentation on Montgomery has a mean Dice of 0.867 against the manual masks. The median Dice is 0.868. The minimum Dice is 0.794. No dataset has an empty mask.
- The prep job calculated the hand-crafted feature caches one time, before the two experiment jobs started. Thus the two jobs used the same caches.
- All 862 run folders, all 72 deep feature caches, and the aggregation record commit `51bb4cc` with `git_dirty: false`.
- No feature extraction used mixed precision (`--amp`). All 72 deep feature caches record `amp: false`.

## 3. Main result: hand-crafted FUSION against frozen deep features

In-domain, FUSION is equal to or better than the frozen deep features in 143 of 144 paired comparisons. One deep model is significantly better than FUSION: RAD-DINO with attention pooling on Shenzhen. This result is at the limit of significance (see the note after the table).

There are 144 paired comparisons: 12 backbones, 4 heads, and 3 datasets.

| Head | Deep model significantly better | FUSION significantly better | No significant difference |
|---|---|---|---|
| RBF-SVM | 0 | 16 | 20 |
| Logistic regression | 0 | 14 | 22 |
| MLP | 0 | 20 | 16 |
| Attention pooling | 1 | 17 | 18 |
| **Total** | **1** | **67** | **76** |

The Holm family is 36 comparisons for each head.

Note: RAD-DINO with attention pooling on Shenzhen has an AUC of 0.961. FUSION has 0.931. The difference is +0.030 (bootstrap 95% CI +0.012 to +0.048). The Holm-corrected p is 0.046. This p is near the limit of 0.05. Thus this result is not strong.

### 3.1 FUSION against each backbone, RBF-SVM head (same classifier)

The values are AUC on repeat 0. "Diff" is deep minus FUSION. A negative diff shows that FUSION is better.

| Backbone | Shenzhen (FUSION 0.931) | Montgomery (FUSION 0.807) | TBX11K (FUSION 0.998) |
|---|---|---|---|
| ResNet-18 | 0.900 (−0.031)* | 0.767 (−0.041) | 0.980 (−0.018)* |
| ResNet-50 | 0.909 (−0.022) | 0.803 (−0.004) | 0.986 (−0.012)* |
| DenseNet-121 | 0.904 (−0.027) | 0.829 (+0.022) | 0.992 (−0.006)* |
| EfficientNet-B0 | 0.901 (−0.031)* | 0.791 (−0.016) | 0.990 (−0.008)* |
| ConvNeXt-T | 0.905 (−0.027) | 0.692 (−0.115) | 0.992 (−0.006)* |
| Swin-T | 0.889 (−0.043)* | 0.726 (−0.081) | 0.990 (−0.008)* |
| ViT-S | 0.884 (−0.048)* | 0.854 (+0.047) | 0.985 (−0.013)* |
| ViT-B | 0.896 (−0.035)* | 0.687 (−0.120) | 0.991 (−0.006)* |
| DINOv2 ViT-S/14 | 0.915 (−0.016) | 0.851 (+0.044) | 0.995 (−0.003) |
| DINOv2 ViT-B/14 | 0.897 (−0.035)* | 0.735 (−0.072) | 0.996 (−0.001) |
| DenseNet-121 (CXR) | 0.900 (−0.031)* | 0.836 (+0.029) | 0.994 (−0.004)* |
| RAD-DINO ViT-B/14 | 0.953 (+0.022) | 0.914 (+0.107) | 0.998 (+0.000) |

\* = significant.

- With the RBF-SVM head, RAD-DINO is the only backbone with a higher AUC than FUSION on both Shenzhen and Montgomery. These differences are not significant after Holm correction. On Montgomery, the Holm-corrected p is 0.092.
- On Montgomery, four other backbones also have a higher AUC than FUSION: DenseNet-121, ViT-S, DINOv2 ViT-S/14, and DenseNet-121 (CXR). These differences are not significant.
- On Shenzhen and TBX11K, FUSION is significantly better than most ImageNet CNNs and ImageNet transformers.
- On Montgomery, no difference is significant because the dataset is small.

### 3.2 Best model on each dataset (mean over repeats)

The best model is the best single model (deep or hand-crafted, without the hybrid models). The rank of FUSION is its rank in all 66 lung-masked models: 48 deep models, 12 hybrid models, and 6 hand-crafted models.

| Dataset | Best model | AUC | FUSION AUC | Rank of FUSION |
|---|---|---|---|---|
| Shenzhen | RAD-DINO / attention pooling | 0.964 ± 0.004 | 0.929 ± 0.004 | 11 of 66 |
| Montgomery | RAD-DINO / attention pooling | 0.920 ± 0.012 | 0.823 ± 0.009 | 25 of 66 |
| TBX11K | RAD-DINO / RBF-SVM | 0.998 ± 0.000 | 0.998 ± 0.000 | 15 of 66 (at the ceiling) |

Note: on TBX11K, 33 of the 66 models have 0.99 or more, so the ranks on TBX11K have no meaning. On TBX11K, RAD-DINO with RBF-SVM, attention pooling, and logistic regression have the same AUC to 3 decimal places.

## 4. CNNs against newer architectures

### 4.1 Mean in-domain AUC for each group

The values are the mean and the maximum over all backbones and heads in the group.

| Group | Shenzhen mean / max | Montgomery mean / max | TBX11K mean / max |
|---|---|---|---|
| ImageNet CNN | 0.899 / 0.915 | 0.780 / 0.831 | 0.984 / 0.993 |
| ImageNet transformer | 0.885 / 0.900 | 0.748 / 0.851 | 0.987 / 0.991 |
| Self-supervised, natural | 0.914 / 0.947 | 0.796 / 0.850 | 0.994 / 0.997 |
| Chest X-ray pretrained | 0.922 / 0.964 | 0.854 / 0.920 | 0.991 / 0.998 |
| Hand-crafted FUSION | 0.929 | 0.823 | 0.998 |

- On Shenzhen and Montgomery, the ImageNet transformers have the lowest mean AUC. They are not better than the ImageNet CNNs.
- The self-supervised and chest X-ray groups have a higher mean AUC than the ImageNet groups.
- The high group mean of the chest X-ray group comes from RAD-DINO. The chest X-ray DenseNet-121 is not better than the ImageNet DenseNet-121 (see 4.2).
- The mean of each deep group is lower than FUSION on Shenzhen and TBX11K. On Montgomery, the mean of the chest X-ray group (0.854) is higher than FUSION (0.823).

### 4.2 Pre-specified paired contrasts (in-domain)

There are 8 pre-specified contrasts (model a against model b). Each contrast is tested on 3 datasets with 2 heads. The heads are RBF-SVM and attention pooling. The Holm family is 24 comparisons for each head.

| Contrast | Question | Significant results | Conclusion |
|---|---|---|---|
| ResNet-50 vs ViT-S | CNN against plain transformer, about 25M parameters | 1 of 6: ViT-S is better on TBX11K, attention pooling (diff −0.013) | No consistent difference |
| ConvNeXt-T vs Swin-T | Modern CNN against hierarchical transformer, about 28M parameters | 0 of 6 | No difference |
| ViT-B vs DINOv2-B | Supervised against self-supervised pretraining | 1 of 6: DINOv2-B is better on Shenzhen, attention pooling (diff −0.046) | Small advantage for self-supervised pretraining |
| DINOv2-B vs RAD-DINO | Natural-image against chest X-ray self-supervised pretraining | 3 of 6: RAD-DINO is better on Shenzhen, SVM (−0.056); Montgomery, SVM (−0.178); Montgomery, attention pooling (−0.140) | Chest X-ray self-supervised pretraining helps |
| DenseNet-121 vs DenseNet-121 (CXR) | ImageNet against supervised chest X-ray pretraining | 1 of 6: the ImageNet model is better on TBX11K, attention pooling (diff +0.014) | Supervised chest X-ray pretraining does not help |
| ResNet-18 vs ResNet-50 | Model size | 0 of 6 | Size has no effect |
| ViT-S vs ViT-B | Model size | 1 of 6: ViT-S is better on Montgomery, SVM (diff +0.167) | The larger model is not better |
| DINOv2-S vs DINOv2-B | Model size | 0 of 6 | Size has no effect |

Thus:

1. The architecture type (CNN or transformer) has no consistent effect on in-domain AUC.
2. A larger model does not give a higher AUC. On Montgomery, the smaller ViT-S is significantly better than ViT-B.
3. The type of pretraining has a larger effect than the architecture. Self-supervised pretraining on chest X-rays (RAD-DINO) gives the best deep features.

## 5. Classifier heads

The values are the mean in-domain AUC over the 3 datasets and all backbones in the group.

| Group | Attention pooling | Logistic regression | MLP | RBF-SVM |
|---|---|---|---|---|
| ImageNet CNN | 0.881 | 0.893 | 0.887 | 0.889 |
| ImageNet transformer | 0.866 | 0.882 | 0.867 | 0.878 |
| Self-supervised, natural | 0.902 | 0.910 | 0.897 | 0.898 |
| Chest X-ray pretrained | 0.917 | 0.926 | 0.925 | 0.922 |

- The differences between the heads are small. They are 0.016 or less in each group.
- Logistic regression has the highest mean in each group.
- Attention pooling gives the best single results with RAD-DINO: 0.964 on Shenzhen and 0.920 on Montgomery.
- The choice of head is less important than the choice of backbone.

## 6. Individual hand-crafted features

The values are the mean over the repeats.

| Feature | Shenzhen | Montgomery | TBX11K |
|---|---|---|---|
| Gabor | 0.915 | 0.795 | 0.991 |
| LBP | 0.889 | 0.761 | 0.990 |
| HOG | 0.880 | 0.785 | 0.981 |
| GLCM | 0.879 | 0.754 | 0.982 |
| Shape context | 0.748 | 0.626 | 0.932 |
| **FUSION (all five)** | **0.929** | **0.823** | **0.998** |

- FUSION is better than each single feature on all three datasets.
- Gabor is the best single feature. Shape context is the weakest feature.
- On Shenzhen, Gabor alone (0.915) is better than the mean of each deep group, except the chest X-ray group.

## 7. Hybrid models (backbone + FUSION)

A hybrid model adds the five hand-crafted feature blocks to the deep features. It uses an RBF-SVM. The values are the mean over the repeats.

| Dataset | Hybrid better than its backbone alone | Mean gain over the backbone | Mean difference to FUSION alone |
|---|---|---|---|
| Shenzhen | 11 of 12 | +0.025 | +0.002 |
| Montgomery | 9 of 12 | +0.052 | +0.014 |
| TBX11K | 12 of 12 | +0.008 | +0.001 |

- In-domain, the hybrid model is better than the backbone alone.
- The hybrid model is almost the same as FUSION alone. The largest mean difference is +0.014, on Montgomery.
- Cause: the code gives each feature block the same weight in the RBF kernel. Thus the deep block is 1 of 6 blocks. The five hand-crafted blocks control the kernel distance.
- The hybrid results thus show the hand-crafted features. They do not show a combination with equal contributions.

## 8. Lung mask against full image (in-domain)

The values are AUC with the lung mask minus AUC without a mask (RBF-SVM for the 12 backbones, and FUSION; mean over repeats).

- Shenzhen: the difference is between −0.017 and +0.013 for all models.
- TBX11K: the difference is between −0.016 and −0.001 for all models.
- Montgomery: the difference is between −0.155 and +0.056. This dataset is small, so these values are not stable.

The lung mask has a very small effect on in-domain AUC.

## 9. Cross-dataset results (secondary)

These results are not the purpose of the study. They are here because the pipeline calculated them.

- The pre-registered primary endpoint has 48 comparisons. These are 4 transfer pairs and 12 backbones, FUSION against deep, RBF-SVM. Of these, 28 are significant: 23 show that the deep model is better, and 5 show that FUSION is better.
- FUSION transfers badly. The mean cross-dataset AUC is 0.628. On Montgomery → TBX11K, the AUC is 0.422. On Shenzhen → Montgomery, the AUC is 0.482. Both values are below chance.
- LBP and GLCM cause most of this problem. For example, on Montgomery → TBX11K, LBP has 0.130 and GLCM has 0.220. HOG alone transfers well, with a mean of 0.778.
- RAD-DINO with attention pooling has the best cross-dataset result: a mean of 0.935 over the six pairs.
- A decision threshold set on the source dataset does not transfer. With FUSION, the specificity is 0 on 3 of the 6 pairs: all normal images are classified as TB. 52% of the deep models (151 of 288) have a sensitivity or a specificity below 0.5 on the target dataset.

### 9.1 Size-matched cross-dataset runs

A size-matched run trains on a random stratified subset of the source dataset. The subset has the same size as the training part of one in-domain fold on the target dataset. This shows how much of a cross-dataset result comes from the size of the source dataset.

There are 147 size-matched runs: 49 models and 3 pairs. All runs completed. The values are AUC on repeat 0, mean over the 49 models.

| Pair | Source images (size-matched) | Mean AUC, full source | Mean AUC, size-matched | Mean change | Models with a lower AUC |
|---|---|---|---|---|---|
| TBX11K → Shenzhen | 529 | 0.749 | 0.745 | −0.004 | 27 of 49 |
| Shenzhen → Montgomery | 110 | 0.798 | 0.738 | −0.059 | 44 of 49 |
| TBX11K → Montgomery | 110 | 0.755 | 0.698 | −0.056 | 39 of 49 |

- When the target is Shenzhen, a smaller TBX11K source (529 images) has almost no effect.
- When the target is Montgomery, a source of 110 images decreases the AUC by approximately 0.06. Thus a part of the advantage of a large source dataset comes from its size.
- The full-source AUC is in the 95% CI of the size-matched AUC for 33, 37, and 30 of the 49 models, in the order of the table.
- FUSION, full source against size-matched: 0.685 against 0.720 (TBX11K → Shenzhen), 0.482 against 0.511 (Shenzhen → Montgomery), and 0.637 against 0.444 (TBX11K → Montgomery).
- RAD-DINO with attention pooling has the best size-matched AUC on TBX11K → Shenzhen (0.917) and on Shenzhen → Montgomery (0.920). On TBX11K → Montgomery, DenseNet-121 with MLP has the best size-matched AUC (0.804).
- The size-matched results are in `tables/transfer_gap_size_matched.csv` of the aggregation run.

## 10. Cautions

Read these points before you use the results.

1. **TBX11K is at the ceiling.** FUSION has 0.998. Gabor features alone have 0.991. Many deep models have 0.99 or more. TBX11K thus cannot show differences between the models.
2. **A probe can identify the dataset of each image.** A dataset-identification probe has a balanced accuracy of 0.95 or more for 184 of the 216 probe results. It has this accuracy also with lung masks, and also within one class (TB only or normal only). All 216 probe results are significant (permutation p < 0.005, 200 permutations). The datasets thus have strong differences that are not related to TB. These differences can also exist between the TB and healthy images in one dataset. The very high TBX11K AUC can be an example of this.
3. **Montgomery is small (n = 138).** The confidence intervals are wide. Some of the large differences on Montgomery (for example ViT-S against ViT-B, +0.167) are not reliable.
4. **The input resolution is not the same for all models.** The DINOv2 and RAD-DINO models use 518 px. The other models use 224 px. Some of the advantage of these models can come from the resolution.
5. **The optional full fine-tuning ablation did not run.** This is the planned design. Each deep model is a frozen backbone with a trained classifier head (792 trained runs). The pipeline also has an optional ablation that trains all layers of DenseNet-121. This ablation runs only with `--with-finetune`. The jobs did not use this flag. Thus `tables/finetune_reference.csv` is empty.
6. **The folder has no model checkpoint files.** A search for `.pt`, `.pth` and `.ckpt` files found none.
7. **The in-domain paired tests are not in the aggregation output.** The aggregation script tests only cross-dataset comparisons. The tests in sections 3 and 4.2 were calculated for this summary with `scripts/summary_numbers.py`. This script also calculates all other numbers in this document. The method is the same as the aggregation: `tbshift.eval.metrics.auc_difference` on the run directories listed in `inputs.json` of the aggregation run. The repeat-0 folds are the same for the hand-crafted runs and the deep runs.
8. **TBX11K labels.** The "sick but not TB" class is not in the data. A different label rule can change the TBX11K results.
9. **One significant result is at the limit.** RAD-DINO with attention pooling on Shenzhen is significantly better than FUSION with a Holm-corrected p of 0.046. In the 11 October run, the same comparison had p = 0.056 and was not significant. Do not use this one result as strong evidence.

## 11. Conclusions

1. For in-domain TB classification, hand-crafted FUSION features are equal to or better than frozen deep features in 143 of 144 paired comparisons. The only exception is RAD-DINO with attention pooling on Shenzhen (+0.030), and this result is at the limit of significance.
2. Newer architectures are not better than CNNs. On Shenzhen and Montgomery, the ImageNet transformers (Swin-T, ViT-S, ViT-B) have the lowest mean AUC of all groups. ConvNeXt-T and Swin-T have no difference.
3. A larger model is not better. ResNet-50 is not better than ResNet-18. DINOv2-B is not better than DINOv2-S. ViT-B is worse than ViT-S on Montgomery with the RBF-SVM head.
4. The pretraining data is the most important factor for deep features. RAD-DINO (self-supervised on chest X-rays) is the best backbone in all 12 combinations of dataset and head. On Montgomery with the RBF-SVM head, it has 0.879 ± 0.045. But in-domain, RAD-DINO is significantly better than FUSION in only 1 of 12 comparisons.
5. Supervised pretraining on chest X-rays (TorchXRayVision DenseNet-121) gives no advantage over ImageNet pretraining.
6. The head type has a small effect. The backbone and its pretraining have a larger effect.

## 12. Source files

| Content | Location |
|---|---|
| Aggregation summary | `outputs/runs/20261129T070011Z_aggregate_benchmark/summary.md` |
| All tables (CSV and LaTeX) | `outputs/runs/20261129T070011Z_aggregate_benchmark/tables/` |
| Shortcut probe | `outputs/runs/20261129T053541Z_shortcut_probe_shenzhen-montgomery-tbx11k/` |
| Segmentation Dice | `outputs/runs/20261128T083214Z_segmentation_dice_montgomery/` |
| Figures | `outputs/figures/` |
| Per-job logs | `outputs/logs/` |
| Slurm job scripts and logs (on the HPC) | `/home/gnimpieba_lab/shared/CS_Team/Anup/ThoraxShift_jobs/` |
| Answers on this run | `docs/rerun_answers_2026-11-29.md` |

The job scripts and Slurm logs in the repository root (`prep.sh`, `handcrafted.sh`, `deep.sh`, and the `.out` and `.err` files of jobs 1300821, 1300920 and 1300921) are from the 11 October run. They are kept as a record. This run did not use them.

## 13. Changes from the 11 October run

The run of 11 October 2026 had uncommitted changes (`git_dirty: true` at commit `3440d14`). This run repeats the full pipeline from a clean commit. It also includes one correction.

**Correction: score scale of the folds.** The in-domain AUC uses the out-of-fold scores of all 5 folds together. In some folds, the inner search selected C = 0.01 for the RBF-SVM. With this value, the SVM gives almost the same score to all images in the fold. When the folds are put together, such a fold goes to the bottom or the top of the order. This decreased the AUC, although the AUC in the fold was correct. The correction calibrates the scores of each fold before the folds are put together (see 1.3). The search grids did not change. `docs/analysis_plan.md` records this change as an amendment.

Effects:

- All 621 cross-dataset AUCs and all 147 size-matched AUCs are the same as in the 11 October run. The primary endpoint (section 9) did not change.
- Only the in-domain AUCs of the heads with a search changed. Most of the changes are on Montgomery. Example: RAD-DINO with RBF-SVM on Montgomery changed from 0.834 ± 0.107 to 0.879 ± 0.045.
- Changes in this document:
    - Section 3: one deep model is now significantly better than FUSION (RAD-DINO with attention pooling on Shenzhen). Before, there were none. The FUSION scores changed, so the comparison changed.
    - Section 4.2: DINOv2-S against DINOv2-B on Montgomery is no longer significant.
    - Section 11: RAD-DINO is now the best backbone in all 12 combinations. Before, the exception was Montgomery with the RBF-SVM head. The low result of that combination came from the score-scale problem.
