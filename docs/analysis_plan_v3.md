# Analysis plan v3: Shape-Context Transformer and masked point pretraining

Status: **frozen at git tag `plan-v3`** (pushed to the public repository before any run of
`scripts/shape_study.py` or `scripts/pretrain_shape_mpm.py`). This plan adds to
[analysis_plan.md](analysis_plan.md) (v2), which still governs the benchmark. Any later change is
reported as a deviation.

## Background (why this study exists)
An exploratory pilot (`scripts/pilot_shape_transformer.py`, Shenzhen and Montgomery only, one seed,
transformer trained from scratch) compared a transformer over thoracic edge-point tokens with the
shape-context RBF-SVM on the same points. The go/no-go rule was written before the pilot ran: continue
only if the transformer had the higher target AUC on both cross-dataset pairs. It did. The pilot's
numbers are not results and are never reported as such.

## Research questions
1. **(Primary)** Does masked point pretraining on a large unlabelled chest X-ray collection improve
   the cross-dataset AUC of the Shape-Context Transformer over the same network trained from scratch?
2. Is the pretrained Shape-Context Transformer different in cross-dataset AUC from the shape-context
   RBF-SVM on the same edge points?
3. Does the from-scratch transformer differ from the shape-context SVM (confirmation of the pilot on
   three datasets and five seeds)?

## Data
- Evaluation: Shenzhen, Montgomery, TBX11K (train + val, TB vs healthy, sick-non-TB excluded),
  prepared and lung-segmented exactly as in v2 (512 × 512, CLAHE, same segmentation model).
- Images whose lung mask is empty or that yield fewer than 400 edge points cannot be tokenised. They
  are excluded from ALL models and listed with the reason (`images.json` in the run directory).
- Pretraining: NIH ChestX-ray14, frontal (PA/AP) views only. No label of this collection is read.
  Any pretraining image matching an evaluation image (63-bit DCT pHash Hamming distance ≤ 10 and
  64 × 64 thumbnail correlation ≥ 0.95) is excluded before pretraining (`exclude.json`).
- Cross-dataset near-duplicates among the evaluation sets are found with `scripts/audit_duplicates.py`
  (same criteria). Sensitivity analysis: all cross-dataset results recomputed with flagged target
  images removed.

## Representation (identical for the three models)
400 Canny (σ = 2) edge points in the 15-pixel-dilated lung region, per-image seed crc32(image_id);
per point a 5 × 12 log-polar shape-context histogram, normalised (row, col) and (cos 2φ, sin 2φ) of
the local edge orientation. No pixel intensity enters any model.

## Models (fixed)
| Name | Input | Model |
|---|---|---|
| `sc_svm` | 2 × 2-pooled shape-context vector | standardise → RBF-SVM, class-balanced, v2 grid (C, γ), inner 5-fold CV |
| `sc_transformer` | 400 point tokens | set transformer, width 128, depth 4, 4 heads, FF 256, dropout 0.1, token dropout 0.2, [CLS] logit; AdamW lr 3e-4, wd 0.05, batch 32, ≤ 100 epochs, early stopping (patience 15) on the AUC of a 15% stratified validation split of the training data; standardisation from training data |
| `sc_transformer_pretrained` | 400 point tokens | same network and training; encoder initialised from masked point pretraining; standardisation from the pretraining set |

**Masked point pretraining (fixed).** 40% of points hidden; the encoder sees the visible points; a
2-layer decoder (width 128) predicts each hidden point's shape-context histogram (cross-entropy) and
orientation (squared error) from its position. AdamW lr 1e-3, betas (0.9, 0.95), wd 0.05, batch 256,
5 warm-up epochs then cosine to 100 epochs, fp16 autocast, gradient clip 1.0, 2% of images held out
for the loss curve, seed 0. The encoder after the final epoch is used (no checkpoint selection).

## Protocols
- In-domain: stratified 5-fold outer CV per dataset (inner 5-fold CV for the SVM grid).
- Cross-dataset: all six ordered pairs; fit on the whole source, score every target image once;
  threshold = Youden's J on source out-of-fold scores, applied unchanged to the target.
- Seeds 0–4 for every model and setting (they set the CV splits and network initialisation). The
  **primary score of an image is the mean of its five seed scores**; the source threshold is computed
  on the mean of the five source out-of-fold score vectors. Per-seed AUCs are reported for stability.

## Endpoints and tests
Paired difference in target AUC on identical images, paired DeLong test confirmed by a paired
stratified bootstrap (2,000 resamples). Holm correction within each fixed family:
- **F1 (primary):** pretrained − scratch, six cross-dataset pairs (m = 6).
- **F2:** pretrained − SVM, six cross-dataset pairs (m = 6).
- **F3:** scratch − SVM, six cross-dataset pairs (m = 6).
- **F4 (secondary):** the three contrasts in-domain on three datasets (m = 9).

A difference is "significant" only if the Holm-adjusted DeLong p < 0.05 AND the bootstrap 95% CI
excludes 0; otherwise it is reported as not significant (or not robust if the two disagree).
Montgomery as a target (n = 138) is descriptive. Sensitivity and specificity at the source threshold
with Wilson 95% CIs are secondary.

Reporting: every pair is reported, in both directions; no single verdict that ignores the pattern.
A null primary result is reported as a null result.

## Rules
- Architecture, pretraining recipe, training schedule, seeds and families are fixed above. No target
  result is used to change them.
- Every reported number comes from the run directories of `scripts/shape_study.py` (and the
  pretraining run it cites by SHA-256 of `encoder.pt`), produced from a commit at or after
  `plan-v3` with a clean working tree.
