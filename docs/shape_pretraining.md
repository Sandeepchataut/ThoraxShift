# Shape-Context Transformer: GPU runbook

Self-supervised pretraining of the Shape-Context Transformer on a large unlabelled chest X-ray
collection, then evaluation on the TB datasets. Every step is a repository script; every output is a
run directory that records the commit, environment and configuration.

| Step | Script | Where | Approx. need |
|---|---|---|---|
| 0 | environment | GPU machine | 10 min |
| 1 | `build_pretrain_tokens.py` | GPU (segmentation) + CPU cores (tokens) | a few hours for ~112k images; ~6 GB output |
| 2 | `check_pretrain_overlap.py` | any machine with the evaluation data package | minutes |
| 3 | `pretrain_shape_mpm.py` | GPU | hours; resumable |
| 4 | `pilot_shape_transformer.py --pretrained` | GPU or CPU | ~1 h on GPU |

## 0. Environment (Linux + CUDA, e.g. a Kaggle notebook, a cluster node or a cloud GPU)

```bash
git clone https://github.com/Sandeepchataut/ThoraxShift.git && cd ThoraxShift
git checkout <PUSHED_COMMIT_SHA>                     # the commit the runs will cite
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
export TBSHIFT_DATA=/path/to/data                    # manifests/, prepared/, masks/ of the evaluation sets
export TBSHIFT_RUNS=/path/to/runs                    # where run directories are written
python -m pytest -q                                  # must pass before any run
```

## 1. Unlabelled pretraining collection → shape tokens

NIH ChestX-ray14 (frontal PA/AP views). On Kaggle, attach the dataset `nih-chest-xrays/data` as an
input; elsewhere download it from the NIH Clinical Center release. Check its terms of use before
running. No label from this collection is ever read.

```bash
python scripts/build_pretrain_tokens.py \
    --images /kaggle/input/data \
    --metadata /kaggle/input/data/Data_Entry_2017.csv \
    --out $TBSHIFT_DATA/pretrain/nih14 \
    --device cuda --batch 32 --jobs -1
```

Resumable: finished chunks are kept, so rerunning the same command continues. To split across
machines or GPUs, run with `--shard 0/2` on one and `--shard 1/2` on the other into the same `--out`.

## 2. Overlap check (blocking)

Proves that no Shenzhen, Montgomery or TBX11K image is in the pretraining set, and writes the
exclusion list that step 3 requires.

```bash
python scripts/check_pretrain_overlap.py \
    --pretrain $TBSHIFT_DATA/pretrain/nih14 \
    --datasets shenzhen montgomery tbx11k --write-exclude
```

Only `phash.npy`, `thumb.npy`, `image_id.npy` and `meta.json` of each chunk are needed for this step,
so it can also run on a CPU machine after copying those small files.

## 3. Masked point pretraining

```bash
python scripts/pretrain_shape_mpm.py --tokens $TBSHIFT_DATA/pretrain/nih14 --device cuda
```

Defaults: 100 epochs, batch 256, AdamW (lr 1e-3, weight decay 0.05), 5 warm-up epochs then cosine,
40% of points hidden, encoder width 128, depth 4, 4 heads; fp16 autocast on the GPU. The run directory
receives `log.jsonl` (training and held-out loss per epoch), `last.pt` after every epoch, and
`encoder.pt` at the end.

If the session ends early, continue with the same arguments plus
`--resume $TBSHIFT_RUNS/<run_id>_pretrain_shape_mpm`. A resume with different settings is refused.

## 4. Evaluation with the pretrained encoder

```bash
python scripts/pilot_shape_transformer.py --device cuda \
    --pretrained $TBSHIFT_RUNS/<run_id>_pretrain_shape_mpm/encoder.pt
```

Runs the shape-context SVM, the transformer from scratch and the pretrained transformer on the same
edge points: in-domain (5-fold) and across datasets with the decision threshold fixed on the source.

## What to send back

The whole run directories of steps 2, 3 and 4 (without `last.pt`), and the `manifest_shard*.json`
files from step 1.
