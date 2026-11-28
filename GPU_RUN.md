# GPU run: Shape-Context Transformer study

**If you were sent this repository to run the GPU experiments, this file is all you need.**
Run the numbered scripts in `gpu/` in order, 0 to 7. Do not run any other script in this repository.

---

## 1. What this study does (plain language)

**The problem.** AI models that detect tuberculosis (TB) on chest X-rays often work well at the hospital
whose images they were trained on and much worse at a new hospital (different scanners, settings,
patients). This project measures and tries to reduce that drop.

**The idea.** Instead of looking at pixel brightness and texture, which change from scanner to scanner,
our model looks only at the **shape** of the chest: the outlines of the lungs, ribs, heart and any
abnormal regions.

1. Each X-ray is reduced to **400 edge points** sampled inside the lungs.
2. Each point is described by a **shape-context histogram**: how the other edge points are spread
   around it, by distance and direction (a classical shape descriptor). Each point also records its
   position and local edge direction. No brightness value is kept.
3. **Shape-Context Transformer:** a small transformer (the architecture behind modern AI models)
   reads the 400 points as a set of tokens and outputs the probability of TB.
4. **Self-supervised pretraining:** before it sees any TB label, the transformer is trained on about
   112,000 unlabelled chest X-rays (NIH ChestX-ray14). 40% of each image's points are hidden, and the
   model learns to predict their shape descriptors from the visible ones. It learns what normal chest
   shape looks like, much as a language model learns language by filling in missing words.
5. **The test:** train on one TB dataset and test on a different one, comparing:
   - the pretrained transformer;
   - the same transformer without pretraining;
   - the classical shape-context + SVM method.

A small pilot (no pretraining, two datasets) favoured the transformer in both cross-dataset
directions, which is why this full run is being done. The rules for judging the results were fixed
in advance in [docs/analysis_plan_v3.md](docs/analysis_plan_v3.md) (git tag `plan-v3`).

**Datasets (all public):**

| Dataset | What it is | Size |
|---|---|---|
| Shenzhen | TB screening X-rays, Shenzhen No.3 Hospital, China (US National Library of Medicine release) | 662 |
| Montgomery | TB screening X-rays, Montgomery County, Maryland, USA (same NLM release) | 138 |
| TBX11K | Large TB X-ray dataset (Liu et al., CVPR 2020); downloaded from Kaggle `vbookshelf/tbx11k-simplified` | several thousand |
| NIH ChestX-ray14 | ~112k chest X-rays from the NIH Clinical Center; used **without labels**, for pretraining only (Kaggle `nih-chest-xrays/data`) | ~112,000 |

---

## 2. What you need

- **Machine:**
  - a Linux machine with an NVIDIA GPU (8 GB or more of GPU memory is plenty);
  - Python 3.10 or 3.11;
  - git;
  - 8 or more CPU cores help.

  A university cluster node or a cloud GPU (AWS, GCP, Lambda, RunPod) works.
- **Disk space: ~120 GB free during step 3.**
  - NIH zip and unzipped images: ~90 GB. The images can be deleted after step 3.
  - Evaluation datasets: ~10 GB.
  - Tokens and results: ~10 GB.
- **Kaggle account and API token** (free), for TBX11K and NIH ChestX-ray14:
  1. Go to kaggle.com → Settings → API → "Create New Token". This downloads `kaggle.json`.
  2. Put it at `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.
  3. Open https://www.kaggle.com/datasets/nih-chest-xrays/data and
     https://www.kaggle.com/datasets/vbookshelf/tbx11k-simplified in the browser once, and accept
     the terms if asked.
- **Time:** about 1–2 days of wall-clock time in total, most of it unattended. Every long step
  can be stopped and restarted: run the same script again and it continues where it stopped.

---

## 3. Steps

```bash
git clone https://github.com/Sandeepchataut/ThoraxShift.git
cd ThoraxShift
cp gpu/config.example.sh gpu/config.sh
nano gpu/config.sh        # set the four paths to a disk with enough space; save
```

Then run these, one after another. Each one prints `STEP n OK` and the next command when it
succeeds. If a step prints an ERROR, stop and send the full output.

| Run | What it does | Time |
|---|---|---|
| `bash gpu/0_setup.sh` | Installs packages, checks the GPU, checks the code version, runs the unit tests | 10 min |
| `bash gpu/1_prepare_eval_data.sh` | Downloads Shenzhen, Montgomery, TBX11K; preprocesses; segments the lungs | 1–2 h |
| `bash gpu/2_duplicate_audit.sh` | Finds near-duplicate images within and between the three datasets | minutes |
| `bash gpu/3_build_pretrain_tokens.sh` | Downloads NIH ChestX-ray14; converts every image to 400 shape tokens | 3–8 h |
| `bash gpu/4_overlap_check.sh` | Removes any pretraining image that is also an evaluation image | minutes |
| `bash gpu/5_pretrain.sh` | Self-supervised pretraining of the transformer | several hours |
| `bash gpu/6_evaluate.sh` | The study: 3 models × 9 train/test settings × 5 seeds | several hours |
| `bash gpu/7_package_results.sh` | Packs all results into one `.tar.gz` file | 1 min |

**Send back** the `.tar.gz` file printed by step 7 (Google Drive or similar), plus the terminal
output of any step that printed a warning or an error.

### Long runs on a remote machine
So a closed laptop or dropped connection does not stop a run, start each long step inside `tmux`:

```bash
tmux new -s ts
bash gpu/3_build_pretrain_tokens.sh
# detach: Ctrl-b then d.  Re-attach later: tmux attach -t ts
```

On a SLURM cluster, put the line `bash gpu/<step>.sh` into a job script instead, with one GPU, 8 or
more CPUs, 32 GB RAM and a 24 h limit. If the job hits the time limit, submit it again; the step
resumes.

---

## 4. Rules (important for the results to be valid)

- **Do not edit any file except `gpu/config.sh`.**
  - Every result records the exact code version.
  - Step 0 refuses to run if the code was changed.
  - If something needs fixing, report it. A fix will be pushed and you run `git pull`.
- **Do not change settings** (epochs, batch size, seeds, datasets). They are fixed by the analysis
  plan. If the GPU runs out of memory, report it; do not lower the settings yourself.
- **Do not run** the other scripts in `scripts/`. They belong to other parts of the project, and the
  `*_PILOT` script has already been run.
  - Examples: `run_experiments.py`, `run_frozen.py`, `run_deep.py`, `run_classical.py`,
    `pilot_shape_transformer.py`.
- **Do not delete** anything in the runs folder until the results file has been received.
- Results go only to the project owner. Do not post or share them.

---

## 5. If something goes wrong

| Message | What to do |
|---|---|
| `No CUDA GPU visible` | The machine has no GPU, or the driver is missing. Check with `nvidia-smi`. |
| `401 Unauthorized` / `403` from Kaggle | `~/.kaggle/kaggle.json` is missing, or the dataset terms were not accepted in the browser. |
| `older than tag plan-v3` | Run `git pull`. |
| `the code has local changes` | Run `git stash`, or clone again. Only `gpu/config.sh` may differ. |
| `No space left on device` | Free space, or point the paths in `gpu/config.sh` at a bigger disk. Rerun the same step. |
| `CUDA out of memory` | Report it with the output. Do not change settings. |
| The run stopped (time limit, disconnect) | Run the same step again. It resumes. |
| A unit test fails in step 0 | Stop and send the output. |
