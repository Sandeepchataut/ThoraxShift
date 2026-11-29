#!/bin/bash
#SBATCH --job-name=tbshift_prep
#SBATCH --partition=nodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH -c24
#SBATCH --mem=0
#SBATCH --time=23:59:59
#SBATCH -o prep_%j.out
#SBATCH -e prep_%j.err

# Shared inputs for both pipelines (data, prepared images, lung masks, model weights).
# Run before handcrafted.sh and deep.sh. Safe to re-run: every step skips work already done.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

PY=/home/usd.local/bichar.shresthagurun/anaconda3/envs/thorax/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

$PY scripts/download_data.py --datasets montgomery shenzhen
$PY scripts/download_tbx11k.py

for ds in shenzhen montgomery tbx11k; do
    $PY scripts/prepare_images.py --dataset "$ds" --jobs "$SLURM_CPUS_PER_TASK"
done

$PY scripts/segment_lungs.py --dataset montgomery --evaluate
$PY scripts/segment_lungs.py --dataset shenzhen
$PY scripts/segment_lungs.py --dataset tbx11k

$PY scripts/audit_datasets.py --datasets shenzhen montgomery tbx11k

# Download every backbone's weights here, once, so the GPU job never downloads anything.
$PY scripts/extract_deep_features.py --prefetch --device cpu
