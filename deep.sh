#!/bin/bash
#SBATCH --job-name=tbshift_dl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH -c24
#SBATCH --mem=0
#SBATCH --time=47:59:59
#SBATCH -o dl_%j.out
#SBATCH -e dl_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi

PY=/home/usd.local/bichar.shresthagurun/anaconda3/envs/thorax/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# $PY -m pip install -q -r requirements.txt

$PY scripts/run_experiments.py \
    --stages check hc_features deep_features frozen probe aggregate figures \
    --batch-size 32 \
    --num-workers 8
