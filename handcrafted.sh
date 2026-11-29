#!/bin/bash
#SBATCH --job-name=tbshift_hc
#SBATCH --partition=nodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH -c24
#SBATCH --mem=0
#SBATCH --time=47:59:59
#SBATCH -o hc_%j.out
#SBATCH -e hc_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

PY=/home/usd.local/bichar.shresthagurun/anaconda3/envs/thorax/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# $PY -m pip install -q -r requirements.txt

$PY scripts/run_experiments.py --stages check hc_features handcrafted aggregate figures
