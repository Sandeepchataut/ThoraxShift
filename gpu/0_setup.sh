#!/usr/bin/env bash
# STEP 0: install packages, check the GPU, run the unit tests. ~10 minutes.
source "$(dirname "$0")/_common.sh"

step "Installing PyTorch (CUDA 12.1) and the pinned requirements"
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
grep -viE '^(torch|torchvision|mkl|intel-openmp|tbb)==' requirements.txt > /tmp/tbshift_req.txt
pip install -r /tmp/tbshift_req.txt
pip install kaggle

step "GPU check"
python -c "import torch; assert torch.cuda.is_available(), 'No CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"

step "Code version check"
git fetch --tags -q || true
git merge-base --is-ancestor plan-v3 HEAD || { echo "ERROR: this checkout is older than tag plan-v3. Run: git pull"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "ERROR: the code has local changes. Do not edit the code; run: git stash  (or re-clone)"; exit 1; }
echo "commit $(git rev-parse HEAD)"

step "Unit tests (must all pass)"
python -m pytest -q

echo; echo "STEP 0 OK. Next: bash gpu/1_prepare_eval_data.sh"
