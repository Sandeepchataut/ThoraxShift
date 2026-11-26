#!/usr/bin/env bash
# STEP 1: download Shenzhen + Montgomery (NLM) and TBX11K (Kaggle), preprocess, segment lungs.
# ~1-2 hours, mostly downloading. Safe to rerun: finished files are skipped.
source "$(dirname "$0")/_common.sh"

step "Shenzhen + Montgomery (public NLM download, ~4 GB)"
python scripts/download_data.py --datasets shenzhen montgomery

step "TBX11K (Kaggle 'vbookshelf/tbx11k-simplified'; needs ~/.kaggle/kaggle.json)"
python scripts/download_tbx11k.py

for ds in shenzhen montgomery tbx11k; do
  step "Preprocess $ds"
  python scripts/prepare_images.py --dataset "$ds"
  step "Lung segmentation $ds"
  python scripts/segment_lungs.py --dataset "$ds" --device "$DEVICE"
done
step "Segmentation quality on Montgomery (manual masks available)"
python scripts/segment_lungs.py --dataset montgomery --device "$DEVICE" --evaluate

echo; echo "STEP 1 OK. Next: bash gpu/2_duplicate_audit.sh"
