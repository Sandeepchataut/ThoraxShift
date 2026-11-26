#!/usr/bin/env bash
# STEP 4: make sure no evaluation image is in the pretraining set; writes the exclusion list. Minutes.
source "$(dirname "$0")/_common.sh"
step "Pretraining / evaluation overlap check"
python scripts/check_pretrain_overlap.py --pretrain "$PRETRAIN_TOKENS" \
    --datasets shenzhen montgomery tbx11k --write-exclude
echo; echo "STEP 4 OK. Next: bash gpu/5_pretrain.sh"
