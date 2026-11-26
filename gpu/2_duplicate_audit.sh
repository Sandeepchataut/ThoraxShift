#!/usr/bin/env bash
# STEP 2: find near-duplicate images within and across the three evaluation datasets. Minutes.
source "$(dirname "$0")/_common.sh"
step "Duplicate audit"
python scripts/audit_duplicates.py --datasets shenzhen montgomery tbx11k
echo; echo "STEP 2 OK. Next: bash gpu/3_build_pretrain_tokens.sh"
