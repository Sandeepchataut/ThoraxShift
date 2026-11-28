#!/usr/bin/env bash
# STEP 5: self-supervised masked point pretraining of the Shape-Context Transformer encoder.
# Several hours. If it stops, run this script again: it resumes from the last finished epoch.
source "$(dirname "$0")/_common.sh"

done_run=$(ls -d "$TBSHIFT_RUNS"/*_pretrain_shape_mpm 2>/dev/null | while read d; do [ -f "$d/encoder.pt" ] && echo "$d"; done | tail -1)
if [ -n "$done_run" ]; then echo "Already finished: $done_run/encoder.pt"; echo "Next: bash gpu/6_evaluate.sh"; exit 0; fi

open_run=$(ls -d "$TBSHIFT_RUNS"/*_pretrain_shape_mpm 2>/dev/null | while read d; do [ -f "$d/last.pt" ] && echo "$d"; done | tail -1)
if [ -n "$open_run" ]; then
  step "Resuming $open_run"
  python scripts/pretrain_shape_mpm.py --tokens "$PRETRAIN_TOKENS" --device "$DEVICE" --resume "$open_run"
else
  step "Starting pretraining"
  python scripts/pretrain_shape_mpm.py --tokens "$PRETRAIN_TOKENS" --device "$DEVICE"
fi
echo; echo "STEP 5 OK. Next: bash gpu/6_evaluate.sh"
