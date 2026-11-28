#!/usr/bin/env bash
# STEP 6: the study. 3 models x (3 in-domain + 6 cross-dataset settings) x 5 seeds.
# Hours. If it stops, run this script again: finished parts are kept.
source "$(dirname "$0")/_common.sh"

enc=$(ls -d "$TBSHIFT_RUNS"/*_pretrain_shape_mpm 2>/dev/null | while read d; do [ -f "$d/encoder.pt" ] && echo "$d/encoder.pt"; done | tail -1)
[ -n "$enc" ] || { echo "ERROR: no finished pretraining run (encoder.pt). Run gpu/5_pretrain.sh first."; exit 1; }

open_run=$(ls -d "$TBSHIFT_RUNS"/*_shape_study 2>/dev/null | while read d; do [ ! -f "$d/metrics.json" ] && echo "$d"; done | tail -1)
if [ -n "$open_run" ]; then
  step "Resuming $open_run"
  python scripts/shape_study.py --pretrained "$enc" --device "$DEVICE" --resume "$open_run"
else
  step "Starting the study with $enc"
  python scripts/shape_study.py --pretrained "$enc" --device "$DEVICE"
fi
echo; echo "STEP 6 OK. Next: bash gpu/7_package_results.sh"
