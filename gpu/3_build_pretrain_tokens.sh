#!/usr/bin/env bash
# STEP 3: turn NIH ChestX-ray14 (~112k unlabelled X-rays) into shape tokens. A few hours.
# Safe to rerun: finished chunks are kept and the run continues where it stopped.
source "$(dirname "$0")/_common.sh"

if [ ! -f "$NIH_DIR/Data_Entry_2017.csv" ]; then
  step "Downloading NIH ChestX-ray14 from Kaggle (~45 GB zip; needs ~90 GB free during unzip)"
  mkdir -p "$NIH_DIR"
  kaggle datasets download -d nih-chest-xrays/data -p "$NIH_DIR" --unzip
fi
[ -f "$NIH_DIR/Data_Entry_2017.csv" ] || { echo "ERROR: $NIH_DIR/Data_Entry_2017.csv not found; check NIH_DIR in gpu/config.sh"; exit 1; }

step "Building shape tokens"
python scripts/build_pretrain_tokens.py \
    --images "$NIH_DIR" --metadata "$NIH_DIR/Data_Entry_2017.csv" \
    --out "$PRETRAIN_TOKENS" --device "$DEVICE" --batch 32 --jobs -1

echo; echo "STEP 3 OK (the NIH images can now be deleted to free space). Next: bash gpu/4_overlap_check.sh"
