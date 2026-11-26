#!/usr/bin/env bash
# STEP 7: pack everything that has to be sent back into one file (large checkpoints left out).
source "$(dirname "$0")/_common.sh"
out="$HOME/thoraxshift_results_$(date -u +%Y%m%d).tar.gz"
tar -czf "$out" --exclude='last.pt' --exclude='*.tmp*' \
    -C "$TBSHIFT_RUNS" . \
    -C "$PRETRAIN_TOKENS" $(cd "$PRETRAIN_TOKENS" && ls manifest_shard*.json exclude.json 2>/dev/null)
echo "Send this file back: $out ($(du -h "$out" | cut -f1))"
