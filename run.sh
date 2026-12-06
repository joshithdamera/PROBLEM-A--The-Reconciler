#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$SCRIPT_DIR/run.py" "$@" \
  --method hybrid \
  --model "$SCRIPT_DIR/hybrid_model.json" \
  --threshold 0.95 \
  --top-k 20 \
  --profile-out "$SCRIPT_DIR/pipeline_profile.json"
