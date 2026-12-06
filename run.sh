#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 register_a.csv register_b.csv matches.csv" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$SCRIPT_DIR/run.py" "$@" \
  --method hybrid \
  --model "$SCRIPT_DIR/hybrid_model.json" \
  --threshold 0.97 \
  --top-k 20 \
  --max-query-terms 8 \
  --profile-out "$SCRIPT_DIR/pipeline_profile.json"
