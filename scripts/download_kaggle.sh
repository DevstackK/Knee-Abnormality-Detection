#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-metadata}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KAGGLE="${KAGGLE_BIN:-$ROOT/../rsna-knee-app-venv/bin/kaggle}"
DATA_DIR="$ROOT/data/raw"
COMPETITION="rsna-knee-abnormality-detection"

mkdir -p "$DATA_DIR"

if [[ "$MODE" == "metadata" ]]; then
  for file in train.csv train_series.csv test.csv test_series.csv sample_submission.csv; do
    "$KAGGLE" competitions download -c "$COMPETITION" -f "$file" -p "$DATA_DIR"
  done
elif [[ "$MODE" == "all" ]]; then
  "$KAGGLE" competitions download -c "$COMPETITION" -p "$DATA_DIR"
else
  echo "Usage: $0 [metadata|all]" >&2
  exit 2
fi
