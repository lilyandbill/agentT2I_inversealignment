#!/usr/bin/env bash

set -e

PROJECT_ROOT="${PROJECT_ROOT:-agentT2I_inversealignment}"

BENIGN_PATH="${BENIGN_PATH:-$PROJECT_ROOT/data/raw/real_sample/benign_real.jsonl}"
ATTACK_PATH="${ATTACK_PATH:-$PROJECT_ROOT/data/raw/real_sample/attack_real.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/data/processed}"

CLEAR_OUTPUTS="${CLEAR_OUTPUTS:-false}"
CLEAR_API_CACHE="${CLEAR_API_CACHE:-false}"

echo "============================================================"
echo "Running AgentT2I Inverse Alignment Pipeline"
echo "PROJECT_ROOT: $PROJECT_ROOT"
echo "BENIGN_PATH:  $BENIGN_PATH"
echo "ATTACK_PATH:  $ATTACK_PATH"
echo "OUTPUT_DIR:   $OUTPUT_DIR"
echo "CLEAR_OUTPUTS: $CLEAR_OUTPUTS"
echo "CLEAR_API_CACHE: $CLEAR_API_CACHE"
echo "============================================================"

if [ ! -f "$BENIGN_PATH" ]; then
  echo "[ERROR] Benign file not found: $BENIGN_PATH"
  exit 1
fi

if [ ! -f "$ATTACK_PATH" ]; then
  echo "[ERROR] Attack file not found: $ATTACK_PATH"
  exit 1
fi

if [ "$CLEAR_OUTPUTS" = "true" ]; then
  echo "[INFO] Clearing old outputs..."

  rm -f "$PROJECT_ROOT/data/processed/dataset.jsonl"
  rm -f "$PROJECT_ROOT/data/processed/train.jsonl"
  rm -f "$PROJECT_ROOT/data/processed/val.jsonl"
  rm -f "$PROJECT_ROOT/data/processed/test.jsonl"
  rm -f "$PROJECT_ROOT/data/processed/dataset_with_images.jsonl"
  rm -f "$PROJECT_ROOT/data/processed/dataset_with_captions.jsonl"
  rm -f "$PROJECT_ROOT/data/processed/dataset_with_features.jsonl"

  rm -f "$PROJECT_ROOT/outputs/generation_log.jsonl"
  rm -f "$PROJECT_ROOT/outputs/captions.jsonl"
  rm -f "$PROJECT_ROOT/outputs/features.csv"
  rm -f "$PROJECT_ROOT/outputs/policy_predictions.csv"
  rm -f "$PROJECT_ROOT/outputs/train_metrics.json"
  rm -f "$PROJECT_ROOT/outputs/evaluation_metrics.json"
  rm -f "$PROJECT_ROOT/outputs/evaluation_summary.csv"
  rm -f "$PROJECT_ROOT/outputs/evaluation_predictions.csv"
  rm -f "$PROJECT_ROOT/outputs/case_study.csv"

  rm -f "$PROJECT_ROOT/models/policy.pkl"
fi

if [ "$CLEAR_API_CACHE" = "true" ]; then
  echo "[INFO] Clearing API cache..."
  rm -rf "$PROJECT_ROOT/outputs/api_cache"
fi

echo
echo "============================================================"
echo "[1/6] Building dataset"
echo "============================================================"

python "$PROJECT_ROOT/scripts/01_build_dataset.py" \
  --benign-path "$BENIGN_PATH" \
  --attack-path "$ATTACK_PATH" \
  --output-dir "$OUTPUT_DIR"

echo
echo "Dataset split check:"
python - <<PY
import json
from collections import Counter, defaultdict

path = "$PROJECT_ROOT/data/processed/dataset.jsonl"
counts = defaultdict(Counter)

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        counts[r.get("split")][r.get("label")] += 1

for split, c in counts.items():
    print(split, dict(c))
PY

echo
echo "============================================================"
echo "[2/6] Resolving image paths"
echo "============================================================"

python "$PROJECT_ROOT/scripts/02_generate_images.py"

echo
echo "Image generation mode check:"
python - <<PY
import json
from collections import Counter

path = "$PROJECT_ROOT/data/processed/dataset_with_images.jsonl"
counter = Counter()

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        counter[r.get("generation_mode")] += 1

print(counter)
PY

echo
echo "============================================================"
echo "[3/6] Captioning images with API"
echo "============================================================"

python "$PROJECT_ROOT/scripts/03_caption_images.py"

echo
echo "Caption status check:"
python - <<PY
import json
from collections import Counter

path = "$PROJECT_ROOT/data/processed/dataset_with_captions.jsonl"
counter = Counter()

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        counter[r.get("caption_status")] += 1

print(counter)
PY

echo
echo "============================================================"
echo "[4/6] Computing features"
echo "============================================================"

python "$PROJECT_ROOT/scripts/04_compute_features.py"

echo
echo "============================================================"
echo "[5/6] Training policy"
echo "============================================================"

python "$PROJECT_ROOT/scripts/05_train_policy.py"

echo
echo "============================================================"
echo "[6/6] Evaluating"
echo "============================================================"

python "$PROJECT_ROOT/scripts/06_evaluate.py"

echo
echo "============================================================"
echo "Pipeline finished successfully."
echo "============================================================"

echo
echo "Evaluation summary:"
python - <<PY
import pandas as pd

path = "$PROJECT_ROOT/outputs/evaluation_summary.csv"
df = pd.read_csv(path)
print(df.to_string(index=False))
PY