#!/usr/bin/env bash
# Aggregate per-task results from a finetune dir and compare against the
# published BERT-base numbers from configs/sota_scores.yaml.
#
# ─────────────────────────────────────────────────────────────────────────
# Usage
# ─────────────────────────────────────────────────────────────────────────
#   # Aggregate the freshest finetune run:
#   FINETUNE_DIR=outputs/finetune-20260516-1200 \
#       bash scripts/evaluation/run_evaluation.sh
#
#   # Write the markdown / json report to a custom location:
#   FINETUNE_DIR=outputs/finetune-... EVAL_DIR=/tmp/bert_eval \
#       bash scripts/evaluation/run_evaluation.sh
#
#   # Use a custom SOTA reference (e.g. for BERT-large comparison):
#   FINETUNE_DIR=outputs/finetune-... \
#       SOTA_CONFIG=configs/sota_scores_large.yaml \
#       bash scripts/evaluation/run_evaluation.sh
#
#   # Submit as a remote ssub job (CPU-only is fine for aggregation):
#   python -m src.utils.job_submission \
#       --stage evaluate --finetune-dir outputs/finetune-... --ngpu 0
#
# ─────────────────────────────────────────────────────────────────────────
# Environment variables
# ─────────────────────────────────────────────────────────────────────────
#   FINETUNE_DIR   (required) Output dir produced by run_finetuning.sh
#   EVAL_DIR       Default: $FINETUNE_DIR/_eval
#   SOTA_CONFIG    Default: configs/sota_scores.yaml

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

: "${FINETUNE_DIR:?FINETUNE_DIR must point to a finetuning output directory}"
if [[ ! -d "$FINETUNE_DIR" ]]; then
  echo "ERROR: FINETUNE_DIR=$FINETUNE_DIR is not a directory" >&2
  exit 1
fi

EVAL_DIR="${EVAL_DIR:-$FINETUNE_DIR/_eval}"
SOTA_CONFIG="${SOTA_CONFIG:-$REPO_ROOT/configs/sota_scores.yaml}"

mkdir -p "$EVAL_DIR"

python -m src.evaluation.aggregate \
  --finetune-dir "$FINETUNE_DIR" \
  --sota-config "$SOTA_CONFIG" \
  --out-dir "$EVAL_DIR"

echo ""
echo "Comparison table:"
cat "$EVAL_DIR/summary.md"
echo ""
echo "Detailed JSON: $EVAL_DIR/summary.json"
