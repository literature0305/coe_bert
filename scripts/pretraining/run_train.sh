#!/usr/bin/env bash
# Pretrain a BERT model from scratch on the tokenised wiki+bookcorpus.
#
# Detects the visible-GPU count and picks a sensible Accelerate launch
# config + per-device gradient accumulation. Override any of these via env
# vars (see "Environment variables" below).
#
# ─────────────────────────────────────────────────────────────────────────
# Usage
# ─────────────────────────────────────────────────────────────────────────
#   # Default: train on full tokenised corpus, auto-detect GPUs.
#   bash scripts/pretraining/run_train.sh
#
#   # Train on the debug preset of the data (must have run
#   # `PRESET=debug bash scripts/preprocess/run_preprocess.sh` first).
#   # Combined with smaller max_steps this finishes in <5 min on 1 GPU.
#   TOK_SUBDIR=tokenized-debug RUN_NAME=bert-debug \
#       MAX_STEPS=200 EVAL_STEPS=100 LOGGING_STEPS=20 \
#       bash scripts/pretraining/run_train.sh
#
#   # Force a specific GPU count.
#   GPUS=4 bash scripts/pretraining/run_train.sh
#
#   # Resume from a saved Accelerate state.
#   RESUME_FROM=outputs/<run>/best bash scripts/pretraining/run_train.sh
#
#   # Submit as a remote ssub job (8× A100):
#   python -m src.utils.job_submission --stage pretrain --ngpu 8
#
# ─────────────────────────────────────────────────────────────────────────
# Environment variables
# ─────────────────────────────────────────────────────────────────────────
#   DATA_DIR            Default: ./data
#   TOK_SUBDIR          Default: tokenized  (use tokenized-debug / -smoke for presets)
#   OUTPUT_DIR          Default: ./outputs/<RUN_NAME>
#   REPORT_DIR          Default: ./reports
#   RUN_NAME            Default: bert-base-baseline-<timestamp>
#   CONFIG              Default: configs/pretrain.yaml
#   GPUS                Default: nvidia-smi visible count
#   RESUME_FROM         Optional Accelerate state dir to resume from
#   GRAD_ACCUM_OVERRIDE Per-step gradient-accumulation override
#   MAX_STEPS           Override pretrain.yaml max_steps (handy for debug)
#   EVAL_STEPS          Override pretrain.yaml eval_steps
#   LOGGING_STEPS       Override pretrain.yaml logging_steps

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_common.sh"

DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
TOK_SUBDIR="${TOK_SUBDIR:-tokenized}"
TOK_DIR="$DATA_DIR/$TOK_SUBDIR"
CONFIG="${CONFIG:-$REPO_ROOT/configs/pretrain.yaml}"
RUN_NAME="${RUN_NAME:-bert-base-baseline-$(date +%Y%m%d-%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/$RUN_NAME}"
REPORT_DIR="${REPORT_DIR:-$REPO_ROOT/reports}"

if ! [[ -d "$TOK_DIR/train" && -d "$TOK_DIR/validation" ]]; then
  echo "ERROR: tokenised dataset not found at $TOK_DIR. " \
       "Run scripts/preprocess/run_preprocess.sh first." >&2
  exit 1
fi

detect_gpu_count
mapfile -t LAUNCH_ARGS < <(accelerate_launch_args)

echo "=========================================================="
echo "Pretraining BERT-base"
echo "  GPUS:        $GPUS"
echo "  RUN_NAME:    $RUN_NAME"
echo "  DATA:        $TOK_DIR"
echo "  OUTPUT:      $OUTPUT_DIR"
echo "  CONFIG:      $CONFIG"
echo "=========================================================="

mkdir -p "$OUTPUT_DIR" "$REPORT_DIR"

# Per-cluster sizing recommendations:
#   1xA100   : per_device_train_batch_size=64, grad_accum=32 (eff 2048)
#   4xA100   : per_device_train_batch_size=64, grad_accum=8  (eff 2048)
#   8xA100   : per_device_train_batch_size=64, grad_accum=4  (eff 2048)
# The default pretrain.yaml ships with the 8-GPU config; if the user is on
# fewer GPUs and hasn't overridden, scale grad_accum to keep the effective
# batch constant.
if [[ -z "${GRAD_ACCUM_OVERRIDE:-}" ]]; then
  case "$GPUS" in
    1)  EFFECTIVE_GA=32 ;;
    2)  EFFECTIVE_GA=16 ;;
    4)  EFFECTIVE_GA=8  ;;
    *)  EFFECTIVE_GA=4  ;;
  esac
  export GRAD_ACCUM_OVERRIDE="$EFFECTIVE_GA"
fi
echo "  effective grad_accum: $GRAD_ACCUM_OVERRIDE"

# Collect env-var overrides as --override KEY=VALUE flags; the original
# pretrain.yaml is left untouched and the train script parses each value as
# YAML so types are preserved.
# MIXED_PRECISION (single source of truth) drives both the accelerate
# launcher (`_common.sh::accelerate_launch_args`) and the cfg bf16/fp16
# flags inside `train.py` (via `apply_mixed_precision_env`). Don't expose a
# separate BF16/FP16 passthrough — having two ways to set the same thing
# leads to silent contradictions.
OVERRIDES=(--override "gradient_accumulation_steps=$GRAD_ACCUM_OVERRIDE")
for pair in \
    "MAX_STEPS:max_steps" \
    "EVAL_STEPS:eval_steps" \
    "LOGGING_STEPS:logging_steps" \
    "WARMUP_STEPS:warmup_steps" \
    "PER_DEVICE_TRAIN_BATCH_SIZE:per_device_train_batch_size" \
    "PER_DEVICE_EVAL_BATCH_SIZE:per_device_eval_batch_size"; do
  env_key="${pair%%:*}"; cfg_key="${pair##*:}"
  if [[ -n "${!env_key:-}" ]]; then
    OVERRIDES+=(--override "$cfg_key=${!env_key}")
  fi
done

accelerate launch "${LAUNCH_ARGS[@]}" \
  src/pretraining/train.py \
  --config "$CONFIG" \
  --tokenized-dir "$TOK_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  --report-dir "$REPORT_DIR" \
  "${OVERRIDES[@]}" \
  ${RESUME_FROM:+--resume-from "$RESUME_FROM"}

echo ""
echo "Done. Checkpoints in $OUTPUT_DIR. Best checkpoint: $OUTPUT_DIR/best"
echo "Health report: $REPORT_DIR/$RUN_NAME/health.jsonl"
