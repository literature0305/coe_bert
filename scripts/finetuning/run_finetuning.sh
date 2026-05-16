#!/usr/bin/env bash
# Finetune a pretrained BERT checkpoint on GLUE + SQuAD v1.1.
#
# Each task runs sequentially as its own Accelerate process; within a task
# all visible GPUs are used data-parallel. For GLUE the smaller tasks usually
# saturate well below a full A100; SQuAD benefits from the full GPU count.
#
# ─────────────────────────────────────────────────────────────────────────
# Usage
# ─────────────────────────────────────────────────────────────────────────
#   # Run every GLUE task + SQuAD against a pretrained checkpoint:
#   PRETRAINED=outputs/<run>/best bash scripts/finetuning/run_finetuning.sh
#
#   # Single task (e.g. for debugging SST-2 locally on 1 GPU):
#   PRETRAINED=bert-base-uncased TASKS="sst2" \
#       bash scripts/finetuning/run_finetuning.sh
#
#   # A faster smoke loop on a small subset of train data:
#   PRETRAINED=bert-base-uncased TASKS="sst2 mrpc" MAX_TRAIN_SAMPLES=200 \
#       bash scripts/finetuning/run_finetuning.sh
#
#   # Submit as a remote ssub job:
#   python -m src.utils.job_submission \
#       --stage finetune --pretrained outputs/<run>/best --ngpu 4
#
# ─────────────────────────────────────────────────────────────────────────
# Environment variables
# ─────────────────────────────────────────────────────────────────────────
#   PRETRAINED          (required) Path or HF id of the pretrained BERT.
#                       Tip: pass `bert-base-uncased` to sanity-check the
#                       pipeline against the public reference weights.
#   FINETUNE_DIR        Default: ./outputs/finetune-<timestamp>
#   TASKS               Space-separated list. Default: all GLUE + squad
#                       Valid: cola sst2 mrpc stsb qqp mnli qnli rte squad
#   SEED                Default: 42
#   GLUE_CONFIG         Default: configs/glue_tasks.yaml
#   SQUAD_CONFIG        Default: configs/squad.yaml
#   MAX_TRAIN_SAMPLES   Optional cap for GLUE train sets (smoke-debug).
#   GPUS                Default: nvidia-smi visible count

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/_common.sh"

: "${PRETRAINED:?PRETRAINED must point to a pretrained checkpoint dir or HF model id}"
# A local checkpoint must exist on disk; a HF hub id has no slash-prefixed
# path component, so we only fail when it looks like a path that's not there.
if [[ "$PRETRAINED" == /* || "$PRETRAINED" == ./* || "$PRETRAINED" == ../* ]] \
   && [[ ! -d "$PRETRAINED" ]]; then
  echo "ERROR: PRETRAINED=$PRETRAINED looks like a path but isn't a directory" >&2
  exit 1
fi

FINETUNE_DIR="${FINETUNE_DIR:-$REPO_ROOT/outputs/finetune-$(date +%Y%m%d-%H%M%S)}"
TASKS="${TASKS:-cola sst2 mrpc stsb qqp mnli qnli rte squad}"
SEED="${SEED:-42}"
GLUE_CONFIG="${GLUE_CONFIG:-$REPO_ROOT/configs/glue_tasks.yaml}"
SQUAD_CONFIG="${SQUAD_CONFIG:-$REPO_ROOT/configs/squad.yaml}"

mkdir -p "$FINETUNE_DIR"

detect_gpu_count
mapfile -t LAUNCH_FLAGS < <(accelerate_launch_args)
LAUNCH=(accelerate launch "${LAUNCH_FLAGS[@]}")

echo "=========================================================="
echo "Finetuning"
echo "  PRETRAINED:  $PRETRAINED"
echo "  FINETUNE_DIR: $FINETUNE_DIR"
echo "  TASKS:       $TASKS"
echo "  GPUS:        $GPUS"
echo "=========================================================="

MAX_TRAIN_FLAG=()
if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
  MAX_TRAIN_FLAG=(--max-train-samples "$MAX_TRAIN_SAMPLES")
fi

read -ra TASK_ARR <<< "$TASKS"
for task in "${TASK_ARR[@]}"; do
  echo ""
  echo "----- task: $task -----"
  if [[ "$task" == "squad" ]]; then
    "${LAUNCH[@]}" src/finetuning/run_squad.py \
      --config "$SQUAD_CONFIG" \
      --pretrained-model "$PRETRAINED" \
      --output-dir "$FINETUNE_DIR" \
      --run-name "squad-$(basename "$PRETRAINED")" \
      --seed "$SEED"
  else
    "${LAUNCH[@]}" src/finetuning/run_glue.py \
      --task "$task" \
      --config "$GLUE_CONFIG" \
      --pretrained-model "$PRETRAINED" \
      --output-dir "$FINETUNE_DIR" \
      --run-name "$task-$(basename "$PRETRAINED")" \
      --seed "$SEED" \
      "${MAX_TRAIN_FLAG[@]}"
  fi
done

echo ""
echo "All tasks finished. Results under: $FINETUNE_DIR"
echo "Run scripts/evaluation/run_evaluation.sh to produce the comparison table."
