# Sourced helpers shared by all run_*.sh scripts.
# Usage:  source "$REPO_ROOT/scripts/_common.sh"

# detect_gpu_count: sets GPUS to the visible-GPU count (respects an
# existing GPUS override). Falls back to 1 when no GPUs are visible.
detect_gpu_count() {
  if [[ -n "${GPUS:-}" ]]; then return; fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPUS="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d '[:space:]')"
  fi
  [[ "${GPUS:-0}" == "0" || -z "${GPUS:-}" ]] && GPUS=1
  export GPUS
}

# accelerate_launch_args: emits `accelerate launch` flags appropriate for
# the current GPU count and mixed precision. Defaults to bf16 (A100/H100);
# set MIXED_PRECISION=fp16 on Turing/Volta or =no for pure fp32.
accelerate_launch_args() {
  detect_gpu_count
  local mp="${MIXED_PRECISION:-bf16}"
  local args=(--num_processes "$GPUS" --mixed_precision "$mp")
  if [[ "$GPUS" -ge 2 ]]; then args+=(--multi_gpu); fi
  printf '%s\n' "${args[@]}"
}
