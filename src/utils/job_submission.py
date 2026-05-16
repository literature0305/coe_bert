#!/usr/bin/env python3
"""Submit pretraining / finetuning / evaluation jobs to the Space server.

Built on top of the ssub CLI in the same shape as
``tsm-trainer/scripts/forecasting/training/utils/space_job_submission.py``
so the experience is consistent with the rest of the lab. Each stage maps to
one of the ``scripts/<stage>/run_*.sh`` entrypoints and inherits the env-var
contract documented at the top of each shell.

Usage examples
==============

Pretrain BERT-base on 8× A100::

    python -m src.utils.job_submission \\
        --stage pretrain \\
        --ngpu 8 \\
        --run-name bert-base-baseline

Pretrain on the debug preset (1× A100, tiny dataset, finishes in minutes)::

    python -m src.utils.job_submission \\
        --stage pretrain \\
        --ngpu 1 \\
        --run-name bert-debug \\
        --env TOK_SUBDIR=tokenized-debug \\
        --env MAX_STEPS=200 --env EVAL_STEPS=100 --env LOGGING_STEPS=20

Finetune on every GLUE task + SQuAD against a pretrained run::

    python -m src.utils.job_submission \\
        --stage finetune \\
        --pretrained outputs/bert-base-baseline/best \\
        --ngpu 4

Finetune on a single task (smoke debug)::

    python -m src.utils.job_submission \\
        --stage finetune \\
        --pretrained bert-base-uncased \\
        --ngpu 1 \\
        --env TASKS=sst2 --env MAX_TRAIN_SAMPLES=500

Aggregate finetuning results (CPU)::

    python -m src.utils.job_submission \\
        --stage evaluate \\
        --finetune-dir outputs/finetune-20260516-1200 \\
        --ngpu 0

Dry run -- inspect the ssub invocation without sending it::

    python -m src.utils.job_submission --stage pretrain --ngpu 8 --dry-run
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

# ── ssub defaults (mirror the reference setup; override on the CLI) ───────
SSUB_BIN = "/group-volume/share/space-cli/ssub"
PRIORITY = "3"
EXP_ID = "370"
IMAGE = "sr-asr/tsm-trainer-torch2.6.0-cu121-20260218"
BUCKET = "sdp-time-series"

# POSIX env-var name: must match [A-Za-z_][A-Za-z0-9_]*. We reject anything
# else because the names land verbatim in a bash command line, where a stray
# space or '=' silently corrupts the prefix into a separate command.
_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


# Per-stage spec: which shell to invoke, which `args.<attr>` flow into which
# env-var, which env-vars are required, and the default ngpu for that stage.
STAGE_SPEC: dict[str, dict] = {
    "pretrain": {
        "script": "scripts/pretraining/run_train.sh",
        "arg_to_env": {"run_name": "RUN_NAME", "resume_from": "RESUME_FROM",
                       "tok_subdir": "TOK_SUBDIR"},
        "required_env": (),
        "default_ngpu": "8",
        "name_tag_arg": "run_name",
        "name_tag_default": "bert-base",
    },
    "finetune": {
        "script": "scripts/finetuning/run_finetuning.sh",
        "arg_to_env": {"pretrained": "PRETRAINED", "finetune_dir": "FINETUNE_DIR",
                       "tasks": "TASKS"},
        "required_env": ("PRETRAINED",),
        "default_ngpu": "8",
        "name_tag_arg": "pretrained",
        "name_tag_default": "finetune",
    },
    "evaluate": {
        "script": "scripts/evaluation/run_evaluation.sh",
        "arg_to_env": {"finetune_dir": "FINETUNE_DIR"},
        "required_env": ("FINETUNE_DIR",),
        "default_ngpu": "1",
        "name_tag_arg": "finetune_dir",
        "name_tag_default": "eval",
    },
}


def build_combined_cmd(workdir: str, stage: str, env_vars: dict[str, str]) -> str:
    """Build the semicolon-separated command string for ssub.

    All stage-specific configuration is funnelled through env vars so the
    `run_*.sh` contract stays single-sourced.
    """
    script = os.path.join(workdir, STAGE_SPEC[stage]["script"])
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
    bash_cmd = f"{env_prefix} bash {script}".strip()
    parts = [
        f"cd {workdir}",
        f"export PYTHONPATH={workdir}:${{PYTHONPATH:-}}",
        bash_cmd,
    ]
    return "; ".join(parts)


def submit_job(
    job_name: str,
    combined_cmd: str,
    *,
    dry_run: bool,
    priority: str,
    exp_id: str,
    ngpu: str,
    gpu_type: str,
    image: str,
    bucket: str,
) -> None:
    ssub_cmd = [
        SSUB_BIN,
        f"job_name={job_name}",
        f"cmd={combined_cmd}",
        f"priority={priority}",
        f"exp_id={exp_id}",
        f"image={image}",
        f"ngpu={ngpu}",
        f"gpu_type={gpu_type}",
        f"bucket={bucket}",
    ]

    print(f"\n{'=' * 70}")
    print(f"  Job: {job_name}")
    print(f"{'=' * 70}")
    print(f"  ssub command:")
    for arg in ssub_cmd:
        print(f"    {arg}")
    print(f"\n  combined_cmd:")
    for part in combined_cmd.split("; "):
        print(f"    {part}")
    print(flush=True)

    if dry_run:
        print("  [DRY RUN] Skipped submission.\n")
        return

    try:
        result = subprocess.run(ssub_cmd, text=True)
    except FileNotFoundError:
        print(
            f"  ERROR: ssub not found at {SSUB_BIN}\n"
            f"  Make sure you are logged in:\n"
            f"    /group-volume/share/space-cli/space login --regin n6",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as e:
        print(f"  ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if result.returncode != 0:
        print(f"  WARNING: ssub exited with code {result.returncode}", file=sys.stderr)
    else:
        print(f"  Submitted successfully.\n")


def _stage_env_vars(args: argparse.Namespace) -> dict[str, str]:
    spec = STAGE_SPEC[args.stage]
    env: dict[str, str] = {}

    # Free-form --env KEY=VAL applied first so explicit flags can override.
    for kv in args.env or []:
        if "=" not in kv:
            raise SystemExit(f"--env expects KEY=VALUE, got: {kv}")
        k, v = kv.split("=", 1)
        if not _ENV_KEY_RE.match(k):
            raise SystemExit(
                f"--env key must match [A-Za-z_][A-Za-z0-9_]*, got: {k!r}"
            )
        env[k] = v

    for arg_attr, env_key in spec["arg_to_env"].items():
        value = getattr(args, arg_attr, None)
        if value:
            env[env_key] = value

    for required in spec["required_env"]:
        if required not in env:
            raise SystemExit(
                f"--stage {args.stage} requires {required} "
                f"(use --{required.lower().replace('_', '-')} or --env {required}=...)"
            )

    return env


def _default_job_name(stage: str, args: argparse.Namespace) -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    spec = STAGE_SPEC[stage]
    raw = getattr(args, spec["name_tag_arg"], None)
    tag = Path(raw).name if raw else spec["name_tag_default"]
    return f"coe-bert-{stage}-{tag}-{stamp}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Submit coe_bert pipeline jobs to the Space server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--stage", required=True, choices=list(STAGE_SPEC),
                   help="Which pipeline stage to submit.")
    p.add_argument("--job-name", default=None,
                   help="ssub job name (default: auto-generated from stage + tag + timestamp).")

    # Stage-specific shortcuts (also expressible via --env).
    p.add_argument("--run-name", default=None,
                   help="(pretrain) RUN_NAME for the training script.")
    p.add_argument("--resume-from", default=None,
                   help="(pretrain) Resume Accelerate state dir.")
    p.add_argument("--tok-subdir", default=None,
                   help="(pretrain) TOK_SUBDIR under DATA_DIR. Use 'tokenized-debug' "
                        "after running the debug preprocess preset.")
    p.add_argument("--pretrained", default=None,
                   help="(finetune) PRETRAINED path or HF id.")
    p.add_argument("--finetune-dir", default=None,
                   help="(finetune|evaluate) FINETUNE_DIR path.")
    p.add_argument("--tasks", default=None,
                   help="(finetune) Space-separated TASKS list.")

    # Generic env-var passthrough.
    p.add_argument("--env", action="append", default=None,
                   help="Extra env vars KEY=VALUE injected before the bash script. May repeat.")

    # Compute resources.
    p.add_argument("--ngpu", type=str, default=None,
                   help="Number of GPUs (default: 8 for pretrain/finetune, 1 for evaluate).")
    p.add_argument("--gpu-type", type=str, default="A100",
                   choices=["A100", "H100", "2080ti"],
                   help="GPU type (default: A100).")
    p.add_argument("--priority", default=PRIORITY)
    p.add_argument("--exp-id", default=EXP_ID)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--bucket", default=BUCKET)
    p.add_argument("--dry-run", action="store_true",
                   help="Print the ssub invocation without submitting it.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # script_dir = src/utils/ → src/ → project root.
    repo_root = Path(__file__).resolve().parents[2]
    if not (repo_root / "scripts" / "_common.sh").exists():
        raise SystemExit(
            f"REPO_ROOT={repo_root} doesn't look like the coe_bert project root "
            f"(no scripts/_common.sh). Did this file move?"
        )
    workdir = str(repo_root)

    if args.ngpu is None:
        args.ngpu = STAGE_SPEC[args.stage]["default_ngpu"]

    env_vars = _stage_env_vars(args)
    job_name = args.job_name or _default_job_name(args.stage, args)
    combined_cmd = build_combined_cmd(workdir, args.stage, env_vars)

    print("=" * 70)
    print(" coe_bert — Job Submission")
    print("=" * 70)
    print(f"  workdir      : {workdir}")
    print(f"  stage        : {args.stage}")
    print(f"  job-name     : {job_name}")
    print(f"  gpu-type     : {args.gpu_type}")
    print(f"  ngpu         : {args.ngpu}")
    print(f"  image        : {args.image}")
    print(f"  bucket       : {args.bucket}")
    if env_vars:
        print(f"  env          :")
        for k, v in env_vars.items():
            print(f"    {k}={v}")
    print("=" * 70)

    submit_job(
        job_name=job_name,
        combined_cmd=combined_cmd,
        dry_run=args.dry_run,
        priority=args.priority,
        exp_id=args.exp_id,
        ngpu=args.ngpu,
        gpu_type=args.gpu_type,
        image=args.image,
        bucket=args.bucket,
    )

    print("Done." + ("  [DRY RUN]" if args.dry_run else ""))


if __name__ == "__main__":
    main()
