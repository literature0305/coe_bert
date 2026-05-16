"""Small helpers for config loading and run-id generation."""

from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def make_run_dir(base: str | os.PathLike, prefix: str) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    p = Path(base) / f"{prefix}-{stamp}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def apply_mixed_precision_env(cfg: dict) -> dict:
    """If MIXED_PRECISION env var is set, overwrite cfg's bf16/fp16 flags.

    Useful for running the finetune scripts on hardware that doesn't support
    bf16 (e.g. RTX 2080 Ti / Turing) without editing the yaml. Recognised
    values: "bf16", "fp16", "no". Anything else is silently ignored so the
    yaml setting stands.
    """
    mp = os.environ.get("MIXED_PRECISION", "").lower()
    if mp == "bf16":
        cfg["bf16"], cfg["fp16"] = True, False
    elif mp == "fp16":
        cfg["bf16"], cfg["fp16"] = False, True
    elif mp == "no":
        cfg["bf16"], cfg["fp16"] = False, False
    return cfg
