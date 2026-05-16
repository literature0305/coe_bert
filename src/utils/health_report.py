"""Append-only training-health log.

Writes one JSON line per logging event to `reports/<run>/health.jsonl` and a
`health_summary.json` that always reflects the most-recent snapshot. The log
is meant to be cheap (no synchronisation, single-rank writer) so we never
slow down the training loop.

The "best eval loss / best metric" is owned by :class:`BestCheckpointTracker`
— pass it in (or its current best value) when you want the summary file to
show it, instead of duplicating the bookkeeping here.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:  # pragma: no cover
    _NVML_OK = False


@dataclass
class HealthSnapshot:
    step: int
    epoch: float
    learning_rate: float
    train_loss: float | None = None
    eval_loss: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)  # mlm_loss/nsp_loss/eval_*_acc/etc.
    grad_norm: float | None = None
    samples_per_sec: float | None = None
    tokens_per_sec: float | None = None


class HealthReporter:
    def __init__(self, run_dir: str | os.PathLike, run_name: str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.jsonl_path = self.run_dir / "health.jsonl"
        self.summary_path = self.run_dir / "health_summary.json"
        self.start_time = time.time()
        self._write_summary({"run_name": run_name, "started_at": self.start_time, "status": "started"})

    def _collect_system_metrics(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if psutil is not None:
            out["cpu_percent"] = psutil.cpu_percent(interval=None)
            out["ram_used_gb"] = round(psutil.virtual_memory().used / 1024 ** 3, 2)
        if _NVML_OK:
            try:
                count = pynvml.nvmlDeviceGetCount()
                mems, utils = [], []
                for i in range(count):
                    h = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mems.append(pynvml.nvmlDeviceGetMemoryInfo(h).used / 1024 ** 2)
                    utils.append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                out["gpu_memory_mb"] = round(sum(mems) / len(mems), 1)
                out["gpu_utilization"] = round(sum(utils) / len(utils), 1)
            except Exception:
                pass
        return out

    def log(self, snap: HealthSnapshot, *, best_metric: float | None = None,
            best_metric_name: str | None = None) -> None:
        payload = {
            "step": snap.step,
            "epoch": snap.epoch,
            "wall_clock_seconds": time.time() - self.start_time,
            "learning_rate": snap.learning_rate,
            "train_loss": snap.train_loss,
            "eval_loss": snap.eval_loss,
            "grad_norm": snap.grad_norm,
            "samples_per_sec": snap.samples_per_sec,
            "tokens_per_sec": snap.tokens_per_sec,
            **snap.metrics,
            **self._collect_system_metrics(),
        }
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(payload) + "\n")
        summary = {
            "run_name": self.run_name,
            "started_at": self.start_time,
            "status": "running",
            "latest": payload,
        }
        if best_metric is not None:
            summary[f"best_{best_metric_name or 'metric'}"] = best_metric
        self._write_summary(summary)

    def mark_finished(self, status: str = "completed", note: str = "",
                      best_metric: float | None = None,
                      best_metric_name: str | None = None) -> None:
        summary = {
            "run_name": self.run_name,
            "started_at": self.start_time,
            "finished_at": time.time(),
            "status": status,
            "note": note,
        }
        if best_metric is not None:
            summary[f"best_{best_metric_name or 'metric'}"] = best_metric
        self._write_summary(summary)

    def _write_summary(self, payload: dict[str, Any]) -> None:
        with self.summary_path.open("w") as f:
            json.dump(payload, f, indent=2)
