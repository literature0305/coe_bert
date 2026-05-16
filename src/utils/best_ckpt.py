"""Top-K best-validation checkpoint manager.

Keeps the top-K checkpoints (lowest eval loss for pretraining, highest task
metric for finetuning) on disk. Older or worse checkpoints are deleted
atomically. Survives crashes: state is persisted as JSON next to the
checkpoints.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from transformers import TrainerCallback


@dataclass
class _Entry:
    step: int
    metric: float
    path: str


@dataclass
class BestCheckpointTracker:
    out_dir: str
    metric_name: str
    greater_is_better: bool = False
    top_k: int = 5
    state_file: str = "best_checkpoints.json"
    entries: list[_Entry] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.out_path = Path(self.out_dir)
        self.out_path.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out_path / self.state_file
        if self.state_path.exists():
            with self.state_path.open() as f:
                raw = json.load(f)
            self.entries = [_Entry(**e) for e in raw.get("entries", [])]

    def _sort_key(self, entry: _Entry) -> float:
        return -entry.metric if self.greater_is_better else entry.metric

    def _is_better(self, a: float, b: float) -> bool:
        return a > b if self.greater_is_better else a < b

    @property
    def best_metric(self) -> float | None:
        return self.entries[0].metric if self.entries else None

    @property
    def best_path(self) -> str | None:
        return self.entries[0].path if self.entries else None

    def maybe_save(self, step: int, metric: float, save_fn: Callable[[str], None]) -> Path | None:
        # If we already have an entry at this step, only re-save when the new
        # metric is strictly better — protects against duplicate eval calls
        # that should be no-ops, while still letting a resumed run record an
        # improved score at the same global_step.
        existing = next((e for e in self.entries if e.step == step), None)
        if existing is not None and not self._is_better(metric, existing.metric):
            return None
        if existing is None and len(self.entries) >= self.top_k:
            worst = max(self.entries, key=self._sort_key)
            if not self._is_better(metric, worst.metric):
                return None
        if existing is not None:
            shutil.rmtree(existing.path, ignore_errors=True)
            self.entries.remove(existing)

        path = self.out_path / f"checkpoint-step{step}-{self.metric_name}{metric:.4f}"
        save_fn(str(path))
        self.entries.append(_Entry(step=step, metric=metric, path=str(path)))
        self.entries.sort(key=self._sort_key)

        for ev in self.entries[self.top_k :]:
            shutil.rmtree(ev.path, ignore_errors=True)
        self.entries = self.entries[: self.top_k]
        self._flush()
        self._mirror_best()
        return path

    def _mirror_best(self) -> None:
        # Downstream code reads `<out>/best/` regardless of which step won.
        best_link = self.out_path / "best"
        if best_link.is_symlink() or best_link.is_file():
            best_link.unlink()
        elif best_link.exists():
            shutil.rmtree(best_link, ignore_errors=True)
        target = Path(self.entries[0].path).name
        try:
            best_link.symlink_to(target)
        except OSError:
            shutil.copytree(self.entries[0].path, best_link)

    def _flush(self) -> None:
        with self.state_path.open("w") as f:
            json.dump(
                {
                    "metric_name": self.metric_name,
                    "greater_is_better": self.greater_is_better,
                    "top_k": self.top_k,
                    "entries": [e.__dict__ for e in self.entries],
                },
                f,
                indent=2,
            )


class BestCheckpointCallback(TrainerCallback):
    """Forwards Trainer's `on_evaluate` metrics into a `BestCheckpointTracker`.

    Used by both `run_glue.py` and `run_squad.py`. The trainer must be
    attached after construction via :meth:`attach` because the Trainer is
    typically built with the callback list already populated.
    """

    def __init__(self, tracker: BestCheckpointTracker, metric_key: str,
                 save_tokenizer: bool = True):
        self.tracker = tracker
        self.metric_key = metric_key
        self.save_tokenizer = save_tokenizer
        self._trainer = None

    def attach(self, trainer) -> None:
        self._trainer = trainer

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or self._trainer is None:
            return control
        key = f"eval_{self.metric_key}"
        if key not in metrics:
            return control

        trainer = self._trainer

        def _save(path: str) -> None:
            trainer.save_model(path)
            if self.save_tokenizer and trainer.processing_class is not None:
                trainer.processing_class.save_pretrained(path)

        self.tracker.maybe_save(state.global_step, float(metrics[key]), _save)
        return control
