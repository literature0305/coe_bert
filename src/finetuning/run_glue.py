"""Finetune a pretrained BERT checkpoint on one GLUE task.

Follows the canonical recipe from Devlin et al., 2019 Appendix A.3:
  - sequence-level head on the [CLS] pooled output;
  - AdamW + linear warmup + linear decay;
  - 3-5 epochs at batch size 32.

The script is intentionally a single-file Trainer-based program -- this
matches HuggingFace's own ``run_glue.py`` reference closely enough that
results can be directly compared with the public BERT-base numbers.

Best-val checkpoints are saved through ``BestCheckpointTracker``; a
per-task ``results.json`` is written to ``--output-dir`` for the
evaluation script to aggregate.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import evaluate as hf_evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.best_ckpt import BestCheckpointCallback, BestCheckpointTracker
from src.utils.io import apply_mixed_precision_env, load_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("glue")


TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
    "qqp":  ("question1", "question2"),
    "mnli": ("premise", "hypothesis"),
    "qnli": ("question", "sentence"),
    "rte":  ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASK_TO_KEYS))
    p.add_argument("--config", required=True, help="Path to glue_tasks.yaml")
    p.add_argument("--pretrained-model", required=True,
                   help="Path or hub id of the pretrained BERT to finetune from")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-train-samples", type=int, default=None,
                   help="Optional cap for smoke tests")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg_all = load_yaml(args.config)
    defaults = cfg_all["defaults"]
    task_cfg = cfg_all["tasks"][args.task]
    cfg = apply_mixed_precision_env({**defaults, **task_cfg})
    set_seed(int(args.seed if args.seed is not None else cfg.get("seed", 42)))

    output_dir = Path(args.output_dir) / args.task
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- data
    raw = load_dataset(task_cfg["dataset"], task_cfg["subset"], cache_dir=args.cache_dir)
    is_reg = bool(task_cfg["is_regression"])
    num_labels = int(task_cfg["num_labels"])

    sent1, sent2 = TASK_TO_KEYS[args.task]
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, use_fast=True)

    def _tok(batch):
        if sent2 is None:
            enc = tokenizer(batch[sent1], truncation=True, max_length=cfg["max_seq_length"])
        else:
            enc = tokenizer(batch[sent1], batch[sent2], truncation=True,
                            max_length=cfg["max_seq_length"])
        if "label" in batch:
            if is_reg:
                enc["labels"] = [float(x) for x in batch["label"]]
            else:
                enc["labels"] = batch["label"]
        return enc

    keep_cols = [c for c in raw["train"].column_names if c not in {"label", "idx"}]
    tokenized = raw.map(_tok, batched=True, remove_columns=keep_cols, desc="tokenizing")

    train_split = tokenized["train"]
    if args.max_train_samples:
        train_split = train_split.select(range(min(args.max_train_samples, len(train_split))))

    # MNLI has matched/mismatched validation splits; pick matched as primary.
    eval_split_name = "validation_matched" if args.task == "mnli" else "validation"
    eval_split = tokenized[eval_split_name]

    # ---- model
    model_cfg = AutoConfig.from_pretrained(
        args.pretrained_model, num_labels=num_labels,
        problem_type="regression" if is_reg else "single_label_classification",
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.pretrained_model, config=model_cfg,
    )

    # ---- metric
    metric = hf_evaluate.load("glue", task_cfg["subset"])
    metric_key = task_cfg["metric"]

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.squeeze() if is_reg else np.argmax(logits, axis=-1)
        result = metric.compute(predictions=preds, references=labels)
        # Some tasks return multiple metrics (e.g. mrpc -> {accuracy,f1}); make
        # sure the primary metric configured for this task is always present.
        if metric_key not in result:
            result[metric_key] = float(next(iter(result.values())))
        return result

    # ---- trainer
    targs = TrainingArguments(
        output_dir=str(output_dir / "trainer_state"),
        run_name=args.run_name,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        learning_rate=float(cfg["learning_rate"]),
        num_train_epochs=float(cfg["num_train_epochs"]),
        weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        max_grad_norm=cfg["max_grad_norm"],
        adam_epsilon=cfg["adam_epsilon"],
        bf16=cfg.get("bf16", False),
        fp16=cfg.get("fp16", False),
        eval_strategy="epoch",
        save_strategy="no",       # we handle saving via callback / tracker
        logging_steps=50,
        report_to=["none"],
        seed=int(args.seed if args.seed is not None else cfg.get("seed", 42)),
        load_best_model_at_end=False,
    )

    tracker = BestCheckpointTracker(
        out_dir=str(output_dir / "best"),
        metric_name=metric_key,
        greater_is_better=True,
        top_k=3,
    )
    cb = BestCheckpointCallback(tracker, metric_key=metric_key, save_tokenizer=True)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_split,
        eval_dataset=eval_split,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[cb],
    )
    cb.attach(trainer)

    train_out = trainer.train()

    # eval_strategy="epoch" already produced an eval at the end of the final
    # epoch; pull it from log_history to avoid a second full pass. If no
    # eval entry exists (e.g. user overrode eval_strategy="no"), fall back
    # to running one eval pass explicitly so results.json is never NaN.
    final_metrics = next(
        (h for h in reversed(trainer.state.log_history)
         if any(k.startswith("eval_") for k in h)),
        None,
    )
    if final_metrics is None:
        final_metrics = trainer.evaluate(eval_split, metric_key_prefix="eval")
    log.info("Final eval (%s): %s", args.task, final_metrics)

    # MNLI needs a separate evaluation on the mismatched split.
    extra = {}
    if args.task == "mnli":
        extra["mnli_mismatched"] = trainer.evaluate(
            tokenized["validation_mismatched"], metric_key_prefix="eval_mm"
        )

    summary = {
        "task": args.task,
        "metric": metric_key,
        "primary_score": float(final_metrics.get(f"eval_{metric_key}", float("nan"))),
        "all_metrics": {k: float(v) for k, v in final_metrics.items() if isinstance(v, (int, float))},
        "best_checkpoint": tracker.best_path,
        "train_loss": float(train_out.training_loss),
        **{k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))}
           for k, v in extra.items()},
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2))
    log.info("Wrote %s", output_dir / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
