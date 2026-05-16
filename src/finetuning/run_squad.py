"""Finetune a pretrained BERT checkpoint on SQuAD v1.1.

This is a lightly customised version of HuggingFace's ``run_qa.py`` example:
   https://github.com/huggingface/transformers/tree/main/examples/pytorch/question-answering
We use the same offset-mapping / postprocessing logic as the reference
implementation so our F1/EM numbers are directly comparable with the
HuggingFace bert-base-uncased SQuAD card.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

import evaluate as hf_evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.best_ckpt import BestCheckpointTracker
from src.utils.io import apply_mixed_precision_env, load_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("squad")


# ---------------------------------------------------------------------------- prep
def _prepare_train_features(examples, tokenizer, max_seq_length, doc_stride):
    questions = [q.lstrip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_seq_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_map = tokenized.pop("overflow_to_sample_mapping")
    offsets_all = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []
    for i, offsets in enumerate(offsets_all):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(i)
        sample_idx = sample_map[i]
        answers = examples["answers"][sample_idx]

        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])

        token_start = 0
        while sequence_ids[token_start] != 1:
            token_start += 1
        token_end = len(input_ids) - 1
        while sequence_ids[token_end] != 1:
            token_end -= 1

        if not (offsets[token_start][0] <= start_char and offsets[token_end][1] >= end_char):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        while token_start < len(offsets) and offsets[token_start][0] <= start_char:
            token_start += 1
        start_positions.append(token_start - 1)
        while offsets[token_end][1] >= end_char:
            token_end -= 1
        end_positions.append(token_end + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


def _prepare_eval_features(examples, tokenizer, max_seq_length, doc_stride):
    questions = [q.lstrip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_seq_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_map = tokenized.pop("overflow_to_sample_mapping")
    tokenized["example_id"] = []
    for i in range(len(tokenized["input_ids"])):
        sequence_ids = tokenized.sequence_ids(i)
        sample_idx = sample_map[i]
        tokenized["example_id"].append(examples["id"][sample_idx])
        tokenized["offset_mapping"][i] = [
            (o if sequence_ids[k] == 1 else None)
            for k, o in enumerate(tokenized["offset_mapping"][i])
        ]
    return tokenized


def _postprocess(examples, features, raw_preds, *, n_best_size, max_answer_length):
    all_start, all_end = raw_preds
    example_id_to_index = {k: i for i, k in enumerate(examples["id"])}
    features_per_example = collections.defaultdict(list)
    for i, feat in enumerate(features):
        features_per_example[example_id_to_index[feat["example_id"]]].append(i)

    predictions: dict[str, str] = {}
    for example_index, example in enumerate(examples):
        feat_indices = features_per_example[example_index]
        min_null_score = None
        valid_answers = []
        context = example["context"]
        for fi in feat_indices:
            start_logits = all_start[fi]
            end_logits = all_end[fi]
            offset_mapping = features[fi]["offset_mapping"]
            cls_score = start_logits[0] + end_logits[0]
            if min_null_score is None or cls_score < min_null_score:
                min_null_score = cls_score
            start_idx = np.argsort(start_logits)[-1 : -n_best_size - 1 : -1].tolist()
            end_idx = np.argsort(end_logits)[-1 : -n_best_size - 1 : -1].tolist()
            for s in start_idx:
                for e in end_idx:
                    if (
                        s >= len(offset_mapping)
                        or e >= len(offset_mapping)
                        or offset_mapping[s] is None
                        or offset_mapping[e] is None
                    ):
                        continue
                    if e < s or e - s + 1 > max_answer_length:
                        continue
                    start_char = offset_mapping[s][0]
                    end_char = offset_mapping[e][1]
                    valid_answers.append({
                        "score": start_logits[s] + end_logits[e],
                        "text": context[start_char:end_char],
                    })
        if valid_answers:
            best = max(valid_answers, key=lambda x: x["score"])
            predictions[example["id"]] = best["text"]
        else:
            predictions[example["id"]] = ""
    return predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to squad.yaml")
    p.add_argument("--pretrained-model", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = apply_mixed_precision_env(load_yaml(args.config))
    set_seed(int(args.seed if args.seed is not None else cfg.get("seed", 42)))

    output_dir = Path(args.output_dir) / "squad"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_dataset(cfg["dataset"])
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.pretrained_model)

    train_ds = raw["train"].map(
        lambda b: _prepare_train_features(b, tokenizer, cfg["max_seq_length"], cfg["doc_stride"]),
        batched=True,
        remove_columns=raw["train"].column_names,
        desc="prep train",
    )
    val_examples = raw["validation"]
    val_features = val_examples.map(
        lambda b: _prepare_eval_features(b, tokenizer, cfg["max_seq_length"], cfg["doc_stride"]),
        batched=True,
        remove_columns=val_examples.column_names,
        desc="prep val",
    )

    metric = hf_evaluate.load("squad")

    def _post_and_score(p: EvalPrediction):
        preds = _postprocess(
            val_examples,
            val_features,
            (p.predictions[0], p.predictions[1]),
            n_best_size=cfg["n_best_size"],
            max_answer_length=cfg["max_answer_length"],
        )
        formatted_preds = [{"id": k, "prediction_text": v} for k, v in preds.items()]
        refs = [{"id": ex["id"], "answers": ex["answers"]} for ex in val_examples]
        return metric.compute(predictions=formatted_preds, references=refs)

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
        eval_strategy="no",  # PerEpochEvaluator handles QA eval (Trainer has no eval_dataset/compute_metrics)
        save_strategy="no",
        logging_steps=100,
        report_to=["none"],
        seed=int(args.seed if args.seed is not None else cfg.get("seed", 42)),
    )

    tracker = BestCheckpointTracker(
        out_dir=str(output_dir / "best"),
        metric_name="f1",
        greater_is_better=True,
        top_k=3,
    )
    val_features_for_predict = val_features.remove_columns(["offset_mapping", "example_id"])

    # QA scoring needs to map start/end logits back to text — labels alone are
    # not enough, so we run the eval inside an epoch-end callback rather than
    # via Trainer.compute_metrics.
    class PerEpochEvaluator(TrainerCallback):
        def __init__(self, trainer: Trainer):
            self.trainer = trainer

        def on_epoch_end(self, args_, state, control, **kwargs):
            raw_preds = self.trainer.predict(val_features_for_predict)
            scores = _post_and_score(EvalPrediction(predictions=raw_preds.predictions, label_ids=None))
            log.info("epoch=%.2f SQuAD eval: %s", state.epoch, scores)
            tracker.maybe_save(state.global_step, float(scores["f1"]), self.trainer.save_model)
            (output_dir / "results.json").write_text(json.dumps({
                "task": "squad_v1",
                "metric": "f1",
                "primary_score": float(scores["f1"]),
                "all_metrics": {k: float(v) for k, v in scores.items()},
                "best_checkpoint": tracker.best_path,
                "epoch": float(state.epoch),
            }, indent=2))
            return control

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )
    trainer.add_callback(PerEpochEvaluator(trainer))
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
