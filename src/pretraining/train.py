"""Pretrain a BERT model from scratch using HuggingFace + Accelerate.

Usage (multi-GPU)::

    accelerate launch --config_file configs/accelerate_multi_gpu.yaml \
        src/pretraining/train.py \
        --config configs/pretrain.yaml \
        --tokenized-dir data/tokenized \
        --output-dir outputs/bert-base \
        --run-name bert-base-baseline
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertConfig, BertForPreTraining, get_scheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.pretraining.collator import BertPretrainCollator
from src.utils.best_ckpt import BestCheckpointTracker
from src.utils.health_report import HealthReporter, HealthSnapshot
from src.utils.io import apply_mixed_precision_env, load_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pretrain")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to pretrain.yaml")
    p.add_argument("--tokenized-dir", required=True,
                   help="Directory containing train/ and validation/ Arrow datasets")
    p.add_argument("--output-dir", required=True, help="Where to write checkpoints")
    p.add_argument("--run-name", required=True)
    p.add_argument("--report-dir", default="reports", help="Base dir for training-health reports")
    p.add_argument("--resume-from", default=None, help="Optional checkpoint dir to resume from")
    p.add_argument(
        "--override", action="append", default=[], metavar="KEY=VALUE",
        help="Override a config key. Value is parsed as YAML so 1, 1.0, true, [a,b] "
             "all work. May repeat: --override max_steps=200 --override eval_steps=100.",
    )
    return p.parse_args()


def _apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    import yaml as _yaml
    for kv in overrides:
        if "=" not in kv:
            raise SystemExit(f"--override expects KEY=VALUE, got: {kv}")
        key, raw = kv.split("=", 1)
        if key not in cfg:
            raise SystemExit(f"--override key {key!r} is not in the config")
        cfg[key] = _yaml.safe_load(raw)
    return cfg


def _mixed_precision(cfg: dict) -> str:
    for k in ("bf16", "fp16"):
        if cfg.get(k):
            return k
    return "no"


@torch.no_grad()
def evaluate(model, loader, accelerator, max_batches: int | None = None) -> dict[str, float]:
    """Compute eval loss + MLM/NSP accuracy. Caller is responsible for
    switching back to train mode afterwards."""
    model.eval()
    device = accelerator.device
    # [total_loss, mlm_correct, mlm_total, nsp_correct, nsp_total, steps]
    acc = torch.zeros(6, device=device, dtype=torch.float64)
    for i, batch in enumerate(loader):
        out = model(**batch)
        acc[0] += out.loss.detach().double()

        labels = batch["labels"]
        active = labels.ne(-100)
        if active.any():
            preds = out.prediction_logits.argmax(dim=-1)
            acc[1] += (preds[active] == labels[active]).sum()
            acc[2] += active.sum()

        nsp_labels = batch["next_sentence_label"]
        nsp_preds = out.seq_relationship_logits.argmax(dim=-1)
        acc[3] += (nsp_preds == nsp_labels).sum()
        acc[4] += nsp_labels.size(0)
        acc[5] += 1

        if max_batches and i + 1 >= max_batches:
            break

    acc = accelerator.reduce(acc, reduction="sum")
    total_loss, mlm_c, mlm_t, nsp_c, nsp_t, steps = acc.tolist()
    return {
        "eval_loss": total_loss / max(1, steps),
        "eval_mlm_accuracy": mlm_c / max(1, mlm_t),
        "eval_nsp_accuracy": nsp_c / max(1, nsp_t),
    }


def main() -> int:
    args = parse_args()
    cfg = apply_mixed_precision_env(_apply_overrides(load_yaml(args.config), args.override))
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        mixed_precision=_mixed_precision(cfg),
    )
    set_seed(int(cfg.get("seed", 42)))
    if cfg.get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir) / args.run_name
    report_dir.mkdir(parents=True, exist_ok=True)

    bert_cfg = BertConfig.from_json_file(cfg["model_config"])
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer_name"], use_fast=True)
    bert_cfg.vocab_size = tok.vocab_size
    model = BertForPreTraining(bert_cfg)
    if accelerator.is_main_process:
        n_params = sum(p.numel() for p in model.parameters())
        log.info("Model: BERT (%d params, %.1fM)", n_params, n_params / 1e6)
        log.info("Output dir: %s", output_dir)

    train_ds = load_from_disk(os.path.join(args.tokenized_dir, "train"))
    val_ds = load_from_disk(os.path.join(args.tokenized_dir, "validation"))
    if accelerator.is_main_process:
        log.info("Train segments: %d  Val segments: %d", len(train_ds), len(val_ds))

    collator = BertPretrainCollator(
        tokenizer=tok,
        max_seq_length=cfg["max_seq_length"],
        mlm_probability=cfg["mlm_probability"],
        nsp_enabled=cfg.get("nsp_enabled", True),
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["per_device_train_batch_size"], shuffle=True,
        collate_fn=collator, num_workers=4, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["per_device_eval_batch_size"], shuffle=False,
        collate_fn=collator, num_workers=2, pin_memory=True, drop_last=False,
    )

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(
        grouped, lr=cfg["learning_rate"],
        betas=(cfg["adam_beta1"], cfg["adam_beta2"]),
        eps=cfg["adam_epsilon"],
    )
    scheduler = get_scheduler(
        cfg["lr_scheduler_type"], optim,
        num_warmup_steps=cfg["warmup_steps"],
        num_training_steps=cfg["max_steps"],
    )

    model, optim, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optim, train_loader, val_loader, scheduler
    )

    if args.resume_from is not None:
        accelerator.load_state(args.resume_from)
        if accelerator.is_main_process:
            log.info("Resumed from %s", args.resume_from)

    tracker: BestCheckpointTracker | None = None
    reporter: HealthReporter | None = None
    if accelerator.is_main_process:
        tracker = BestCheckpointTracker(
            out_dir=str(output_dir),
            metric_name="eval_loss",
            greater_is_better=False,
            top_k=int(cfg.get("save_total_limit", 5)),
        )
        reporter = HealthReporter(run_dir=str(report_dir), run_name=args.run_name)

    global_step = 0
    running_loss = torch.zeros((), device=accelerator.device, dtype=torch.float64)
    running_samples = 0
    last_log_time = time.time()
    train_iter = iter(train_loader)

    ce = torch.nn.functional.cross_entropy
    logging_steps = int(cfg["logging_steps"])
    eval_steps = int(cfg["eval_steps"])
    max_steps = int(cfg["max_steps"])
    grad_clip = cfg["max_grad_norm"]
    train_ds_size = len(train_ds)
    eff_batch = (
        cfg["per_device_train_batch_size"]
        * cfg["gradient_accumulation_steps"]
        * accelerator.num_processes
    )

    model.train()
    while global_step < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        with accelerator.accumulate(model):
            out = model(**batch)
            loss = out.loss
            accelerator.backward(loss)
            grad_norm = (
                accelerator.clip_grad_norm_(model.parameters(), grad_clip)
                if accelerator.sync_gradients else None
            )
            optim.step()
            scheduler.step()
            optim.zero_grad()

        running_loss += loss.detach().double()
        running_samples += batch["input_ids"].size(0)

        if not accelerator.sync_gradients:
            continue

        global_step += 1

        if global_step % logging_steps == 0:
            # Compute the MLM/NSP split for this single batch only — cheap,
            # gives a useful trend without per-step .item() syncs.
            with torch.no_grad():
                mlm_l = ce(
                    out.prediction_logits.view(-1, out.prediction_logits.size(-1)),
                    batch["labels"].view(-1), ignore_index=-100,
                ).item()
                nsp_l = ce(out.seq_relationship_logits, batch["next_sentence_label"]).item()
            now = time.time()
            dt = max(now - last_log_time, 1e-6)
            samples_per_sec = running_samples * accelerator.num_processes / dt
            tokens_per_sec = samples_per_sec * cfg["max_seq_length"]
            avg_loss = (running_loss / logging_steps).item()
            if accelerator.is_main_process:
                log.info(
                    "step=%d loss=%.4f mlm=%.4f nsp=%.4f lr=%.2e gn=%s sps=%.1f",
                    global_step, avg_loss, mlm_l, nsp_l,
                    scheduler.get_last_lr()[0],
                    f"{grad_norm:.3f}" if grad_norm is not None else "n/a",
                    samples_per_sec,
                )
                reporter.log(
                    HealthSnapshot(
                        step=global_step,
                        epoch=global_step * eff_batch / max(1, train_ds_size),
                        learning_rate=scheduler.get_last_lr()[0],
                        train_loss=avg_loss,
                        grad_norm=float(grad_norm) if grad_norm is not None else None,
                        samples_per_sec=samples_per_sec,
                        tokens_per_sec=tokens_per_sec,
                        metrics={"mlm_loss": mlm_l, "nsp_loss": nsp_l},
                    ),
                    best_metric=tracker.best_metric,
                    best_metric_name="eval_loss",
                )
            running_loss.zero_()
            running_samples = 0
            last_log_time = now

        if global_step % eval_steps == 0 or global_step == max_steps:
            metrics = evaluate(model, val_loader, accelerator, max_batches=200)
            model.train()
            if accelerator.is_main_process:
                log.info(
                    "EVAL @ step=%d  loss=%.4f mlm_acc=%.4f nsp_acc=%.4f",
                    global_step, metrics["eval_loss"],
                    metrics["eval_mlm_accuracy"], metrics["eval_nsp_accuracy"],
                )

                def _save(path: str) -> None:
                    accelerator.unwrap_model(model).save_pretrained(path, safe_serialization=True)
                    tok.save_pretrained(path)

                saved = tracker.maybe_save(global_step, metrics["eval_loss"], _save)
                if saved is not None:
                    log.info("Saved checkpoint -> %s", saved)
                reporter.log(
                    HealthSnapshot(
                        step=global_step, epoch=0.0,
                        learning_rate=scheduler.get_last_lr()[0],
                        eval_loss=metrics["eval_loss"],
                        metrics={
                            "eval_mlm_accuracy": metrics["eval_mlm_accuracy"],
                            "eval_nsp_accuracy": metrics["eval_nsp_accuracy"],
                        },
                    ),
                    best_metric=tracker.best_metric,
                    best_metric_name="eval_loss",
                )
            accelerator.wait_for_everyone()

    # Always emit a `final/` checkpoint regardless of validation outcome — it
    # gives the user a known-good handle for resumption and for downstream
    # scripts that don't want to wait on the best-K bookkeeping.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_path = output_dir / "final"
        accelerator.unwrap_model(model).save_pretrained(str(final_path), safe_serialization=True)
        tok.save_pretrained(str(final_path))
        reporter.mark_finished(
            "completed",
            best_metric=tracker.best_metric,
            best_metric_name="eval_loss",
        )
        log.info("Done. Final: %s. Best by eval-loss: %s", final_path, tracker.best_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
