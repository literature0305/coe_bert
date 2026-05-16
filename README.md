# BERT-base baseline (`coe_bert`)

End-to-end pipeline for training a **baseline BERT-base** model from scratch and
evaluating it on GLUE + SQuAD v1.1, intended as the reference baseline for the
"Chain of Encoders" paper.

The implementation follows the canonical BERT recipe (Devlin et al., 2019) so
that the reproduced numbers are directly comparable to the published table.

---

## Hardware sizing

The pipeline auto-detects the visible GPU count and scales gradient
accumulation to keep the effective batch size constant.

| Cluster        | Effective batch | Pretrain wall-clock (250k steps) |
|----------------|-----------------|----------------------------------|
| 1 × A100 80G   | 2048            | ~12–14 days (smoke / debug only) |
| 4 × A100 80G   | 2048            | ~3–4 days                        |
| 8 × A100 80G   | 2048            | **~1.5–2 days** (target)         |

---

## Layout

```
coe_bert/
├── scripts/
│   ├── preprocess/run_preprocess.sh     # entry: download + tokenize
│   ├── pretraining/run_train.sh         # entry: pretrain BERT
│   ├── finetuning/run_finetuning.sh     # entry: GLUE + SQuAD
│   └── evaluation/run_evaluation.sh     # entry: aggregate + SOTA compare
├── src/
│   ├── preprocess/                      # download_corpus.py, tokenize_corpus.py
│   ├── pretraining/                     # train.py, collator.py
│   ├── finetuning/                      # run_glue.py, run_squad.py
│   ├── evaluation/                      # aggregate.py
│   └── utils/                           # health_report.py, best_ckpt.py, io.py
├── configs/
│   ├── bert_base.json                   # 12L/768H/12A  – paper baseline
│   ├── bert_large.json                  # 24L/1024H/16A – optional larger run
│   ├── pretrain.yaml                    # pretraining hyperparameters
│   ├── glue_tasks.yaml                  # per-GLUE-task hyperparameters
│   ├── squad.yaml                       # SQuAD v1.1 hyperparameters
│   ├── sota_scores.yaml                 # reference numbers from BERT paper / HF
│   └── accelerate_multi_gpu.yaml        # Accelerate launcher config
├── data/                                # populated by preprocess (gitignored)
├── outputs/                             # checkpoints (gitignored)
└── reports/                             # training-health JSONL logs
```

---

## Pipeline

### 0. Install
```bash
pip install -r requirements.txt
```

### 1. Preprocess: download + tokenize
Three presets so the local box can iterate while the remote cluster builds
the real thing:
```bash
# Full corpus (one-off, ~6-10 h, hundreds of GB intermediate)
bash scripts/preprocess/run_preprocess.sh

# Smoke (~30 min, ~1 GB on disk) — large enough to see learning curves
PRESET=smoke bash scripts/preprocess/run_preprocess.sh

# Debug (~3-5 min, <500 MB) — local-iteration preset, wiki only
PRESET=debug bash scripts/preprocess/run_preprocess.sh
```
Each preset writes to its own subtree:
`data/tokenized{,-smoke,-debug}/{train,validation}`. Point the pretrainer
at one of them via `TOK_SUBDIR=...`.

### 2. Pretrain
```bash
# Full A100x8 run:
bash scripts/pretraining/run_train.sh

# Local debug loop (1 GPU, debug data, 200 steps, finishes in minutes):
TOK_SUBDIR=tokenized-debug RUN_NAME=bert-debug \
    MAX_STEPS=200 EVAL_STEPS=100 LOGGING_STEPS=20 \
    bash scripts/pretraining/run_train.sh
```
Best-validation-loss checkpoints land in `outputs/<run>/checkpoint-step*`
with the single best symlinked at `outputs/<run>/best`. A training-health
report is written every `logging_steps` to `reports/<run>/health.jsonl`
and `health_summary.json`.

### 3. Finetune on GLUE + SQuAD
```bash
PRETRAINED=outputs/<run>/best bash scripts/finetuning/run_finetuning.sh

# Subset / smoke loop:
PRETRAINED=bert-base-uncased TASKS="sst2 mrpc" MAX_TRAIN_SAMPLES=200 \
  bash scripts/finetuning/run_finetuning.sh
```

### 4. Evaluate + compare with published BERT-base
```bash
FINETUNE_DIR=outputs/finetune-<timestamp> \
  bash scripts/evaluation/run_evaluation.sh
```
Writes `<finetune-dir>/_eval/summary.{md,json}` with deltas vs. SOTA.

### 5. Submit any stage to the remote Space cluster
The same shells can be packaged into ssub jobs through
`src/utils/job_submission.py`:
```bash
# Pretrain on 8× A100:
python -m src.utils.job_submission --stage pretrain --ngpu 8

# Debug pretrain (1× A100, debug data, 200 steps):
python -m src.utils.job_submission --stage pretrain --ngpu 1 \
    --tok-subdir tokenized-debug \
    --env MAX_STEPS=200 --env EVAL_STEPS=100 --env LOGGING_STEPS=20

# Finetune on every task against a pretrained run:
python -m src.utils.job_submission --stage finetune \
    --pretrained outputs/<run>/best --ngpu 4

# Aggregate + compare (CPU-only is fine):
python -m src.utils.job_submission --stage evaluate \
    --finetune-dir outputs/finetune-<ts> --ngpu 1

# Inspect without submitting:
python -m src.utils.job_submission --stage pretrain --ngpu 8 --dry-run
```

---

## Training-health report

`reports/<run>/health.jsonl` contains one JSON object per logging event:

```json
{
  "step": 5000, "epoch": 0.42, "wall_clock_seconds": 8421.1,
  "train_loss": 4.32, "mlm_loss": 4.18, "nsp_loss": 0.14,
  "learning_rate": 9.8e-05, "grad_norm": 1.34,
  "samples_per_sec": 1834.2, "tokens_per_sec": 234777,
  "gpu_memory_mb": 73210.4, "gpu_utilization": 96.8,
  "cpu_percent": 18.4, "ram_used_gb": 102.3
}
```

`reports/<run>/health_summary.json` always reflects the latest state and the
running best eval loss; safe to tail externally for a live dashboard.

---

## SOTA reference (BERT-base, uncased)

Numbers below are taken from the public sources listed in
`configs/sota_scores.yaml`:

1. Devlin, Chang, Lee, Toutanova, **BERT: Pre-training of Deep Bidirectional
   Transformers for Language Understanding** (NAACL 2019).
   <https://aclanthology.org/N19-1423/>
2. HuggingFace `bert-base-uncased` model card.
   <https://huggingface.co/bert-base-uncased>
3. GLUE leaderboard. <https://gluebenchmark.com/leaderboard>

| Benchmark   | Metric            | BERT-base ref |
|-------------|-------------------|---------------|
| GLUE CoLA   | Matthews corr.    | 52.1          |
| GLUE SST-2  | accuracy          | 93.5          |
| GLUE MRPC   | F1                | 88.9          |
| GLUE STS-B  | Spearman          | 85.8          |
| GLUE QQP    | F1                | 71.2          |
| GLUE MNLI-m | accuracy          | 84.6          |
| GLUE MNLI-mm| accuracy          | 83.4          |
| GLUE QNLI   | accuracy          | 90.5          |
| GLUE RTE    | accuracy          | 66.4          |
| GLUE avg    | —                 | **79.6**      |
| SQuAD v1.1  | F1 / EM           | 88.5 / 80.8   |

The aggregator (`src/evaluation/aggregate.py`) emits per-task deltas and a
verdict line; absolute tolerances are configurable in `sota_scores.yaml`
(default ±2.0 pts per task, ±1.0 on the GLUE average, ±1.5 on SQuAD).

---

## References

- **BERT paper.** Devlin, Chang, Lee, Toutanova. *BERT: Pre-training of Deep
  Bidirectional Transformers for Language Understanding.* NAACL 2019.
- **GLUE.** Wang et al. *GLUE: A Multi-Task Benchmark and Analysis Platform for
  Natural Language Understanding.* ICLR 2019.
- **SQuAD v1.1.** Rajpurkar et al. *SQuAD: 100,000+ Questions for Machine
  Comprehension of Text.* EMNLP 2016.
- **HuggingFace Transformers examples** — `run_mlm.py`, `run_glue.py`,
  `run_qa.py`. <https://github.com/huggingface/transformers/tree/main/examples/pytorch>
- **Google BERT reference code.** <https://github.com/google-research/bert>
- **MosaicBERT.** Portes et al., *MosaicBERT: A Bidirectional Encoder
  Optimized for Fast Pretraining.* NeurIPS 2023. Used as sanity reference
  for "BERT-base in ~1 day on 8×A100".

The HuggingFace `bert-base-uncased` weights and tokenizer are used only as
the **tokenizer source** (WordPiece vocab) and as the **reference comparison**;
the pretraining script always initialises the model fresh from
`configs/bert_base.json` to keep this an honest baseline.
