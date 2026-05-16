"""Convert text shards into a tokenised Arrow dataset ready for BERT pretraining.

Each example in the output dataset is one *segment* — a sequence of token ids
of length up to `max_seq_length - 3` (so we have room for [CLS] / [SEP] /
[SEP]). The pretraining script then forms NSP pairs by sampling another
segment from the same dataset on the fly.

We follow the original BERT data preparation as closely as practical
(Devlin et al., 2019; reference Google `create_pretraining_data.py`):

  * documents are split on the `<<<DOC_BOUNDARY>>>` marker we wrote during
    download;
  * each document is split into sentences using a lightweight regex; we keep
    sentence boundaries so the NSP sampler can build proper (A, B) pairs;
  * tokens are produced with the standard `bert-base-uncased` WordPiece
    tokenizer.

We deliberately don't materialise the full (A, B) NSP pairs here — that
would balloon the corpus and would commit to one masking realisation. The
data collator at training time draws fresh masks and fresh NSP pairs each
step, which is the recipe used by `transformers`' BERT examples.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import logging
import os
import re
from pathlib import Path
from typing import Iterable

from datasets import Dataset, Features, Sequence, Value
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("tokenize_corpus")

DOC_BOUNDARY = "<<<DOC_BOUNDARY>>>"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _iter_docs(shard_glob: str) -> Iterable[str]:
    for path in sorted(glob.glob(shard_glob)):
        log.info("Reading %s", path)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
            buf: list[str] = []
            for line in f:
                if DOC_BOUNDARY in line:
                    if buf:
                        yield "".join(buf).strip()
                    buf = []
                    continue
                buf.append(line)
            if buf:
                yield "".join(buf).strip()


def _split_sentences(doc: str) -> list[str]:
    sents: list[str] = []
    for para in doc.split("\n"):
        para = para.strip()
        if not para:
            continue
        for s in SENT_SPLIT.split(para):
            s = s.strip()
            if len(s) >= 8:
                sents.append(s)
    return sents


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-glob", required=True, action="append",
                   help="Glob(s) for raw .txt.gz shards. Pass multiple times "
                        "to merge corpora (wiki + bookcorpus).")
    p.add_argument("--tokenizer", default="bert-base-uncased")
    p.add_argument("--max-seq-length", type=int, default=128)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--validation-fraction", type=float, default=0.001,
                   help="Fraction of docs reserved for validation (default 0.1%).")
    p.add_argument("--num-proc", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    max_tokens = args.max_seq_length - 3  # leave room for [CLS] [SEP] [SEP]
    log.info("Loaded tokenizer %s (vocab=%d)", args.tokenizer, tok.vocab_size)

    # Stream docs straight into an Arrow Dataset. Holding the entire
    # wiki+bookcorpus as a Python list would peak at 50-80 GB of RAM.
    def _doc_generator():
        for g in args.raw_glob:
            for raw in _iter_docs(g):
                sents = _split_sentences(raw)
                if len(sents) >= 2:
                    yield {"sentences": sents}

    ds = Dataset.from_generator(_doc_generator)
    log.info("Loaded %d documents with ≥2 sentences", len(ds))

    def _tokenize(batch):
        out = {"input_ids": [], "sentence_offsets": []}
        for sents in batch["sentences"]:
            doc_ids: list[int] = []
            offsets: list[int] = [0]
            # Each sentence -> list[int] WordPiece ids (no special tokens).
            enc = tok(sents, add_special_tokens=False, truncation=False)
            for ids in enc["input_ids"]:
                doc_ids.extend(ids)
                offsets.append(len(doc_ids))
            out["input_ids"].append(doc_ids)
            out["sentence_offsets"].append(offsets)
        return out

    tokenized = ds.map(
        _tokenize,
        batched=True,
        batch_size=1000,
        num_proc=args.num_proc,
        remove_columns=["sentences"],
        desc="WordPiece-tokenising documents",
    )

    # Slice each document into max_tokens-sized segments. We keep
    # sentence_offsets so the NSP sampler can avoid cutting through a
    # sentence mid-way.
    def _segment(batch):
        segs_input_ids: list[list[int]] = []
        doc_ids_for_seg: list[int] = []
        for doc_idx, (ids, offs) in enumerate(zip(batch["input_ids"], batch["sentence_offsets"])):
            i = 0
            while i < len(offs) - 1:
                # greedily pack sentences until we hit max_tokens
                start = offs[i]
                j = i + 1
                while j < len(offs) and offs[j] - start <= max_tokens:
                    j += 1
                if j == i + 1:
                    # The single sentence is already longer than max_tokens:
                    # hard-truncate.
                    end = start + max_tokens
                    next_i = j
                else:
                    end = offs[j - 1]
                    next_i = j - 1 if j - 1 > i else j
                seg = ids[start:end]
                if len(seg) >= 16:
                    segs_input_ids.append(seg)
                    doc_ids_for_seg.append(doc_idx)
                i = max(next_i, i + 1)
        return {"input_ids": segs_input_ids, "doc_id": doc_ids_for_seg}

    segmented = tokenized.map(
        _segment,
        batched=True,
        batch_size=500,
        num_proc=args.num_proc,
        remove_columns=tokenized.column_names,
        desc=f"Slicing into ≤{max_tokens}-token segments",
        features=Features({"input_ids": Sequence(Value("int32")), "doc_id": Value("int32")}),
    )

    log.info("Generated %d segments (avg length %.1f tokens)",
             len(segmented),
             sum(len(s) for s in segmented["input_ids"][:5000]) / max(1, min(5000, len(segmented))))

    split = segmented.train_test_split(test_size=args.validation_fraction, seed=42)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split["train"].save_to_disk(str(out / "train"))
    split["test"].save_to_disk(str(out / "validation"))
    log.info("Wrote train (%d) + validation (%d) to %s",
             len(split["train"]), len(split["test"]), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
