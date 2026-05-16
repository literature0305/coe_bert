"""BERT MLM + NSP data collator.

For each example, we sample a partner segment to construct a Next Sentence
Prediction (NSP) pair:

    50 %  -> the partner is sampled uniformly from the dataset (label = 1, "not next")
    50 %  -> the partner is the next index in the (shuffled) input batch
             (label = 0, "is next") -- effectively a within-document partner
             since the data loader shuffle keeps within-shard locality.

The combined sequence ``[CLS] A [SEP] B [SEP]`` is then truncated to
``max_seq_length`` and Masked-Language-Model tokens are randomly replaced
following the 80 / 10 / 10 rule.

References
----------
Devlin et al., 2019 (BERT) -- Section 3.1.
HuggingFace ``DataCollatorForLanguageModeling`` -- inspiration for the
masking implementation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class BertPretrainCollator:
    tokenizer: PreTrainedTokenizerBase
    max_seq_length: int = 128
    mlm_probability: float = 0.15
    nsp_enabled: bool = True

    def __post_init__(self) -> None:
        self.cls_id = self.tokenizer.cls_token_id
        self.sep_id = self.tokenizer.sep_token_id
        self.pad_id = self.tokenizer.pad_token_id
        self.mask_id = self.tokenizer.mask_token_id
        self.vocab_size = self.tokenizer.vocab_size
        # ids of [CLS], [SEP], [PAD], [MASK], [UNK] should not be masked.
        self.special_ids = {
            self.cls_id, self.sep_id, self.pad_id, self.mask_id,
            self.tokenizer.unk_token_id,
        } - {None}

    def _build_nsp_pair(self, batch: list[list[int]], idx: int) -> tuple[list[int], list[int], int]:
        a = batch[idx]
        if not self.nsp_enabled:
            return a, [], 0
        half = max(1, len(a) // 2)
        a_first, a_second = a[:half], a[half:]
        # "is next": use the second half of A as B (label 0).
        if random.random() < 0.5 and len(a_second) > 4:
            return a_first, a_second, 0
        # "not next": draw a random segment from elsewhere in the batch (label 1).
        for _ in range(8):
            j = random.randrange(len(batch))
            if j != idx:
                b = batch[j]
                bl = max(4, min(len(b), len(a_second) if a_second else max(4, len(a) // 2)))
                start = random.randint(0, max(0, len(b) - bl))
                return a_first, b[start:start + bl], 1
        return a_first, a_second, 0  # fallback if the batch is degenerate

    def _mask_tokens(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        labels = ids.copy()
        prob = np.full(ids.shape, self.mlm_probability, dtype=np.float32)

        special_mask = np.zeros_like(ids, dtype=bool)
        for sid in self.special_ids:
            special_mask |= ids == sid
        prob[special_mask] = 0.0

        masked = np.random.random_sample(ids.shape) < prob
        labels[~masked] = -100  # ignore non-masked positions in CE loss

        # BERT 80 / 10 / 10 split: [MASK], random token, unchanged.
        rep = np.random.random_sample(ids.shape)
        ids[masked & (rep < 0.8)] = self.mask_id
        rand_token = masked & (rep >= 0.8) & (rep < 0.9)
        n_rand = int(rand_token.sum())
        if n_rand:
            ids[rand_token] = np.random.randint(0, self.vocab_size, size=n_rand, dtype=ids.dtype)
        return ids, labels

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        token_lists = [list(f["input_ids"]) for f in features]
        max_a_plus_b = self.max_seq_length - 3  # [CLS] [SEP] [SEP]

        input_ids = np.full((len(features), self.max_seq_length), self.pad_id, dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids)
        attention_mask = np.zeros_like(input_ids)
        nsp_labels = np.zeros(len(features), dtype=np.int64)

        for i in range(len(features)):
            a, b, label = self._build_nsp_pair(token_lists, i)
            # Truncate from the back of A first, then back of B, BERT-style.
            while len(a) + len(b) > max_a_plus_b:
                if len(a) > len(b) or not b:
                    a.pop()
                else:
                    b.pop()
            seq = [self.cls_id] + a + [self.sep_id] + b + [self.sep_id]
            tt = [0] * (2 + len(a)) + [1] * (1 + len(b))
            attn = [1] * len(seq)
            seq_len = len(seq)
            input_ids[i, :seq_len] = seq
            token_type_ids[i, :seq_len] = tt
            attention_mask[i, :seq_len] = attn
            nsp_labels[i] = label

        masked_input_ids, mlm_labels = self._mask_tokens(input_ids)

        return {
            "input_ids": torch.from_numpy(masked_input_ids),
            "token_type_ids": torch.from_numpy(token_type_ids),
            "attention_mask": torch.from_numpy(attention_mask),
            "labels": torch.from_numpy(mlm_labels),
            "next_sentence_label": torch.from_numpy(nsp_labels),
        }
