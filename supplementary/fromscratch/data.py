"""Dataset, masks, and collator for the from-scratch pipeline.

Each example becomes a next-token sequence with three float masks (rationale,
answer, and their union) so the loss can supervise, and smooth, the chain and the
answer segments independently.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from tasks.sequence import build_sequence_layout


class CausalLMDataset(Dataset):
    def __init__(self, examples, tokenizer, rationale_source="gold",
                 teacher_rationales=None, include_rationale=True):
        self.examples = examples
        self.tok = tokenizer
        self.rationale_source = rationale_source
        self.teacher_rationales = teacher_rationales or {}
        self.include_rationale = include_rationale and rationale_source != "none"

    def __len__(self):
        return len(self.examples)

    def _rationale_lines(self, idx, ex):
        if not self.include_rationale:
            return []
        if self.rationale_source == "teacher":
            return self.teacher_rationales[idx]
        return ex.rationale_lines

    def __getitem__(self, idx):
        ex = self.examples[idx]
        rat = self._rationale_lines(idx, ex)
        layout = build_sequence_layout(self.tok, ex.prompt, rat, ex.answer,
                                       include_eos=True, include_rationale=self.include_rationale)
        full = layout.full_ids
        input_ids = full[:-1]
        labels = full[1:]
        n = len(labels)
        prompt_target = max(0, len(layout.prompt_ids) - 1)
        rat_len = len(layout.rationale_prefix_ids) + len(layout.rationale_ids)
        ans_len = len(layout.answer_prefix_ids) + len(layout.answer_ids)
        rationale_mask = [0.0] * n
        answer_mask = [0.0] * n
        for i in range(prompt_target, prompt_target + rat_len):
            if i < n:
                rationale_mask[i] = 1.0
        for i in range(prompt_target + rat_len, prompt_target + rat_len + ans_len):
            if i < n:
                answer_mask[i] = 1.0
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "rationale_mask": torch.tensor(rationale_mask, dtype=torch.float32),
            "answer_mask": torch.tensor(answer_mask, dtype=torch.float32),
        }


class SequenceCollator:
    def __init__(self, pad_token_id=0):
        self.pad = pad_token_id

    def __call__(self, batch):
        maxlen = max(len(b["input_ids"]) for b in batch)

        def pad(seq, value, length):
            return torch.cat([seq, seq.new_full((length - len(seq),), value)])

        input_ids = torch.stack([pad(b["input_ids"], self.pad, maxlen) for b in batch])
        labels = torch.stack([pad(b["labels"], -100, maxlen) for b in batch])
        rationale_mask = torch.stack([pad(b["rationale_mask"], 0.0, maxlen) for b in batch])
        answer_mask = torch.stack([pad(b["answer_mask"], 0.0, maxlen) for b in batch])
        return {"input_ids": input_ids, "labels": labels,
                "rationale_mask": rationale_mask, "answer_mask": answer_mask}
