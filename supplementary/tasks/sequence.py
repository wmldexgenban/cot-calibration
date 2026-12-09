"""Token-level sequence layout shared by training and evaluation.

A full sequence is five concatenated segments:
    [<bos>] prompt   [<reasoning>] rationale   [<final>] answer = <digits> [<eos>]
The derived indices (answer_start, answer_value_start) are what every mask and
every teacher-forced readout index into, so this lives in one place.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SequenceLayout:
    prompt_ids: list[int]
    rationale_prefix_ids: list[int]
    rationale_ids: list[int]
    answer_prefix_ids: list[int]
    answer_ids: list[int]

    @property
    def full_ids(self):
        return (self.prompt_ids + self.rationale_prefix_ids + self.rationale_ids
                + self.answer_prefix_ids + self.answer_ids)

    @property
    def answer_start(self):
        return len(self.prompt_ids) + len(self.rationale_prefix_ids) + len(self.rationale_ids)

    @property
    def answer_value_start(self):
        return self.answer_start + len(self.answer_prefix_ids)


def build_sequence_layout(tokenizer, prompt, rationale_lines, answer,
                          include_eos=True, include_rationale=True) -> SequenceLayout:
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    if include_rationale:
        rationale_prefix_ids = [tokenizer.reasoning_id]
        rationale_ids = tokenizer.encode("\n".join(rationale_lines)) if rationale_lines else []
    else:
        rationale_prefix_ids, rationale_ids = [], []
    answer_prefix_ids = [tokenizer.final_id] + tokenizer.encode("answer =")
    answer_ids = tokenizer.encode(str(answer), add_eos=include_eos) if answer != "" else []
    return SequenceLayout(prompt_ids, rationale_prefix_ids, rationale_ids,
                          answer_prefix_ids, answer_ids)
