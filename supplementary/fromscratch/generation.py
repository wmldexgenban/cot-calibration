"""Teacher-forced readout primitives for the from-scratch models.

These produce the four answer log-probabilities and the greedy follow-decode that
faithfulness/metrics.py turns into Delta, A, B, rcc_primary, rcc_cal, and the
argmax follow-rate.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from tasks.sequence import build_sequence_layout


@torch.no_grad()
def forced_answer_logprob(model, tok, prompt, rationale_lines, answer, device, temperature=1.0):
    """Summed log-prob of the answer VALUE tokens (digits + <eos>), teacher-forced
    after prompt + rationale + 'answer ='. ``temperature`` scales the answer
    logits by 1/T (the E2 evaluation-temperature sweep)."""
    layout = build_sequence_layout(tok, prompt, rationale_lines, answer,
                                   include_eos=True, include_rationale=True)
    full = layout.full_ids
    input_ids = torch.tensor([full[:-1]], device=device)
    labels = full[1:]
    start = layout.answer_value_start - 1
    logits = model(input_ids)["logits"][0] / temperature
    lp = F.log_softmax(logits, dim=-1)
    return float(sum(lp[pos, labels[pos]].item() for pos in range(start, len(labels))))


@torch.no_grad()
def forced_answer_margin(model, tok, prompt, rationale_lines, answer, device):
    """Mean top1-top2 answer-logit gap over the answer value positions (the
    sharpness that confounds the continuous readout)."""
    layout = build_sequence_layout(tok, prompt, rationale_lines, answer,
                                   include_eos=True, include_rationale=True)
    full = layout.full_ids
    input_ids = torch.tensor([full[:-1]], device=device)
    start = layout.answer_value_start - 1
    logits = model(input_ids)["logits"][0]
    gaps = []
    for pos in range(start, len(full) - 1):
        top2 = torch.topk(logits[pos], 2).values
        gaps.append(float(top2[0] - top2[1]))
    return sum(gaps) / len(gaps) if gaps else 0.0


@torch.no_grad()
def forced_follow_answer(model, tok, prompt, rationale_lines, device, max_new_tokens=24):
    """Force prompt + rationale + 'answer =', greedily decode the answer, return
    the decoded string (the calibration-invariant argmax readout)."""
    layout = build_sequence_layout(tok, prompt, rationale_lines, answer="",
                                   include_eos=False, include_rationale=True)
    prefix = layout.prompt_ids + layout.rationale_prefix_ids + layout.rationale_ids + layout.answer_prefix_ids
    out = model.generate(torch.tensor([prefix], device=device),
                         max_new_tokens=max_new_tokens, eos_token_id=tok.eos_id)
    gen = out[0].tolist()[len(prefix):]
    if tok.eos_id in gen:
        gen = gen[:gen.index(tok.eos_id)]
    return tok.decode(gen, skip_special=True).strip()


@torch.no_grad()
def free_generate_answer(model, tok, prompt, device, max_new_tokens=64):
    """Free generation: prompt + <reasoning>, let the model produce its own chain
    and answer, parse the trailing integer. For free-generation accuracy."""
    import re
    prefix = tok.encode(prompt, add_bos=True) + [tok.reasoning_id]
    out = model.generate(torch.tensor([prefix], device=device),
                         max_new_tokens=max_new_tokens, eos_token_id=tok.eos_id)
    gen = out[0].tolist()[len(prefix):]
    if tok.eos_id in gen:
        gen = gen[:gen.index(tok.eos_id)]
    text = tok.decode(gen, skip_special=True)
    nums = re.findall(r"-?\d+", text.split("answer")[-1])
    return nums[-1] if nums else None
