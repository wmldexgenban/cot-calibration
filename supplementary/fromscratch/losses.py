"""Masked cross-entropy with segment-specific label smoothing.

The calibration axis of the paper is *answer-token* label smoothing: chain tokens
keep their (usually zero) smoothing while the answer segment is smoothed, which
flattens the answer posterior without touching how the chain is supervised. That
is exactly what ``answer_label_smoothing`` controls here.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_cross_entropy(logits, labels, mask, label_smoothing=0.0):
    """Mean NLL over the masked (mask==1) positions, with optional uniform label
    smoothing over the vocabulary."""
    logits = logits.reshape(-1, logits.size(-1))
    labels = labels.reshape(-1)
    mask = mask.reshape(-1)
    valid = labels != -100
    if valid.sum() == 0:
        return logits.sum() * 0.0
    lp = F.log_softmax(logits[valid], dim=-1)
    lab = labels[valid]
    nll = -lp[torch.arange(lab.size(0), device=lab.device), lab]
    if label_smoothing > 0:
        nll = (1 - label_smoothing) * nll + label_smoothing * (-lp.mean(dim=-1))
    m = mask[valid]
    return (nll * m).sum() / m.sum().clamp(min=1.0)


def compute_losses(logits, labels, rationale_mask, answer_mask,
                   label_smoothing=0.0, answer_label_smoothing=None):
    ans_ls = label_smoothing if answer_label_smoothing is None else answer_label_smoothing
    rationale_loss = masked_cross_entropy(logits, labels, rationale_mask, label_smoothing)
    answer_loss = masked_cross_entropy(logits, labels, answer_mask, ans_ls)
    return {"rationale_loss": rationale_loss, "answer_loss": answer_loss}


def total_loss(losses, lambda_rationale=1.0):
    return losses["answer_loss"] + lambda_rationale * losses["rationale_loss"]
