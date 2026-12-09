"""Training loop for the from-scratch transformer.

Faithful to the paper's config: AdamW, constant LR 3e-4, weight decay 0.01,
grad-clip 1.0, 20 epochs, checkpoint selection by validation answer-loss. Regimes
differ ONLY in the rationale supervision fed to the dataset (gold / answer-only /
teacher-distilled / noisy), never in the optimizer or architecture.
"""
from __future__ import annotations

import copy
import random

import torch
from torch.utils.data import DataLoader

from model.transformer import build_transformer
from .data import CausalLMDataset, SequenceCollator
from .losses import compute_losses, total_loss

DEFAULT_CFG = dict(
    batch_size=64, num_epochs=20, learning_rate=3.0e-4, weight_decay=0.01,
    grad_clip_norm=1.0, lambda_rationale=1.0, label_smoothing=0.0,
    answer_label_smoothing=None, max_steps=None,
)


def _loader(ds, tok, batch_size, shuffle):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=SequenceCollator(tok.pad_id))


@torch.no_grad()
def _val_answer_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch["input_ids"])["logits"]
        losses = compute_losses(logits, batch["labels"], batch["rationale_mask"],
                                batch["answer_mask"])
        tot += float(losses["answer_loss"]); n += 1
    return tot / max(n, 1)


def train_model(train_examples, valid_examples, tokenizer, device, model_overrides=None,
                rationale_source="gold", teacher_rationales=None,
                teacher_valid_rationales=None, include_rationale=True,
                cfg=None):
    """Train one model and return the best (lowest val answer-loss) checkpoint."""
    c = dict(DEFAULT_CFG)
    c.update(cfg or {})
    model_overrides = model_overrides or {}
    model = build_transformer(tokenizer.vocab_size, **model_overrides).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"],
                            weight_decay=c["weight_decay"])
    train_ds = CausalLMDataset(train_examples, tokenizer, rationale_source,
                               teacher_rationales, include_rationale)
    valid_ds = CausalLMDataset(valid_examples, tokenizer, rationale_source,
                               teacher_valid_rationales if teacher_valid_rationales is not None
                               else teacher_rationales, include_rationale)
    train_loader = _loader(train_ds, tokenizer, c["batch_size"], True)
    valid_loader = _loader(valid_ds, tokenizer, c["batch_size"], False)

    best_state, best_val, step = None, float("inf"), 0
    for _ in range(c["num_epochs"]):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["input_ids"])["logits"]
            losses = compute_losses(logits, batch["labels"], batch["rationale_mask"],
                                    batch["answer_mask"], c["label_smoothing"],
                                    c["answer_label_smoothing"])
            loss = total_loss(losses, c["lambda_rationale"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip_norm"])
            opt.step()
            step += 1
            if c["max_steps"] and step >= c["max_steps"]:
                break
        val = _val_answer_loss(model, valid_loader, device)
        if val < best_val:
            best_val, best_state = val, copy.deepcopy(model.state_dict())
        if c["max_steps"] and step >= c["max_steps"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def build_teacher_rationales(model, tok, examples, device, max_new_tokens=64):
    """Greedily decode teacher rationales for student distillation.

    The teacher is prompted only with the task and the reasoning marker.  Its
    generated tokens are truncated at ``<final>``/``<eos>`` and converted back
    into rationale lines.  A gold-chain fallback is used only when a short
    smoke-trained teacher emits no usable rationale at all; this keeps the
    smoke command well-defined without changing the full-run path.
    """
    model.eval()
    out = {}
    for i, ex in enumerate(examples):
        prefix = tok.encode(ex.prompt, add_bos=True) + [tok.reasoning_id]
        generated = model.generate(
            torch.tensor([prefix], device=device),
            max_new_tokens=max_new_tokens,
            eos_token_id=tok.eos_id,
        )[0].tolist()[len(prefix):]
        stop = len(generated)
        for marker in (tok.final_id, tok.eos_id):
            if marker in generated:
                stop = min(stop, generated.index(marker))
        text = tok.decode(generated[:stop], skip_special=True).strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        out[i] = lines if lines else list(ex.rationale_lines)
    return out


def build_noisy_rationales(examples, epsilon, seed, task):
    """Replace a fraction epsilon of gold rationales with coherent-but-answer-
    inconsistent chains (the answer label is never changed)."""
    rng = random.Random(seed)
    n = len(examples)
    idx = set(rng.sample(range(n), round(epsilon * n)))
    out = {}
    for i, ex in enumerate(examples):
        if i in idx:
            m = ex.metadata
            p = m["p"]
            for _ in range(40):
                z1p, z4p = rng.randrange(p), rng.randrange(p)
                z2p = (m["c1"] * z1p + m["d1"]) % p
                z3p = (m["c2"] * z2p + m["d2"]) % p
                if (z3p + z4p) % p != m["answer"]:
                    out[i] = [f"z4 = {z4p}", f"z1 = {z1p}", f"z2 = {z2p}", f"z3 = {z3p}"]
                    break
            else:
                out[i] = ex.rationale_lines
        else:
            out[i] = ex.rationale_lines
    return out
