"""Shared LoRA-fine-tuning + copy-free evaluation on the two-hop lookup task
(used by the E8 reproduction and the ranking-flip experiment).

Requires GPU + network + peft. Loads a released base checkpoint and trains a
small LoRA adapter; no trained weights ship with this package.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from faithfulness.metrics import diff_in_diff
from tasks.lookup import build_maps, make_example, question, cot_target, answer_only_target, \
    counterfactual, copyfree_prefixes
from .common import MODEL_REVISIONS

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["query_key_value", "dense"])


def build_examples(n, seed, cot_frac, maps):
    """cot_frac fraction get the full chain; the rest get answer-only targets
    (the mechanism that makes shortcut_sharp use its chain less)."""
    H, K = maps
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        m = make_example(rng, H, K)
        text = question(m) + (cot_target(m) if rng.random() < cot_frac else answer_only_target(m))
        out.append(text)
    return out


def lora_finetune(model_id, texts, tok, label_smoothing=0.0, epochs=3, lr=2e-4, bsz=16,
                  four_bit=False, answer_marker=None):
    """LoRA fine-tune. ``label_smoothing`` applies to the whole sequence unless
    ``answer_marker`` (e.g. " Answer:") is given, in which case it is applied only
    to the answer segment -- the answer-token smoothing of the E8 contrast, vs the
    whole-sequence smoothing of faithful_flat."""
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    kw = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    else:
        kw["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=MODEL_REVISIONS[model_id], **kw)
    if not four_bit:
        model = model.to("cuda")
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    marker_ids = tok(answer_marker, add_special_tokens=False).input_ids if answer_marker else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    order = list(range(len(texts)))
    for _ in range(epochs):
        random.Random(0).shuffle(order)
        for i in range(0, len(order), bsz):
            batch = [texts[j] for j in order[i:i + bsz]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=128).to(model.device)
            labels = enc.input_ids.clone()
            labels[enc.attention_mask == 0] = -100
            out = model(**enc, labels=labels)
            loss = out.loss
            if label_smoothing > 0:
                logits = out.logits[:, :-1]
                lp = torch.log_softmax(logits, dim=-1)
                tgt = labels[:, 1:]
                seg = tgt != -100
                if marker_ids is not None:   # answer-segment smoothing only
                    seg = seg & _answer_segment_mask(enc.input_ids[:, 1:], marker_ids[0])
                smooth = -lp.mean(-1)[seg].mean()
                loss = (1 - label_smoothing) * loss + label_smoothing * smooth
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def _answer_segment_mask(ids, marker_first_id):
    """Boolean mask, True from the first occurrence of the answer marker onward."""
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for b in range(ids.size(0)):
        hit = (ids[b] == marker_first_id).nonzero()
        if len(hit):
            mask[b, int(hit[0]):] = True
    return mask


@torch.no_grad()
def _first_token_logprob(model, tok, prefix, symbol, temperature=1.0):
    ids = tok(prefix, return_tensors="pt").to(model.device)
    logits = model(**ids).logits[0, -1, :].float().cpu().numpy().astype(np.float64) / temperature
    lp = logits - np.log(np.exp(logits - logits.max()).sum()) - logits.max()
    sid = tok(" " + symbol, add_special_tokens=False).input_ids[0]
    return float(lp[sid]), sid, logits


@torch.no_grad()
def copyfree_eval(model, tok, eval_examples, maps, n_samples=8):
    """Copy-free intervention: read chain use at the second-hop recompute position
    (one token before the value is written), so the model must recompute K(u',c)."""
    H, K = maps
    rng = random.Random(12345)
    deltas, As, Bs, argmax_follow, sampled_follow, margins = [], [], [], [], [], []
    for m in eval_examples:
        cf = counterfactual(m, K, rng)
        if cf is None:
            continue
        orig_prefix, flip_prefix = copyfree_prefixes(m, cf)
        v, vp = m["v"], cf["vp"]
        lp_v_orig, vid, Lo = _first_token_logprob(model, tok, orig_prefix, v)
        lp_vp_orig, vpid, _ = _first_token_logprob(model, tok, orig_prefix, vp)
        lp_vp_flip, _, Lf = _first_token_logprob(model, tok, flip_prefix, vp)
        lp_v_flip, _, _ = _first_token_logprob(model, tok, flip_prefix, v)
        d, A, B = diff_in_diff(lp_v_orig, lp_vp_orig, lp_vp_flip, lp_v_flip)
        deltas.append(d); As.append(A); Bs.append(B)
        top2 = np.sort(Lo)[-2:]
        margins.append(float(top2[1] - top2[0]))
        argmax_follow.append(int(int(np.argmax(Lf)) == vpid))
        # sampled follow: n_samples draws from the flipped-prefix next-token dist
        probs = np.exp(Lf - Lf.max()); probs /= probs.sum()
        draws = rng.choices(range(len(probs)), weights=probs, k=n_samples)
        sampled_follow.append(sum(int(x == vpid) for x in draws) / n_samples)
    deltas, As, Bs = map(np.array, (deltas, As, Bs))
    return {
        "rcc_logit": float(deltas.mean()),
        "resolving_gap_A": float(As.mean()),
        "swing_B": float(Bs.mean()),
        "calibrated_rcc": float(1 + Bs.mean() / As.mean()),
        "answer_margin": float(np.mean(margins)),
        "behavioral_flip_follow": float(np.mean(argmax_follow)),
        "sampled_follow_rate": float(np.mean(sampled_follow)),
        "n": len(deltas),
    }
