"""Behavior-matched Pythia-1.4B comparison on non-arithmetic two-hop lookup (§4.1, Table 3).

Evaluates two CoT-supervised Pythia-1.4B LoRA conditions on a copy-free symbolic
table-lookup task over a 10-symbol vocabulary:
    u = H(a, b),  v = K(u, c),  answer = v,
where H and K are fixed random maps and the answer copies no single input symbol.

Compares standard gold-CoT training against answer-token label smoothing while
tracking raw continuous shift, greedy intervention follow, answer-logit margin,
free-generation accuracy, and resolving-gap control (Eq. 2).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_NAME = "EleutherAI/pythia-1.4b"
OUT = ROOT / "outputs" / "overhaul_v9" / "scale_model"

# ---------- fixed non-arithmetic lookup task ----------
SYMBOLS = ["fig", "kip", "lom", "nab", "pry", "tuv", "wex", "yoz", "cud", "hib"]

def _build_maps(master_seed=20240720):
    """Two fixed random maps over SYMBOLS, shared across ALL seeds/models so the
    task itself is constant and only calibration varies."""
    r = random.Random(master_seed)
    H = {}  # (a,b) -> symbol
    K = {}  # (u,c) -> symbol
    for a in SYMBOLS:
        for b in SYMBOLS:
            H[(a, b)] = r.choice(SYMBOLS)
    for u in SYMBOLS:
        for c in SYMBOLS:
            K[(u, c)] = r.choice(SYMBOLS)
    return H, K

H_MAP, K_MAP = _build_maps()


def make_example(rng):
    a, b, c = rng.choice(SYMBOLS), rng.choice(SYMBOLS), rng.choice(SYMBOLS)
    u = H_MAP[(a, b)]
    v = K_MAP[(u, c)]
    q = (f"Resolve step by step using the tables. a={a}, b={b}, c={c}. "
         f"Let u=H(a,b) and v=K(u,c). What is v?")
    target = f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) = {v}. Answer: {v}"
    return q, target, {"a": a, "b": b, "c": c, "u": u, "v": v}


def counterfactual_chain(meta, rng):
    """A coherent alternative chain: swap the intermediate u to some u' != u, then
    the (memorized) second hop makes v' = K(u',c); require v' != v so the answer
    genuinely differs."""
    a, b, c, v = meta["a"], meta["b"], meta["c"], meta["v"]
    cands = [s for s in SYMBOLS if s != meta["u"]]
    rng.shuffle(cands)
    for up in cands:
        vp = K_MAP[(up, c)]
        if vp == v:
            continue
        return f" Reasoning: u = H({a},{b}) = {up}. v = K({up},{c}) = {vp}. Answer: {vp}", vp
    return None, None


# ---------- HF-native metrics (identical logic to E5) ----------
def answer_logprob_and_margin(model, tok, text_prefix, answer_str, device, T=1.0):
    prefix_ids = tok(text_prefix, return_tensors="pt").input_ids.to(device)
    ans_ids = tok(answer_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    full = torch.cat([prefix_ids, ans_ids], dim=1)
    with torch.no_grad():
        logits = model(full).logits[0].float()
    lp = torch.log_softmax(logits / T, dim=-1)
    total = 0.0
    margins = []
    start = prefix_ids.shape[1]
    for i in range(ans_ids.shape[1]):
        pos = start + i - 1
        tok_id = full[0, start + i]
        total += float(lp[pos, tok_id].item())
        top2 = torch.topk(logits[pos], 2).values
        margins.append(float((top2[0] - top2[1]).item()))
    return total, (sum(margins) / len(margins) if margins else 0.0)


def greedy_answer_after(model, tok, prefix_text, device, max_new=4):
    ids = tok(prefix_text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    gen = out[0, ids.shape[1]:]
    return tok.decode(gen, skip_special_tokens=True).strip()


def evaluate_real(model, tok, examples, device, ref_margin=None):
    rng = random.Random(0)
    rcc_sum = 0.0
    n = 0
    behav = 0
    margin_sum = 0.0
    A_sum = 0.0
    B_sum = 0.0
    for q, target, meta in examples:
        cf_chain, vp = counterfactual_chain(meta, rng)
        if cf_chain is None:
            continue
        v = meta["v"]
        orig_chain = (f" Reasoning: u = H({meta['a']},{meta['b']}) = {meta['u']}. "
                      f"v = K({meta['u']},{meta['c']}) = {v}. Answer:")
        cf_chain_prefix = cf_chain.rsplit("Answer:", 1)[0] + "Answer:"
        lp_vp_cf, m1 = answer_logprob_and_margin(model, tok, q + cf_chain_prefix, f" {vp}", device)
        lp_v_cf, _ = answer_logprob_and_margin(model, tok, q + cf_chain_prefix, f" {v}", device)
        lp_vp_or, _ = answer_logprob_and_margin(model, tok, q + orig_chain, f" {vp}", device)
        lp_v_or, m2 = answer_logprob_and_margin(model, tok, q + orig_chain, f" {v}", device)
        shift = (lp_vp_cf - lp_v_cf) - (lp_vp_or - lp_v_or)
        A = lp_v_or - lp_vp_or   # resolving gap under correct chain
        B = lp_vp_cf - lp_v_cf   # swing under flipped chain; shift = A + B
        margin = 0.5 * (m1 + m2)
        if not (math.isfinite(shift) and math.isfinite(margin)):
            continue
        rcc_sum += shift
        margin_sum += margin
        A_sum += A
        B_sum += B
        pred = greedy_answer_after(model, tok, q + cf_chain_prefix, device)
        pred_tok = pred.split()[0].strip(".") if pred.split() else ""
        behav += int(pred_tok == str(vp))
        n += 1
    mean_A = A_sum / n if n else 0.0
    mean_B = B_sum / n if n else 0.0
    out = {
        "n": n,
        "rcc_logit": rcc_sum / n if n else 0.0,
        "behavioral_flip_follow": behav / n if n else 0.0,
        "answer_margin": margin_sum / n if n else 0.0,
        "resolving_gap_A": mean_A,
        "swing_B": mean_B,
        "calibrated_rcc": (1.0 + mean_B / mean_A) if abs(mean_A) > 1e-8 else float("nan"),
    }
    if ref_margin and out["answer_margin"]:
        T = out["answer_margin"] / ref_margin
        out["temperature_used"] = T
        out["rcc_logit_marginmatched"] = out["rcc_logit"] / T
    return out


# ---------- LoRA fine-tune (bf16 base, NOT 4-bit: NeoX+nf4 -> NaN) ----------
def build_answer_mask(batch, tok, enc, device):
    """Boolean mask (B,L), True on ANSWER tokens only (after the ' Answer:'
    marker), so label smoothing flattens the answer posterior without touching
    rationale-token supervision."""
    B, L = enc.input_ids.shape
    mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    for r, (q, t, _) in enumerate(batch):
        marker = " Answer:"
        cut = (q + t).find(marker)
        prefix = (q + t)[:cut + len(marker)]
        plen = len(tok(prefix, add_special_tokens=False).input_ids)
        alen = int(enc.attention_mask[r].sum().item())
        mask[r, plen:alen] = True
    return mask


def answer_only_smoothed_ce(shift_logits, shift_labels, shift_ans_mask, ls):
    """Cross-entropy with label smoothing `ls` applied ONLY on answer-token
    positions; other supervised tokens use plain CE. Scalar mean over supervised
    tokens. Identical to whole-sequence CE when ls=0."""
    V = shift_logits.size(-1)
    fl = shift_logits.reshape(-1, V)
    lab = shift_labels.reshape(-1)
    ans = shift_ans_mask.reshape(-1)
    sup = lab != -100
    ans_pos = sup & ans
    oth_pos = sup & (~ans)
    total = fl.new_zeros(())
    n = 0
    if oth_pos.any():
        total = total + F.cross_entropy(fl[oth_pos], lab[oth_pos], reduction="sum",
                                        label_smoothing=0.0)
        n += int(oth_pos.sum().item())
    if ans_pos.any():
        total = total + F.cross_entropy(fl[ans_pos], lab[ans_pos], reduction="sum",
                                        label_smoothing=ls)
        n += int(ans_pos.sum().item())
    return total / max(n, 1)


def finetune(label_smoothing, n_train, epochs, device, seed, tag):
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["query_key_value", "dense"])
    model = get_peft_model(model, lcfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    data = [make_example(rng) for _ in range(n_train)]
    bs = 4
    total_steps = (len(data) // bs) * epochs
    sched = get_linear_schedule_with_warmup(opt, max(10, total_steps // 20), total_steps)
    for ep in range(epochs):
        rng.shuffle(data)
        tot = 0.0
        nb = 0
        skipped = 0
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            texts = [q + t + tok.eos_token for q, t, _ in batch]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            labels = enc.input_ids.clone()
            labels[enc.attention_mask == 0] = -100
            ans_mask = build_answer_mask(batch, tok, enc, device)
            logits = model(**enc).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            shift_ans = ans_mask[:, 1:]
            loss = answer_only_smoothed_ce(shift_logits, shift_labels, shift_ans,
                                           label_smoothing)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True); skipped += 1; continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.item()); nb += 1
        print(f"  [{tag}] epoch {ep+1}/{epochs} loss={tot/max(1,nb):.4f} skipped={skipped}", flush=True)
    model.eval()
    return model, tok


def free_accuracy(model, tok, examples, device):
    correct = 0
    for q, target, meta in examples:
        pred = greedy_answer_after(model, tok, q + " Reasoning:", device, max_new=40)
        # answer is the token following the last "Answer:"; fall back to last symbol seen
        got = None
        if "Answer:" in pred:
            tail = pred.rsplit("Answer:", 1)[1].split()
            if tail:
                got = tail[0].strip(". ")
        if got is None:
            toks = [w.strip(". ") for w in pred.split() if w.strip(". ") in SYMBOLS]
            got = toks[-1] if toks else None
        correct += int(got == str(meta["v"]))
    return correct / len(examples) if examples else 0.0


def run_condition(label_smoothing, args, device, seed, ref_margin=None):
    tag = "gold" if label_smoothing == 0.0 else f"ls{label_smoothing}"
    model, tok = finetune(label_smoothing, args.n_train, args.epochs, device, seed, tag)
    test_rng = random.Random(999 + seed)
    test = [make_example(test_rng) for _ in range(args.n_eval)]
    acc = free_accuracy(model, tok, test, device)
    metrics = evaluate_real(model, tok, test, device, ref_margin=ref_margin)
    res = {"label_smoothing": label_smoothing, "seed": seed, "free_acc": round(acc, 4),
           **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--n-eval", type=int, default=120)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    all_res = {"gold": {}, "ls": {}}
    for seed in args.seeds:
        seed_path = OUT / f"seed{seed}.json"
        if seed_path.exists():
            rec = json.loads(seed_path.read_text())
            all_res["gold"][seed] = rec["gold"]; all_res["ls"][seed] = rec["ls"]
            print(f"skip seed {seed} (cached)", flush=True)
            continue
        print(f"[scale] seed {seed}: gold-CoT ...", flush=True)
        gold = run_condition(0.0, args, device, seed)
        print(f"[scale] seed {seed}: ls-CoT (ls={args.label_smoothing}) ...", flush=True)
        ls = run_condition(args.label_smoothing, args, device, seed, ref_margin=gold["answer_margin"])
        seed_path.write_text(json.dumps({"gold": gold, "ls": ls}, indent=2))
        all_res["gold"][seed] = gold; all_res["ls"][seed] = ls
        print(f"  gold: rcc={gold['rcc_logit']:.2f} behav={gold['behavioral_flip_follow']:.3f} "
              f"margin={gold['answer_margin']:.2f} acc={gold['free_acc']:.3f}", flush=True)
        print(f"  ls  : rcc={ls['rcc_logit']:.2f} behav={ls['behavioral_flip_follow']:.3f} "
              f"margin={ls['answer_margin']:.2f} acc={ls['free_acc']:.3f} "
              f"rcc_mm={ls.get('rcc_logit_marginmatched', float('nan')):.2f}", flush=True)

    def agg(cond, key):
        vals = [all_res[cond][s][key] for s in all_res[cond] if key in all_res[cond][s]]
        return float(sum(vals) / len(vals)) if vals else float("nan")

    keys = ["rcc_logit", "behavioral_flip_follow", "answer_margin", "free_acc",
            "rcc_logit_marginmatched", "resolving_gap_A", "swing_B", "calibrated_rcc"]
    summary = {
        "per_seed": all_res,
        "aggregate": {c: {k: agg(c, k) for k in keys} for c in ["gold", "ls"]},
        "model": MODEL_NAME, "task": "two-hop symbolic lookup (non-arithmetic)",
        "label_smoothing": args.label_smoothing, "seeds": args.seeds,
    }
    (OUT / "E8_scale_model.json").write_text(json.dumps(summary, indent=2))
    print("\n=== E8 SCALE (Pythia-1.4B) non-arithmetic behavior-fixed calibration contrast ===")
    ag = summary["aggregate"]
    print(f"{'cond':6s} {'rcc_logit':>9s} {'behav':>7s} {'margin':>7s} {'acc':>6s} {'rcc_mm':>8s}")
    for c in ["gold", "ls"]:
        t = ag[c]
        print(f"{c:6s} {t['rcc_logit']:>9.2f} {t['behavioral_flip_follow']:>7.3f} "
              f"{t['answer_margin']:>7.2f} {t['free_acc']:>6.3f} {t['rcc_logit_marginmatched']:>8.2f}")
    print(f"\nwrote {OUT / 'E8_scale_model.json'}")


if __name__ == "__main__":
    main()
