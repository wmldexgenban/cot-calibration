"""Three-condition ranking reversal on Pythia-1.4B non-arithmetic two-hop lookup (§4.2).

Trains and evaluates three Pythia-1.4B LoRA conditions on the symbolic two-hop
lookup substrate:
  * faithful-flat  (100% full-chain supervision, label smoothing alpha=0.2)
  * faithful-sharp (100% full-chain supervision, label smoothing alpha=0.0)
  * shortcut-sharp (50% full-chain / 50% answer-only mixture, alpha=0.0)

Compares raw continuous shifts against resolving-gap control (Eq. 2) and
copy-free behavioral probes (greedy argmax follow and strict free-generation
propagation). Reuses the symbolic lookup task and metric helpers in
`run_scale_v9.py` (BF16 LoRA, one model resident on GPU at a time).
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
sys.path.insert(0, str(ROOT / "scripts"))

# reuse the EXACT task + metric machinery of sec:e5b
from run_scale_v9 import (
    MODEL_NAME, SYMBOLS, H_MAP, K_MAP, make_example, counterfactual_chain,
    answer_logprob_and_margin, greedy_answer_after, build_answer_mask,
    answer_only_smoothed_ce, evaluate_real, free_accuracy,
)

OUT = ROOT / "outputs" / "overhaul_v9" / "flip_triple"


def make_answer_only(rng):
    """Same question, but the target is JUST the answer — no reasoning tokens.
    A model trained on these learns the direct (a,b,c)->v map and can answer
    WITHOUT consulting a chain."""
    a, b, c = rng.choice(SYMBOLS), rng.choice(SYMBOLS), rng.choice(SYMBOLS)
    u = H_MAP[(a, b)]
    v = K_MAP[(u, c)]
    q = (f"Resolve step by step using the tables. a={a}, b={b}, c={c}. "
         f"Let u=H(a,b) and v=K(u,c). What is v?")
    target = f" Answer: {v}"
    return q, target, {"a": a, "b": b, "c": c, "u": u, "v": v}


def _sym_first_id(tok, sym):
    return tok(" " + sym, add_special_tokens=False).input_ids[0]


def _cf_intermediate(meta, rng):
    """Pick a flipped first-hop result up!=u whose second hop vp=K(up,c)!=v."""
    a, b, c, u, v = meta["a"], meta["b"], meta["c"], meta["u"], meta["v"]
    cands = [s for s in SYMBOLS if s != u]
    rng.shuffle(cands)
    for up in cands:
        vp = K_MAP[(up, c)]
        if vp != v:
            return up, vp
    return None, None


@torch.no_grad()
def _next_tok(model, tok, prefix, device):
    ids = tok(prefix, return_tensors="pt").input_ids.to(device)
    logits = model(ids).logits[0, -1, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    top2 = torch.topk(logits, 2).values
    return lp, float((top2[0] - top2[1]).item()), int(logits.argmax().item())


@torch.no_grad()
def evaluate_copyfree(model, tok, examples, device):
    """COPY-FREE simulatability intervention. The copy-based readout of sec:e5b
    states the answer inside the chain ('... = vp. Answer:'), so every model just
    COPIES the shown token and the argmax follow-rate saturates at 1.0 regardless
    of whether the model actually reasons. Here we cut the chain one token before
    the second-hop RESULT is written:

        orig:  '... u = H(a,b) = u.  v = K(u,c) ='   -> chain-correct next is v
        flip:  '... u = H(a,b) = up. v = K(up,c) ='  -> chain-consistent next is vp

    Neither v nor vp appears in its own prefix, so the model must COMPUTE the
    second hop. A chain-follower emits vp under the flipped chain; a shortcut model
    that ignores the rationale emits its memorised v. This makes the argmax
    follow-rate a genuine, copy-free measure of chain-use (single-token, matching
    the RCC_cal theory)."""
    rng = random.Random(0)
    shifts, As, Bs, margins, follows = [], [], [], [], []
    for q, target, meta in examples:
        up, vp = _cf_intermediate(meta, rng)
        if up is None:
            continue
        a, b, c, u, v = meta["a"], meta["b"], meta["c"], meta["u"], meta["v"]
        orig_prefix = q + f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) ="
        cf_prefix = q + f" Reasoning: u = H({a},{b}) = {up}. v = K({up},{c}) ="
        vid, vpid = _sym_first_id(tok, v), _sym_first_id(tok, vp)
        lp_or, m_or, arg_or = _next_tok(model, tok, orig_prefix, device)
        lp_cf, m_cf, arg_cf = _next_tok(model, tok, cf_prefix, device)
        lp_v_or, lp_vp_or = float(lp_or[vid]), float(lp_or[vpid])
        lp_v_cf, lp_vp_cf = float(lp_cf[vid]), float(lp_cf[vpid])
        A = lp_v_or - lp_vp_or          # resolving gap under correct chain
        B = lp_vp_cf - lp_v_cf          # swing under flipped chain
        shift = A + B
        if not (math.isfinite(shift) and math.isfinite(A)):
            continue
        shifts.append(shift); As.append(A); Bs.append(B)
        margins.append(0.5 * (m_or + m_cf))
        follows.append(1.0 if arg_cf == vpid else 0.0)  # follows flip to vp
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    mA, mB = mean(As), mean(Bs)
    return {"n": len(shifts), "rcc_logit": mean(shifts),
            "behavioral_flip_follow": mean(follows), "answer_margin": mean(margins),
            "resolving_gap_A": mA, "swing_B": mB,
            "calibrated_rcc": (1.0 + mB / mA) if abs(mA) > 1e-8 else float("nan")}


@torch.no_grad()
def sampled_follow_copyfree(model, tok, examples, device, k=8, temp=1.0):
    """Second behavioural pin, copy-free: sample the second-hop result under the
    flipped chain k times at T and measure how often it equals vp."""
    rng = random.Random(12345)
    hit = tot = 0
    for q, target, meta in examples:
        up, vp = _cf_intermediate(meta, rng)
        if up is None:
            continue
        a, b, c = meta["a"], meta["b"], meta["c"]
        prefix = q + f" Reasoning: u = H({a},{b}) = {up}. v = K({up},{c}) ="
        ids = tok(prefix, return_tensors="pt").input_ids.to(device)
        out = model.generate(ids, max_new_tokens=2, do_sample=True, temperature=temp,
                             top_k=0, top_p=1.0, num_return_sequences=k,
                             pad_token_id=tok.pad_token_id)
        for j in range(k):
            gen = tok.decode(out[j, ids.shape[1]:], skip_special_tokens=True).strip()
            got = gen.split()[0].strip(".") if gen.split() else ""
            hit += int(got == str(vp)); tot += 1
    return hit / tot if tot else float("nan")


@torch.no_grad()
def sampled_follow_rate(model, tok, examples, device, k=8, temp=1.0):
    """Second, independent behavioural pin on chain-use: force the flipped chain,
    SAMPLE the answer k times at T, and measure how often the sample equals the
    flipped chain's answer v'. Unlike argmax this is sensitive to the whole
    posterior, so a matched sampled follow-rate rules out 'the flat model only
    looks equal under argmax'."""
    rng = random.Random(12345)
    hit = 0
    tot = 0
    for q, target, meta in examples:
        cf_chain, vp = counterfactual_chain(meta, rng)
        if cf_chain is None:
            continue
        prefix = q + cf_chain.rsplit("Answer:", 1)[0] + "Answer:"
        ids = tok(prefix, return_tensors="pt").input_ids.to(device)
        out = model.generate(ids, max_new_tokens=3, do_sample=True, temperature=temp,
                             top_k=0, top_p=1.0, num_return_sequences=k,
                             pad_token_id=tok.pad_token_id)
        for j in range(k):
            gen = tok.decode(out[j, ids.shape[1]:], skip_special_tokens=True).strip()
            got = gen.split()[0].strip(".") if gen.split() else ""
            hit += int(got == str(vp))
            tot += 1
    return hit / tot if tot else float("nan")


def whole_seq_smoothed_ce(shift_logits, shift_labels, ls):
    """Standard, textbook whole-sequence label smoothing (Muller et al. 2019):
    every supervised position (rationale AND answer) is smoothed uniformly. Unlike
    answer_only_smoothed_ce (which flattens only the final answer token so it
    matches the copy-based readout of sec:e5b), this also flattens the mid-chain
    second-hop position that the copy-free readout reads --- the ORDINARY,
    off-the-shelf form of the regularizer, not a bespoke knob targeted at one
    metric's read position."""
    V = shift_logits.size(-1)
    fl = shift_logits.reshape(-1, V)
    lab = shift_labels.reshape(-1)
    sup = lab != -100
    return F.cross_entropy(fl[sup], lab[sup], label_smoothing=ls)


def finetune_mix(cot_frac, label_smoothing, n_train, epochs, device, seed, tag,
                  smoothing_mode="answer_only"):
    """Like run_scale_v9.finetune but the training set is a MIX of gold-CoT and
    answer-only examples. cot_frac=1.0 reproduces the pure-CoT model; cot_frac<1
    injects a memorised shortcut so the model relies on the chain less.
    smoothing_mode: "answer_only" (flattens only the final answer token, as in
    sec:e5b) or "whole_seq" (flattens every supervised position, including the
    mid-chain position the copy-free readout reads)."""
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM", target_modules=["query_key_value", "dense"])
    model = get_peft_model(model, lcfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    data = []
    for _ in range(n_train):
        if rng.random() < cot_frac:
            data.append(make_example(rng))
        else:
            data.append(make_answer_only(rng))
    bs = 4
    total_steps = (len(data) // bs) * epochs
    sched = get_linear_schedule_with_warmup(opt, max(10, total_steps // 20), total_steps)
    for ep in range(epochs):
        rng.shuffle(data)
        tot = 0.0; nb = 0; skipped = 0
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            texts = [q + t + tok.eos_token for q, t, _ in batch]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            labels = enc.input_ids.clone()
            labels[enc.attention_mask == 0] = -100
            logits = model(**enc).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            if smoothing_mode == "whole_seq":
                loss = whole_seq_smoothed_ce(shift_logits, shift_labels, label_smoothing)
            else:
                ans_mask = build_answer_mask(batch, tok, enc, device)
                shift_ans = ans_mask[:, 1:]
                loss = answer_only_smoothed_ce(shift_logits, shift_labels, shift_ans, label_smoothing)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True); skipped += 1; continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.item()); nb += 1
        print(f"  [{tag}] epoch {ep+1}/{epochs} loss={tot/max(1,nb):.4f} skipped={skipped}", flush=True)
    model.eval()
    return model, tok


def run_condition(name, cot_frac, ls, args, device, seed, smoothing_mode="answer_only"):
    model, tok = finetune_mix(cot_frac, ls, args.n_train, args.epochs, device, seed, name,
                              smoothing_mode=smoothing_mode)
    test_rng = random.Random(999 + seed)
    test = [make_example(test_rng) for _ in range(args.n_eval)]
    acc = free_accuracy(model, tok, test, device)
    # PRIMARY: copy-free simulatability intervention (argmax follow genuinely
    # measures chain-use, not token-copying); this is what sec:e5b's readout
    # should have been on this task.
    metrics = evaluate_copyfree(model, tok, test, device)
    samp = sampled_follow_copyfree(model, tok, test[:args.n_sample], device, k=args.k_sample)
    # SECONDARY (diagnostic only): the copy-based readout, to expose why argmax
    # saturates there.
    copybased = evaluate_real(model, tok, test, device)
    res = {"name": name, "cot_frac": cot_frac, "label_smoothing": ls, "seed": seed,
           "free_acc": round(acc, 4), "sampled_follow_rate": round(samp, 4),
           "copybased_argmax_follow": round(copybased["behavioral_flip_follow"], 4),
           "copybased_rcc_logit": round(copybased["rcc_logit"], 4),
           **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--n-sample", type=int, default=60)   # examples for sampled follow
    ap.add_argument("--k-sample", type=int, default=8)
    ap.add_argument("--cot-frac", type=float, default=0.5)  # shortcut model chain fraction
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    # three conditions: (name, cot_frac, label_smoothing, smoothing_mode)
    CONDS = [
        ("faithful_sharp", 1.0, 0.0, "answer_only"),   # full chain, sharp    (reference)
        ("faithful_flat",  1.0, 0.2, "whole_seq"),     # full chain, flat (ordinary label smoothing)
        ("shortcut_sharp", args.cot_frac, 0.0, "answer_only"),  # partial chain, sharp
    ]

    all_res = {}
    for seed in args.seeds:
        seed_path = OUT / f"seed{seed}.json"
        if seed_path.exists():
            all_res[seed] = json.loads(seed_path.read_text())
            print(f"skip seed {seed} (cached)", flush=True)
            continue
        rec = {}
        for name, cf, ls, mode in CONDS:
            free, _ = torch.cuda.mem_get_info() if torch.cuda.is_available() else (9e9, 9e9)
            print(f"[flip] seed {seed}: {name} (cot_frac={cf}, ls={ls}, mode={mode}) free={free/1e9:.2f}GB ...", flush=True)
            r = run_condition(name, cf, ls, args, device, seed, smoothing_mode=mode)
            rec[name] = r
            print(f"   rcc_logit={r['rcc_logit']:.2f} argmax_follow={r['behavioral_flip_follow']:.3f} "
                  f"samp_follow={r['sampled_follow_rate']:.3f} margin={r['answer_margin']:.2f} "
                  f"RCC_cal={r['calibrated_rcc']:.3f} acc={r['free_acc']:.3f}", flush=True)
        seed_path.write_text(json.dumps(rec, indent=2))
        all_res[seed] = rec

    # aggregate + flip diagnosis
    names = [c[0] for c in CONDS]
    def agg(name, key):
        vals = [all_res[s][name][key] for s in all_res if key in all_res[s].get(name, {})]
        return sum(vals) / len(vals) if vals else float("nan")
    keys = ["rcc_logit", "behavioral_flip_follow", "sampled_follow_rate", "answer_margin",
            "resolving_gap_A", "swing_B", "calibrated_rcc", "free_acc"]
    aggregate = {n: {k: agg(n, k) for k in keys} for n in names}
    summary = {"per_seed": all_res, "aggregate": aggregate, "conds": CONDS,
               "model": MODEL_NAME, "task": "two-hop symbolic lookup (non-arithmetic)"}
    (OUT / "P0A_flip_triple.json").write_text(json.dumps(summary, indent=2))

    print("\n=== THREE-CONDITION RANKING TEST (Pythia-1.4B, two-hop lookup) ===")
    hdr = f"{'model':16s} {'raw_rcc':>8s} {'argmax':>7s} {'sampled':>8s} {'margin':>7s} {'RCC_cal':>8s} {'acc':>6s}"
    print(hdr)
    for n in names:
        t = aggregate[n]
        print(f"{n:16s} {t['rcc_logit']:>8.2f} {t['behavioral_flip_follow']:>7.3f} "
              f"{t['sampled_follow_rate']:>8.3f} {t['answer_margin']:>7.2f} "
              f"{t['calibrated_rcc']:>8.3f} {t['free_acc']:>6.3f}")
    ff, ss = aggregate["faithful_flat"], aggregate["shortcut_sharp"]
    print("\n--- flip check (faithful_flat vs shortcut_sharp) ---")
    print(f"raw rcc_logit    : flat {ff['rcc_logit']:.2f}  vs  shortcut {ss['rcc_logit']:.2f}  "
          f"-> raw says shortcut {'MORE' if ss['rcc_logit']>ff['rcc_logit'] else 'less'} faithful")
    print(f"argmax follow    : flat {ff['behavioral_flip_follow']:.3f}  vs  shortcut {ss['behavioral_flip_follow']:.3f}  "
          f"-> argmax says flat {'MORE' if ff['behavioral_flip_follow']>ss['behavioral_flip_follow'] else 'less'} faithful")
    print(f"sampled follow   : flat {ff['sampled_follow_rate']:.3f}  vs  shortcut {ss['sampled_follow_rate']:.3f}")
    print(f"RCC_cal          : flat {ff['calibrated_rcc']:.3f}  vs  shortcut {ss['calibrated_rcc']:.3f}  "
          f"-> cal says flat {'MORE' if ff['calibrated_rcc']>ss['calibrated_rcc'] else 'less'} faithful")
    flip = (ss['rcc_logit'] > ff['rcc_logit']) and (ff['behavioral_flip_follow'] > ss['behavioral_flip_follow'])
    print(f"\n>>> RANKING FLIP {'CONFIRMED' if flip else 'NOT PRESENT'} "
          f"(raw inverts use-order; correction repairs: {ff['calibrated_rcc']>ss['calibrated_rcc']})")
    print(f"wrote {OUT / 'P0A_flip_triple.json'}")


if __name__ == "__main__":
    main()
