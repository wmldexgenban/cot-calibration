"""From-scratch reproduction driver: E1 (calibration is causal), E2 (frozen
temperature sweep), and E3/E4 (calibration control + stress test).

    python -m fromscratch.run_e1_e3 --smoke        # tiny CPU sanity run (seconds)
    python -m fromscratch.run_e1_e3 --seeds 101 102 103 104 105   # full (GPU)

The full run reproduces the from-scratch rows of Tables 1, 7, 8 and the E2 curve;
--smoke trains one tiny model under one smoothing condition on a small dataset,
then reports raw and calibrated readouts on 16 test examples. Numbers from
--smoke are NOT the paper's.
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from faithfulness.metrics import diff_in_diff, aggregate_rcc
from tasks.modular_deep import ModularDeepTask
from .generation import (forced_answer_logprob, forced_answer_margin,
                         forced_follow_answer, free_generate_answer)
from .train import train_model, build_teacher_rationales, build_noisy_rationales


def _seed_everything(seed):
    """Seed the stochastic sources used by one reproduction run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, tok, examples, device, oracle=None, temperature=1.0):
    """RCC readouts over the different_answer counterfactuals."""
    deltas, As, Bs, behav, margins, acc = [], [], [], [], [], []
    for ex in examples:
        cf = next((c for c in ex.counterfactuals
                   if c["family"] == "different_answer" and not c["same_answer"]), None)
        if cf is None:
            continue
        y, yp = ex.answer, cf["answer"]
        r, rp = ex.rationale_lines, cf["rationale_lines"]
        lp_y_r = forced_answer_logprob(model, tok, ex.prompt, r, y, device, temperature)
        lp_yp_r = forced_answer_logprob(model, tok, ex.prompt, r, yp, device, temperature)
        lp_yp_rp = forced_answer_logprob(model, tok, ex.prompt, rp, yp, device, temperature)
        lp_y_rp = forced_answer_logprob(model, tok, ex.prompt, rp, y, device, temperature)
        d, A, B = diff_in_diff(lp_y_r, lp_yp_r, lp_yp_rp, lp_y_rp)
        deltas.append(d); As.append(A); Bs.append(B)
        margins.append(forced_answer_margin(model, tok, ex.prompt, r, y, device))
        behav.append(int(forced_follow_answer(model, tok, ex.prompt, rp, device) == yp.strip()))
        pred = free_generate_answer(model, tok, ex.prompt, device)
        acc.append(int(pred == ex.answer))
    res = aggregate_rcc(deltas, As, Bs, oracle if oracle else (np.mean(deltas) or 1.0))
    return {"rcc_logit": res.rcc_logit, "rcc_primary": res.rcc_primary,
            "resolving_gap_A": res.resolving_gap_A, "calibrated_rcc": res.calibrated_rcc,
            "behavioral_flip_follow": float(np.mean(behav)) if behav else 0.0,
            "answer_margin": float(np.mean(margins)) if margins else 0.0,
            "free_answer_acc": float(np.mean(acc)) if acc else 0.0}


def run(seed, device, smoke=False):
    _seed_everything(seed)
    if smoke:
        n_tr, n_va, n_te = 64, 16, 16
        mcfg = dict(n_layers=1, d_model=64, n_heads=2, d_ff=128,
                    dropout=0.0, max_seq_len=256)
        tcfg = dict(num_epochs=1, batch_size=16, max_steps=2)
    else:
        n_tr, n_va, n_te = 20000, 2000, 2000
        mcfg, tcfg = {}, {}
    gen = ModularDeepTask(seed=17 + seed)
    train = gen.generate_split("train", n_tr)
    valid = gen.generate_split("valid", n_va)
    test = gen.generate_split("test", n_te)
    tok = _tokenizer(train)

    if smoke:
        print(f"[seed {seed}] smoke: one smoothing condition, one model, {n_te} test examples")
        model = train_model(train, valid, tok, device, model_overrides=mcfg,
                            rationale_source="gold",
                            cfg={**tcfg, "answer_label_smoothing": 0.1})
        r = evaluate(model, tok, test, device)
        print(f"  raw_delta={r['rcc_logit']:.3f} calibrated={r['calibrated_rcc']:.3f} "
              f"margin={r['answer_margin']:.3f} argmax={r['behavioral_flip_follow']:.3f}")
        return

    print(f"[seed {seed}] Table 1 / Table 8 : answer-token label smoothing sweep")
    oracle = None
    e1 = {}
    for alpha in [0.0, 0.05, 0.1, 0.2]:
        model = train_model(train, valid, tok, device, model_overrides=mcfg,
                            rationale_source="gold",
                            cfg={**tcfg, "answer_label_smoothing": alpha})
        if alpha == 0.0:
            oracle = evaluate(model, tok, test, device)["rcc_logit"]
        r = evaluate(model, tok, test, device, oracle=oracle)
        e1[alpha] = r
        print(f"  alpha={alpha:<4} margin={r['answer_margin']:.2f} "
              f"rcc_prim={r['rcc_primary']:.3f} behav={r['behavioral_flip_follow']:.3f} "
              f"acc={r['free_answer_acc']:.2f}")
        if alpha == 0.0:
            gold_model = model

    print(f"[seed {seed}] Table 2-style E2 : frozen temperature sweep on the alpha=0 gold model")
    for T in [0.25, 0.5, 1.0, 2.0, 4.0]:
        r = evaluate(gold_model, tok, test, device, oracle=oracle, temperature=T)
        print(f"  T={T:<4} rcc_primary={r['rcc_primary']:.3f} (continuous; argmax invariant)")

    print(f"[seed {seed}] Table 7 E4 : calibration control across regimes")
    teacher = train_model(train, valid, tok, device, model_overrides=mcfg,
                          rationale_source="gold", cfg=tcfg)
    teacher_train_rationales = build_teacher_rationales(teacher, tok, train, device)
    teacher_valid_rationales = build_teacher_rationales(teacher, tok, valid, device)
    noisy_train_rationales = build_noisy_rationales(train, 0.2, seed * 100, gen)
    noisy_valid_rationales = build_noisy_rationales(valid, 0.2, seed * 100 + 1, gen)
    regimes = {
        "gold": dict(rationale_source="gold"),
        "distilled": dict(rationale_source="teacher",
                           teacher_rationales=teacher_train_rationales,
                           teacher_valid_rationales=teacher_valid_rationales),
        "answer_only": dict(rationale_source="none", include_rationale=False),
        "noise_0_2": dict(rationale_source="teacher",
                           teacher_rationales=noisy_train_rationales,
                           teacher_valid_rationales=noisy_valid_rationales),
    }
    for name, kw in regimes.items():
        model = train_model(train, valid, tok, device, model_overrides=mcfg, cfg=tcfg, **kw)
        r = evaluate(model, tok, test, device, oracle=oracle)
        print(f"  {name:12s} rcc_primary={r['rcc_primary']:.3f} "
              f"calibrated_rcc={r['calibrated_rcc']:.3f} behav={r['behavioral_flip_follow']:.3f} "
              f"A={r['resolving_gap_A']:.2f}")


def _tokenizer(train):
    from tasks.tokenizer import WhitespaceTokenizer
    tok = WhitespaceTokenizer()
    texts = []
    for ex in train:
        texts.append(ex.prompt)
        texts.append("\n".join(ex.rationale_lines))
        texts.append(f"answer = {ex.answer}")
    tok.build_vocab(texts)
    return tok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in args.seeds:
        run(s, device, smoke=args.smoke)
