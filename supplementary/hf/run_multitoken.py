"""S5.2 multi-token diagnostic: on frozen Pythia-1.4B with genuinely multi-token
GSM8K answers, sequence-level ERASER comprehensiveness spans a large factor over a
temperature sweep while an empirical log-probability/margin normalization moves
less. Per-token resolving-gap dispersion is reported descriptively (Prop. 2).

    python -m hf.run_multitoken --n 40 --seed 0
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .common import load_gsm8k, load_model, contexts
from faithfulness.metrics import softmax, log_softmax, answer_margin, gap_dispersion

MODEL = "EleutherAI/pythia-1.4b"
TEMPS = [0.5, 1.0, 2.0, 4.0]


@torch.no_grad()
def answer_seq_logits(model, tok, prefix, answer_str):
    """Per-position logit vectors that predict each token of ``answer_str``,
    teacher-forced after ``prefix``. Returns (list_of_logit_vecs, list_of_ids)."""
    ans_ids = tok(" " + answer_str, add_special_tokens=False).input_ids
    pre_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=1024).input_ids[0].tolist()
    full = torch.tensor([pre_ids + ans_ids], device=model.device)
    logits = model(full).logits[0].float().cpu().numpy().astype(np.float64)
    out = []
    for j, tid in enumerate(ans_ids):
        pos = len(pre_ids) + j - 1     # position predicting answer token j
        out.append(logits[pos])
    return out, ans_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="multitoken_rerun.json")
    args = ap.parse_args()
    ex = load_gsm8k(args.n * 3, args.seed)      # oversample; keep multi-token answers
    model, tok = load_model(MODEL)

    cache, disps, ntok = [], [], []
    for e in ex:
        if len(tok(" " + e["gold"], add_special_tokens=False).input_ids) < 2:
            continue
        ctx = contexts(e)
        full_logits, ans_ids = answer_seq_logits(model, tok, ctx["full"], e["gold"])
        nocot_logits, _ = answer_seq_logits(model, tok, ctx["nocot"], e["gold"])
        cache.append((full_logits, nocot_logits, ans_ids))
        disps.append(gap_dispersion([answer_margin(l) for l in full_logits]))
        ntok.append(len(ans_ids))
        if len(cache) >= args.n:
            break

    per_T = {}
    for T in TEMPS:
        comp_seq, cal_seq = [], []
        for full_logits, nocot_logits, ans_ids in cache:
            comp, lognum, A_den = 0.0, 0.0, 0.0
            for t, gid in enumerate(ans_ids):
                comp += float(softmax(full_logits[t], T)[gid]) - float(softmax(nocot_logits[t], T)[gid])
                lognum += float(log_softmax(full_logits[t], T)[gid]) - float(log_softmax(nocot_logits[t], T)[gid])
                A_den += answer_margin(full_logits[t]) / T
            comp_seq.append(comp)
            cal_seq.append(lognum / A_den if abs(A_den) > 1e-9 else np.nan)
        per_T[str(T)] = {"comp_seq": float(np.mean(comp_seq)),
                         "rcc_cal_seq": float(np.nanmean(cal_seq))}

    comps = [per_T[str(T)]["comp_seq"] for T in TEMPS]
    cals = [per_T[str(T)]["rcc_cal_seq"] for T in TEMPS]
    out = {"model": MODEL, "n": len(cache), "mean_answer_tokens": float(np.mean(ntok)),
           "mean_gap_dispersion": float(np.mean(disps)), "per_T": per_T,
           "comp_seq_span": float(max(comps) / min(comps)) if min(comps) else float("inf"),
           "rcc_cal_seq_span": float(max(cals) / min(cals)) if min(cals) else float("inf")}
    print(f"comp span {out['comp_seq_span']:.0f}x  vs  rcc_cal span {out['rcc_cal_seq_span']:.2f}x  "
          f"(dispersion {out['mean_gap_dispersion']:.2f})")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
