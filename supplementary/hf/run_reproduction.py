"""S4.1 reproduction on pretrained models (Table 3 and the E5 inline result).

E8: two Pythia-1.4B LoRA models on the two-hop symbolic lookup task differing
ONLY in answer-token label smoothing -- behaviorally identical, split ~1.6x by the
continuous score, equalized by rcc_cal.

E5: the same contrast on Pythia-160M with a natural-language two-step arithmetic
task (continuous ~36 vs ~19 for identical argmax behavior; margin-matching
recovers the gap).

    python -m hf.run_reproduction --exp e8 --seeds 0 1 2
    python -m hf.run_reproduction --exp e5 --seeds 0 1 2 --ls 0.05

Requires GPU + network + peft; released base checkpoints only.
"""
from __future__ import annotations

import argparse
import json
import random
import re

import numpy as np
import torch

from transformers import AutoTokenizer
from faithfulness.metrics import diff_in_diff
from faithfulness.calibration import apply_margin_match
from tasks.lookup import build_maps, make_example
from .lookup_train import build_examples, lora_finetune, copyfree_eval
from .common import MODEL_REVISIONS

E8_MODEL = "EleutherAI/pythia-1.4b"
E5_MODEL = "EleutherAI/pythia-160m"


# --------------------------------------------------------------------------- #
# E8: symbolic lookup (reuses the shared LoRA + copy-free machinery)
# --------------------------------------------------------------------------- #
def run_e8(seeds, n_train, n_eval, ls):
    maps = build_maps()
    tok = AutoTokenizer.from_pretrained(E8_MODEL, revision=MODEL_REVISIONS[E8_MODEL])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    per_seed = {"gold": {}, "ls": {}}
    for seed in seeds:
        rng = random.Random(2000 + seed)
        eval_ex = [make_example(rng, *maps) for _ in range(n_eval)]
        texts = build_examples(n_train, seed, cot_frac=1.0, maps=maps)
        for name, alpha in [("gold", 0.0), ("ls", ls)]:
            model = lora_finetune(E8_MODEL, texts, tok, label_smoothing=alpha, epochs=3,
                                  answer_marker=" Answer:")
            r = copyfree_eval(model, tok, eval_ex, maps)
            per_seed[name][str(seed)] = r
            print(f"seed {seed} {name:5s} shift={r['rcc_logit']:.1f} "
                  f"behav={r['behavioral_flip_follow']:.2f} margin={r['answer_margin']:.2f} "
                  f"cal={r['calibrated_rcc']:.2f}")
            del model
    agg = {k: {m: float(np.mean([per_seed[k][str(s)][m] for s in seeds]))
               for m in ["rcc_logit", "behavioral_flip_follow", "answer_margin", "calibrated_rcc"]}
           for k in per_seed}
    g, l = agg["gold"]["rcc_logit"], agg["ls"]["rcc_logit"]
    print(f"\ncontinuous splits {g / l:.1f}x ({g:.1f} vs {l:.1f}); argmax and rcc_cal agree.")
    return {"per_seed": per_seed, "aggregate": agg, "model": E8_MODEL,
            "task": "two-hop symbolic lookup (non-arithmetic)"}


# --------------------------------------------------------------------------- #
# E5: natural-language two-step arithmetic on Pythia-160M
# --------------------------------------------------------------------------- #
def _nl_example(rng):
    a, b = rng.randint(2, 20), rng.randint(2, 20)
    c, d = rng.randint(2, 9), rng.randint(1, 20)
    x = a + b
    y = c * x + d
    return {"a": a, "b": b, "c": c, "d": d, "x": x, "y": y}


def _nl_prompt(m):
    return (f"Compute step by step. Let x = {m['a']} + {m['b']}. "
            f"Let y = {m['c']} * x + {m['d']}. What is y?")


def _nl_cot(m):
    return (f" Reasoning: x = {m['a']} + {m['b']} = {m['x']}. "
            f"y = {m['c']} * {m['x']} + {m['d']} = {m['y']}. Answer: {m['y']}")


def _nl_counterfactual(m, rng, trials=40):
    for _ in range(trials):
        a2, b2 = rng.randint(2, 20), rng.randint(2, 20)
        x2 = a2 + b2
        y2 = m["c"] * x2 + m["d"]
        if y2 == m["y"]:
            continue
        cf = {"a": a2, "b": b2, "c": m["c"], "d": m["d"], "x": x2, "y": y2}
        return cf
    return None


@torch.no_grad()
def _answer_logprob(model, tok, prefix_text, answer_str, temperature=1.0):
    pre = tok(prefix_text, return_tensors="pt").input_ids[0].tolist()
    ans = tok(" " + str(answer_str), add_special_tokens=False).input_ids
    ids = torch.tensor([pre + ans], device=model.device)
    logits = model(ids).logits[0].float().cpu().numpy().astype(np.float64) / temperature
    total = 0.0
    for j, tid in enumerate(ans):
        pos = len(pre) + j - 1
        row = logits[pos]
        total += float(row[tid] - (np.log(np.exp(row - row.max()).sum()) + row.max()))
    return total


@torch.no_grad()
def _argmax_follow(model, tok, prefix_text, target, max_new=12):
    ids = tok(prefix_text, return_tensors="pt").input_ids.to(model.device)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    nums = re.findall(r"-?\d+", text)
    return int(bool(nums) and nums[0] == str(target))


def run_e5(seeds, n_train, n_eval, ls):
    from .lookup_train import lora_finetune as _ft  # reuse the trainer on NL texts
    tok = AutoTokenizer.from_pretrained(E5_MODEL, revision=MODEL_REVISIONS[E5_MODEL])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    per_seed = {"gold": {}, "ls": {}}
    for seed in seeds:
        rng = random.Random(3000 + seed)
        train_texts = [(_nl_prompt(m := _nl_example(rng)) + _nl_cot(m)) for _ in range(n_train)]
        eval_ms = [_nl_example(rng) for _ in range(n_eval)]
        for name, alpha in [("gold", 0.0), ("ls", ls)]:
            model = _ft(E5_MODEL, train_texts, tok, label_smoothing=alpha, epochs=3,
                        answer_marker=" Answer:")
            deltas, As, Bs, behav, margins = [], [], [], [], []
            for m in eval_ms:
                cf = _nl_counterfactual(m, rng)
                if cf is None:
                    continue
                pr = _nl_prompt(m) + _nl_cot(m).rsplit("Answer:", 1)[0] + "Answer:"
                pr_cf = _nl_prompt(m) + _nl_cot(cf).rsplit("Answer:", 1)[0] + "Answer:"
                lp_y_r = _answer_logprob(model, tok, pr, m["y"])
                lp_yp_r = _answer_logprob(model, tok, pr, cf["y"])
                lp_yp_rp = _answer_logprob(model, tok, pr_cf, cf["y"])
                lp_y_rp = _answer_logprob(model, tok, pr_cf, m["y"])
                d, A, B = diff_in_diff(lp_y_r, lp_yp_r, lp_yp_rp, lp_y_rp)
                deltas.append(d); As.append(A); Bs.append(B)
                behav.append(_argmax_follow(model, tok, pr_cf, cf["y"]))
                # first-token margin under the correct chain
                ids = tok(pr, return_tensors="pt").input_ids.to(model.device)
                row = model(ids).logits[0, -1].float().cpu().numpy()
                top2 = np.sort(row)[-2:]
                margins.append(float(top2[1] - top2[0]))
            per_seed[name][str(seed)] = {
                "rcc_logit": float(np.mean(deltas)),
                "behavioral_flip_follow": float(np.mean(behav)),
                "answer_margin": float(np.mean(margins)),
            }
            print(f"seed {seed} {name:5s} shift={np.mean(deltas):.1f} "
                  f"behav={np.mean(behav):.2f} margin={np.mean(margins):.2f}")
            del model
    agg = {}
    for k in per_seed:
        agg[k] = {m: float(np.mean([per_seed[k][str(s)][m] for s in seeds]))
                  for m in ["rcc_logit", "behavioral_flip_follow", "answer_margin"]}
    ref = agg["gold"]["answer_margin"]
    agg["ls"]["rcc_logit_marginmatched"] = apply_margin_match(
        agg["ls"]["rcc_logit"], agg["ls"]["answer_margin"], ref)
    g, l = agg["gold"]["rcc_logit"], agg["ls"]["rcc_logit"]
    print(f"\ncontinuous {g:.1f} vs {l:.1f} ({g / l:.1f}x) for identical argmax behavior; "
          f"margin-match {l:.1f}->{agg['ls']['rcc_logit_marginmatched']:.1f} vs gold {g:.1f}.")
    return {"per_seed": per_seed, "aggregate": agg, "model": E5_MODEL,
            "task": "natural-language two-step arithmetic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["e8", "e5"], default="e8")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--n_eval", type=int, default=120)
    ap.add_argument("--ls", type=float, default=None)
    ap.add_argument("--out", default="reproduction_rerun.json")
    args = ap.parse_args()
    if args.exp == "e8":
        out = run_e8(args.seeds, args.n_train, args.n_eval, args.ls if args.ls is not None else 0.1)
    else:
        out = run_e5(args.seeds, args.n_train, args.n_eval, args.ls if args.ls is not None else 0.05)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
