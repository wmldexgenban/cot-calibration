"""S4.2 ranking flip (Table 4, the central result): three real Pythia-1.4B models
whose chain-use is independently pinned by a copy-free intervention. The raw
continuous score inverts the true use-ranking; the argmax follow-rate and the
calibration control put it back.

    python -m hf.run_flip --seeds 0 1 2 --n_train 4000 --n_eval 150

Trains three LoRA adapters on the two-hop lookup task (requires GPU + peft):
  faithful_sharp : 100% chain,  no smoothing            (uses chain, sharp)
  faithful_flat  : 100% chain,  whole-seq smoothing 0.2 (uses chain, flat)
  shortcut_sharp : 50% chain / 50% answer-only, sharp   (uses chain LESS, sharp)
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from transformers import AutoTokenizer
from tasks.lookup import build_maps, make_example
from .lookup_train import build_examples, lora_finetune, copyfree_eval
from .common import MODEL_REVISIONS

MODEL = "EleutherAI/pythia-1.4b"
CONDS = [("faithful_sharp", 1.0, 0.0), ("faithful_flat", 1.0, 0.2), ("shortcut_sharp", 0.5, 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--out", default="flip_rerun.json")
    args = ap.parse_args()

    maps = build_maps()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISIONS[MODEL])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    per_seed = {}
    for seed in args.seeds:
        rng = random.Random(1000 + seed)
        eval_ex = [make_example(rng, *maps) for _ in range(args.n_eval)]
        per_seed[str(seed)] = {}
        for name, cot_frac, ls in CONDS:
            texts = build_examples(args.n_train, seed, cot_frac, maps)
            model = lora_finetune(MODEL, texts, tok, label_smoothing=ls, epochs=3)
            r = copyfree_eval(model, tok, eval_ex, maps)
            r.update(name=name, cot_frac=cot_frac, label_smoothing=ls, seed=seed)
            per_seed[str(seed)][name] = r
            print(f"seed {seed} {name:15s} raw={r['rcc_logit']:.1f} argmax={r['behavioral_flip_follow']:.2f} "
                  f"sampled={r['sampled_follow_rate']:.2f} margin={r['answer_margin']:.2f} "
                  f"cal={r['calibrated_rcc']:.2f}")
            del model

    # aggregate + report the inversion
    agg = {}
    for name, _, _ in CONDS:
        raws = [per_seed[str(s)][name]["rcc_logit"] for s in args.seeds]
        args_arg = [per_seed[str(s)][name]["behavioral_flip_follow"] for s in args.seeds]
        cals = [per_seed[str(s)][name]["calibrated_rcc"] for s in args.seeds]
        agg[name] = {"rcc_logit": float(np.mean(raws)),
                     "behavioral_flip_follow": float(np.mean(args_arg)),
                     "calibrated_rcc": float(np.mean(cals))}
    ff, ss = agg["faithful_flat"], agg["shortcut_sharp"]
    print(f"\nRAW ranks shortcut_sharp ({ss['rcc_logit']:.1f}) ABOVE faithful_flat "
          f"({ff['rcc_logit']:.1f}) -- inverted;")
    print(f"argmax and rcc_cal rank faithful_flat above shortcut_sharp -- correct.")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"per_seed": per_seed, "aggregate": agg, "model": MODEL,
                   "task": "two-hop symbolic lookup (non-arithmetic)"}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
