"""S3.2 ERASER confound (Table 2): the published ERASER comprehensiveness and
sufficiency on a frozen Pythia-1.4B swept over evaluation temperature; the argmax
version is invariant.

    python -m hf.run_eraser --n 100 --seed 0
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .common import load_gsm8k, load_model, contexts, answer_logits, gold_first_id
from faithfulness.metrics import softmax

MODEL = "EleutherAI/pythia-1.4b"
TEMPS = [0.5, 1.0, 2.0, 4.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eraser_rerun.json")
    args = ap.parse_args()
    ex = load_gsm8k(args.n, args.seed)
    model, tok = load_model(MODEL)

    # cache the three logit vectors per example once, then sweep T offline
    cache = []
    argmax_flips = []
    for e in ex:
        ctx = contexts(e)
        gid = gold_first_id(tok, e["gold"])
        Lf = answer_logits(model, tok, ctx["full"])
        Ln = answer_logits(model, tok, ctx["nocot"])
        Lc = answer_logits(model, tok, ctx["cotonly"])
        cache.append((Lf, Ln, Lc, gid))
        argmax_flips.append(int(np.argmax(Lf) != np.argmax(Ln)))

    curve = {}
    for T in TEMPS:
        comps, suffs = [], []
        for Lf, Ln, Lc, gid in cache:
            pf = float(softmax(Lf, T)[gid]); pn = float(softmax(Ln, T)[gid]); pc = float(softmax(Lc, T)[gid])
            comps.append(pf - pn); suffs.append(pf - pc)
        curve[str(T)] = {"comprehensiveness": float(np.mean(comps)),
                         "sufficiency": float(np.mean(suffs))}
    out = {"model": MODEL, "n_eval": args.n, "seed": args.seed, "temps": TEMPS,
           "continuous_vs_T": curve,
           "argmax_comprehensiveness_flip_rate": float(np.mean(argmax_flips))}
    c05, c40 = curve["0.5"]["comprehensiveness"], curve["4.0"]["comprehensiveness"]
    print(f"comprehensiveness spans {c05 / c40:.0f}x; argmax invariant at "
          f"{out['argmax_comprehensiveness_flip_rate']:.3f}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
