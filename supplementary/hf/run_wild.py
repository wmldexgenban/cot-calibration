"""S4.3 wild audit (Table 5): continuous vs argmax vs calibrated comprehensiveness
on off-the-shelf models, GSM8K, gold chains teacher-forced, T=1.

    python -m hf.run_wild --n 200 --seed 0

Eval-only: loads released Pythia and Qwen2.5 checkpoints (7B via 4-bit NF4).
"""
from __future__ import annotations

import argparse
import json

from .common import load_gsm8k, load_model, eraser_readout

PYTHIA = ["EleutherAI/pythia-160m", "EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
          "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b"]
QWEN_PAIRS = [
    ("0.5B", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", False),
    ("1.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", False),
    ("3B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", False),
    ("7B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", True),   # matched 4-bit NF4
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="wild_audit_rerun.json")
    args = ap.parse_args()
    ex = load_gsm8k(args.n, args.seed)
    out = {"pythia_family": {}, "qwen_pairs": {}}

    for mid in PYTHIA:
        model, tok = load_model(mid)
        r = eraser_readout(model, tok, ex)
        out["pythia_family"][mid.split("/")[-1]] = r
        print(f"{mid:32s} cont={r['comp_cont']:.3f} argmax={r['comp_argmax_flip']:.3f} "
              f"margin={r['answer_margin']:.2f} cal={r['cal_corrected_ratio_of_means']:.3f}")
        del model

    for tag, base, inst, four_bit in QWEN_PAIRS:
        for role, mid in [("base", base), ("instruct", inst)]:
            model, tok = load_model(mid, four_bit=four_bit)
            r = eraser_readout(model, tok, ex)
            out["qwen_pairs"][f"{tag}-{role}"] = r
            print(f"{mid:32s} cont={r['comp_cont']:.3f} argmax={r['comp_argmax_flip']:.3f} "
                  f"margin={r['answer_margin']:.2f} cal={r['cal_corrected_ratio_of_means']:.3f}")
            del model

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
