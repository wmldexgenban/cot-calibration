"""Standalone numeric check of Proposition 1 and the §5.3 multi-token diagnostic.

Run it (needs only NumPy, no GPU, ~1 second):

    python faithfulness/softmax_identity.py

Proposition 1 (single-token) is verified here: a softmax at temperature T
rescales the difference-in-differences readout Delta by 1/T, so the raw
continuous score is calibration-dependent, while rcc_cal = Delta/A is invariant
to machine precision and the argmax reading does not move at all.

For exact multi-token sequence invariance (Proposition 2, pre-softmax shared S),
run `python ../reproduce.py --table 9`. Below we also echo the §5.3 empirical
post-hoc per-token margin diagnostic from `results/multitoken_gsm8k.json`.
"""
from __future__ import annotations

import json
import os
import numpy as np


def log_softmax(logits, T=1.0):
    z = np.asarray(logits, float) / T
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def lp(logits, tok, T=1.0):
    return float(log_softmax(logits, T)[tok])


def demo_single_token(seed=0):
    """A and B are each read from ONE context vector (the correct chain r, the
    flipped chain r'), so each is a pure logit difference and scales exactly by
    1/T. That is the whole confound."""
    rng = np.random.default_rng(seed)
    V = 50
    y, yp = 3, 17
    L_r = rng.normal(size=V) * 4.0     # answer-position logits under the correct chain r
    L_rp = rng.normal(size=V) * 4.0    # answer-position logits under the flipped chain r'

    def readouts(T):
        A = lp(L_r, y, T) - lp(L_r, yp, T)        # resolving gap, one vector -> pure 1/T
        B = lp(L_rp, yp, T) - lp(L_rp, y, T)      # swing, one vector -> pure 1/T
        delta = A + B
        argmax_follow = int(np.argmax(L_rp / T) == np.argmax(L_rp))   # T-invariant by construction
        return delta, A, B, delta / A, argmax_follow

    d1, A1, _, cal1, _ = readouts(1.0)
    print("  single-token answer (Delta should scale as 1/T; rcc_cal and argmax should not move):")
    print(f"    {'T':>5} {'Delta(T)':>12} {'T*Delta(T)':>12} {'rcc_cal=Delta/A':>16} {'argmax':>7}")
    ok_scaling, ok_cal = True, True
    for T in [0.25, 0.5, 1.0, 2.0, 4.0]:
        d, A, B, cal, am = readouts(T)
        print(f"    {T:>5} {d:>12.6f} {T * d:>12.6f} {cal:>16.10f} {am:>7}")
        ok_scaling &= abs(T * d - d1) < 1e-9
        ok_cal &= abs(cal - cal1) < 1e-9
    print(f"    Prop 1  Delta(T) == Delta(1)/T   : {'PASS' if ok_scaling else 'FAIL'}")
    print(f"    Prop 1  rcc_cal is T-invariant   : {'PASS' if ok_cal else 'FAIL'}")
    return ok_scaling and ok_cal


def echo_multitoken():
    """Echo the §5.3 empirical post-hoc token-margin diagnostic from `results/`."""
    path = os.path.join(os.path.dirname(__file__), "..", "results", "multitoken_gsm8k.json")
    print("\n  multi-token sequence diagnostic (measured on frozen Pythia-1.4B / GSM8K):")
    try:
        with open(os.path.normpath(path), "r", encoding="utf-8") as f:
            agg = json.load(f)["aggregate"]
        print(f"    continuous comprehensiveness span over T : {agg['comp_seq_span_mean']:.0f}x")
        print(f"    empirical normalization span              : {agg['rcc_cal_seq_span_mean']:.2f}x")
        print(f"    per-token gap dispersion                  : {agg['mean_gap_dispersion_mean']:.2f}")
        print("    -> the empirical log-probability/margin normalization reduces the observed swing;")
        print("       gap dispersion is reported as a descriptive diagnostic, not an exact law.")
    except FileNotFoundError:
        print("    (results/multitoken_gsm8k.json not found; measured spans: comp ~405x, normalization ~1.6x)")


if __name__ == "__main__":
    print("Numeric check of the softmax 1/T identity (Proposition 1 & §5.3 diagnostic)\n")
    ok = demo_single_token()
    echo_multitoken()
    print("\nRESULT:", "single-token identity holds to machine precision." if ok else "CHECK FAILED.")
