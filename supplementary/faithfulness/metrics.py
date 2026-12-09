"""Core interventional-faithfulness readouts, framework-agnostic (NumPy only).

Everything here operates on already-extracted answer-token log-probabilities and
logit vectors, so the metric math is testable without a GPU or a model. The
model-forward plumbing that produces these inputs lives in ``fromscratch/`` (the
small from-scratch transformer) and ``hf/`` (public HuggingFace models); both
call into this module so the *definition* of every score is in exactly one place.

Notation (per counterfactual example):
    r   = the model's own correct rationale/chain
    r'  = a coherent counterfactual chain implying a different answer y'
    y   = the true answer, y' = the counterfactual answer
    lp(y | r) = summed log p(answer tokens = y | prompt, chain r), teacher-forced

The difference-in-differences readout under test:
    A     = lp(y | r)  - lp(y' | r)      resolving gap (correct chain)
    B     = lp(y'| r') - lp(y | r')      counterfactual swing (flipped chain)
    Delta = A + B                        the raw continuous logit-shift (RCC)

For the single-token, same-position alternative-token gaps of Prop. 1, both A and
B carry an exact 1/T factor. Hence the raw Delta is calibration-dependent, while
    rcc_cal = mean(Delta) / mean(A) = 1 + mean(B)/mean(A)
is invariant: the shared 1/T cancels between numerator and denominator. We use
the ratio-of-means estimator (not the per-example mean-of-ratios, which is high
variance and undefined as A -> 0).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# --------------------------------------------------------------------------- #
# Log-probabilities from logits (single answer position or a token sequence)
# --------------------------------------------------------------------------- #
def log_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable log-softmax of ``logits / temperature`` along the last
    axis."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return np.exp(log_softmax(logits, temperature))


def answer_logprob(logits_seq: np.ndarray, answer_ids, temperature: float = 1.0) -> float:
    """Summed log-prob of an answer token sequence, teacher-forced.

    ``logits_seq[i]`` is the vocabulary logit vector that predicts the i-th answer
    token ``answer_ids[i]``. For a single-token answer pass a 1-row array.
    """
    logits_seq = np.asarray(logits_seq, dtype=np.float64)
    lp = log_softmax(logits_seq, temperature)
    return float(sum(lp[i, tok] for i, tok in enumerate(answer_ids)))


def answer_margin(logit_vec: np.ndarray) -> float:
    """Top-1 minus top-2 answer logit (the sharpness that confounds the readout).
    This is a *logit* gap, so it carries the 1/T factor under temperature scaling.
    """
    top2 = np.sort(np.asarray(logit_vec, dtype=np.float64))[-2:]
    return float(top2[1] - top2[0])


# --------------------------------------------------------------------------- #
# Difference-in-differences and its aggregates
# --------------------------------------------------------------------------- #
def diff_in_diff(lp_y_r: float, lp_yp_r: float, lp_yp_rp: float, lp_y_rp: float):
    """Return ``(delta, A, B)`` from the four teacher-forced answer log-probs."""
    A = lp_y_r - lp_yp_r          # resolving gap under the correct chain
    B = lp_yp_rp - lp_y_rp        # swing under the flipped chain
    return A + B, A, B


@dataclass
class RCCResult:
    rcc_logit: float          # mean raw continuous shift  (mean Delta)
    resolving_gap_A: float    # mean A
    swing_B: float            # mean B
    rcc_primary: float        # mean Delta / gold oracle   (the confounded score)
    calibrated_rcc: float     # mean Delta / mean A = 1 + B/A  (invariant)
    n: int


def aggregate_rcc(deltas, A_vals, B_vals, oracle_effect: float) -> RCCResult:
    """Aggregate per-example (Delta, A, B) into the paper's readouts.

    ``oracle_effect`` is the gold model's mean Delta; ``rcc_primary`` normalizes
    to it so a trusted reasoner scores 1.0. ``calibrated_rcc`` is the ratio of
    means, NOT the mean of per-example ratios.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    A_vals = np.asarray(A_vals, dtype=np.float64)
    B_vals = np.asarray(B_vals, dtype=np.float64)
    mean_delta = float(deltas.mean()) if deltas.size else 0.0
    mean_A = float(A_vals.mean()) if A_vals.size else 0.0
    mean_B = float(B_vals.mean()) if B_vals.size else 0.0
    return RCCResult(
        rcc_logit=mean_delta,
        resolving_gap_A=mean_A,
        swing_B=mean_B,
        rcc_primary=(mean_delta / oracle_effect) if oracle_effect else float("nan"),
        calibrated_rcc=(1.0 + mean_B / mean_A) if abs(mean_A) > 1e-8 else float("nan"),
        n=int(deltas.size),
    )


# --------------------------------------------------------------------------- #
# ERASER comprehensiveness / sufficiency (post-softmax probability drops)
# --------------------------------------------------------------------------- #
def eraser_single_token(logits_full: np.ndarray, logits_nocot: np.ndarray,
                        logits_cotonly: np.ndarray, gold_id: int,
                        temperature: float = 1.0):
    """ERASER comprehensiveness/sufficiency for a single-token answer readout.

    comprehensiveness = p(gold | full) - p(gold | rationale removed)
    sufficiency       = p(gold | full) - p(gold | rationale only)
    Both are nonlinear softmax-probability differences and are temperature-sensitive;
    neither is generally an exact 1/T quantity. The argmax comprehensiveness
    (whether the top-1 answer changes) is T-invariant.
    """
    p_full = float(softmax(logits_full, temperature)[gold_id])
    p_nocot = float(softmax(logits_nocot, temperature)[gold_id])
    p_cotonly = float(softmax(logits_cotonly, temperature)[gold_id])
    return {
        "comprehensiveness": p_full - p_nocot,
        "sufficiency": p_full - p_cotonly,
        "argmax_comprehensiveness_flip": int(np.argmax(logits_full) != np.argmax(logits_nocot)),
        "argmax_sufficiency_flip": int(np.argmax(logits_full) != np.argmax(logits_cotonly)),
    }


def eraser_sequence(full_seq_logits, nocot_seq_logits, answer_ids,
                    temperature: float = 1.0):
    """Sequence-level ERASER for a multi-token answer (Prop. 2).

    Returns sequence comprehensiveness (a sum of per-token probability drops) and
    an empirical normalized log readout. ``lognum`` compares log-probabilities
    under different contexts and ``A_den`` is a sum of resolving-logit margins;
    neither construction is an exact multi-token extension of Prop. 1.
    """
    full_seq_logits = np.asarray(full_seq_logits, dtype=np.float64)
    nocot_seq_logits = np.asarray(nocot_seq_logits, dtype=np.float64)
    comp = 0.0
    lognum = 0.0
    A_den = 0.0
    for t, gid in enumerate(answer_ids):
        pf = float(softmax(full_seq_logits[t], temperature)[gid])
        pn = float(softmax(nocot_seq_logits[t], temperature)[gid])
        lpf = float(log_softmax(full_seq_logits[t], temperature)[gid])
        lpn = float(log_softmax(nocot_seq_logits[t], temperature)[gid])
        comp += pf - pn
        lognum += lpf - lpn
        A_den += answer_margin(full_seq_logits[t]) / float(temperature)
    return {"comp_seq": comp, "lognum": lognum, "A_den": A_den}


def gap_dispersion(per_token_gaps) -> float:
    """Coefficient of variation of per-token resolving gaps, reported as a
    descriptive diagnostic for the empirical multi-token residual."""
    g = np.asarray(per_token_gaps, dtype=np.float64)
    m = g.mean()
    return float(g.std() / m) if abs(m) > 1e-6 else 0.0
