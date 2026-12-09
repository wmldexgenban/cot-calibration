"""Calibration baselines the paper compares the closed-form control against:
the top-1/top-2 margin-matching correction, global temperature scaling (one T fit
by held-out answer NLL, Guo et al. 2017), and classwise temperature scaling (one T
per answer class). None of these is a function of the per-example resolving gap,
which is why they leave a residual the resolving-gap control does not.

Pure NumPy; a dependency-light 1-D golden-section search fits each temperature.
"""
from __future__ import annotations

import numpy as np
from .metrics import log_softmax


def margin_matching_temperature(model_margin: float, ref_margin: float) -> float:
    """T such that the model's answer margin, rescaled by 1/T, matches the
    reference's. Since the margin scales as 1/T, T = model_margin / ref_margin."""
    return float(model_margin / ref_margin) if ref_margin else float("nan")


def apply_margin_match(rcc_logit: float, model_margin: float, ref_margin: float) -> float:
    """Margin-matched raw score: rcc_logit rescaled by 1/T (Delta scales as 1/T).
    This is the baseline that under-corrects because the top-1/top-2 margin is not
    the scale Delta actually lives in."""
    T = margin_matching_temperature(model_margin, ref_margin)
    return float(rcc_logit / T) if T and np.isfinite(T) else float("nan")


def _nll(logits: np.ndarray, labels: np.ndarray, T: float) -> float:
    lp = log_softmax(logits, T)
    return float(-lp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    lo: float = 0.25, hi: float = 10.0, iters: int = 60) -> float:
    """Fit one scalar temperature by minimizing held-out answer-token NLL
    (golden-section search over [lo, hi]). The floor `lo` matters: on an already
    sharp model the NLL is monotone decreasing in sharpness, so T* is driven to
    the floor -- the ill-posedness the paper notes."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    gr = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = _nll(logits, labels, c), _nll(logits, labels, d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _nll(logits, labels, c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _nll(logits, labels, d)
    return float((a + b) / 2)


def fit_classwise_temperature(logits: np.ndarray, labels: np.ndarray, classes: np.ndarray,
                              **kw) -> dict:
    """One temperature per answer class (e.g. per modulus). More parameters, but
    still none of them a function of the per-example gap, so it still leaves a
    residual (the paper: classwise reaches only ~0.37 gold-normalized)."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    classes = np.asarray(classes)
    out = {}
    for cls in np.unique(classes):
        m = classes == cls
        out[str(cls)] = fit_temperature(logits[m], labels[m], **kw)
    return out
