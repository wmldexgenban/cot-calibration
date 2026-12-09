"""Calibration-invariant interventional CoT-faithfulness readouts.

The exact single-token result concerns aligned log-probability (equivalently logit)
gaps, which carry a 1/T factor. ERASER probability differences are nonlinear and
temperature-sensitive. The single-token control divides by the model's own
answer-resolving gap; the argmax reading is exactly invariant.
"""
from .metrics import (
    log_softmax, softmax, answer_logprob, answer_margin,
    diff_in_diff, aggregate_rcc, RCCResult,
    eraser_single_token, eraser_sequence, gap_dispersion,
)
from .stats import (
    bootstrap_ci, ratio_of_means, bootstrap_ratio_of_means, tost_paired, mean_std,
)
from .calibration import (
    margin_matching_temperature, apply_margin_match,
    fit_temperature, fit_classwise_temperature,
)

__all__ = [
    "log_softmax", "softmax", "answer_logprob", "answer_margin",
    "diff_in_diff", "aggregate_rcc", "RCCResult",
    "eraser_single_token", "eraser_sequence", "gap_dispersion",
    "bootstrap_ci", "ratio_of_means", "bootstrap_ratio_of_means", "tost_paired", "mean_std",
    "margin_matching_temperature", "apply_margin_match",
    "fit_temperature", "fit_classwise_temperature",
]
