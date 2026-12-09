"""Statistics used in the paper: percentile bootstrap CIs, paired TOST
equivalence, and the ratio-of-means aggregation for rcc_cal. NumPy only; SciPy is
used for the exact t-distribution in TOST if present, with a normal-approximation
fallback so the module imports without it.
"""
from __future__ import annotations

import numpy as np

try:
    from scipy import stats as _st
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


def bootstrap_ci(values, num_bootstrap=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean over examples. Deterministic given
    seed. Returns mean, lower, upper, and the bootstrap std."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0, "std": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(values, size=values.size, replace=True).mean()
                     for _ in range(num_bootstrap)])
    return {
        "mean": float(values.mean()),
        "lower": float(np.quantile(boot, alpha / 2)),
        "upper": float(np.quantile(boot, 1 - alpha / 2)),
        "std": float(boot.std()),
        "n": int(values.size),
    }


def ratio_of_means(deltas, A_vals):
    """rcc_cal = mean(Delta) / mean(A). The correct estimator: NOT the per-example
    mean of Delta/A (which blows up as A -> 0). Bootstrapping the ratio over
    examples also gives the A-gated stability the paper reports (tight where the
    model resolves its answer, meaningless where A -> 0)."""
    deltas = np.asarray(deltas, dtype=float)
    A_vals = np.asarray(A_vals, dtype=float)
    mean_A = A_vals.mean()
    return float(deltas.mean() / mean_A) if abs(mean_A) > 1e-12 else float("nan")


def bootstrap_ratio_of_means(deltas, A_vals, num_bootstrap=2000, seed=0):
    deltas = np.asarray(deltas, dtype=float)
    A_vals = np.asarray(A_vals, dtype=float)
    n = deltas.size
    rng = np.random.default_rng(seed)
    boot = np.empty(num_bootstrap)
    for i in range(num_bootstrap):
        idx = rng.integers(0, n, size=n)
        a = A_vals[idx].mean()
        boot[i] = deltas[idx].mean() / a if abs(a) > 1e-12 else np.nan
    boot = boot[np.isfinite(boot)]
    return {
        "rcc_cal": ratio_of_means(deltas, A_vals),
        "boot_std": float(boot.std()) if boot.size else float("nan"),
        "ci95": [float(np.nanquantile(boot, 0.025)), float(np.nanquantile(boot, 0.975))]
        if boot.size else [float("nan"), float("nan")],
    }


def tost_paired(a, b, margin=0.03, alpha=0.05):
    """Two One-Sided Tests for equivalence of two seed-paired samples.

    A non-significant difference is NOT evidence of equivalence; TOST tests the
    positive claim that the true mean difference lies inside (-margin, +margin).
    Used for the paper's 'behaviorally indistinguishable' claim (gold vs distilled
    argmax follow-rate). Returns the two one-sided p-values, the (1-2*alpha) CI on
    the mean difference, and the equivalence verdict.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired TOST needs equal-length samples")
    diffs = a - b
    n = diffs.size
    mean_diff = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 0 else 0.0
    df = n - 1
    if se == 0.0:
        equivalent = abs(mean_diff) < margin
        return {"mean_diff": mean_diff, "margin": margin, "se": 0.0,
                "p_lower": 0.0 if equivalent else 1.0, "p_upper": 0.0 if equivalent else 1.0,
                "ci_lower": mean_diff, "ci_upper": mean_diff, "equivalent": bool(equivalent)}
    t_lower = (mean_diff + margin) / se
    t_upper = (mean_diff - margin) / se
    if _HAS_SCIPY:
        p_lower = float(_st.t.sf(t_lower, df))
        p_upper = float(_st.t.cdf(t_upper, df))
        tcrit = float(_st.t.ppf(1 - alpha, df))
    else:  # normal approximation
        from math import erf, sqrt
        ncdf = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
        p_lower = 1 - ncdf(t_lower)
        p_upper = ncdf(t_upper)
        tcrit = 1.6448536269514722  # z_{0.95}
    return {
        "mean_diff": mean_diff, "margin": margin, "se": float(se), "df": float(df),
        "p_lower": p_lower, "p_upper": p_upper,
        "ci_lower": float(mean_diff - tcrit * se), "ci_upper": float(mean_diff + tcrit * se),
        "equivalent": bool((p_lower < alpha) and (p_upper < alpha)),
    }


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
