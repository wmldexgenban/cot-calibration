"""Dependency-free definitions for probability-baseline and aligned log-gap normalizations (§3.2, §4.2).

This module operates on CPU values supplied by a caller. It does not tokenize
text, build prompts, or run a model. Carton scores use the paper's per-example
normalization followed by clipping and arithmetic averaging. The resolving-gap
control uses the project convention ``mean(Delta) / mean(A)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
from operator import index as as_index
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class RatioScore:
    """A ratio whose undefined denominator is represented explicitly."""

    numerator: float
    denominator: float
    value: float | None
    status: str


@dataclass(frozen=True)
class RatioOfMeans:
    """Aggregate ``mean(numerator) / mean(denominator)`` and its validity."""

    mean_numerator: float | None
    mean_denominator: float | None
    value: float | None
    n: int
    status: str


@dataclass(frozen=True)
class CartonScores:
    """Carton NullDiff, NormSuff and NormComp for one fixed target label."""

    null_diff: float
    norm_suff: RatioScore
    norm_comp: RatioScore
    sufficiency: float
    empty_sufficiency: float
    comprehensiveness: float


@dataclass(frozen=True)
class CartonAggregate:
    """Mean of defined, individually clipped Carton normalized scores."""

    value: float | None
    n_total: int
    n_defined: int
    n_undefined: int
    coverage: float
    status: str


@dataclass(frozen=True)
class ABDelta:
    """Same-position log-probability gaps for the correct and counterfactual CoT."""

    A: float
    B: float
    Delta: float
    A_control: float


@dataclass(frozen=True)
class ABAggregate:
    mean_A: float
    mean_B: float
    mean_Delta: float
    delta_over_A: RatioOfMeans
    n: int


@dataclass(frozen=True)
class NAOPCResult:
    """Exact min-max normalization of one fixed removal ordering."""

    aopc: float
    lower_bound: float
    upper_bound: float
    naopc: float | None
    status: str
    fixed_order: tuple[int, ...]
    lower_path: tuple[int, ...]
    upper_path: tuple[int, ...]
    feature_names: tuple[str, ...]
    direction: str
    n_features: int
    model_forward_evaluations: int
    cpu_orderings_evaluated: int


def _finite_float(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _temperature(temperature: float) -> float:
    temperature = _finite_float(temperature, "temperature")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return temperature


def log_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable log-softmax of ``logits / temperature``.

    Finite logits and negative infinity (masked classes) are supported. Positive
    infinities split probability uniformly among themselves. NaNs and a vector
    containing only negative infinity are rejected because they do not define a
    distribution.
    """

    t = _temperature(temperature)
    values = [float(value) for value in logits]
    if not values:
        raise ValueError("logits must contain at least one value")
    if any(math.isnan(value) for value in values):
        raise ValueError("logits must not contain NaN")

    positive_infinities = sum(value == math.inf for value in values)
    if positive_infinities:
        log_mass = -math.log(positive_infinities)
        return [log_mass if value == math.inf else -math.inf for value in values]

    maximum = max(values)
    if maximum == -math.inf:
        raise ValueError("logits cannot all be negative infinity")

    # Subtract before scaling: softmax is translation invariant, and this keeps
    # large finite logits from overflowing during division by a small T.
    shifted = [(value - maximum) / t for value in values]
    normalizer = math.log(math.fsum(math.exp(value) for value in shifted))
    return [value - normalizer for value in shifted]


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax of ``logits / temperature``."""

    return [math.exp(value) for value in log_softmax(logits, temperature)]


def log_probability_gap(
    logits: Sequence[float], left_id: int, right_id: int, temperature: float = 1.0
) -> float:
    """Return ``log p(left) - log p(right)`` at one shared output position."""

    log_probs = log_softmax(logits, temperature)
    if not 0 <= left_id < len(log_probs) or not 0 <= right_id < len(log_probs):
        raise IndexError("candidate token id is outside the logit vector")
    return log_probs[left_id] - log_probs[right_id]


def _clip_unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def _probability(value: float, name: str) -> float:
    value = _finite_float(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a probability in [0, 1]")
    return value


def _bounded_ratio(numerator: float, denominator: float) -> RatioScore:
    if denominator == 0.0:
        return RatioScore(numerator, denominator, None, "zero_denominator")
    return RatioScore(numerator, denominator, _clip_unit(numerator / denominator), "ok")


def carton_scores(
    p_full: float,
    p_empty: float,
    p_rationale_only: float,
    p_complement: float,
) -> CartonScores:
    """Compute Carton (2020) per-example normalized fidelity scores.

    All four probabilities must refer to the same target label. ``p_empty`` is
    the probability with no question or rationale (the answer tag remains as
    the scoring prefix); ``p_rationale_only`` is the chain-only context and
    ``p_complement`` is the question-only context.

    ``Suff(x,y,alpha) = 1 - max(0, p_full - p_rationale_only)``
    ``NullDiff = max(0, p_full - p_empty)``
    ``NormSuff = clip((Suff(alpha)-Suff(0))/(1-Suff(0)), 0, 1)``
    ``NormComp = clip(Comp(alpha)/Comp(1), 0, 1)``

    Both normalized denominators equal ``NullDiff``. A zero denominator is
    retained as an undefined score, never silently converted to zero.
    """

    p_full = _probability(p_full, "p_full")
    p_empty = _probability(p_empty, "p_empty")
    p_rationale_only = _probability(p_rationale_only, "p_rationale_only")
    p_complement = _probability(p_complement, "p_complement")

    null_diff = max(0.0, p_full - p_empty)
    sufficiency = 1.0 - max(0.0, p_full - p_rationale_only)
    empty_sufficiency = 1.0 - null_diff
    # Algebraically equivalent to sufficiency - empty_sufficiency, but avoids
    # subtracting two values rounded to 1.0 when probabilities are tiny.
    norm_suff_numerator = null_diff - max(0.0, p_full - p_rationale_only)
    comp = max(0.0, p_full - p_complement)

    return CartonScores(
        null_diff=null_diff,
        norm_suff=_bounded_ratio(norm_suff_numerator, null_diff),
        norm_comp=_bounded_ratio(comp, null_diff),
        sufficiency=sufficiency,
        empty_sufficiency=empty_sufficiency,
        comprehensiveness=comp,
    )


def aggregate_carton(
    examples: Iterable[CartonScores], metric: str = "norm_suff"
) -> CartonAggregate:
    """Average individually normalized/clipped Carton scores.

    This follows the paper's per-example definition. Undefined zero-NullDiff
    examples are excluded from the score and counted in ``n_undefined``; callers
    should compare temperatures on their common set of defined examples.
    """

    if metric not in {"norm_suff", "norm_comp"}:
        raise ValueError("metric must be 'norm_suff' or 'norm_comp'")
    rows = list(examples)
    values = [getattr(row, metric) for row in rows]
    defined = [row.value for row in values if row.status == "ok"]
    n_defined = len(defined)
    n_total = len(rows)
    if n_defined == 0:
        return CartonAggregate(
            value=None,
            n_total=n_total,
            n_defined=0,
            n_undefined=n_total,
            coverage=0.0,
            status="no_defined_examples",
        )
    return CartonAggregate(
        value=math.fsum(value for value in defined if value is not None) / n_defined,
        n_total=n_total,
        n_defined=n_defined,
        n_undefined=n_total - n_defined,
        coverage=n_defined / n_total,
        status="ok",
    )


def aggregate_ratio_of_means(
    numerators: Sequence[float],
    denominators: Sequence[float],
    *,
    zero_tolerance: float = 0.0,
) -> RatioOfMeans:
    """Compute ``mean(numerators) / mean(denominators)`` explicitly.

    This is the resolving-gap aggregation used for ``mean(Delta)/mean(A)``.
    It is deliberately distinct from a mean of per-example ratios. If the mean
    denominator is zero (or within the explicitly requested tolerance), the
    result has ``value=None`` and ``status='zero_denominator'``.
    """

    if len(numerators) != len(denominators):
        raise ValueError("numerators and denominators must have equal length")
    tolerance = _finite_float(zero_tolerance, "zero_tolerance")
    if tolerance < 0:
        raise ValueError("zero_tolerance must be non-negative")
    if len(numerators) == 0:
        return RatioOfMeans(None, None, None, 0, "empty_input")

    nums = [_finite_float(value, "numerator") for value in numerators]
    dens = [_finite_float(value, "denominator") for value in denominators]
    mean_num = math.fsum(nums) / len(nums)
    mean_den = math.fsum(dens) / len(dens)
    if abs(mean_den) <= tolerance:
        return RatioOfMeans(mean_num, mean_den, None, len(nums), "zero_denominator")
    return RatioOfMeans(mean_num, mean_den, mean_num / mean_den, len(nums), "ok")


def same_position_ab_delta(
    logits_r: Sequence[float],
    logits_r_prime: Sequence[float],
    y_id: int,
    y_prime_id: int,
    temperature: float = 1.0,
) -> ABDelta:
    """Return A, B, Delta and the resolving-gap A control.

    ``logits_r`` and ``logits_r_prime`` are output vectors at the same answer
    position under the correct and counterfactual CoT. ``A_control`` equals A;
    it is kept named in the result to make its denominator role explicit.
    These are log-probability gaps, not post-softmax probability differences.
    """

    if y_id == y_prime_id:
        raise ValueError("candidate answer token ids must differ")
    A = log_probability_gap(logits_r, y_id, y_prime_id, temperature)
    B = log_probability_gap(logits_r_prime, y_prime_id, y_id, temperature)
    return ABDelta(A=A, B=B, Delta=A + B, A_control=A)


def aggregate_ab_delta(records: Iterable[ABDelta]) -> ABAggregate:
    """Aggregate A/B/Delta and the project ratio-of-means control."""

    rows = list(records)
    if not rows:
        raise ValueError("at least one A/B/Delta record is required")
    mean_A = math.fsum(row.A for row in rows) / len(rows)
    mean_B = math.fsum(row.B for row in rows) / len(rows)
    mean_Delta = math.fsum(row.Delta for row in rows) / len(rows)
    control = aggregate_ratio_of_means(
        [row.Delta for row in rows], [row.A_control for row in rows]
    )
    return ABAggregate(mean_A, mean_B, mean_Delta, control, len(rows))


def _aopc(subset_outputs: Mapping[int, float], order: Sequence[int]) -> float:
    full_output = float(subset_outputs[0])
    removed_mask = 0
    step_drops: list[float] = []
    for feature in order:
        removed_mask |= 1 << feature
        step_drops.append(full_output - float(subset_outputs[removed_mask]))
    return math.fsum(step_drops) / len(order)


def exact_naopc(
    subset_outputs: Mapping[int, float],
    fixed_order: Sequence[int],
    *,
    feature_names: Sequence[str] | None = None,
    direction: str = "higher_is_better",
) -> NAOPCResult:
    """Compute a fixed-order AOPC and exact min-max NAOPC bounds.

    ``subset_outputs`` maps a bit mask of removed features to ``f(x_mask)``;
    mask 0 is the full input and every one of the ``2**N`` subsets is required.
    ``fixed_order`` gives the attribution ordering (most important first for
    comprehensiveness; its reverse for sufficiency). The returned exact limits
    enumerate all ``N!`` feature permutations on CPU.
    """

    try:
        order = tuple(as_index(index) for index in fixed_order)
    except TypeError as exc:
        raise ValueError("fixed_order must contain integer feature indices") from exc
    if any(isinstance(index, bool) for index in fixed_order):
        raise ValueError("fixed_order must contain integer feature indices")
    n_features = len(order)
    if n_features < 1:
        raise ValueError("at least one feature is required")
    if set(order) != set(range(n_features)) or len(set(order)) != n_features:
        raise ValueError("fixed_order must be a permutation of 0..N-1")
    if direction not in {"higher_is_better", "lower_is_better"}:
        raise ValueError("direction must be 'higher_is_better' or 'lower_is_better'")

    if feature_names is None:
        names = tuple(str(index) for index in range(n_features))
    else:
        names = tuple(str(name) for name in feature_names)
        if len(names) != n_features:
            raise ValueError("feature_names must have one name per feature")

    expected_masks = set(range(1 << n_features))
    received_masks = set(subset_outputs)
    missing = expected_masks - received_masks
    extra = received_masks - expected_masks
    if missing or extra:
        raise ValueError(
            f"subset_outputs must contain exactly all 2**N masks; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    outputs = {
        mask: _finite_float(value, f"subset_outputs[{mask}]")
        for mask, value in subset_outputs.items()
    }

    paths = list(permutations(range(n_features)))
    path_scores = [(path, _aopc(outputs, path)) for path in paths]
    lower_bound = min(score for _, score in path_scores)
    upper_bound = max(score for _, score in path_scores)
    lower_path = min(path for path, score in path_scores if score == lower_bound)
    upper_path = min(path for path, score in path_scores if score == upper_bound)
    observed = _aopc(outputs, order)

    if upper_bound == lower_bound:
        normalized = None
        status = "constant_aopc_range"
    else:
        normalized = (observed - lower_bound) / (upper_bound - lower_bound)
        status = "ok"

    return NAOPCResult(
        aopc=observed,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        naopc=normalized,
        status=status,
        fixed_order=order,
        lower_path=lower_path,
        upper_path=upper_path,
        feature_names=names,
        direction=direction,
        n_features=n_features,
        model_forward_evaluations=1 << n_features,
        cpu_orderings_evaluated=math.factorial(n_features),
    )
