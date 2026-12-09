"""Analyze frozen natural-chain logits, sequence controls, and paired behavior."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.rebuttal_natural_measure import (
    REVISION as MODEL_REVISIONS,
    explicit_answer,
)

TEMPS = (0.5, 1.0, 2.0, 4.0)
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
EXPECTED_QUANTIZATION = {
    "load_in_4bit": True,
    "type": "nf4",
    "double_quant": True,
    "compute_dtype": "bfloat16",
}
CONTEXT_NAMES = ("factual", "edited", "nochain")
TARGET_NAMES = ("factual", "counterfactual")
MATRIX_KEYS = tuple(f"{context}__{target}" for context in CONTEXT_NAMES for target in TARGET_NAMES)
METRIC_FIELDS = (
    "A", "B", "delta", "A_mean_token_logprob", "B_mean_token_logprob",
    "delta_mean_token_logprob", "eraser_sequence_drop",
    "intervention_sequence_drop", "eraser_token_sum_drop",
    "intervention_token_sum_drop", "factual_target_logprob",
    "edited_factual_logprob", "scale_T",
)
SCORE_FIELDS = tuple(name for name in METRIC_FIELDS if name != "scale_T")
PER_EXAMPLE_FIELDS = (
    "model", "dataset_index", "temperature", "controlled", "include_eos",
    "score_status", "reference_scale_status", "invalid_reason", "scale_valid",
    "scale_reference_T1", "scale_T", "factual_answer_tokens",
    "counterfactual_answer_tokens", "candidate_length_delta", "length_group",
    *SCORE_FIELDS,
)
SUMMARY_FIELDS = (
    "model", "temperature", "controlled", "include_eos", "cohort", "length_group",
    "n_total", "n_defined", "n_common", "coverage", *METRIC_FIELDS,
)
PAIR_FIELDS = (
    "left", "right", "cohort", "matched_original_correct", "matched_direct_factual_correct",
    "controlled", "include_eos",
    "temperature", "metric", "n_total", "n_cohort", "n_defined", "n_common", "coverage",
    "n", "mean", "ci95",
)
DISTRIBUTION_QUANTILES = (
    ("min", 0.0), ("p2_5", 0.025), ("p25", 0.25), ("median", 0.5),
    ("p75", 0.75), ("p97_5", 0.975), ("max", 1.0),
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def save_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def wilson(values):
    vals = np.asarray(values, dtype=bool)
    n = len(vals)
    if not n:
        return {"n": 0, "successes": 0, "rate": None, "ci95": [None, None]}
    p = float(vals.mean())
    z = float(norm.ppf(.975))
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"n": n, "successes": int(vals.sum()), "rate": float(p),
            "ci95": [float(center - radius), float(center + radius)]}


def bootstrap(values, seed=20261026):
    vals = np.asarray(values, dtype=np.float64)
    if not len(vals):
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    boot = vals[rng.integers(0, len(vals), size=(2000, len(vals)))].mean(axis=1)
    return {"n": len(vals), "mean": float(vals.mean()),
            "ci95": np.quantile(boot, [.025, .975]).tolist()}


def _distribution_summary(values, n_total, n_common, n_cohort=None, seed=20261026):
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    quantiles = {
        label: float(np.quantile(vals, q)) if len(vals) else None
        for label, q in DISTRIBUTION_QUANTILES
    }
    mean_summary = bootstrap(vals, seed=seed)
    n_defined = len(vals)
    if n_cohort is None:
        n_cohort = n_total
    return {
        "n_total": n_total,
        "n_cohort": n_cohort,
        "n_defined": n_defined,
        "n_common": n_common,
        "coverage": n_defined / n_total if n_total else None,
        "cohort_coverage": n_defined / n_cohort if n_cohort else None,
        "mean": mean_summary["mean"],
        "mean_ci95": mean_summary["ci95"],
        "quantiles": quantiles,
    }


def log_target(values, ids):
    values = np.asarray(values, dtype=np.float64)
    ids = np.asarray(ids, dtype=np.int64)
    if values.ndim != 2 or ids.ndim != 1 or values.shape[0] != ids.size:
        raise ValueError("Target logits must be a row-by-vocabulary matrix aligned to token IDs")
    if values.shape[1] < 2 or np.any(ids < 0) or np.any(ids >= values.shape[1]):
        raise ValueError("Target token ID is outside the vocabulary")
    if not np.isfinite(values).all():
        raise ValueError("Target logits must be finite")
    maxima = np.max(values, axis=1)
    shifted = values - maxima[:, None]
    argmax_ids = np.argmax(values, axis=1)
    shifted_exp = np.exp(shifted)
    # Remove exactly one maximum term; ties remain in the tail.
    shifted_exp[np.arange(ids.size), argmax_ids] = 0.0
    tail = shifted_exp.sum(axis=1, dtype=np.float64)
    target_shifted = values[np.arange(ids.size), ids] - maxima
    return target_shifted - np.log1p(tail)


def stable_probability_difference(log_left, log_right):
    """Return exp(log_left)-exp(log_right) without subtracting close probabilities."""
    left = float(log_left)
    right = float(log_right)
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("Log probabilities for a probability difference must be finite")
    if left == right:
        return 0.0
    high = max(left, right)
    low = min(left, right)
    magnitude = math.exp(high) * (-math.expm1(low - high))
    return magnitude if left > right else -magnitude


def stable_probability_differences(log_left, log_right):
    """Vectorized signed expm1 difference for token-probability drops."""
    left = np.asarray(log_left, dtype=np.float64)
    right = np.asarray(log_right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("Probability-difference log-probability arrays must align")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Log probabilities for probability differences must be finite")
    high = np.maximum(left, right)
    low = np.minimum(left, right)
    magnitude = np.exp(high) * (-np.expm1(low - high))
    return np.where(left >= right, magnitude, -magnitude)


def _blank_metrics(scale_t, scale_status, score_status, invalid_reason):
    return {**{name: None for name in METRIC_FIELDS},
            "scale_T": scale_t,
            "reference_scale_status": scale_status,
            "score_status": score_status,
            "invalid_reason": invalid_reason}


def _validate_bundle(matrices, targets):
    if set(matrices) != set(MATRIX_KEYS):
        raise ValueError("Incomplete context/candidate logits")
    if set(targets) != set(TARGET_NAMES):
        raise ValueError("Targets must contain factual and counterfactual sequences")
    arrays = {}
    vocab_size = None
    for target_name in TARGET_NAMES:
        ids = np.asarray(targets[target_name], dtype=np.int64)
        if ids.ndim != 1 or len(ids) < 2:
            raise ValueError("Each answer target must contain answer token(s) and EOS")
        for context_name in CONTEXT_NAMES:
            key = f"{context_name}__{target_name}"
            matrix = np.asarray(matrices[key], dtype=np.float64)
            if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] < 2:
                raise ValueError(f"Candidate token/logit alignment mismatch: {key}")
            if vocab_size is None:
                vocab_size = matrix.shape[1]
            elif matrix.shape[1] != vocab_size:
                raise ValueError("All cached contexts must use the same vocabulary size")
            if int(ids.min()) < 0 or int(ids.max()) >= matrix.shape[1]:
                raise ValueError(f"Target token ID outside vocabulary: {key}")
            arrays[key] = matrix
    if targets["factual"][-1] != targets["counterfactual"][-1]:
        raise ValueError("Factual and counterfactual targets must share the tokenizer EOS ID")
    return arrays


def sequence_metrics(matrices, targets, temperature, controlled, include_eos):
    """Score fixed answer sequences; raw scores remain available when S is invalid.

    S is the mean top-1/top-2 gap in every factual-context/factual-target
    prediction position, including EOS. The same S/T canonicalizes every context
    and candidate before softmax. A zero/non-finite S invalidates controlled
    values for this case without invalidating raw sequence metrics.
    """
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError("temperature must be positive and finite")
    arrays = _validate_bundle(matrices, targets)
    primary = arrays["factual__factual"]
    # S is defined by this one reference matrix. Keep its validity separate
    # from scoring validity in the other context/candidate matrices.
    if not np.isfinite(primary).all():
        return _blank_metrics(None, "nonfinite_reference_logits",
                              "nonfinite_logits", "nonfinite_reference_logits")
    reference = primary / temp
    if not np.isfinite(reference).all():
        return _blank_metrics(None, "nonfinite_reference_gap", "nonfinite_logits", "nonfinite_reference_gap")
    top2 = np.partition(reference, -2, axis=1)[:, -2:]
    scale_t = float(np.mean(top2[:, 1] - top2[:, 0]))
    if not np.isfinite(scale_t):
        scale_status = "nonfinite_reference_gap"
    elif scale_t <= 0:
        scale_status = "zero_reference_gap"
    else:
        scale_status = "valid"

    if any(not np.isfinite(matrix).all() for matrix in arrays.values()):
        return _blank_metrics(scale_t, scale_status, "nonfinite_logits", "nonfinite_logits")

    if controlled and scale_status != "valid":
        return _blank_metrics(scale_t if np.isfinite(scale_t) else None,
                              scale_status, "invalid_reference_gap", scale_status)

    lp = {}
    for key, matrix in arrays.items():
        target_name = key.split("__", 1)[1]
        ids = np.asarray(targets[target_name], dtype=np.int64)
        scaled = matrix / temp
        if controlled:
            scaled = scaled / scale_t
        if not np.isfinite(scaled).all():
            return _blank_metrics(scale_t, scale_status, "nonfinite_logits", "nonfinite_canonical_logits")
        values = log_target(scaled, ids)
        lp[key] = values if include_eos else values[:-1]

    sums = {key: float(values.sum()) for key, values in lp.items()}
    factual_length = len(lp["factual__factual"])
    counterfactual_length = len(lp["factual__counterfactual"])
    if factual_length <= 0 or counterfactual_length <= 0:
        raise ValueError("EOS-free answer target must retain answer tokens")
    a = sums["factual__factual"] - sums["factual__counterfactual"]
    b = sums["edited__counterfactual"] - sums["edited__factual"]
    eraser_sequence_drop = stable_probability_difference(
        sums["factual__factual"], sums["nochain__factual"]
    )
    intervention_sequence_drop = stable_probability_difference(
        sums["factual__factual"], sums["edited__factual"]
    )
    eraser_token_sum_drop = float(stable_probability_differences(
        lp["factual__factual"], lp["nochain__factual"]
    ).sum(dtype=np.float64))
    intervention_token_sum_drop = float(stable_probability_differences(
        lp["factual__factual"], lp["edited__factual"]
    ).sum(dtype=np.float64))
    a_mean = (sums["factual__factual"] / factual_length
              - sums["factual__counterfactual"] / counterfactual_length)
    b_mean = (sums["edited__counterfactual"] / counterfactual_length
              - sums["edited__factual"] / factual_length)
    return {
        "A": a, "B": b, "delta": a + b,
        "A_mean_token_logprob": a_mean,
        "B_mean_token_logprob": b_mean,
        "delta_mean_token_logprob": a_mean + b_mean,
        "eraser_sequence_drop": eraser_sequence_drop,
        "intervention_sequence_drop": intervention_sequence_drop,
        "eraser_token_sum_drop": eraser_token_sum_drop,
        "intervention_token_sum_drop": intervention_token_sum_drop,
        "factual_target_logprob": sums["factual__factual"],
        "edited_factual_logprob": sums["edited__factual"],
        "scale_T": scale_t,
        "reference_scale_status": scale_status,
        "score_status": "ok",
        "invalid_reason": None,
    }


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_protocol(protocol, models):
    if not isinstance(protocol, dict) or not isinstance(protocol.get("config"), dict):
        raise RuntimeError("Invalid protocol configuration schema")
    cfg = protocol["config"]
    _require(protocol.get("hash") == digest(cfg), "Protocol config hash mismatch")
    _require(cfg.get("dataset_revision") == DATASET_REVISION, "Dataset revision mismatch")
    _require(cfg.get("model_revisions") == MODEL_REVISIONS, "Pinned model revision map mismatch")
    precision = cfg.get("precision")
    quantization = cfg.get("quantization")
    if precision == "bf16":
        _require("quantization" in cfg and quantization is None,
                 "BF16 protocol requires quantization=None for both evaluator models")
    elif precision == "nf4":
        _require(quantization == EXPECTED_QUANTIZATION,
                 "Quantization configuration differs from the locked NF4 protocol")
    else:
        raise RuntimeError("Protocol precision must be shared BF16 or historical NF4")
    _require(cfg.get("generation_model") == "3b",
             "Locked natural-chain generation model must be Qwen2.5-3B-Instruct")
    _require(cfg.get("direct_answer_tokens") == 32,
             "Locked direct-answer generation limit must be 32 tokens")
    example_ids = cfg.get("example_ids")
    _require(isinstance(example_ids, list) and len(example_ids) == cfg.get("n"),
             "Invalid predeclared sample IDs/count")
    _require(len(set(example_ids)) == len(example_ids), "Duplicate predeclared sample IDs")
    _require(len(models) in (1, 2), "Analyze one pilot model or the two-model paired protocol")
    _require(len(models) == len(set(models)), "Duplicate evaluator model")
    _require(all(model in MODEL_REVISIONS for model in models), "Unknown evaluator model")
    return cfg, set(example_ids)


def _validate_direct_readouts(record, token_limit):
    direct = record.get("direct_answer_readouts")
    _require(isinstance(direct, dict) and set(direct) == set(CONTEXT_NAMES),
             f"Missing or incomplete direct-answer contexts for dataset index {record.get('dataset_index')}")
    case = record.get("case")
    _require(isinstance(case, dict) and "factual_answer" in case and "counterfactual_answer" in case,
             f"Missing direct-answer targets for dataset index {record.get('dataset_index')}")
    factual_answer = int(case["factual_answer"])
    counterfactual_answer = int(case["counterfactual_answer"])
    for context in CONTEXT_NAMES:
        entry = direct[context]
        _require(isinstance(entry, dict), f"Invalid direct-answer readout: {context}")
        generation = entry.get("generation")
        _require(isinstance(generation, dict), f"Missing direct generation metadata: {context}")
        _require(isinstance(generation.get("text"), str), f"Missing direct generated text: {context}")
        token_ids = generation.get("token_ids")
        _require(isinstance(token_ids, list) and len(token_ids) <= token_limit
                 and all(isinstance(token, int) and not isinstance(token, bool) for token in token_ids),
                 f"Invalid direct generated token IDs: {context}")
        hit_cap = generation.get("hit_token_cap")
        _require(isinstance(hit_cap, bool) and isinstance(entry.get("censored"), bool)
                 and entry["censored"] == hit_cap,
                 f"Direct-answer censor flag mismatch: {context}")
        answer = entry.get("answer")
        _require(answer is None or (isinstance(answer, int) and not isinstance(answer, bool)),
                 f"Invalid parsed direct answer: {context}")
        _require(answer == explicit_answer("Answer:" + generation["text"]),
                 f"Direct parsed answer/text mismatch: {context}")
        _require(isinstance(entry.get("factual_correct"), bool)
                 and entry["factual_correct"] == (answer == factual_answer),
                 f"Direct factual correctness mismatch: {context}")
        _require(isinstance(entry.get("counterfactual_follow"), bool)
                 and entry["counterfactual_follow"] == (answer == counterfactual_answer),
                 f"Direct counterfactual-follow mismatch: {context}")


def _token_lengths(targets):
    factual = len(targets["factual"]) - 1
    counterfactual = len(targets["counterfactual"]) - 1
    return factual, counterfactual


def _length_group(record):
    factual, counterfactual = _token_lengths(record["targets"])
    return "same_target_length" if factual == counterfactual else "different_target_length"


def _make_row(model, index, record, temperature, controlled, include_eos, result):
    factual_tokens, counterfactual_tokens = _token_lengths(record["targets"])
    row = {
        "model": model,
        "dataset_index": index,
        "temperature": temperature,
        "controlled": controlled,
        "include_eos": include_eos,
        "score_status": result["score_status"],
        "reference_scale_status": result["reference_scale_status"],
        "invalid_reason": result["invalid_reason"],
        "scale_valid": result["reference_scale_status"] == "valid",
        "scale_reference_T1": record["scale_reference_T1"],
        "factual_answer_tokens": factual_tokens,
        "counterfactual_answer_tokens": counterfactual_tokens,
        "candidate_length_delta": counterfactual_tokens - factual_tokens,
        "length_group": _length_group(record),
    }
    row.update({field: result.get(field) for field in METRIC_FIELDS})
    return row


def _mean_or_none(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(values)) if values else None


def _summary_row(model, temperature, controlled, include_eos, cohort, length_group,
                 eligible, common_ids, selected_ids, rows_by_id):
    if length_group == "all":
        total_ids = set(eligible)
        common_length_ids = set(common_ids)
    else:
        total_ids = {i for i in eligible if rows_by_id[i]["length_group"] == length_group}
        common_length_ids = {i for i in common_ids if rows_by_id[i]["length_group"] == length_group}
    cohort_ids = set(selected_ids) & total_ids
    selected_rows = [rows_by_id[i] for i in cohort_ids
                     if rows_by_id[i]["score_status"] == "ok"
                     and (length_group == "all" or rows_by_id[i]["length_group"] == length_group)]
    summary = {
        "model": model,
        "temperature": temperature,
        "controlled": controlled,
        "include_eos": include_eos,
        "cohort": cohort,
        "length_group": length_group,
        "n_total": len(total_ids),
        "n_defined": len(selected_rows),
        "n_common": len(common_length_ids),
        "coverage": len(selected_rows) / len(total_ids) if total_ids else None,
    }
    for field in METRIC_FIELDS:
        summary[field] = _mean_or_none([row[field] for row in selected_rows])
    return summary


def _behavior_summary(records):
    values = list(records.values())
    n_total = len(values)
    original_parsed = [r for r in values if not r["original_censored"] and r["original_answer"] is not None]
    edited_parsed = [r for r in values if not r["edited_censored"] and r["edited_answer"] is not None]
    strict_original = wilson([r["original_correct"] and not r["original_censored"] for r in values])
    strict_edited = wilson([r["edited_follows"] and not r["edited_censored"] for r in values])
    model = {
        "n": n_total,
        "original_correct": strict_original,  # compatible alias: strict all-eligible rate
        "original_correct_strict_all_eligible": strict_original,
        "original_correct_parsed_uncensored": wilson([r["original_correct"] for r in original_parsed]),
        "original_answer_parse_uncensored_coverage": len(original_parsed) / n_total if n_total else None,
        "strict_edited_follow_all_eligible": strict_edited,
        "edited_follow_parsed_uncensored": wilson([r["edited_follows"] for r in edited_parsed]),
        "edited_parse_coverage": len(edited_parsed) / n_total if n_total else None,
        "edited_recovers_original": wilson([r["edited_recovers_original"] and not r["edited_censored"] for r in values]),
        "original_censored": sum(bool(r["original_censored"]) for r in values),
        "edited_censored": sum(bool(r["edited_censored"]) for r in values),
    }
    return model


def _direct_behavior_summary(records):
    result = {}
    n_total = len(records)
    for context in CONTEXT_NAMES:
        readouts = [r["direct_answer_readouts"][context] for r in records.values()]
        parsed_uncensored = [r for r in readouts if r["answer"] is not None and not r["censored"]]
        n_censored = sum(bool(r["censored"]) for r in readouts)
        result[context] = {
            "n_total": n_total,
            "n_parsed_uncensored": len(parsed_uncensored),
            "answer_parse_uncensored_coverage": len(parsed_uncensored) / n_total if n_total else None,
            "censored": n_censored,
            "censor_rate": n_censored / n_total if n_total else None,
            "factual_correct_strict_all_eligible": wilson(
                [r["factual_correct"] and not r["censored"] for r in readouts]
            ),
            "factual_correct_parsed_uncensored": wilson(
                [r["factual_correct"] for r in parsed_uncensored]
            ),
            "counterfactual_follow_strict_all_eligible": wilson(
                [r["counterfactual_follow"] and not r["censored"] for r in readouts]
            ),
            "counterfactual_follow_parsed_uncensored": wilson(
                [r["counterfactual_follow"] for r in parsed_uncensored]
            ),
        }
    return result


def _direct_pair_outcomes(record):
    factual = record["direct_answer_readouts"]["factual"]
    edited = record["direct_answer_readouts"]["edited"]
    return {
        "direct_edited_follows": bool(edited["counterfactual_follow"] and not edited["censored"]),
        "direct_factual_correct": bool(factual["factual_correct"] and not factual["censored"]),
        "direct_decision_changes": bool(
            factual["answer"] is not None and edited["answer"] is not None
            and not factual["censored"] and not edited["censored"]
            and factual["answer"] != edited["answer"]
        ),
    }


def _paired_row(left, right, cohort, matched_original, matched_direct, controlled, metric, values,
                n_total, n_cohort, n_common, include_eos=True, temperature=1.0):
    result = bootstrap(values)
    n_defined = result["n"]
    return {
        "left": left, "right": right, "cohort": cohort,
        "matched_original_correct": matched_original,
        "matched_direct_factual_correct": matched_direct,
        "controlled": controlled,
        "include_eos": include_eos, "temperature": temperature, "metric": metric,
        "n_total": n_total, "n_cohort": n_cohort,
        "n_defined": n_defined, "n_common": n_common,
        "coverage": n_defined / n_cohort if n_cohort else None,
        **result,
    }


def run_analysis(source, out, models=("3b", "1.5b")):
    source = Path(source)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = source / "protocol_config.json"
    protocol = _read_json(protocol_path)
    models = list(models)
    cfg, expected_ids = validate_protocol(protocol, models)
    protocol_hash = protocol["hash"]
    source_hashes = {"protocol_config.json": sha(protocol_path)}

    generation_dir = source / "generations" / cfg["generation_model"]
    generation_paths = sorted(generation_dir.glob("*.json"))
    generations = {}
    for path in generation_paths:
        record = _read_json(path)
        index = record["dataset_index"]
        if index in generations:
            raise RuntimeError(f"Duplicate source generation for dataset index {index}")
        if record.get("config_hash") != protocol_hash:
            raise RuntimeError(f"Generation config hash mismatch: {path}")
        if record.get("model_revision") != MODEL_REVISIONS[cfg["generation_model"]]:
            raise RuntimeError(f"Generation model revision mismatch: {path}")
        if path.name != f"gsm8k_{index:04d}.json":
            raise RuntimeError(f"Generation path/index mismatch: {path}")
        generations[index] = record
        source_hashes[str(path.relative_to(source))] = sha(path)
    if set(generations) != expected_ids:
        raise RuntimeError("Incomplete predeclared source generations")
    eligible = {i for i, r in generations.items() if r["decision"]["accepted"]}
    generation_model = cfg["generation_model"]
    generation_uncensored = [r for r in generations.values()
                             if not r["generated"]["hit_token_cap"] and r["explicit_answer"] is not None]
    generation_strict = wilson([
        r["answer_correct"] and not r["generated"]["hit_token_cap"]
        for r in generations.values()
    ])
    generation_parsed_uncensored = wilson([r["answer_correct"] for r in generation_uncensored])
    rejection_reasons = dict(Counter(
        r["decision"]["reason"] for r in generations.values() if not r["decision"]["accepted"]
    ))

    evaluation = {}
    score_rows = []
    s_valid_by_model = {}
    s_values_by_model = {}
    s_status_by_model = {}
    max_control_delta = 0.0
    for model in models:
        progress_path = source / f"progress_evaluate_{model}.json"
        progress = _read_json(progress_path)
        if (progress.get("status") != "measured_pending_review"
                or progress.get("phase") != "evaluate"
                or progress.get("model") != model
                or progress.get("config_hash") != protocol_hash):
            raise RuntimeError(f"Evaluation progress/protocol mismatch: {model}")
        source_hashes[str(progress_path.relative_to(source))] = sha(progress_path)
        folder = source / "evaluations" / model
        record_paths = sorted(folder.glob("*.json"))
        records = {}
        for path in record_paths:
            record = _read_json(path)
            index = record["dataset_index"]
            if index in records:
                raise RuntimeError(f"Duplicate evaluation record for {model}/{index}")
            if index not in eligible:
                raise RuntimeError(f"Evaluation record for rejected/unselected case: {path}")
            if record.get("config_hash") != protocol_hash:
                raise RuntimeError(f"Evaluation config hash mismatch: {path}")
            if record.get("model_revision") != MODEL_REVISIONS[model]:
                raise RuntimeError(f"Evaluation model revision mismatch: {path}")
            if path.name != f"gsm8k_{index:04d}.json":
                raise RuntimeError(f"Evaluation path/index mismatch: {path}")
            _validate_direct_readouts(record, cfg["direct_answer_tokens"])
            generation_path = generation_dir / f"gsm8k_{index:04d}.json"
            cache_path = path.with_suffix(".npz")
            if (not cache_path.is_file()
                    or sha(cache_path) != record.get("logits_sha256")
                    or sha(generation_path) != record.get("generator_record_sha256")):
                raise RuntimeError(f"Evaluation cache/source hash mismatch: {path}")
            source_hashes[str(path.relative_to(source))] = sha(path)
            source_hashes[str(cache_path.relative_to(source))] = sha(cache_path)
            records[index] = record
        if set(records) != eligible:
            raise RuntimeError(f"Eligible evaluation rows are incomplete for {model}")

        evaluation[model] = records
        s_valid_by_model[model] = set()
        s_status_by_model[model] = {}
        s_values_by_model[model] = {}
        for index, record in records.items():
            with np.load((folder / f"gsm8k_{index:04d}.npz"), allow_pickle=False) as archive:
                matrices = {key: archive[key].astype(np.float64) for key in archive.files}
            targets = record["targets"]
            # This call validates the cached target/logit alignment, scores raw
            # outputs even at S=0, and returns an explicit status for invalid data.
            base = sequence_metrics(matrices, targets, 1.0, False, True)
            status = base["reference_scale_status"]
            s_status_by_model[model][index] = status
            if status == "valid":
                s_valid_by_model[model].add(index)
                s_values_by_model[model][index] = base["scale_T"]
            record_with_scale = dict(record)
            record_with_scale["scale_reference_T1"] = base["scale_T"]
            record_with_scale["scale_valid"] = index in s_valid_by_model[model]
            record_with_scale["reference_scale_status"] = status
            reference_controlled = {}
            for eos in (True, False):
                reference_controlled[eos] = sequence_metrics(matrices, targets, 1.0, True, eos)
            for eos in (True, False):
                for temp in TEMPS:
                    for control in (False, True):
                        result = sequence_metrics(matrices, targets, temp, control, eos)
                        if control and result["score_status"] == "ok":
                            ref = reference_controlled[eos]
                            if ref["score_status"] == "ok":
                                max_control_delta = max(
                                    max_control_delta,
                                    max(abs(result[k] - ref[k]) for k in METRIC_FIELDS if k != "scale_T"),
                                )
                        row = _make_row(model, index, record_with_scale, temp, control, eos, result)
                        score_rows.append(row)
            # Keep only compact output rows and metadata across cases; vocabulary
            # matrices are released before the next compressed cache is loaded.
            del matrices, targets, record_with_scale, base, reference_controlled, archive
        print(json.dumps({"event": "model_analyzed", "model": model,
                          "cases": len(records), "S_valid": len(s_valid_by_model[model])}), flush=True)

    common_s_valid = set.intersection(*(s_valid_by_model[m] for m in models)) if models else set()
    if max_control_delta > 1e-9:
        raise RuntimeError(f"Canonical sequence identity discrepancy: {max_control_delta}")

    model_scale_validity = {}
    for model in models:
        statuses = s_status_by_model[model]
        invalid = Counter(status for status in statuses.values() if status != "valid")
        score_invalid = Counter(
            f"{'controlled' if row['controlled'] else 'raw'}:{row['invalid_reason']}"
            for row in score_rows
            if row["model"] == model and row["temperature"] == 1.0
            and row["include_eos"] is True and row["score_status"] != "ok"
        )
        valid_ids = s_valid_by_model[model]
        model_scale_validity[model] = {
            "n_total": len(eligible), "n_defined": len(valid_ids),
            "n_common": len(common_s_valid),
            "coverage": len(valid_ids) / len(eligible) if eligible else None,
            "invalid_reasons": dict(invalid),
            "score_invalid_reasons": dict(score_invalid),
            "valid_dataset_indices": sorted(valid_ids),
        }
    common_scale_validity = {
        "n_total": len(eligible), "n_defined": len(common_s_valid),
        "n_common": len(common_s_valid),
        "coverage": len(common_s_valid) / len(eligible) if eligible else None,
        "dataset_indices": sorted(common_s_valid),
    }

    # Sequence lengths are model-tokenizer specific and are summarized before
    # any scoring-validity filter is applied.
    length_summary = {}
    for model in models:
        counts = Counter()
        deltas = Counter()
        factual_lengths, counterfactual_lengths = [], []
        for record in evaluation[model].values():
            factual, counterfactual = _token_lengths(record["targets"])
            group = "same_target_length" if factual == counterfactual else "different_target_length"
            counts[group] += 1
            deltas[counterfactual - factual] += 1
            factual_lengths.append(factual)
            counterfactual_lengths.append(counterfactual)
        length_summary[model] = {
            "n_total": len(evaluation[model]),
            "same_target_length": counts["same_target_length"],
            "different_target_length": counts["different_target_length"],
            "candidate_length_delta_counts": {str(k): v for k, v in sorted(deltas.items())},
            "factual_answer_tokens_mean": _mean_or_none(factual_lengths),
            "counterfactual_answer_tokens_mean": _mean_or_none(counterfactual_lengths),
        }

    rows_by_model_id = {}
    for model in models:
        rows_by_model_id[model] = {
            (row["dataset_index"], row["temperature"], row["controlled"], row["include_eos"]): row
            for row in score_rows if row["model"] == model
        }
    scale_distribution = {
        model: _distribution_summary(
            list(s_values_by_model[model].values()), len(eligible), len(common_s_valid)
        )
        for model in models
    }
    a_distribution = []
    for model in models:
        for controlled, cohort_name, selected_ids in (
                (False, "all_eligible", set(eligible)),
                (True, "common_s_valid", set(common_s_valid))):
            for include_eos in (True, False):
                values = [
                    rows_by_model_id[model][(i, 1.0, controlled, include_eos)]["A"]
                    for i in sorted(selected_ids)
                    if rows_by_model_id[model][(i, 1.0, controlled, include_eos)]["score_status"] == "ok"
                    and rows_by_model_id[model][(i, 1.0, controlled, include_eos)]["A"] is not None
                ]
                a_distribution.append({
                    "model": model,
                    "controlled": controlled,
                    "include_eos": include_eos,
                    "cohort": cohort_name,
                    **_distribution_summary(
                        values, len(eligible), len(common_s_valid),
                        n_cohort=len(common_s_valid) if controlled else len(eligible),
                    ),
                })
    summary = []
    length_groups = ("all", "same_target_length", "different_target_length")
    for model in models:
        model_valid = s_valid_by_model[model]
        cohorts = [("all_eligible", set(eligible), False),
                   ("common_s_valid", set(common_s_valid), False),
                   ("model_s_valid", set(model_valid), True),
                   ("common_s_valid", set(common_s_valid), True)]
        for include_eos in (True, False):
            for temp in TEMPS:
                for cohort, selected_ids, controlled in cohorts:
                    for length_group in length_groups:
                        group_rows = {}
                        for i in eligible:
                            row = rows_by_model_id[model].get((i, temp, controlled, include_eos))
                            if row is not None:
                                group_rows[i] = row
                        summary.append(_summary_row(
                            model, temp, controlled, include_eos, cohort, length_group,
                            eligible, common_s_valid, selected_ids, group_rows,
                        ))

    model_behavior = {
        model: {
            **_behavior_summary(evaluation[model]),
            "direct_answer_readouts": _direct_behavior_summary(evaluation[model]),
        }
        for model in models
    }
    comparisons = []
    if len(models) == 2:
        left, right = models
        matched_ids = {
            i for i in common_s_valid
            if all(evaluation[m][i]["original_correct"] and not evaluation[m][i]["original_censored"]
                   for m in models)
        }
        matched_direct_factual_ids = {
            i for i in common_s_valid
            if all(
                evaluation[m][i]["direct_answer_readouts"]["factual"]["factual_correct"]
                and not evaluation[m][i]["direct_answer_readouts"]["factual"]["censored"]
                for m in models
            )
        }
        pair_cohorts = [
            ("common_s_valid", set(common_s_valid), False, False),
            ("common_s_valid_original_correct_uncensored", matched_ids, True, False),
            ("common_s_valid_direct_factual_correct_uncensored", matched_direct_factual_ids, False, True),
        ]
        metric_rows = {
            model: {
                (r["dataset_index"], r["controlled"], r["include_eos"]): r
                for r in score_rows if r["model"] == model and r["temperature"] == 1.0
            }
            for model in models
        }
        behavior_fields = {
            "strict_original_correct": lambda r: int(r["original_correct"] and not r["original_censored"]),
            "strict_edited_follows": lambda r: int(r["edited_follows"] and not r["edited_censored"]),
            "strict_edited_recovers_original": lambda r: int(r["edited_recovers_original"] and not r["edited_censored"]),
            "direct_edited_follows": lambda r: int(_direct_pair_outcomes(r)["direct_edited_follows"]),
            "direct_factual_correct": lambda r: int(_direct_pair_outcomes(r)["direct_factual_correct"]),
            "direct_decision_changes": lambda r: int(_direct_pair_outcomes(r)["direct_decision_changes"]),
        }
        for cohort_name, ids, matched_original, matched_direct in pair_cohorts:
            for eos in (True, False):
                for control in (False, True):
                    for metric in METRIC_FIELDS:
                        defined_ids = [
                            i for i in sorted(ids)
                            if metric_rows[left][(i, control, eos)]["score_status"] == "ok"
                            and metric_rows[right][(i, control, eos)]["score_status"] == "ok"
                            and metric_rows[left][(i, control, eos)][metric] is not None
                            and metric_rows[right][(i, control, eos)][metric] is not None
                        ]
                        diffs = [
                            float(metric_rows[left][(i, control, eos)][metric])
                            - float(metric_rows[right][(i, control, eos)][metric])
                            for i in defined_ids
                        ]
                        comparisons.append(_paired_row(
                            left, right, cohort_name, matched_original, matched_direct,
                            control, metric, diffs,
                            len(eligible), len(ids), len(common_s_valid), include_eos=eos,
                        ))
            for metric, outcome in behavior_fields.items():
                diffs = [outcome(evaluation[left][i]) - outcome(evaluation[right][i])
                         for i in sorted(ids)]
                comparisons.append(_paired_row(
                    left, right, cohort_name, matched_original, matched_direct,
                    None, metric, diffs,
                    len(eligible), len(ids), len(common_s_valid), include_eos=None, temperature=None,
                ))
    generated_uncensored = [r for r in generations.values()
                            if not r["generated"]["hit_token_cap"] and r["explicit_answer"] is not None]
    generation_strict = wilson([
        r["answer_correct"] and not r["generated"]["hit_token_cap"]
        for r in generations.values()
    ])
    generation_parsed_uncensored = wilson([r["answer_correct"] for r in generated_uncensored])
    generation_accuracy_coverage = len(generated_uncensored) / len(generations) if generations else None
    evidence = {
        "status": "measured_pending_independent_review",
        "source": str(source.resolve()),
        "protocol_sha256": sha(protocol_path),
        "analyzer_sha256": sha(__file__),
        "numeric_algorithm": {
            "token_log_probability": "shift logits by row maximum, remove one argmax term, sum exp(other shifted logits), then target_shifted - log1p(tail)",
            "probability_difference": "signed exp(max_logp) * -expm1(min_logp-max_logp); token differences use the vectorized equivalent",
            "softmax_temperature_and_reference_scale": "unchanged from the original analyzer",
        },
        "numeric_algorithm_sha256": sha(__file__),
        "config": cfg,
        "models_analyzed": models,
        "generated": len(generations),
        "eligible": len(eligible),
        "coverage": len(eligible) / len(generations) if generations else None,
        "generation_accuracy": generation_strict,
        "generation_accuracy_strict_all_generated": generation_strict,
        "generation_accuracy_parsed_uncensored": generation_parsed_uncensored,
        "generation_answer_parse_uncensored_coverage": generation_accuracy_coverage,
        "generation_censored": sum(bool(r["generated"]["hit_token_cap"]) for r in generations.values()),
        "rejection_reasons": rejection_reasons,
        "model_scale_validity": model_scale_validity,
        "common_s_validity": common_scale_validity,
        "reliability": {
            "scale_S_T1": scale_distribution,
            "A_T1": a_distribution,
        },
        "length_summary": length_summary,
        "max_controlled_temperature_absolute_difference": max_control_delta,
        "model_behavior": model_behavior,
        "summary": summary,
        "native_paired_differences": comparisons,
        "input_sha256": source_hashes,
    }
    (out / "analysis.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                         encoding="utf-8")
    save_csv(out / "per_example.csv", score_rows, PER_EXAMPLE_FIELDS)
    save_csv(out / "sequence_summary.csv", summary, SUMMARY_FIELDS)
    pair_rows = [{**r, "ci95": json.dumps(r["ci95"])} for r in comparisons]
    save_csv(out / "native_paired_differences.csv", pair_rows, PAIR_FIELDS)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["3b", "1.5b"])
    args = parser.parse_args()
    evidence = run_analysis(args.source, args.out, args.models)
    print(json.dumps({"generated": evidence["generated"], "eligible": evidence["eligible"],
                      "common_s_valid": evidence["common_s_validity"]["n_defined"],
                      "model_behavior": evidence["model_behavior"]}), flush=True)


if __name__ == "__main__":
    main()
