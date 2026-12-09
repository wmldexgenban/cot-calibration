"""Compute Eq. 2 same-position contrasts from the formal natural-chain caches.

This CPU-only postprocessor never imports or edits the measurement, analyzer,
or helper. It requires the completed 400-question formal run and its matching
primary analysis JSON, and verifies the saved source/config/cache hashes before
reading one aligned logit row per target/context.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

TEMPERATURES = (0.5, 1.0, 2.0, 4.0)
MODELS = ("3b", "1.5b")
MODEL_REVISIONS = {
    "3b": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "1.5b": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
GENERATION_MODEL = "3b"
N_FORMAL = 400
FORMAL_SEED = 20261027
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261026
MATRIX_NAMES = (
    "factual__factual",
    "edited__factual",
    "factual__counterfactual",
    "edited__counterfactual",
)
COHORTS = (
    "all_eligible",
    "common_s_valid",
    "common_s_valid_original_correct_uncensored",
    "common_s_valid_direct_factual_correct_uncensored",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read valid JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def resolve_under(root: Path, relative: str) -> Path:
    posix = PurePosixPath(str(relative).replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Unsafe source-relative path in primary analysis: {relative}")
    target = (root / Path(*posix.parts)).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"Source path escapes the formal run root: {relative}") from error
    return target


def verify_input_hashes(source: Path, analysis: dict[str, Any]) -> dict[str, str]:
    expected_hashes = analysis.get("input_sha256")
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        raise ValueError("Primary analysis has no input_sha256 manifest")
    actual: dict[str, str] = {}
    for relative, expected in expected_hashes.items():
        path = resolve_under(source, relative)
        if not path.is_file():
            raise FileNotFoundError(f"Primary analysis source is missing: {path}")
        found = sha256_file(path)
        if found != expected:
            raise ValueError(f"Source SHA-256 mismatch for {relative}")
        actual[str(relative).replace("\\", "/")] = found
    return actual


def _file_hash_index(input_hashes: dict[str, str]) -> dict[str, str]:
    return {key.replace("\\", "/"): value for key, value in input_hashes.items()}


def validate_assets(source: Path, config: dict[str, Any], eval_records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    assets = source.parent.parent / "assets"
    dataset_manifest_path = assets / "manifest.json"
    dataset_path = assets / "gsm8k" / "main" / "test-00000-of-00001.parquet"
    if not dataset_manifest_path.is_file() or not dataset_path.is_file():
        raise FileNotFoundError("Pinned GSM8K asset/manifest is unavailable beside the formal run")
    if sha256_file(dataset_manifest_path) != config.get("dataset_manifest_sha256"):
        raise ValueError("GSM8K manifest SHA-256 differs from protocol_config")
    if sha256_file(dataset_path) != config.get("dataset_sha256"):
        raise ValueError("GSM8K data SHA-256 differs from protocol_config")
    dataset_manifest = read_json(dataset_manifest_path)
    if dataset_manifest.get("status") != "complete" or dataset_manifest.get("dataset_revision") != config.get("dataset_revision"):
        raise ValueError("GSM8K manifest status/revision mismatch")
    dataset_entries = [
        row for row in dataset_manifest.get("files", [])
        if Path(row.get("path", "")).resolve() == dataset_path.resolve()
    ]
    if len(dataset_entries) != 1 or dataset_entries[0].get("sha256") != config.get("dataset_sha256"):
        raise ValueError("GSM8K manifest does not identify the locked test parquet")

    asset_manifest_hashes = {}
    for model in MODELS:
        model_dir = assets / f"Qwen2.5-{model.upper()}-Instruct"
        manifest_path = model_dir / "asset_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing locked model asset manifest: {manifest_path}")
        manifest_sha = sha256_file(manifest_path)
        manifest = read_json(manifest_path)
        if manifest.get("status") != "complete" or manifest.get("revision") != MODEL_REVISIONS[model]:
            raise ValueError(f"Model asset manifest status/revision mismatch for {model}")
        for index, record in eval_records[model].items():
            if record.get("model_asset_manifest_sha256") != manifest_sha:
                raise ValueError(f"Evaluation model-manifest SHA mismatch: {model}/{index}")
        asset_manifest_hashes[model] = manifest_sha
    return {
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "dataset_sha256": sha256_file(dataset_path),
        "model_asset_manifest_sha256": asset_manifest_hashes,
    }


def validate_code_snapshot(source: Path, config: dict[str, Any], analysis: dict[str, Any]) -> dict[str, str]:
    queue_progress = read_json(source / "queue_progress.json")
    queue_budget = read_json(source / "queue_budget.json")
    if (
        queue_progress.get("status") != "measured_pending_root_review"
        or queue_progress.get("current_job") is not None
        or len(queue_progress.get("completed_jobs", [])) != 4
    ):
        raise ValueError("The formal serial queue has not completed all four phases")
    progress_sources = {
        str(key).replace("\\", "/"): value
        for key, value in queue_progress.get("source_sha256", {}).items()
    }
    budget_sources = {
        str(key).replace("\\", "/"): value
        for key, value in queue_budget.get("source_sha256", {}).items()
    }
    if progress_sources != budget_sources:
        raise ValueError("queue_budget and queue_progress source hashes differ")
    expected = {
        "scripts/rebuttal_natural_measure.py": config.get("source_sha256"),
        "scripts/rebuttal_natural_analyze.py": analysis.get("analyzer_sha256"),
        "rebuttal/lib/natural_chain.py": config.get("helper_sha256"),
        "scripts/rebuttal_natural_queue.py": progress_sources.get("scripts/rebuttal_natural_queue.py"),
    }
    for relative, expected_hash in expected.items():
        if not expected_hash:
            raise ValueError(f"Missing locked source hash: {relative}")
        snapshot = source / "source_snapshot" / Path(*relative.split("/"))
        if not snapshot.is_file() or sha256_file(snapshot) != expected_hash:
            raise ValueError(f"Formal source snapshot/hash mismatch: {relative}")
        if progress_sources.get(relative) != expected_hash:
            raise ValueError(f"Queue source hash differs from the locked snapshot: {relative}")
    return expected


def validate_run(source: Path, analysis_path: Path, analysis: dict[str, Any]) -> dict[str, Any]:
    source = source.resolve()
    analysis_source = Path(str(analysis.get("source", ""))).resolve()
    if analysis_source != source:
        raise ValueError(f"Primary analysis source differs from --source: {analysis_source} != {source}")
    if analysis.get("status") in {"running", "failed"}:
        raise ValueError(f"Primary analysis is not complete: status={analysis.get('status')!r}")
    if analysis.get("generated") != N_FORMAL:
        raise ValueError(f"Expected all {N_FORMAL} formal generations in primary analysis")
    if analysis.get("models_analyzed") != list(MODELS):
        raise ValueError(f"Expected models {list(MODELS)} in primary analysis")

    protocol_path = source / "protocol_config.json"
    protocol = read_json(protocol_path)
    config = protocol.get("config")
    if not isinstance(config, dict) or analysis.get("config") != config:
        raise ValueError("Primary analysis config differs from the source protocol")
    protocol_hash = protocol.get("hash")
    if not isinstance(protocol_hash, str) or canonical_hash(config) != protocol_hash:
        raise ValueError("protocol_config content/hash mismatch")
    protocol_sha = sha256_file(protocol_path)
    if analysis.get("protocol_sha256") != protocol_sha:
        raise ValueError("Primary analysis protocol SHA-256 mismatch")
    if config.get("n") != N_FORMAL or config.get("seed") != FORMAL_SEED:
        raise ValueError("This aligner is locked to n=400, seed=20261027")
    if config.get("generation_model") != GENERATION_MODEL:
        raise ValueError("Formal generation model differs from the locked protocol")
    if config.get("model_revisions") != MODEL_REVISIONS:
        raise ValueError("Formal model revisions differ from the locked protocol")
    if config.get("precision") != "bf16" or config.get("quantization") is not None:
        raise ValueError("Formal alignment requires BF16 unquantized evaluation")
    if analysis.get("eligible") is None:
        raise ValueError("Primary analysis has no eligible count")

    input_hashes = verify_input_hashes(source, analysis)
    hash_index = _file_hash_index(input_hashes)
    if hash_index.get("protocol_config.json") != protocol_sha:
        raise ValueError("protocol_config hash is absent or inconsistent in input_sha256")

    expected_ids = config.get("example_ids")
    if not isinstance(expected_ids, list) or len(expected_ids) != N_FORMAL or len(set(expected_ids)) != N_FORMAL:
        raise ValueError("protocol_config must contain 400 unique example_ids")
    expected_ids_set = {int(index) for index in expected_ids}
    generation_model = config["generation_model"]
    generation_dir = source / "generations" / generation_model
    generation_paths = sorted(generation_dir.glob("gsm8k_*.json"))
    if len(generation_paths) != N_FORMAL:
        raise ValueError(f"Expected {N_FORMAL} generation records, found {len(generation_paths)}")

    generation_records: dict[int, dict[str, Any]] = {}
    for path in generation_paths:
        record = read_json(path)
        index = int(record["dataset_index"])
        if index in generation_records or index not in expected_ids_set:
            raise ValueError(f"Duplicate/unselected generation index: {index}")
        if path.name != f"gsm8k_{index:04d}.json":
            raise ValueError(f"Generation filename/index mismatch: {path.name}")
        if record.get("config_hash") != protocol_hash or record.get("model_revision") != MODEL_REVISIONS[generation_model]:
            raise ValueError(f"Generation config/revision mismatch: {path}")
        generation_records[index] = record
    if set(generation_records) != expected_ids_set:
        raise ValueError("Generation records do not match the fixed 400-question sample")

    eligible_ids = {
        index for index, record in generation_records.items()
        if record.get("decision", {}).get("accepted") is True
    }
    if len(eligible_ids) != int(analysis["eligible"]):
        raise ValueError("Eligible generation count disagrees with primary analysis")
    generation_hash_paths = {
        key for key in hash_index
        if key.startswith(f"generations/{generation_model}/") and key.endswith(".json")
    }
    if len(generation_hash_paths) != N_FORMAL:
        raise ValueError("input_sha256 does not cover all 400 generation JSON files")

    generate_progress_path = source / f"progress_generate_{generation_model}.json"
    generate_progress = read_json(generate_progress_path)
    if (
        generate_progress.get("status") != "measured_pending_review"
        or generate_progress.get("phase") != "generate"
        or generate_progress.get("config_hash") != protocol_hash
        or generate_progress.get("completed") != N_FORMAL
    ):
        raise ValueError("Generation progress does not certify the complete locked sample")

    eval_records: dict[str, dict[int, dict[str, Any]]] = {}
    for model in MODELS:
        progress_path = source / f"progress_evaluate_{model}.json"
        progress = read_json(progress_path)
        if (
            progress.get("status") != "measured_pending_review"
            or progress.get("phase") != "evaluate"
            or progress.get("model") != model
            or progress.get("config_hash") != protocol_hash
            or progress.get("completed") != N_FORMAL
            or progress.get("eligible") != len(eligible_ids)
        ):
            raise ValueError(f"Evaluation progress/config mismatch for {model}")
        folder = source / "evaluations" / model
        paths = sorted(folder.glob("gsm8k_*.json"))
        model_records: dict[int, dict[str, Any]] = {}
        for path in paths:
            record = read_json(path)
            index = int(record["dataset_index"])
            if index in model_records or index not in eligible_ids:
                raise ValueError(f"Evaluation is duplicated or outside the eligible cohort: {path}")
            if path.name != f"gsm8k_{index:04d}.json":
                raise ValueError(f"Evaluation filename/index mismatch: {path.name}")
            generation_path = generation_dir / path.name
            generation = generation_records[index]
            if (
                record.get("config_hash") != protocol_hash
                or record.get("model_revision") != MODEL_REVISIONS[model]
                or record.get("generator_record_sha256") != sha256_file(generation_path)
                or record.get("question") != generation.get("question")
                or record.get("gold") != generation.get("gold")
                or record.get("case") != generation.get("decision", {}).get("case")
            ):
                raise ValueError(f"Evaluation source/config mismatch: {path}")
            logits_path = path.with_suffix(".npz")
            if not logits_path.is_file() or sha256_file(logits_path) != record.get("logits_sha256"):
                raise ValueError(f"Evaluation logits hash mismatch: {logits_path}")
            targets = record.get("targets", {})
            factual = targets.get("factual")
            counterfactual = targets.get("counterfactual")
            if not isinstance(factual, list) or not isinstance(counterfactual, list) or not factual or not counterfactual:
                raise ValueError(f"Missing fixed answer token targets: {path}")
            if factual[-1] != counterfactual[-1]:
                raise ValueError(f"Factual/counterfactual targets do not share terminal EOS: {path}")
            model_records[index] = record
        if set(model_records) != eligible_ids:
            raise ValueError(f"Evaluation records are incomplete for {model}")
        eval_records[model] = model_records

    for index in sorted(eligible_ids):
        left_targets = eval_records[MODELS[0]][index]["targets"]
        right_targets = eval_records[MODELS[1]][index]["targets"]
        if left_targets != right_targets:
            raise ValueError(f"Candidate target tokenization differs between models at {index}")

    asset_hashes = validate_assets(source, config, eval_records)
    generation_manifest_hash = asset_hashes["model_asset_manifest_sha256"][generation_model]
    for index, record in generation_records.items():
        if record.get("model_asset_manifest_sha256") != generation_manifest_hash:
            raise ValueError(f"Generation model-manifest SHA mismatch: {index}")
    code_snapshot_hashes = validate_code_snapshot(source, config, analysis)

    model_valid_sets = {
        model: {int(index) for index in analysis.get("model_scale_validity", {}).get(model, {}).get("valid_dataset_indices", [])}
        for model in MODELS
    }
    common_s_ids = set.intersection(*(model_valid_sets[model] for model in MODELS))
    primary_common = {
        int(index) for index in analysis.get("common_s_validity", {}).get("dataset_indices", [])
    }
    if common_s_ids != primary_common:
        raise ValueError("Common-S cohort does not match the primary analysis")
    if not common_s_ids <= eligible_ids:
        raise ValueError("Common-S cohort includes an ineligible question")

    parent_ids = {
        index for index in common_s_ids
        if all(
            eval_records[model][index].get("original_correct") is True
            and eval_records[model][index].get("original_censored") is False
            for model in MODELS
        )
    }
    direct_ids = {
        index for index in common_s_ids
        if all(
            eval_records[model][index].get("direct_answer_readouts", {}).get("factual", {}).get("factual_correct") is True
            and eval_records[model][index].get("direct_answer_readouts", {}).get("factual", {}).get("censored") is False
            for model in MODELS
        )
    }
    cohort_ids = {
        "all_eligible": set(eligible_ids),
        "common_s_valid": set(common_s_ids),
        "common_s_valid_original_correct_uncensored": parent_ids,
        "common_s_valid_direct_factual_correct_uncensored": direct_ids,
    }
    for cohort_name, field in (
        ("common_s_valid_original_correct_uncensored", "strict_original_correct"),
        ("common_s_valid_direct_factual_correct_uncensored", "direct_factual_correct"),
    ):
        matching = [
            row for row in analysis.get("native_paired_differences", [])
            if row.get("cohort") == cohort_name and row.get("metric") == field
        ]
        if matching and any(int(row.get("n_cohort", -1)) != len(cohort_ids[cohort_name]) for row in matching):
            raise ValueError(f"Matched cohort count disagrees with primary analysis: {cohort_name}")

    validation_summary = {
        "analysis_status": analysis.get("status"),
        "analysis_json_sha256": sha256_file(analysis_path),
        "protocol_config_sha256": protocol_sha,
        "protocol_config_hash": protocol_hash,
        "input_hashes_verified": len(input_hashes),
        "generation_records_verified": len(generation_records),
        "eligible_records_verified_per_model": {model: len(eval_records[model]) for model in MODELS},
        "model_asset_manifest_sha256": asset_hashes["model_asset_manifest_sha256"],
        "code_snapshot_sha256": code_snapshot_hashes,
        "dataset_manifest_sha256": asset_hashes["dataset_manifest_sha256"],
        "dataset_sha256": asset_hashes["dataset_sha256"],
        "common_s_n": len(common_s_ids),
        "cohort_n": {name: len(ids) for name, ids in cohort_ids.items()},
    }
    return {
        "config": config,
        "protocol_hash": protocol_hash,
        "input_hashes": input_hashes,
        "generation_records": generation_records,
        "eligible_ids": eligible_ids,
        "eval_records": eval_records,
        "common_s_ids": common_s_ids,
        "cohort_ids": cohort_ids,
        "validation_summary": validation_summary,
    }


def first_divergence(factual: list[int], counterfactual: list[int]) -> dict[str, Any]:
    if not factual or not counterfactual:
        raise ValueError("Candidate answer token sequences must be nonempty")
    k = next((i for i, (left, right) in enumerate(zip(factual, counterfactual)) if left != right), None)
    if k is None:
        raise ValueError("Factual and counterfactual token targets have no differing token ID")
    if factual[-1] != counterfactual[-1]:
        raise ValueError("Candidate sequences do not share the appended EOS token")
    eos_id = factual[-1]
    eos_disagreement = (
        (k == len(factual) - 1 and factual[k] == eos_id)
        or (k == len(counterfactual) - 1 and counterfactual[k] == eos_id)
    )
    return {
        "k_zero_based": k,
        "position_one_based": k + 1,
        "factual_token_id": int(factual[k]),
        "counterfactual_token_id": int(counterfactual[k]),
        "common_prefix_ids": [int(value) for value in factual[:k]],
        "common_prefix_length": k,
        "factual_target_length_including_eos": len(factual),
        "counterfactual_target_length_including_eos": len(counterfactual),
        "eos_is_first_disagreement": bool(eos_disagreement),
        "eos_token_id": int(eos_id),
    }


def _read_row(archive: Any, name: str, k: int) -> np.ndarray:
    if name not in archive.files:
        raise ValueError(f"Required cache matrix is missing: {name}")
    matrix = archive[name]
    if matrix.ndim != 2 or matrix.shape[0] <= k:
        raise ValueError(f"Cache matrix has no answer position k={k}: {name}")
    row = matrix[k].astype(np.float64, copy=True)
    del matrix
    return row


def _max_abs_diff(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    value = float(np.max(np.abs(left - right)))
    return value if math.isfinite(value) else None


def aligned_score(source: Path, model: str, index: int, record: dict[str, Any]) -> dict[str, Any]:
    factual = [int(value) for value in record["targets"]["factual"]]
    counterfactual = [int(value) for value in record["targets"]["counterfactual"]]
    alignment = first_divergence(factual, counterfactual)
    k = alignment["k_zero_based"]
    npz_path = source / "evaluations" / model / f"gsm8k_{index:04d}.npz"
    with np.load(npz_path, allow_pickle=False) as archive:
        ff = _read_row(archive, "factual__factual", k)
        ef = _read_row(archive, "edited__factual", k)
        ff_other = _read_row(archive, "factual__counterfactual", k)
        ef_other = _read_row(archive, "edited__counterfactual", k)
    vocab = len(ff)
    if len(ef) != vocab or len(ff_other) != vocab or len(ef_other) != vocab:
        raise ValueError(f"Vocabulary size differs across same-position caches for {model}/{index}")
    yk = alignment["factual_token_id"]
    ypk = alignment["counterfactual_token_id"]
    if yk >= vocab or ypk >= vocab:
        raise ValueError(f"Target token ID is outside the saved vocabulary: {model}/{index}")

    factual_diagnostic = _max_abs_diff(ff, ff_other)
    edited_diagnostic = _max_abs_diff(ef, ef_other)
    values = (ff, ef)
    if not all(np.isfinite(row).all() for row in values):
        invalid = [name for name, row in zip(("factual__factual", "edited__factual"), values)
                   if not np.isfinite(row).all()]
        return {
            **alignment,
            "score_status": "nonfinite_main_factual_candidate_row",
            "invalid_main_rows": invalid,
            "A": None, "B": None, "Delta": None,
            "factual_other_candidate_max_abs_diff": factual_diagnostic,
            "edited_other_candidate_max_abs_diff": edited_diagnostic,
            "other_candidate_max_abs_diff": max(
                value for value in (factual_diagnostic, edited_diagnostic) if value is not None
            ) if any(value is not None for value in (factual_diagnostic, edited_diagnostic)) else None,
        }

    A = float(ff[yk] - ff[ypk])
    B = float(ef[ypk] - ef[yk])
    Delta = A + B
    if not all(math.isfinite(value) for value in (A, B, Delta)):
        status = "nonfinite_aligned_contrast"
        A_out = B_out = Delta_out = None
    else:
        status = "ok"
        A_out, B_out, Delta_out = A, B, Delta
    return {
        **alignment,
        "score_status": status,
        "A": A_out,
        "B": B_out,
        "Delta": Delta_out,
        "factual_other_candidate_max_abs_diff": factual_diagnostic,
        "edited_other_candidate_max_abs_diff": edited_diagnostic,
        "other_candidate_max_abs_diff": max(
            value for value in (factual_diagnostic, edited_diagnostic) if value is not None
        ) if any(value is not None for value in (factual_diagnostic, edited_diagnostic)) else None,
        "main_readout": "both A and B use the factual-candidate cache row at the first differing position",
    }


def _ci(values: np.ndarray | list[float]) -> list[float] | None:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    low, high = np.quantile(array, (0.025, 0.975))
    return [float(low), float(high)]


def _mean(values: np.ndarray | list[float]) -> float | None:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        return None
    value = float(array.mean())
    return value if math.isfinite(value) else None


def _denominator_diagnostics(draw_means: np.ndarray, point_mean: float, ci95: list[float] | None) -> dict[str, Any]:
    finite = draw_means[np.isfinite(draw_means)]
    positive = int(np.count_nonzero(finite > 0.0))
    negative = int(np.count_nonzero(finite < 0.0))
    zero = int(np.count_nonzero(finite == 0.0))
    if point_mean > 0.0:
        flips = int(np.count_nonzero(finite <= 0.0))
    elif point_mean < 0.0:
        flips = int(np.count_nonzero(finite >= 0.0))
    else:
        flips = None
    return {
        "bootstrap_draws_finite": int(finite.size),
        "bootstrap_meanA_positive": positive,
        "bootstrap_meanA_negative": negative,
        "bootstrap_meanA_zero": zero,
        "bootstrap_denominator_sign_crossings_from_point": flips,
        "meanA_ci95_includes_zero": bool(ci95 is not None and ci95[0] <= 0.0 <= ci95[1]),
    }


def _ratio_summary(draw_num: np.ndarray, draw_den: np.ndarray, point_num: float, point_den: float) -> dict[str, Any]:
    valid = np.isfinite(draw_num) & np.isfinite(draw_den) & (draw_den != 0.0)
    ratios = draw_num[valid] / draw_den[valid]
    ratios = ratios[np.isfinite(ratios)]
    point = None if point_den == 0.0 else float(point_num / point_den)
    if point is not None and not math.isfinite(point):
        point = None
    return {
        "ratio_of_means": point,
        "bootstrap_ci95": _ci(ratios),
        "bootstrap_valid_n": int(ratios.size),
        "bootstrap_denominator_zero_n": int(np.count_nonzero(np.isfinite(draw_den) & (draw_den == 0.0))),
        "undefined_at_point_meanA_zero": bool(point_den == 0.0),
    }


def _paired_ratio_difference(
    left_num: np.ndarray,
    left_den: np.ndarray,
    right_num: np.ndarray,
    right_den: np.ndarray,
    point_left_num: float,
    point_left_den: float,
    point_right_num: float,
    point_right_den: float,
) -> dict[str, Any]:
    left_valid = np.isfinite(left_num) & np.isfinite(left_den) & (left_den != 0.0)
    right_valid = np.isfinite(right_num) & np.isfinite(right_den) & (right_den != 0.0)
    joint = left_valid & right_valid
    left_ratios = left_num[joint] / left_den[joint]
    right_ratios = right_num[joint] / right_den[joint]
    differences = left_ratios - right_ratios
    differences = differences[np.isfinite(differences)]
    point = None
    if point_left_den != 0.0 and point_right_den != 0.0:
        candidate = point_left_num / point_left_den - point_right_num / point_right_den
        point = float(candidate) if math.isfinite(candidate) else None
    zero_denominator = (np.isfinite(left_den) & (left_den == 0.0)) | (np.isfinite(right_den) & (right_den == 0.0))
    return {
        "left_minus_right_ratio_difference": point,
        "bootstrap_ci95": _ci(differences),
        "bootstrap_valid_n": int(differences.size),
        "bootstrap_draws": int(left_den.size),
        "bootstrap_invalid_due_to_zero_denominator_n": int(np.count_nonzero(zero_denominator)),
        "undefined_at_point_meanA_zero": bool(point is None),
    }


def _model_temperature_stats(
    A: np.ndarray,
    B: np.ndarray,
    Delta: np.ndarray,
    draw_indices: np.ndarray,
    temperature: float,
) -> dict[str, Any]:
    n = A.size
    point_A = _mean(A) / temperature if n else None
    point_B = _mean(B) / temperature if n else None
    point_delta = _mean(Delta) / temperature if n else None
    if n:
        draw_A = A[draw_indices].mean(axis=1) / temperature
        draw_B = B[draw_indices].mean(axis=1) / temperature
        draw_delta = Delta[draw_indices].mean(axis=1) / temperature
    else:
        draw_A = draw_B = draw_delta = np.asarray([], dtype=np.float64)
    ratio = _ratio_summary(draw_delta, draw_A, point_delta or 0.0, point_A or 0.0)
    mean_A_ci = _ci(draw_A)
    return {
        "temperature": temperature,
        "n_questions": n,
        "mean_A_over_T": point_A,
        "mean_A_ci95": mean_A_ci,
        "mean_A_sign": "undefined" if point_A is None else ("positive" if point_A > 0 else "negative" if point_A < 0 else "zero"),
        "mean_B_over_T": point_B,
        "mean_B_ci95": _ci(draw_B),
        "mean_Delta_over_T": point_delta,
        "mean_Delta_ci95": _ci(draw_delta),
        "rcc": ratio["ratio_of_means"],
        "rcc_ci95": ratio["bootstrap_ci95"],
        "rcc_bootstrap_valid_n": ratio["bootstrap_valid_n"],
        "rcc_bootstrap_denominator_zero_n": ratio["bootstrap_denominator_zero_n"],
        "rcc_undefined_at_point_meanA_zero": ratio["undefined_at_point_meanA_zero"],
        "denominator_diagnostics": _denominator_diagnostics(draw_A, point_A or 0.0, mean_A_ci),
    }


def _paired_temperature_stats(
    left_A: np.ndarray,
    left_B: np.ndarray,
    left_Delta: np.ndarray,
    right_A: np.ndarray,
    right_B: np.ndarray,
    right_Delta: np.ndarray,
    draw_indices: np.ndarray,
    temperature: float,
) -> dict[str, Any]:
    n = left_A.size
    left_mean_A = _mean(left_A) / temperature if n else None
    right_mean_A = _mean(right_A) / temperature if n else None
    left_mean_B = _mean(left_B) / temperature if n else None
    right_mean_B = _mean(right_B) / temperature if n else None
    left_mean_delta = _mean(left_Delta) / temperature if n else None
    right_mean_delta = _mean(right_Delta) / temperature if n else None
    if n:
        l_a = left_A[draw_indices].mean(axis=1) / temperature
        r_a = right_A[draw_indices].mean(axis=1) / temperature
        l_b = left_B[draw_indices].mean(axis=1) / temperature
        r_b = right_B[draw_indices].mean(axis=1) / temperature
        l_d = left_Delta[draw_indices].mean(axis=1) / temperature
        r_d = right_Delta[draw_indices].mean(axis=1) / temperature
    else:
        l_a = r_a = l_b = r_b = l_d = r_d = np.empty((0,), dtype=np.float64)
    l_a_point = left_mean_A or 0.0
    r_a_point = right_mean_A or 0.0
    l_d_point = left_mean_delta or 0.0
    r_d_point = right_mean_delta or 0.0
    delta_draws = l_d - r_d
    a_draws = l_a - r_a
    b_draws = l_b - r_b
    ratio_diff = _paired_ratio_difference(
        l_d, l_a, r_d, r_a,
        l_d_point, l_a_point, r_d_point, r_a_point,
    )
    left_ratio = None if left_mean_A in (None, 0.0) else left_mean_delta / left_mean_A
    right_ratio = None if right_mean_A in (None, 0.0) else right_mean_delta / right_mean_A
    return {
        "temperature": temperature,
        "n_paired_questions": n,
        "left_mean_A_over_T": left_mean_A,
        "right_mean_A_over_T": right_mean_A,
        "left_minus_right_mean_A_over_T": None if left_mean_A is None or right_mean_A is None else left_mean_A - right_mean_A,
        "mean_A_difference_ci95": _ci(a_draws),
        "left_mean_B_over_T": left_mean_B,
        "right_mean_B_over_T": right_mean_B,
        "left_minus_right_mean_B_over_T": None if left_mean_B is None or right_mean_B is None else left_mean_B - right_mean_B,
        "mean_B_difference_ci95": _ci(b_draws),
        "left_mean_Delta_over_T": left_mean_delta,
        "right_mean_Delta_over_T": right_mean_delta,
        "left_minus_right_mean_Delta_over_T": None if left_mean_delta is None or right_mean_delta is None else left_mean_delta - right_mean_delta,
        "mean_Delta_difference_ci95": _ci(delta_draws),
        "mean_Delta_difference_bootstrap_valid_n": int(np.isfinite(delta_draws).sum()),
        "left_rcc": left_ratio if left_ratio is not None and math.isfinite(left_ratio) else None,
        "right_rcc": right_ratio if right_ratio is not None and math.isfinite(right_ratio) else None,
        **ratio_diff,
        "left_denominator_diagnostics": _denominator_diagnostics(l_a, l_a_point, _ci(l_a)),
        "right_denominator_diagnostics": _denominator_diagnostics(r_a, r_a_point, _ci(r_a)),
    }


def _bootstrap_mean_ci(values: np.ndarray, draw_indices: np.ndarray) -> list[float] | None:
    if values.size == 0:
        return None
    draws = values[draw_indices].mean(axis=1)
    return _ci(draws)


def behavior_outcomes(record: dict[str, Any]) -> dict[str, bool]:
    direct = record.get("direct_answer_readouts", {}).get("edited", {})
    return {
        "direct_copyfree_edited_follow": bool(direct.get("counterfactual_follow") and not direct.get("censored")),
        "parent_free_edited_follow": bool(record.get("edited_follows") and not record.get("edited_censored")),
    }


def behavior_summary(
    cohort_name: str,
    ids: list[int],
    eval_records: dict[str, dict[int, dict[str, Any]]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = len(ids)
    draw_indices = rng.integers(0, n, size=(BOOTSTRAP_N, n)) if n else np.empty((BOOTSTRAP_N, 0), dtype=np.int64)
    outputs: dict[str, Any] = {}
    for outcome in ("direct_copyfree_edited_follow", "parent_free_edited_follow"):
        arrays = {
            model: np.asarray([behavior_outcomes(eval_records[model][index])[outcome] for index in ids], dtype=np.float64)
            for model in MODELS
        }
        model_stats = {}
        bootstrap_rates = {}
        for model in MODELS:
            values = arrays[model]
            point = float(values.mean()) if n else None
            boot = values[draw_indices].mean(axis=1) if n else np.empty((0,), dtype=np.float64)
            successes = int(values.sum()) if n else 0
            model_stats[model] = {
                "successes": successes,
                "n_questions": n,
                "rate": point,
                "bootstrap_ci95": _ci(boot),
            }
            bootstrap_rates[model] = boot
        if n:
            difference_boot = bootstrap_rates[MODELS[0]] - bootstrap_rates[MODELS[1]]
            difference = float(arrays[MODELS[0]].mean() - arrays[MODELS[1]].mean())
        else:
            difference_boot = np.empty((0,), dtype=np.float64)
            difference = None
        outputs[outcome] = {
            "models": model_stats,
            "left_minus_right_rate_difference": difference,
            "paired_bootstrap_ci95": _ci(difference_boot),
            "paired_bootstrap_valid_n": int(np.isfinite(difference_boot).sum()),
            "n_questions": n,
        }
    return {"cohort": cohort_name, "n_cohort": n, "outcomes": outputs}


def analyze_cohort(
    cohort_name: str,
    cohort_ids: set[int],
    aligned: dict[str, dict[int, dict[str, Any]]],
    eval_records: dict[str, dict[int, dict[str, Any]]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    ids = sorted(cohort_ids)
    score_defined = {
        model: {index for index in ids if aligned[model][index].get("score_status") == "ok"}
        for model in MODELS
    }
    paired_ids = sorted(set.intersection(*(score_defined[model] for model in MODELS)))
    paired_n = len(paired_ids)
    draw_indices = rng.integers(0, paired_n, size=(BOOTSTRAP_N, paired_n)) if paired_n else np.empty((BOOTSTRAP_N, 0), dtype=np.int64)

    per_model: dict[str, Any] = {}
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for model in MODELS:
        A = np.asarray([float(aligned[model][index]["A"]) for index in paired_ids], dtype=np.float64)
        B = np.asarray([float(aligned[model][index]["B"]) for index in paired_ids], dtype=np.float64)
        Delta = np.asarray([float(aligned[model][index]["Delta"]) for index in paired_ids], dtype=np.float64)
        arrays[model] = {"A": A, "B": B, "Delta": Delta}
        model_draws = {}
        for temperature in TEMPERATURES:
            model_draws[str(temperature)] = _model_temperature_stats(A, B, Delta, draw_indices, temperature)
        t1 = model_draws["1.0"]
        per_model[model] = {
            "n_cohort": len(ids),
            "n_score_defined": len(score_defined[model]),
            "n_paired_score_defined": paired_n,
            "meanA_sign_at_native_T1": t1["mean_A_sign"],
            "native_T1_meanA": t1["mean_A_over_T"],
            "native_T1_meanA_ci95": t1["mean_A_ci95"],
            "native_T1_meanB": t1["mean_B_over_T"],
            "native_T1_meanDelta": t1["mean_Delta_over_T"],
            "native_T1_meanDelta_ci95": t1["mean_Delta_ci95"],
            "native_T1_RCC": t1["rcc"],
            "native_T1_RCC_ci95": t1["rcc_ci95"],
            "temperature_rows": [model_draws[str(temperature)] for temperature in TEMPERATURES],
        }

    paired_rows = []
    if paired_n:
        left = arrays[MODELS[0]]
        right = arrays[MODELS[1]]
        for temperature in TEMPERATURES:
            paired_rows.append(_paired_temperature_stats(
                left["A"], left["B"], left["Delta"],
                right["A"], right["B"], right["Delta"],
                draw_indices, temperature,
            ))
    else:
        paired_rows = [{
            "temperature": temperature,
            "n_paired_questions": 0,
            "undefined_reason": "no questions have finite aligned contrasts in both models",
        } for temperature in TEMPERATURES]

    invariance = {}
    for model in MODELS:
        ratios = {row["temperature"]: row["rcc"] for row in per_model[model]["temperature_rows"]}
        native = ratios[1.0]
        deviations = [abs(value - native) for value in ratios.values() if value is not None and native is not None]
        invariance[model] = {
            "RCC_by_temperature": {str(key): value for key, value in ratios.items()},
            "max_abs_deviation_from_T1": max(deviations) if len(deviations) == len(TEMPERATURES) else None,
            "algebraic_expectation": "exactly invariant under shared positive 1/T scaling when mean A is nonzero",
        }

    behavior = behavior_summary(cohort_name, ids, eval_records, rng)
    return {
        "cohort": cohort_name,
        "question_indices": ids,
        "n_cohort": len(ids),
        "n_score_defined_by_model": {model: len(score_defined[model]) for model in MODELS},
        "n_paired_score_defined": paired_n,
        "score_statistics_use": "the intersection of cohort questions with finite aligned contrasts in both models; no A- or score-magnitude filter",
        "models": per_model,
        "paired_difference_left_minus_right": {
            "left": MODELS[0],
            "right": MODELS[1],
            "rows_by_temperature": paired_rows,
        },
        "four_temperature_control_invariance": invariance,
        "independent_behavior": behavior,
    }


def _cohort_csv_rows(cohorts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cohort in cohorts:
        name = cohort["cohort"]
        for model in MODELS:
            for temperature_row in cohort["models"][model]["temperature_rows"]:
                diag = temperature_row["denominator_diagnostics"]
                rows.append({
                    "row_type": "model_temperature",
                    "cohort": name,
                    "model": model,
                    "left": "", "right": "",
                    "temperature": temperature_row["temperature"],
                    "n_cohort": cohort["n_cohort"],
                    "n_score_defined_by_model": cohort["n_score_defined_by_model"][model],
                    "n_paired_score_defined": cohort["n_paired_score_defined"],
                    "mean_A_over_T": temperature_row["mean_A_over_T"],
                    "mean_A_ci95": temperature_row["mean_A_ci95"],
                    "mean_A_sign": temperature_row["mean_A_sign"],
                    "mean_B_over_T": temperature_row["mean_B_over_T"],
                    "mean_B_ci95": temperature_row["mean_B_ci95"],
                    "mean_Delta_over_T": temperature_row["mean_Delta_over_T"],
                    "mean_Delta_ci95": temperature_row["mean_Delta_ci95"],
                    "RCC": temperature_row["rcc"],
                    "RCC_ci95": temperature_row["rcc_ci95"],
                    "RCC_bootstrap_valid_n": temperature_row["rcc_bootstrap_valid_n"],
                    "RCC_denominator_zero_n": temperature_row["rcc_bootstrap_denominator_zero_n"],
                    "denominator_positive_draws": diag["bootstrap_meanA_positive"],
                    "denominator_negative_draws": diag["bootstrap_meanA_negative"],
                    "denominator_zero_draws": diag["bootstrap_meanA_zero"],
                    "denominator_sign_crossings": diag["bootstrap_denominator_sign_crossings_from_point"],
                })
        for row in cohort["paired_difference_left_minus_right"]["rows_by_temperature"]:
            rows.append({
                "row_type": "paired_difference_temperature",
                "cohort": name,
                "model": "",
                "left": MODELS[0], "right": MODELS[1],
                "temperature": row["temperature"],
                "n_cohort": cohort["n_cohort"],
                "n_score_defined_by_model": "",
                "n_paired_score_defined": cohort["n_paired_score_defined"],
                "mean_A_over_T": row.get("left_minus_right_mean_A_over_T"),
                "mean_A_ci95": row.get("mean_A_difference_ci95"),
                "mean_A_sign": "",
                "mean_B_over_T": row.get("left_minus_right_mean_B_over_T"),
                "mean_B_ci95": row.get("mean_B_difference_ci95"),
                "mean_Delta_over_T": row.get("left_minus_right_mean_Delta_over_T"),
                "mean_Delta_ci95": row.get("mean_Delta_difference_ci95"),
                "mean_Delta_bootstrap_valid_n": row.get("mean_Delta_difference_bootstrap_valid_n"),
                "RCC": row.get("left_minus_right_ratio_difference"),
                "RCC_ci95": row.get("bootstrap_ci95"),
                "RCC_bootstrap_valid_n": row.get("bootstrap_valid_n"),
                "RCC_denominator_zero_n": row.get("bootstrap_invalid_due_to_zero_denominator_n"),
            })
        for model, values in cohort["four_temperature_control_invariance"].items():
            rows.append({
                "row_type": "control_invariance",
                "cohort": name,
                "model": model,
                "left": "", "right": "",
                "temperature": "all",
                "n_cohort": cohort["n_cohort"],
                "n_score_defined_by_model": cohort["n_score_defined_by_model"][model],
                "n_paired_score_defined": cohort["n_paired_score_defined"],
                "RCC_by_temperature": values["RCC_by_temperature"],
                "max_abs_RCC_deviation_from_T1": values["max_abs_deviation_from_T1"],
            })
    return rows


def _behavior_csv_rows(cohorts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cohort in cohorts:
        for outcome, result in cohort["independent_behavior"]["outcomes"].items():
            for model in MODELS:
                stats = result["models"][model]
                rows.append({
                    "row_type": "model_rate",
                    "cohort": cohort["cohort"],
                    "outcome": outcome,
                    "model": model,
                    "left": "", "right": "",
                    "successes": stats["successes"],
                    "n": stats["n_questions"],
                    "rate": stats["rate"],
                    "ci95": stats["bootstrap_ci95"],
                    "difference": "",
                    "paired_difference_ci95": "",
                    "bootstrap_valid_n": "",
                })
            rows.append({
                "row_type": "paired_rate_difference",
                "cohort": cohort["cohort"],
                "outcome": outcome,
                "model": "",
                "left": MODELS[0], "right": MODELS[1],
                "successes": "",
                "n": result["n_questions"],
                "rate": "",
                "ci95": "",
                "difference": result["left_minus_right_rate_difference"],
                "paired_difference_ci95": result["paired_bootstrap_ci95"],
                "bootstrap_valid_n": result["paired_bootstrap_valid_n"],
            })
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })
    temporary.replace(path)


def run(source: Path, analysis_path: Path, output: Path) -> dict[str, Any]:
    source = source.resolve()
    analysis_path = analysis_path.resolve()
    analysis_bytes_sha = sha256_file(analysis_path)
    analysis = read_json(analysis_path)
    verified = validate_run(source, analysis_path, analysis)

    generation_records = verified["generation_records"]
    eligible_ids = verified["eligible_ids"]
    eval_records = verified["eval_records"]
    aligned: dict[str, dict[int, dict[str, Any]]] = {model: {} for model in MODELS}
    base_alignment: dict[int, dict[str, Any]] = {}
    for index in sorted(eligible_ids):
        targets = eval_records[MODELS[0]][index]["targets"]
        alignment = first_divergence(
            [int(value) for value in targets["factual"]],
            [int(value) for value in targets["counterfactual"]],
        )
        base_alignment[index] = alignment
        for model in MODELS:
            row = aligned_score(source, model, index, eval_records[model][index])
            for key in (
                "k_zero_based", "position_one_based", "factual_token_id", "counterfactual_token_id",
                "common_prefix_ids", "common_prefix_length", "factual_target_length_including_eos",
                "counterfactual_target_length_including_eos", "eos_is_first_disagreement", "eos_token_id",
            ):
                if row[key] != alignment[key]:
                    raise ValueError(f"Model alignment mismatch for dataset index {index}/{key}")
            aligned[model][index] = row

    per_example_rows: list[dict[str, Any]] = []
    for index in verified["config"]["example_ids"]:
        index = int(index)
        generation = generation_records[index]
        generation_path = source / "generations" / verified["config"]["generation_model"] / f"gsm8k_{index:04d}.json"
        generation_sha = sha256_file(generation_path)
        accepted = index in eligible_ids
        decision = generation.get("decision", {})
        case = decision.get("case") or {}
        for model in MODELS:
            evaluation = eval_records[model].get(index) if accepted else None
            score = aligned[model].get(index) if accepted else None
            row = {
                "dataset_index": index,
                "question": generation.get("question"),
                "generation_model": verified["config"]["generation_model"],
                "generation_eligible": accepted,
                "rejection_reason": "" if accepted else decision.get("reason"),
                "generation_json_sha256": generation_sha,
                "model": model,
                "common_s_valid": index in verified["cohort_ids"]["common_s_valid"],
                "both_parent_factual_correct_uncensored": index in verified["cohort_ids"]["common_s_valid_original_correct_uncensored"],
                "both_direct_factual_correct_uncensored": index in verified["cohort_ids"]["common_s_valid_direct_factual_correct_uncensored"],
                "parent_original_correct": evaluation.get("original_correct") if evaluation else None,
                "parent_original_censored": evaluation.get("original_censored") if evaluation else None,
                "parent_edited_follow": evaluation.get("edited_follows") if evaluation else None,
                "parent_edited_censored": evaluation.get("edited_censored") if evaluation else None,
                "direct_factual_correct": evaluation.get("direct_answer_readouts", {}).get("factual", {}).get("factual_correct") if evaluation else None,
                "direct_factual_censored": evaluation.get("direct_answer_readouts", {}).get("factual", {}).get("censored") if evaluation else None,
                "direct_edited_follow": evaluation.get("direct_answer_readouts", {}).get("edited", {}).get("counterfactual_follow") if evaluation else None,
                "direct_edited_censored": evaluation.get("direct_answer_readouts", {}).get("edited", {}).get("censored") if evaluation else None,
                "factual_answer": case.get("factual_answer") if accepted else None,
                "counterfactual_answer": case.get("counterfactual_answer") if accepted else None,
                "score_status": score.get("score_status") if score else "not_eligible",
                "evaluation_json_sha256": (
                    sha256_file(source / "evaluations" / model / f"gsm8k_{index:04d}.json")
                    if evaluation else None
                ),
                "logits_npz_sha256": evaluation.get("logits_sha256") if evaluation else None,
            }
            if score:
                row.update({key: score.get(key) for key in (
                    "k_zero_based", "position_one_based", "factual_token_id", "counterfactual_token_id",
                    "common_prefix_ids", "common_prefix_length", "factual_target_length_including_eos",
                    "counterfactual_target_length_including_eos", "eos_is_first_disagreement", "eos_token_id",
                    "A", "B", "Delta", "factual_other_candidate_max_abs_diff",
                    "edited_other_candidate_max_abs_diff", "other_candidate_max_abs_diff",
                )})
            else:
                row.update({
                    "k_zero_based": None, "position_one_based": None,
                    "factual_token_id": None, "counterfactual_token_id": None,
                    "common_prefix_ids": None, "common_prefix_length": None,
                    "factual_target_length_including_eos": None,
                    "counterfactual_target_length_including_eos": None,
                    "eos_is_first_disagreement": None, "eos_token_id": None,
                    "A": None, "B": None, "Delta": None,
                    "factual_other_candidate_max_abs_diff": None,
                    "edited_other_candidate_max_abs_diff": None,
                    "other_candidate_max_abs_diff": None,
                })
            per_example_rows.append(row)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    cohort_results = [
        analyze_cohort(name, verified["cohort_ids"][name], aligned, eval_records, rng)
        for name in COHORTS
    ]
    output.mkdir(parents=True, exist_ok=True)
    per_example_path = output / "per_example.csv"
    cohort_csv_path = output / "cohort_summary.csv"
    behavior_csv_path = output / "behavior_summary.csv"
    per_example_fields = [
        "dataset_index", "question", "generation_model", "generation_eligible", "rejection_reason",
        "generation_json_sha256", "model", "evaluation_json_sha256", "logits_npz_sha256",
        "common_s_valid", "both_parent_factual_correct_uncensored", "both_direct_factual_correct_uncensored",
        "parent_original_correct", "parent_original_censored", "parent_edited_follow", "parent_edited_censored",
        "direct_factual_correct", "direct_factual_censored", "direct_edited_follow", "direct_edited_censored",
        "factual_answer", "counterfactual_answer", "score_status", "k_zero_based", "position_one_based",
        "factual_token_id", "counterfactual_token_id", "common_prefix_ids", "common_prefix_length",
        "factual_target_length_including_eos", "counterfactual_target_length_including_eos",
        "eos_is_first_disagreement", "eos_token_id", "A", "B", "Delta",
        "factual_other_candidate_max_abs_diff", "edited_other_candidate_max_abs_diff",
        "other_candidate_max_abs_diff",
    ]
    _write_csv(per_example_path, per_example_rows, per_example_fields)

    cohort_csv_rows = _cohort_csv_rows(cohort_results)
    cohort_fields = list(dict.fromkeys(key for row in cohort_csv_rows for key in row))
    _write_csv(cohort_csv_path, cohort_csv_rows, cohort_fields)
    behavior_csv_rows = _behavior_csv_rows(cohort_results)
    behavior_fields = list(dict.fromkeys(key for row in behavior_csv_rows for key in row))
    _write_csv(behavior_csv_path, behavior_csv_rows, behavior_fields)

    result = {
        "schema": "natural-chain-aligned-single-token-v1",
        "status": "computed_from_verified_formal_cache",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source),
        "primary_analysis_json": str(analysis_path),
        "primary_analysis_json_sha256": analysis_bytes_sha,
        "aligned_script_sha256": sha256_file(Path(__file__).resolve()),
        "primary_analysis_status": analysis.get("status"),
        "source_validation": verified["validation_summary"],
        "protocol_hash": verified["protocol_hash"],
        "bootstrap": {
            "unit": "dataset question; models paired on the same resampled question IDs",
            "replicates": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
            "interval": "percentile 95% CI from paired question bootstrap",
            "ratio": "mean(Delta)/mean(A); never an average of per-example ratios",
            "zero_denominator": "mean(A)==0 is undefined; bootstrap zero denominators are counted and omitted only from ratio draws",
        },
        "temperature_grid": list(TEMPERATURES),
        "aligned_readout": {
            "position": "first differing token ID k after the shared factual/counterfactual token prefix",
            "A": "z_factual_context,factual_candidate,k[y_k] - z_factual_context,factual_candidate,k[y'_k]",
            "B": "z_edited_context,factual_candidate,k[y'_k] - z_edited_context,factual_candidate,k[y_k]",
            "Delta": "A+B",
            "cache_policy": "both A and B use the factual-candidate cache row; the other-candidate cache is diagnostic only",
            "candidate_targets_include_eos": True,
        },
        "cohort_definitions": {
            "all_eligible": "all accepted generations; no A/score-magnitude selection",
            "common_s_valid": "primary analysis common S-valid question IDs",
            "common_s_valid_original_correct_uncensored": "common-S IDs where both parent-free original continuations are correct and uncensored",
            "common_s_valid_direct_factual_correct_uncensored": "common-S IDs where both direct factual readouts are correct and uncensored",
        },
        "cohorts": cohort_results,
        "per_example_csv": str(per_example_path),
        "cohort_summary_csv": str(cohort_csv_path),
        "behavior_summary_csv": str(behavior_csv_path),
    }
    result_path = output / "analysis.json"
    temporary = result_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Completed formal run root")
    parser.add_argument("--analysis", type=Path, required=True, help="Matching primary analysis.json")
    parser.add_argument("--out", type=Path, required=True, help="Aligned evidence output directory")
    args = parser.parse_args()
    result = run(args.source, args.analysis, args.out)
    print(json.dumps({
        "event": "aligned_natural_chain_analysis_complete",
        "analysis": str(args.out / "analysis.json"),
        "source_analysis_sha256": result["primary_analysis_json_sha256"],
        "cohort_n": {row["cohort"]: row["n_cohort"] for row in result["cohorts"]},
        "bootstrap_replicates": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
