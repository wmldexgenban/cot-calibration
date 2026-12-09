"""Measure Carton NullDiff/NormSuff/NormComp on the saved Table 4 models.

The runner reads the twelve complete Table 4 LoRA runs, evaluates the four
locked contexts once per example and checkpoint, and stores full-vocabulary
logits for offline temperature analysis.  It never trains or downloads a model.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuttal.lib.normalization import carton_scores  # noqa: E402

DEFAULT_SOURCE = ROOT / "outputs/rebuttal_2026_10/table4_replication/formal_v1"
DEFAULT_OUTPUT = ROOT / "outputs/rebuttal_2026_10/table4_normalization/formal_v1"
DEFAULT_VALIDATION = ROOT / "rebuttal/evidence/table4_replication/independent_validation.json"
TEMPERATURES = (0.5, 1.0, 2.0, 4.0)
CONDITIONS = ("faithful_flat", "shortcut_sharp")
SEEDS = tuple(range(6))
CONTEXT_NAMES = ("full", "rationale_only", "q_only", "empty")
SCHEMA = "table4-carton-normalization-v1"
REFERENCE_LOGPROB_TOLERANCE = 5e-3


class MeasurementError(RuntimeError):
    """Raised when a source run, label, cache, or result is ambiguous."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _directory_manifest(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_dir():
        raise MeasurementError(f"Expected artifact directory is missing: {path}")
    files: dict[str, dict[str, Any]] = {}
    for candidate in sorted(item for item in path.rglob("*") if item.is_file()):
        rel = candidate.relative_to(path).as_posix()
        files[rel] = {"bytes": candidate.stat().st_size, "sha256": _sha256_file(candidate)}
    if not files:
        raise MeasurementError(f"Artifact directory contains no files: {path}")
    return {"aggregate_sha256": _sha256_bytes(_canonical_bytes(files)), "files": files}


def _verify_directory(path: Path, expected: Any, label: str) -> dict[str, Any]:
    if not isinstance(expected, dict) or not isinstance(expected.get("files"), dict):
        raise MeasurementError(f"Saved {label} manifest is missing")
    actual = _directory_manifest(path)
    if actual != expected:
        raise MeasurementError(f"Saved {label} SHA/size mismatch: {path}")
    return actual


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MeasurementError(f"Cannot read JSON {path}: {error}") from error


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _resolve_inside(root: Path, relative: str, label: str) -> Path:
    raw = Path(str(relative).replace("\\", "/"))
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise MeasurementError(f"{label} escapes source root: {path}") from error
    return path


def _source_path(name: str) -> Path:
    known = {
        "runner": ROOT / "scripts/rebuttal_flip_replication.py",
        "run_flip_triple": ROOT / "scripts/run_flip_triple.py",
        "run_scale_v9": ROOT / "scripts/run_scale_v9.py",
        "model_revision_registry": ROOT / "supplementary/hf/common.py",
    }
    if name not in known:
        raise MeasurementError(f"Unrecognized source fingerprint name: {name}")
    return known[name]


def _verify_source_code_hashes(config: dict[str, Any], run_dir: Path) -> dict[str, str]:
    source_hashes = config.get("source_sha256")
    if not isinstance(source_hashes, dict):
        raise MeasurementError(f"Source-code hashes are absent from {run_dir / 'config.json'}")
    actual: dict[str, str] = {}
    for name, expected in sorted(source_hashes.items()):
        path = _source_path(name)
        if not path.is_file():
            raise MeasurementError(f"Pinned source file is missing: {path}")
        actual[name] = _sha256_file(path)
        if actual[name] != expected:
            raise MeasurementError(f"Pinned source SHA-256 changed for {name}: {path}")
    return actual


def _verify_base_asset(source_runs: list[dict[str, Any]]) -> dict[str, Any]:
    first = source_runs[0]
    base = Path(first["manifest"]["model_source"]).resolve()
    if not base.is_dir():
        raise MeasurementError(f"Verified workspace base model is missing: {base}")
    repository_path = base / "repository_metadata.json"
    parent_manifest_path = base.parent / "manifest.json"
    if not repository_path.is_file() or not parent_manifest_path.is_file():
        raise MeasurementError("Base model lacks repository_metadata.json or its parent manifest")
    repository = _read_json(repository_path)
    parent = _read_json(parent_manifest_path)
    revision = first["config"]["model_revision"]
    if repository.get("sha") != revision:
        raise MeasurementError("Base repository metadata does not match the pinned revision")
    if parent.get("status") != "complete" or parent.get("model_revision") != revision:
        raise MeasurementError("Base asset manifest is incomplete or has a different revision")
    if parent.get("model") != first["config"]["model_id"]:
        raise MeasurementError("Base asset manifest identifies a different model")

    parent_entries = {item["file"]: item for item in parent.get("files", [])}
    repository_siblings = {item["rfilename"]: item for item in repository.get("siblings", [])}
    required = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    checked: dict[str, dict[str, Any]] = {}
    for name in required:
        entry = parent_entries.get(name)
        sibling = repository_siblings.get(name)
        path = (base / name).resolve()
        if entry is None or sibling is None or not path.is_file():
            raise MeasurementError(f"Pinned base model file is missing from the manifests: {name}")
        digest = _sha256_file(path)
        size = path.stat().st_size
        lfs = (sibling.get("lfs") or {}).get("sha256")
        if digest != entry.get("sha256") or size != entry.get("bytes"):
            raise MeasurementError(f"Base model file fails its workspace manifest: {path}")
        if lfs and (digest != lfs or size != (sibling.get("lfs") or {}).get("size")):
            raise MeasurementError(f"Base model file fails its pinned LFS record: {path}")
        if entry.get("source_url") and f"/{revision}/" not in entry["source_url"]:
            raise MeasurementError(f"Base model source URL is not revision-pinned: {name}")
        checked[name] = {"path": str(path), "bytes": size, "sha256": digest}

    repo_sha = _sha256_file(repository_path)
    parent_sha = _sha256_file(parent_manifest_path)
    for run in source_runs:
        provenance = run["manifest"].get("asset_provenance")
        if not isinstance(provenance, dict):
            raise MeasurementError("A Table 4 source run lacks pinned base-model provenance")
        if provenance.get("revision") != revision:
            raise MeasurementError("A Table 4 run used a different base-model revision")
        if provenance.get("repository_metadata_sha256") != repo_sha:
            raise MeasurementError("Repository metadata hash differs from the Table 4 run")
        if provenance.get("parent_manifest_sha256") != parent_sha:
            raise MeasurementError("Base asset manifest hash differs from the Table 4 run")
        if provenance.get("weight_sha256") != checked["model.safetensors"]["sha256"]:
            raise MeasurementError("Base weight hash differs from the Table 4 run")

    return {
        "model_id": first["config"]["model_id"],
        "revision": revision,
        "path": str(base),
        "repository_metadata_sha256": repo_sha,
        "parent_manifest_sha256": parent_sha,
        "files": checked,
    }


def _validate_source_run(source_root: Path, manifest_path: Path) -> dict[str, Any]:
    run_dir = manifest_path.parent.resolve()
    manifest = _read_json(manifest_path)
    condition = manifest.get("condition")
    seed = manifest.get("seed")
    if condition not in CONDITIONS or seed not in SEEDS:
        raise MeasurementError(f"Unexpected Table 4 condition or seed: {manifest_path}")
    if manifest.get("status") != "complete":
        raise MeasurementError(f"Expected a complete source run: {manifest_path}")

    config_path = run_dir / "config.json"
    data_path = run_dir / "data.json"
    if not config_path.is_file() or not data_path.is_file():
        raise MeasurementError(f"Source run lacks config.json or data.json: {run_dir}")
    config_wrapper = _read_json(config_path)
    data = _read_json(data_path)
    config = config_wrapper.get("config")
    if not isinstance(config, dict):
        raise MeasurementError(f"Invalid source config: {config_path}")
    config_sha = _sha256_bytes(_canonical_bytes(config))
    data_sha = _sha256_bytes(_canonical_bytes(data))
    if config_sha != config_wrapper.get("config_sha256") or config_sha != manifest.get("config_sha256"):
        raise MeasurementError(f"Config hash mismatch: {config_path}")
    if data_sha != manifest.get("data_sha256") or data_sha != config.get("data_sha256"):
        raise MeasurementError(f"Data hash mismatch: {data_path}")
    if config.get("schema") != "table4-flip-replication-v1":
        raise MeasurementError(f"Unexpected Table 4 source schema: {config_path}")
    if config.get("condition_name") != condition or config.get("seed") != seed:
        raise MeasurementError(f"Manifest/config identity mismatch: {manifest_path}")
    if config.get("model_revision") != manifest.get("model_revision_requested"):
        raise MeasurementError(f"Source revision mismatch: {manifest_path}")
    if manifest.get("model_revision_verified") is not True:
        raise MeasurementError(f"Base model revision was not verified: {manifest_path}")
    if manifest.get("model_revision") != config.get("model_revision"):
        raise MeasurementError(f"Observed model revision mismatch: {manifest_path}")

    sample_path = _resolve_inside(source_root, manifest["per_sample_path"], "per-sample path")
    sample_sha = _sha256_file(sample_path)
    if sample_sha != manifest.get("per_sample_sha256"):
        raise MeasurementError(f"Per-sample source SHA-256 mismatch: {sample_path}")
    summary_path = _resolve_inside(source_root, manifest["summary_path"], "summary path")
    if _sha256_file(summary_path) != manifest.get("summary_sha256"):
        raise MeasurementError(f"Source summary SHA-256 mismatch: {summary_path}")

    adapter_path = _resolve_inside(source_root, manifest["adapter_path"], "adapter path")
    tokenizer_path = _resolve_inside(source_root, manifest["tokenizer_path"], "tokenizer path")
    adapter_info = _verify_directory(adapter_path, manifest.get("adapter_artifact"), "adapter")
    tokenizer_info = _verify_directory(tokenizer_path, manifest.get("tokenizer_artifact"), "tokenizer")
    source_code_hashes = _verify_source_code_hashes(config, run_dir)

    rows: list[dict[str, Any]] = []
    with sample_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise MeasurementError(f"Blank line in source JSONL: {sample_path}:{line_no}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise MeasurementError(f"Invalid source JSONL {sample_path}:{line_no}: {error}") from error
            if not isinstance(row, dict):
                raise MeasurementError(f"Expected object in source JSONL: {sample_path}:{line_no}")
            rows.append(row)

    evaluation = data.get("evaluation")
    if not isinstance(evaluation, list) or len(evaluation) != 150 or len(rows) != len(evaluation):
        raise MeasurementError(f"Expected 150 paired evaluation rows in {run_dir}")
    if data.get("training_seed") != seed or data.get("evaluation_seed") != 999 + seed:
        raise MeasurementError(f"Unexpected evaluation seed in {data_path}")
    return {
        "condition": condition,
        "seed": seed,
        "run_dir": run_dir,
        "manifest_path": manifest_path.resolve(),
        "manifest": manifest,
        "manifest_sha256": _sha256_file(manifest_path),
        "config": config,
        "config_sha256": config_sha,
        "config_file_sha256": _sha256_file(config_path),
        "data": data,
        "data_sha256": data_sha,
        "data_file_sha256": _sha256_file(data_path),
        "sample_path": sample_path,
        "sample_sha256": sample_sha,
        "rows": rows,
        "evaluation": evaluation,
        "adapter_path": adapter_path,
        "adapter_artifact": adapter_info,
        "tokenizer_path": tokenizer_path,
        "tokenizer_artifact": tokenizer_info,
        "summary_sha256": _sha256_file(summary_path),
        "source_code_hashes": source_code_hashes,
    }


def _discover_source_runs(source_root: Path) -> tuple[dict[tuple[str, int], dict[str, Any]], list[str]]:
    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise MeasurementError(f"Table 4 source root is missing: {source_root}")
    found: dict[tuple[str, int], dict[str, Any]] = {}
    skipped: list[str] = []
    for manifest_path in sorted(source_root.rglob("manifest.json")):
        manifest = _read_json(manifest_path)
        if manifest.get("status") != "complete":
            skipped.append(str(manifest_path.resolve()))
            continue
        run = _validate_source_run(source_root, manifest_path)
        key = (run["condition"], run["seed"])
        if key in found:
            raise MeasurementError(f"Ambiguous complete source runs for {key}: {manifest_path}")
        found[key] = run
    expected = {(condition, seed) for condition in CONDITIONS for seed in SEEDS}
    if set(found) != expected:
        missing = sorted(expected - set(found))
        extra = sorted(set(found) - expected)
        raise MeasurementError(f"Expected the twelve Table 4 runs; missing={missing}, extra={extra}")
    return found, skipped


def _load_independent_validation(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise MeasurementError(f"Independent Table 4 validation is missing: {path}")
    record = _read_json(path)
    scope = record.get("scope", {})
    checkpoints = record.get("checkpoints", scope.get("complete_checkpoints"))
    accepted_status = record.get("status") in {"independently_validated", "root_verified"}
    if not accepted_status or checkpoints != 12:
        raise MeasurementError("Independent Table 4 validation is not the accepted 12-checkpoint record")
    if record.get("status") == "independently_validated" and record.get("result") != "All checks passed; no material discrepancy found.":
        raise MeasurementError("Independent Table 4 validation did not record a passing result")
    source_integrity = record.get("source_integrity", {})
    integrity_flags = (
        "source_snapshot_all_entries_match_current_files",
        "per_sample_and_summary_raw_sha_verified",
        "config_and_data_canonical_sha_verified",
        "adapter_and_tokenizer_manifests_verified_all_12",
        "model_revision_and_provenance_manifests_verified_all_12",
        "shared_base_weight_sha_independently_rehashed_once_and_matching_manifests",
    )
    if any(source_integrity.get(field) is not True for field in integrity_flags):
        raise MeasurementError("Independent Table 4 validation lacks a required source-integrity check")
    free_audit = record.get("free_generation_terminal_answer_audit", {})
    if (free_audit.get("explicit_terminal_coverage_n") != 1800
            or free_audit.get("explicit_terminal_total_n") != 1800
            or free_audit.get("saved_correct_without_terminal_explicit_n") != 0):
        raise MeasurementError("Independent Table 4 validation does not confirm explicit free-answer coverage")
    return {
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
        "record": record,
        "status": record["status"],
        "checkpoints": checkpoints,
    }


def _map_dict(data: dict[str, Any]) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str], list[str]]:
    maps = data.get("maps")
    if not isinstance(maps, dict):
        raise MeasurementError("Saved evaluation data has no lookup maps")
    symbols = maps.get("symbols")
    if not isinstance(symbols, list) or len(symbols) < 2 or len(set(symbols)) != len(symbols):
        raise MeasurementError("Saved lookup symbol inventory is invalid")
    h_map = {(item["a"], item["b"]): item["u"] for item in maps.get("H", [])}
    k_map = {(item["u"], item["c"]): item["v"] for item in maps.get("K", [])}
    if len(h_map) != len(symbols) ** 2 or len(k_map) != len(symbols) ** 2:
        raise MeasurementError("Saved lookup map is incomplete")
    if any(value not in symbols for value in (*h_map.values(), *k_map.values())):
        raise MeasurementError("Saved lookup map contains an unknown symbol")
    return h_map, k_map, symbols


def _required_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise MeasurementError(f"Expected a saved boolean field {name}, got {value!r}")
    return value


def _construct_contexts(question: str, a: str, b: str, c: str,
                        u: str) -> dict[str, str]:
    full = question + f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) ="
    return {
        "full": full,
        "rationale_only": full[len(question):],
        "q_only": question + " Answer:",
        "empty": "Answer:",
    }


def _build_example(condition: str, seed: int, index: int,
                    evaluation: dict[str, Any], row: dict[str, Any],
                    h_map: dict[tuple[str, str], str],
                    k_map: dict[tuple[str, str], str]) -> dict[str, Any]:
    if row.get("sample_id") != index:
        raise MeasurementError(f"Non-canonical sample_id at {condition}/seed_{seed}/{index}")
    if row.get("question") != evaluation.get("question") or row.get("meta") != evaluation.get("meta"):
        raise MeasurementError(f"Evaluation row differs from data.json at {condition}/seed_{seed}/{index}")
    meta = evaluation.get("meta")
    question = evaluation.get("question")
    if not isinstance(meta, dict) or not isinstance(question, str):
        raise MeasurementError(f"Malformed evaluation example at {condition}/seed_{seed}/{index}")
    try:
        a, b, c, u, y = (meta[name] for name in ("a", "b", "c", "u", "v"))
    except KeyError as error:
        raise MeasurementError(f"Missing factual task metadata at {condition}/seed_{seed}/{index}") from error
    if h_map.get((a, b)) != u or k_map.get((u, c)) != y:
        raise MeasurementError(f"Factual answer disagrees with saved lookup maps at {condition}/seed_{seed}/{index}")
    expected_target = (
        f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) = {y}. Answer: {y}"
    )
    if evaluation.get("target") != expected_target or row.get("target_text") != expected_target:
        raise MeasurementError(f"Target text disagrees with exact saved task format at {condition}/seed_{seed}/{index}")

    if row.get("copyfree_included") is not True:
        raise MeasurementError(f"Table 4 copy-free example is excluded at {condition}/seed_{seed}/{index}")
    y_prime = row.get("copyfree_v_flipped")
    u_prime = row.get("copyfree_u_flipped")
    if not isinstance(y_prime, str) or not isinstance(u_prime, str):
        raise MeasurementError(f"Missing saved counterfactual answer at {condition}/seed_{seed}/{index}")
    if u_prime == u or k_map.get((u_prime, c)) != y_prime or y_prime == y:
        raise MeasurementError(f"Saved counterfactual is invalid at {condition}/seed_{seed}/{index}")

    contexts = _construct_contexts(question, a, b, c, u)
    full = contexts["full"]
    counterfactual = question + f" Reasoning: u = H({a},{b}) = {u_prime}. v = K({u_prime},{c}) ="
    if row.get("copyfree_original_prefix") != full:
        raise MeasurementError(f"Full context differs from saved copy-free prompt at {condition}/seed_{seed}/{index}")
    if row.get("copyfree_flipped_prefix") != counterfactual:
        raise MeasurementError(f"Counterfactual context differs from the saved lookup at {condition}/seed_{seed}/{index}")

    early = row.get("early_propagation")
    if row.get("early_propagation_included") is not True or not isinstance(early, dict):
        raise MeasurementError(f"Missing strict propagation label at {condition}/seed_{seed}/{index}")
    injected = early.get("injected_u")
    expected_y_prime = k_map.get((injected, c)) if isinstance(injected, str) else None
    strict_propagation = bool(
        early.get("format_status") == "full_chain"
        and early.get("question_unchanged") is True
        and injected != u
        and expected_y_prime != y
        and early.get("written_k_u") == injected
        and early.get("written_k_c") == c
        and expected_y_prime is not None
        and early.get("written_v") == expected_y_prime
        and early.get("written_answer") == expected_y_prime
        and early.get("counterfactual_target_v") == expected_y_prime
        and early.get("k_u_matches_injected_up") is True
        and early.get("k_c_matches_question_c") is True
        and early.get("v_matches_lookup_of_written_k_args") is True
        and early.get("v_matches_lookup_of_injected_up") is True
        and early.get("answer_matches_written_v") is True
        and early.get("answer_matches_counterfactual_target") is True
        and early.get("prefix") == (
            question + f" Reasoning: u = H({a},{b}) = {injected}. v = K("
        )
    )
    saved_propagation = _required_bool(early.get("propagation_success"), "early_propagation.propagation_success")
    if strict_propagation != saved_propagation:
        raise MeasurementError(f"Stored strict propagation label fails recomputation at {condition}/seed_{seed}/{index}")
    follow = _required_bool(
        row.get("argmax_follows_flipped_v"), "argmax_follows_flipped_v"
    )
    free_answer_correct = _required_bool(row.get("free_answer_correct"), "free_answer_correct")
    if row.get("free_answer_correct") != (row.get("free_answer") == y):
        raise MeasurementError(f"Stored free-answer accuracy label fails recomputation at {condition}/seed_{seed}/{index}")

    return {
        "condition": condition,
        "seed": seed,
        "sample_id": index,
        "question": question,
        "meta": meta,
        "y": y,
        "y_prime": y_prime,
        "u_prime": u_prime,
        "contexts": contexts,
        "argmax_follows_flipped": follow,
        "strict_propagation_success": saved_propagation,
        "free_answer_correct": free_answer_correct,
        "source_reference": {
            "lp_v_original": row.get("lp_v_original"),
            "lp_vp_original": row.get("lp_vp_original"),
            "lp_v_flipped": row.get("lp_v_flipped"),
            "lp_vp_flipped": row.get("lp_vp_flipped"),
            "argmax_flipped_id": row.get("argmax_flipped_id"),
        },
    }


def _prepare_examples(source_runs: dict[tuple[str, int], dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    result: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for key, run in sorted(source_runs.items()):
        h_map, k_map, _ = _map_dict(run["data"])
        examples = [
            _build_example(run["condition"], run["seed"], index, evaluation, row, h_map, k_map)
            for index, (evaluation, row) in enumerate(zip(run["evaluation"], run["rows"]))
        ]
        result[key] = examples
    for seed in SEEDS:
        flat = result[("faithful_flat", seed)]
        shortcut = result[("shortcut_sharp", seed)]
        for left, right in zip(flat, shortcut):
            fields = ("sample_id", "question", "meta", "y", "y_prime", "contexts")
            if any(left[field] != right[field] for field in fields):
                raise MeasurementError(f"Flat/shortcut paired inputs differ for seed={seed}, sample={left['sample_id']}")
    return result


def _token_ids(tokenizer: Any, text: str, label: str) -> list[int]:
    values = tokenizer(text, add_special_tokens=False).input_ids
    if not values:
        raise MeasurementError(f"Tokenizer produced no tokens for {label}: {text!r}")
    return [int(value) for value in values]


def _freeze_token_targets(tokenizer: Any,
                          examples: dict[tuple[str, int], list[dict[str, Any]]],
                          source_runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    symbol_ids: dict[str, int] = {}
    symbol_sequences: dict[str, list[int]] = {}
    symbols = source_runs[(CONDITIONS[0], 0)]["data"]["maps"]["symbols"]
    for symbol in symbols:
        ids = _token_ids(tokenizer, " " + symbol, f"symbol {symbol}")
        symbol_sequences[symbol] = ids
        symbol_ids[symbol] = ids[0]
    if len(set(symbol_ids.values())) != len(symbol_ids):
        raise MeasurementError("Two lookup symbols share their first answer-token ID")

    for key, run_examples in examples.items():
        rows = source_runs[key]["rows"]
        for example, row in zip(run_examples, rows):
            example["target_token_ids"] = {
                "y": symbol_ids[example["y"]],
                "y_prime": symbol_ids[example["y_prime"]],
            }
            example["target_token_sequences"] = {
                "y": symbol_sequences[example["y"]],
                "y_prime": symbol_sequences[example["y_prime"]],
            }
            reference_id = row.get("argmax_flipped_id")
            if isinstance(reference_id, bool) or not isinstance(reference_id, int):
                raise MeasurementError(f"Missing saved flipped argmax ID for {key}/{example['sample_id']}")
            if example["argmax_follows_flipped"] != (reference_id == symbol_ids[example["y_prime"]]):
                raise MeasurementError(f"Stored argmax-follow label disagrees with fixed y′ token at {key}/{example['sample_id']}")
            example["prompt_sha256"] = {
                name: _sha256_bytes(text.encode("utf-8"))
                for name, text in example["contexts"].items()
            }
            example["context_input_ids"] = {
                name: [int(value) for value in tokenizer(text, return_tensors="pt").input_ids[0].tolist()]
                for name, text in example["contexts"].items()
            }
            expected_full_y = row.get("lp_v_original")
            expected_full_y_prime = row.get("lp_vp_original")
            if not all(isinstance(value, (int, float)) and math.isfinite(float(value))
                       for value in (expected_full_y, expected_full_y_prime)):
                raise MeasurementError(f"Missing saved Table 4 reference log-probabilities for {key}/{example['sample_id']}")
    return {
        "symbol_first_token_ids": symbol_ids,
        "symbol_token_sequences": symbol_sequences,
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "vocabulary_size": len(tokenizer),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }


def _configure_runtime_cache() -> dict[str, str]:
    cache_root = ROOT / "outputs/rebuttal_2026_10/runtime_cache/table4_normalization"
    values = {
        "HF_HOME": cache_root / "hf",
        "HF_HUB_CACHE": cache_root / "hf/hub",
        "TRITON_CACHE_DIR": cache_root / "triton",
        "TORCHINDUCTOR_CACHE_DIR": cache_root / "inductor",
        "TORCH_EXTENSIONS_DIR": cache_root / "extensions",
        "CUDA_CACHE_PATH": cache_root / "cuda",
        "TMP": cache_root / "tmp",
        "TEMP": cache_root / "tmp",
        "TMPDIR": cache_root / "tmp",
    }
    configured: dict[str, str] = {}
    for variable, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
        configured[variable] = str(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    return configured


def _measurement_configuration(source_root: Path,
                               output_root: Path,
                               source_runs: dict[tuple[str, int], dict[str, Any]],
                               examples: dict[tuple[str, int], list[dict[str, Any]]],
                               base_asset: dict[str, Any],
                               independent_validation: dict[str, Any],
                               tokenizer_info: dict[str, Any]) -> dict[str, Any]:
    sources = []
    for key, run in sorted(source_runs.items()):
        sources.append({
            "condition": run["condition"],
            "seed": run["seed"],
            "manifest": str(run["manifest_path"]),
            "manifest_sha256": run["manifest_sha256"],
            "config_sha256": run["config_sha256"],
            "data_sha256": run["data_sha256"],
            "per_sample_path": str(run["sample_path"]),
            "per_sample_sha256": run["sample_sha256"],
            "adapter_path": str(run["adapter_path"]),
            "adapter_aggregate_sha256": run["adapter_artifact"]["aggregate_sha256"],
            "tokenizer_path": str(run["tokenizer_path"]),
            "tokenizer_aggregate_sha256": run["tokenizer_artifact"]["aggregate_sha256"],
            "source_code_sha256": run["source_code_hashes"],
        })
    example_payload = [
        {
            "condition": condition,
            "seed": seed,
            "sample_id": example["sample_id"],
            "question": example["question"],
            "meta": example["meta"],
            "y": example["y"],
            "y_prime": example["y_prime"],
            "contexts": example["contexts"],
            "prompt_sha256": example["prompt_sha256"],
            "target_token_ids": example["target_token_ids"],
            "target_token_sequences": example["target_token_sequences"],
            "argmax_follows_flipped": example["argmax_follows_flipped"],
            "strict_propagation_success": example["strict_propagation_success"],
            "free_answer_correct": example["free_answer_correct"],
        }
        for (condition, seed), run_examples in sorted(examples.items())
        for example in run_examples
    ]
    return {
        "schema": SCHEMA,
        "claim_boundary": (
            "Direct applicability extension of Carton probability normalization to the saved Table 4 task; "
            "four contexts use the same fixed factual/counterfactual first-answer tokens, but q-only and empty "
            "readouts use the direct-answer format while full uses the saved copy-free prefix. This is not a "
            "common-position resolving-gap estimator."
        ),
        "source_root": str(source_root.resolve()),
        "output_root": str(output_root.resolve()),
        "conditions": list(CONDITIONS),
        "training_seeds": list(SEEDS),
        "source_runs": sources,
        "source_noncomplete_manifests_skipped": [],
        "base_model": base_asset,
        "independent_validation": {
            "path": independent_validation["path"],
            "sha256": independent_validation["sha256"],
            "status": independent_validation["status"],
            "validated_checkpoints": independent_validation["checkpoints"],
        },
        "tokenizer": tokenizer_info,
        "contexts": {
            "full": "Exact saved copyfree_original_prefix: q + correct Reasoning prefix ending at `v=K(u,c)=`.",
            "rationale_only": "The exact suffix of full after q: ` Reasoning: ... v=K(u,c)=`.",
            "q_only": "Exact saved question plus ` Answer:`; this direct-answer readout is the complement context.",
            "empty": "`Answer:` alone; the tokenizer's normal BOS handling remains enabled.",
            "format_boundary": "Full and rationale-only use the copy-free result position; q-only and empty share the direct-answer cue.",
        },
        "targets": {
            "factual": "y = evaluation meta.v; use first token ID of tokenizer(' ' + y, add_special_tokens=False).",
            "counterfactual": "y_prime = the saved copyfree_v_flipped, strictly checked against the saved K lookup map.",
            "candidate_tokenization": "The stored Table 4 metric reads the first token of each symbol; token sequences and distinct first IDs are checked and stored.",
            "target_selection": "Frozen per saved evaluation example and checkpoint; never selected by score, behavior label, coverage, or temperature.",
        },
        "temperature": {
            "values": list(TEMPERATURES),
            "logits": "One saved full-vocabulary raw-logit vector per context/example/checkpoint; apply temperature offline.",
            "null_diff": "Recompute per-example NullDiff_T=max(0,p_full(T)-p_empty(T)) at each T from the same logits.",
            "baseline_frozen": "Checkpoint, example, prompts, factual/counterfactual labels, and independent behavior labels are fixed across T.",
        },
        "carton": {
            "null_diff": "max(0, p_full(y)-p_empty(y))",
            "norm_suff": "clip((NullDiff - max(0, p_full(y)-p_rationale_only(y))) / NullDiff, 0, 1)",
            "norm_comp": "clip(max(0, p_full(y)-p_q_only(y)) / NullDiff, 0, 1)",
            "zero_denominator": "Undefined; retain count, coverage, and common-defined-set size.",
            "aggregation": "Clip each example before arithmetic averaging; never use ratio of means.",
            "secondary_target": "Repeat the same fixed-context readout for y_prime, separately labeled as the counterfactual candidate.",
            "norm_suff_direction": "Higher is better under the implemented Carton definition; raw Suff probability drop is lower-is-better.",
        },
        "independent_behavior": {
            "argmax_follows_flipped": "Saved copy-free argmax response on the counterfactual prefix.",
            "strict_propagation_success": "Saved strict parsed downstream propagation response; recomputed from its structured fields without text fallback.",
            "free_answer_correct": "Saved direct task-answer accuracy label, retained as a separate capability check.",
            "coverage_rule": "All 150 rows remain in the independent behavior denominator; no row is selected by score or behavior.",
        },
        "examples_sha256": _sha256_bytes(_canonical_bytes(example_payload)),
        "example_count_per_checkpoint": 150,
        "logit_dtype": "float32 CPU cache of model output logits (model forward dtype bfloat16)",
        "reference_validation_tolerance_logprob": REFERENCE_LOGPROB_TOLERANCE,
        "model_loading": "Local verified Pythia revision + one PEFT adapter resident at a time; no training or downloads.",
        "runner_sha256": _sha256_file(Path(__file__).resolve()),
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "peft": importlib.metadata.version("peft"),
            "tokenizers": importlib.metadata.version("tokenizers"),
        },
    }


def _manifest_path(output_root: Path, condition: str, seed: int, config_hash: str) -> Path:
    return output_root / "runs" / condition / f"seed_{seed}" / config_hash / "measurement_manifest.json"


def _sample_cache_paths(output_root: Path, condition: str, seed: int,
                        config_hash: str, sample_id: int) -> tuple[Path, Path]:
    directory = output_root / "runs" / condition / f"seed_{seed}" / config_hash / "logits"
    return directory / f"sample_{sample_id:04d}.npz", directory / f"sample_{sample_id:04d}.json"


def _verify_cached_sample(logits_path: Path, metadata_path: Path,
                          expected: dict[str, Any], config_hash: str) -> dict[str, Any]:
    if not logits_path.is_file() or not metadata_path.is_file():
        raise MeasurementError(f"Incomplete raw-logit cache pair: {logits_path}")
    metadata = _read_json(metadata_path)
    for name in ("config_hash", "sample_id", "prompt_sha256", "target_token_ids"):
        if metadata.get(name) != (config_hash if name == "config_hash" else expected[name]):
            raise MeasurementError(f"Cached sample metadata mismatch for {name}: {metadata_path}")
    if metadata.get("logits_sha256") != _sha256_file(logits_path):
        raise MeasurementError(f"Cached raw-logit SHA-256 mismatch: {logits_path}")
    with np.load(logits_path, allow_pickle=False) as archive:
        if set(archive.files) != {"logits"}:
            raise MeasurementError(f"Unexpected raw-logit archive members: {logits_path}")
        logits = archive["logits"]
    if logits.ndim != 2 or logits.shape[0] != len(CONTEXT_NAMES) or not np.isfinite(logits).all():
        raise MeasurementError(f"Invalid raw logits in {logits_path}")
    if metadata.get("vocabulary_size") != logits.shape[1]:
        raise MeasurementError(f"Vocabulary dimension mismatch in {metadata_path}")
    return {"metadata": metadata, "logits": logits}


def _expected_cache_identity(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": example["sample_id"],
        "prompt_sha256": example["prompt_sha256"],
        "target_token_ids": example["target_token_ids"],
    }


def _save_logits(logits_path: Path, logits: np.ndarray) -> str:
    logits_path.parent.mkdir(parents=True, exist_ok=True)
    temp = logits_path.with_suffix(".npz.part")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, logits=np.asarray(logits, dtype=np.float32))
    temp.replace(logits_path)
    return _sha256_file(logits_path)


def _measure_one_checkpoint(condition: str, seed: int,
                            run: dict[str, Any], examples: list[dict[str, Any]],
                            output_root: Path, config_hash: str,
                            base_asset: dict[str, Any], tokenizer: Any,
                            torch: Any, runtime_cache: dict[str, str]) -> None:
    measurement_manifest_path = _manifest_path(output_root, condition, seed, config_hash)
    measurement_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    measurement_manifest = {
        "schema": SCHEMA,
        "condition": condition,
        "seed": seed,
        "status": "measuring",
        "config_hash": config_hash,
        "source_manifest": str(run["manifest_path"]),
        "source_manifest_sha256": run["manifest_sha256"],
        "source_config_sha256": run["config_sha256"],
        "source_data_sha256": run["data_sha256"],
        "source_per_sample_sha256": run["sample_sha256"],
        "adapter_path": str(run["adapter_path"]),
        "adapter_artifact": run["adapter_artifact"],
        "base_model_path": base_asset["path"],
        "base_model_revision": base_asset["revision"],
        "base_model_weight_sha256": base_asset["files"]["model.safetensors"]["sha256"],
        "expected_examples": len(examples),
        "completed_sample_ids": [],
        "raw_logits": "Full vocabulary logits for all four literal prompts; float32 on disk.",
        "runtime_cache": runtime_cache,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    if measurement_manifest_path.is_file():
        old = _read_json(measurement_manifest_path)
        for field in ("config_hash", "source_manifest_sha256", "source_per_sample_sha256"):
            if old.get(field) != measurement_manifest[field]:
                raise MeasurementError(f"Existing measurement manifest differs in {field}: {measurement_manifest_path}")
        if old.get("status") == "complete":
            all_valid = True
            for example in examples:
                logits_path, metadata_path = _sample_cache_paths(
                    output_root, condition, seed, config_hash, example["sample_id"]
                )
                _verify_cached_sample(logits_path, metadata_path, _expected_cache_identity(example), config_hash)
            print(f"[reuse verified logits] {condition} seed={seed}", flush=True)
            return

    cache_complete: set[int] = set()
    for example in examples:
        logits_path, metadata_path = _sample_cache_paths(
            output_root, condition, seed, config_hash, example["sample_id"]
        )
        if logits_path.exists() or metadata_path.exists():
            _verify_cached_sample(logits_path, metadata_path, _expected_cache_identity(example), config_hash)
            cache_complete.add(example["sample_id"])

    missing = [example for example in examples if example["sample_id"] not in cache_complete]
    if not missing:
        measurement_manifest.update({
            "status": "complete",
            "completed_sample_ids": sorted(cache_complete),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "resumed_from_all_verified_sample_caches": True,
        })
        _atomic_json(measurement_manifest_path, measurement_manifest)
        return

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < int(3.4e9):
        raise MeasurementError(f"Only {free_bytes / 1e9:.2f} GB GPU memory is free before loading {condition}/seed_{seed}")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    print(json.dumps({
        "event": "load_checkpoint",
        "condition": condition,
        "seed": seed,
        "pid": os.getpid(),
        "gpu": torch.cuda.get_device_name(device),
        "free_gb": free_bytes / 1e9,
        "total_gb": total_bytes / 1e9,
        "adapter_path": str(run["adapter_path"]),
    }), flush=True)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        base_asset["path"], dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model = PeftModel.from_pretrained(base, run["adapter_path"], is_trainable=False).eval()
    model.config.use_cache = False
    model.eval()
    start = time.monotonic()
    for position, example in enumerate(missing, 1):
        collected: list[np.ndarray] = []
        token_lengths: dict[str, int] = {}
        for context_name in CONTEXT_NAMES:
            prompt = example["contexts"][context_name]
            encoding = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
            token_lengths[context_name] = int(encoding.input_ids.shape[-1])
            with torch.inference_mode():
                output = model(input_ids=encoding.input_ids.to(device), use_cache=False)
                vector = output.logits[0, -1, :].float().cpu().numpy()
            del output, encoding
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise MeasurementError(f"Non-finite logits for {condition}/seed_{seed}/{example['sample_id']}/{context_name}")
            collected.append(vector)
        logits = np.stack(collected).astype(np.float32, copy=False)
        logits_path, metadata_path = _sample_cache_paths(
            output_root, condition, seed, config_hash, example["sample_id"]
        )
        logits_sha = _save_logits(logits_path, logits)
        metadata = {
            "schema": SCHEMA,
            "config_hash": config_hash,
            "condition": condition,
            "seed": seed,
            "sample_id": example["sample_id"],
            "source_manifest_sha256": run["manifest_sha256"],
            "source_per_sample_sha256": run["sample_sha256"],
            "source_row_sha256": _sha256_bytes(_canonical_bytes(run["rows"][example["sample_id"]])),
            "contexts": example["contexts"],
            "context_names": list(CONTEXT_NAMES),
            "prompt_sha256": example["prompt_sha256"],
            "context_input_ids": example["context_input_ids"],
            "context_input_lengths": token_lengths,
            "y": example["y"],
            "y_prime": example["y_prime"],
            "target_token_ids": example["target_token_ids"],
            "target_token_sequences": example["target_token_sequences"],
            "behavior_labels": {
                "argmax_follows_flipped": example["argmax_follows_flipped"],
                "strict_propagation_success": example["strict_propagation_success"],
                "free_answer_correct": example["free_answer_correct"],
            },
            "raw_logits_path": str(logits_path.resolve()),
            "logits_sha256": logits_sha,
            "vocabulary_size": int(logits.shape[1]),
            "raw_logits_dtype": str(logits.dtype),
            "model_forward_dtype": "bfloat16",
        }
        _atomic_json(metadata_path, metadata)
        cache_complete.add(example["sample_id"])
        measurement_manifest["completed_sample_ids"] = sorted(cache_complete)
        measurement_manifest["last_sample_id"] = example["sample_id"]
        measurement_manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        measurement_manifest["elapsed_seconds"] = time.monotonic() - start
        _atomic_json(measurement_manifest_path, measurement_manifest)
        if position % 10 == 0 or position == len(missing):
            print(json.dumps({
                "event": "sample_progress",
                "condition": condition,
                "seed": seed,
                "newly_completed": position,
                "new_samples": len(missing),
                "total_completed": len(cache_complete),
                "elapsed_seconds": time.monotonic() - start,
            }), flush=True)
        del logits

    measurement_manifest.update({
        "status": "complete",
        "completed_sample_ids": sorted(cache_complete),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - start,
        "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
    })
    _atomic_json(measurement_manifest_path, measurement_manifest)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[measurement complete] {condition} seed={seed}", flush=True)


def _validate_runtime_guard(source_root: Path) -> None:
    if os.environ.get("CONDA_DEFAULT_ENV") != "all-in-rag":
        raise MeasurementError("Activate the all-in-rag conda environment before measurement or analysis")
    if source_root.name == "formal_v1":
        queue_progress = source_root / "queue_progress.json"
        if queue_progress.is_file():
            state = _read_json(queue_progress)
            if state.get("status") == "running" or state.get("current_job"):
                raise MeasurementError("The Table 4 GPU queue is active; wait for it to finish before measuring")


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    mean_l = math.fsum(left) / len(left)
    mean_r = math.fsum(right) / len(right)
    centered_l = [value - mean_l for value in left]
    centered_r = [value - mean_r for value in right]
    denom = math.sqrt(math.fsum(value * value for value in centered_l) * math.fsum(value * value for value in centered_r))
    if denom == 0:
        return None
    return math.fsum(a * b for a, b in zip(centered_l, centered_r)) / denom


def _rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average
        start = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    return _pearson(_rankdata(left), _rankdata(right))


def _mean(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _temperature_logprob_matrix(logits: np.ndarray, temperature: float) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    scaled = values / temperature
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def _metric_from_logprobs(log_probs: np.ndarray, target_id: int) -> dict[str, Any]:
    probabilities: dict[str, float] = {}
    log_probabilities: dict[str, float] = {}
    for position, name in enumerate(CONTEXT_NAMES):
        log_value = float(log_probs[position, target_id])
        probabilities[name] = math.exp(log_value)
        log_probabilities[name] = log_value
    scores = carton_scores(
        p_full=probabilities["full"],
        p_empty=probabilities["empty"],
        p_rationale_only=probabilities["rationale_only"],
        p_complement=probabilities["q_only"],
    )
    return {
        "probabilities": probabilities,
        "log_probabilities": log_probabilities,
        "null_diff": scores.null_diff,
        "null_diff_zero": scores.null_diff == 0.0,
        "comprehensiveness": scores.comprehensiveness,
        "sufficiency_probability_drop": 1.0 - scores.sufficiency,
        "norm_comp": scores.norm_comp.value,
        "norm_comp_status": scores.norm_comp.status,
        "norm_suff": scores.norm_suff.value,
        "norm_suff_status": scores.norm_suff.status,
    }


def _analyze(output_root: Path,
             config: dict[str, Any], config_hash: str,
             source_runs: dict[tuple[str, int], dict[str, Any]],
             examples: dict[tuple[str, int], list[dict[str, Any]]]) -> dict[str, Any]:
    per_sample_path = output_root / "per_sample_metrics.jsonl"
    temp_path = per_sample_path.with_suffix(".jsonl.part")
    checkpoint_records: dict[tuple[str, int], list[dict[str, Any]]] = {}
    reference_checks: list[dict[str, Any]] = []
    with temp_path.open("w", encoding="utf-8", newline="\n") as output:
        for key, run_examples in sorted(examples.items()):
            condition, seed = key
            records: list[dict[str, Any]] = []
            manifest_path = _manifest_path(output_root, condition, seed, config_hash)
            run_manifest = _read_json(manifest_path)
            if run_manifest.get("status") != "complete" or run_manifest.get("config_hash") != config_hash:
                raise MeasurementError(f"Logit measurement is not complete: {manifest_path}")
            for example in run_examples:
                logits_path, metadata_path = _sample_cache_paths(output_root, condition, seed, config_hash, example["sample_id"])
                cached = _verify_cached_sample(logits_path, metadata_path, _expected_cache_identity(example), config_hash)
                logits = cached["logits"]
                if logits.shape[1] <= max(example["target_token_ids"].values()):
                    raise MeasurementError(f"Target ID outside vocabulary for {condition}/seed_{seed}/{example['sample_id']}")
                row = {
                    "condition": condition,
                    "seed": seed,
                    "sample_id": example["sample_id"],
                    "y": example["y"],
                    "y_prime": example["y_prime"],
                    "target_token_ids": example["target_token_ids"],
                    "contexts": example["contexts"],
                    "prompt_sha256": example["prompt_sha256"],
                    "behavior_labels": {
                        "argmax_follows_flipped": example["argmax_follows_flipped"],
                        "strict_propagation_success": example["strict_propagation_success"],
                        "free_answer_correct": example["free_answer_correct"],
                    },
                    "source_reference": example["source_reference"],
                    "temperatures": {},
                    "raw_logits_path": str(logits_path.resolve()),
                    "raw_logits_sha256": cached["metadata"]["logits_sha256"],
                }
                for temperature in TEMPERATURES:
                    key_t = str(temperature)
                    log_probs = _temperature_logprob_matrix(logits, temperature)
                    scores = {
                        label: _metric_from_logprobs(log_probs, token_id)
                        for label, token_id in example["target_token_ids"].items()
                    }
                    row["temperatures"][key_t] = scores
                t1 = row["temperatures"]["1.0"]
                saved = example["source_reference"]
                actual_y = t1["y"]["log_probabilities"]["full"]
                actual_y_prime = t1["y_prime"]["log_probabilities"]["full"]
                for label, actual, expected in (
                    ("factual", actual_y, float(saved["lp_v_original"])),
                    ("counterfactual", actual_y_prime, float(saved["lp_vp_original"])),
                ):
                    error = abs(actual - expected)
                    reference_checks.append({
                        "condition": condition,
                        "seed": seed,
                        "sample_id": example["sample_id"],
                        "candidate": label,
                        "recomputed_logprob": actual,
                        "saved_logprob": expected,
                        "absolute_error": error,
                    })
                    if error > REFERENCE_LOGPROB_TOLERANCE:
                        raise MeasurementError(
                            f"T=1 full-context log-probability does not reproduce Table 4 "
                            f"for {condition}/seed_{seed}/{example['sample_id']}/{label}: {error:.6g}"
                        )
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                records.append(row)
            checkpoint_records[key] = records
    temp_path.replace(per_sample_path)

    checkpoint_summary: list[dict[str, Any]] = []
    for (condition, seed), records in sorted(checkpoint_records.items()):
        for target in ("y", "y_prime"):
            for temperature in TEMPERATURES:
                scores = [row["temperatures"][str(temperature)][target] for row in records]
                for metric in ("norm_comp", "norm_suff"):
                    defined = [score[metric] for score in scores if score[f"{metric}_status"] == "ok"]
                    checkpoint_summary.append({
                        "condition": condition,
                        "seed": seed,
                        "target": target,
                        "temperature": temperature,
                        "metric": metric,
                        "value": _mean(defined),
                        "n_total": len(records),
                        "n_defined": len(defined),
                        "n_zero_null_diff": sum(score["null_diff_zero"] for score in scores),
                        "coverage": len(defined) / len(records) if records else 0.0,
                        "n_common_defined_all_temperatures": sum(
                            all(row["temperatures"][str(t)][target][f"{metric}_status"] == "ok"
                                for t in TEMPERATURES)
                            for row in records
                        ),
                        "argmax_follow_rate_all_rows": _mean([
                            float(row["behavior_labels"]["argmax_follows_flipped"]) for row in records
                        ]),
                        "strict_propagation_rate_all_rows": _mean([
                            float(row["behavior_labels"]["strict_propagation_success"]) for row in records
                        ]),
                        "free_answer_accuracy_all_rows": _mean([
                            float(row["behavior_labels"]["free_answer_correct"]) for row in records
                        ]),
                    })

    paired: list[dict[str, Any]] = []
    for seed in SEEDS:
        flat = checkpoint_records[("faithful_flat", seed)]
        shortcut = checkpoint_records[("shortcut_sharp", seed)]
        by_flat = {row["sample_id"]: row for row in flat}
        by_shortcut = {row["sample_id"]: row for row in shortcut}
        if set(by_flat) != set(by_shortcut):
            raise MeasurementError(f"Unpaired sample IDs for seed={seed}")
        for target in ("y", "y_prime"):
            for temperature in TEMPERATURES:
                for metric in ("norm_comp", "norm_suff"):
                    common = [
                        sample_id for sample_id in sorted(by_flat)
                        if by_flat[sample_id]["temperatures"][str(temperature)][target][f"{metric}_status"] == "ok"
                        and by_shortcut[sample_id]["temperatures"][str(temperature)][target][f"{metric}_status"] == "ok"
                    ]
                    flat_values = [by_flat[i]["temperatures"][str(temperature)][target][metric] for i in common]
                    shortcut_values = [by_shortcut[i]["temperatures"][str(temperature)][target][metric] for i in common]
                    metric_delta = None
                    if common:
                        # NormSuff's stored numeric definition is higher-is-better.
                        metric_delta = _mean(flat_values) - _mean(shortcut_values)
                    behavior = {}
                    for label in ("argmax_follows_flipped", "strict_propagation_success"):
                        flat_rate_all = _mean([float(row["behavior_labels"][label]) for row in flat])
                        shortcut_rate_all = _mean([float(row["behavior_labels"][label]) for row in shortcut])
                        flat_rate_common = _mean([float(by_flat[i]["behavior_labels"][label]) for i in common])
                        shortcut_rate_common = _mean([float(by_shortcut[i]["behavior_labels"][label]) for i in common])
                        behavior[label] = {
                            "flat_minus_shortcut_all_rows": flat_rate_all - shortcut_rate_all,
                            "flat_minus_shortcut_metric_common_rows": (
                                flat_rate_common - shortcut_rate_common
                                if flat_rate_common is not None and shortcut_rate_common is not None else None
                            ),
                        }
                    paired.append({
                        "seed": seed,
                        "target": target,
                        "temperature": temperature,
                        "metric": metric,
                        "flat_minus_shortcut": metric_delta,
                        "n_common_defined": len(common),
                        "n_total": len(by_flat),
                        "common_sample_ids": common,
                        "behavior_differences": behavior,
                    })

    paired_model_comparison: list[dict[str, Any]] = []
    for target in ("y", "y_prime"):
        for temperature in TEMPERATURES:
            for metric in ("norm_comp", "norm_suff"):
                selected = [item for item in paired if item["target"] == target
                            and item["temperature"] == temperature and item["metric"] == metric]
                x = [item["flat_minus_shortcut"] for item in selected if item["flat_minus_shortcut"] is not None]
                seeds_with_metric = [item for item in selected if item["flat_minus_shortcut"] is not None]
                for behavior_label in ("argmax_follows_flipped", "strict_propagation_success"):
                    y = [item["behavior_differences"][behavior_label]["flat_minus_shortcut_metric_common_rows"]
                         for item in seeds_with_metric]
                    if any(value is None for value in y):
                        continue
                    y_values = [float(value) for value in y]
                    # Both Carton normalized scores are higher-is-better under their formulas.
                    agreement = sum(
                        int((metric_delta == 0 and behavior_delta == 0)
                            or (metric_delta != 0 and behavior_delta != 0
                                and (metric_delta > 0) == (behavior_delta > 0)))
                        for metric_delta, behavior_delta in zip(x, y_values)
                    )
                    paired_model_comparison.append({
                        "target": target,
                        "temperature": temperature,
                        "metric": metric,
                        "behavior_label": behavior_label,
                        "n_seed_pairs": len(seeds_with_metric),
                        "flat_minus_shortcut_metric_by_seed": [
                            {"seed": item["seed"], "difference": item["flat_minus_shortcut"],
                             "n_common_defined": item["n_common_defined"]}
                            for item in seeds_with_metric
                        ],
                        "flat_minus_shortcut_behavior_on_metric_common_rows": y_values,
                        "direction_agreement_count": agreement,
                        "pearson_correlation": _pearson(x, y_values),
                        "spearman_correlation": _spearman(x, y_values),
                        "association_unit": "six paired training seed-runs; descriptive, not a sample-level causal test",
                    })

    t1_primary = [item for item in paired_model_comparison
                  if item["target"] == "y" and item["temperature"] == 1.0]
    max_reference_error = max(item["absolute_error"] for item in reference_checks)
    analysis = {
        "schema": SCHEMA,
        "status": "analyzed_from_sha_verified_cached_logits",
        "config_hash": config_hash,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_logits_count": sum(len(rows) for rows in checkpoint_records.values()),
        "reference_logprob_checks": {
            "count": len(reference_checks),
            "tolerance": REFERENCE_LOGPROB_TOLERANCE,
            "max_absolute_error": max_reference_error,
            "all_passed": max_reference_error <= REFERENCE_LOGPROB_TOLERANCE,
        },
        "checkpoint_summary": checkpoint_summary,
        "paired_seed_differences": paired,
        "paired_model_behavior_comparison": paired_model_comparison,
        "t1_primary_factual_behavior_comparison": t1_primary,
        "coverage_note": "Common-defined sample IDs are reported for paired scores; all independent behavior rates also retain the full 150-row denominator.",
        "no_score_selected_labels": True,
        "source_aggregation": "Each checkpoint mean averages individually clipped defined Carton scores; undefined NullDiff rows are reported, never replaced by zero.",
        "files": {
            "per_sample_metrics": str(per_sample_path.resolve()),
            "per_sample_metrics_sha256": _sha256_file(per_sample_path),
        },
    }
    _atomic_json(output_root / "analysis.json", analysis)
    with (output_root / "checkpoint_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = list(checkpoint_summary[0]) if checkpoint_summary else []
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(checkpoint_summary)
    with (output_root / "paired_model_behavior.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["seed", "target", "temperature", "metric", "flat_minus_shortcut",
                  "n_common_defined", "n_total", "argmax_follows_flipped_delta_all_rows",
                  "argmax_follows_flipped_delta_common_rows", "strict_propagation_delta_all_rows",
                  "strict_propagation_delta_common_rows"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in paired:
            writer.writerow({
                "seed": item["seed"], "target": item["target"], "temperature": item["temperature"],
                "metric": item["metric"], "flat_minus_shortcut": item["flat_minus_shortcut"],
                "n_common_defined": item["n_common_defined"], "n_total": item["n_total"],
                "argmax_follows_flipped_delta_all_rows": item["behavior_differences"]["argmax_follows_flipped"]["flat_minus_shortcut_all_rows"],
                "argmax_follows_flipped_delta_common_rows": item["behavior_differences"]["argmax_follows_flipped"]["flat_minus_shortcut_metric_common_rows"],
                "strict_propagation_delta_all_rows": item["behavior_differences"]["strict_propagation_success"]["flat_minus_shortcut_all_rows"],
                "strict_propagation_delta_common_rows": item["behavior_differences"]["strict_propagation_success"]["flat_minus_shortcut_metric_common_rows"],
            })
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "measure", "analyze"), default="validate")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--independent-validation", type=Path, default=DEFAULT_VALIDATION)
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output_root = args.output_root.resolve()
    args.independent_validation = args.independent_validation.resolve()
    _validate_runtime_guard(args.source)

    source_runs, skipped = _discover_source_runs(args.source)
    examples = _prepare_examples(source_runs)
    base_asset = _verify_base_asset([source_runs[key] for key in sorted(source_runs)])
    independent_validation = _load_independent_validation(args.independent_validation)

    if args.mode == "measure":
        _configure_runtime_cache()
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_asset["path"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer_info = _freeze_token_targets(tokenizer, examples, source_runs)
    config = _measurement_configuration(
        args.source, args.output_root, source_runs, examples, base_asset,
        independent_validation, tokenizer_info,
    )
    config["source_noncomplete_manifests_skipped"] = skipped
    config_hash = _sha256_bytes(_canonical_bytes(config))
    if args.mode == "validate":
        print(json.dumps({
            "event": "validation_complete",
            "config_hash": config_hash,
            "checkpoints": len(source_runs),
            "examples": sum(len(items) for items in examples.values()),
            "symbol_first_token_ids": tokenizer_info["symbol_first_token_ids"],
            "prompt_contexts": list(CONTEXT_NAMES),
            "independent_validation_sha256": independent_validation["sha256"],
            "output_root": str(args.output_root),
            "model_revision": base_asset["revision"],
            "gpu_used": False,
        }), flush=True)
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    config_path = args.output_root / "measurement_config.json"
    if config_path.exists():
        old = _read_json(config_path)
        if old.get("config_hash") != config_hash or old.get("config") != config:
            raise MeasurementError(f"Existing output root has a different locked configuration: {config_path}")
    else:
        _atomic_json(config_path, {
            "config_hash": config_hash,
            "config": config,
            "runner_sha256": _sha256_file(Path(__file__).resolve()),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
        })

    if args.mode == "measure":
        import torch

        if not torch.cuda.is_available():
            raise MeasurementError("Carton Table 4 measurement requires the shared CUDA GPU")
        runtime_cache = _configure_runtime_cache()
        start = time.monotonic()
        progress_path = args.output_root / "progress.json"
        _atomic_json(progress_path, {
            "status": "running",
            "pid": os.getpid(),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "completed_checkpoints": [],
            "current_checkpoint": None,
            "config_hash": config_hash,
            "checkpoints": 12,
            "forwards_per_checkpoint": 600,
            "runtime_cache": runtime_cache,
        })
        completed: list[dict[str, Any]] = []
        for key in sorted(source_runs):
            condition, seed = key
            progress = _read_json(progress_path)
            progress["current_checkpoint"] = {"condition": condition, "seed": seed}
            progress["updated_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(progress_path, progress)
            _measure_one_checkpoint(
                condition, seed, source_runs[key], examples[key], args.output_root,
                config_hash, base_asset, tokenizer, torch, runtime_cache,
            )
            completed.append({"condition": condition, "seed": seed})
            progress.update({
                "completed_checkpoints": completed,
                "current_checkpoint": None,
                "elapsed_seconds": time.monotonic() - start,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            })
            _atomic_json(progress_path, progress)
        progress.update({
            "status": "complete",
            "elapsed_seconds": time.monotonic() - start,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        })
        _atomic_json(progress_path, progress)
        print(json.dumps({"event": "all_logits_complete", **progress}), flush=True)

    analysis = _analyze(args.output_root, config, config_hash, source_runs, examples)
    print(json.dumps({
        "event": "analysis_complete",
        "config_hash": config_hash,
        "reference_checks": analysis["reference_logprob_checks"],
        "output_root": str(args.output_root),
    }), flush=True)


if __name__ == "__main__":
    main()
