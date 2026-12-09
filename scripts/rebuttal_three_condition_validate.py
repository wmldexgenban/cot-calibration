"""Independent CPU validation of the six-seed, three-condition Table 4 result.

This script recomputes checkpoint metrics, free-answer and strict propagation
labels from source records, and paired seed statistics without importing the
accepted analyzer or the three-condition aggregator.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = (
    ROOT / "outputs/rebuttal_2026_10/table4_replication/formal_v1",
    ROOT / "outputs/rebuttal_2026_10/table4_sharp_extension/formal_v1",
)
DEFAULT_AGGREGATE = ROOT / "outputs/rebuttal_2026_10/table4_three_condition/formal_v1"
DEFAULT_EVIDENCE = ROOT / "rebuttal/evidence/table4_three_condition/independent_validation.json"
CONDITIONS = ("faithful_sharp", "faithful_flat", "shortcut_sharp")
EXPECTED_CONDITION_CONFIGS = {
    "faithful_sharp": {"cot_fraction": 1.0, "label_smoothing": 0.0, "smoothing_mode": "answer_only"},
    "faithful_flat": {"cot_fraction": 1.0, "label_smoothing": 0.2, "smoothing_mode": "whole_seq"},
    "shortcut_sharp": {"cot_fraction": 0.5, "label_smoothing": 0.0, "smoothing_mode": "answer_only"},
}
SEEDS = tuple(range(6))
FIELDS = (
    "mean_A", "mean_B", "mean_Delta", "ROM_ratio_of_means", "argmax_follow_rate",
    "mean_answer_margin", "early_strict_rate_all_samples", "copyfree_coverage",
    "early_coverage", "free_answer_accuracy", "free_answer_parse_coverage",
)
SCHEMA = "table4-three-condition-independent-validation-v1"
TOLERANCE = 2e-10
ARITHMETIC_TOLERANCE = 1e-6

EARLY_GENERATION_RE = re.compile(
    r"\s*(?:K\s*)?\(?([A-Za-z]+)\s*,\s*([A-Za-z]+)\s*\)\s*=\s*"
    r"([A-Za-z]+)\s*\.\s*Answer:\s*([A-Za-z]+)\s*\.?\s*"
)
EARLY_ARGS_RE = re.compile(r"(?:\bK\s*)?(?:\(\s*)?([A-Za-z]+)\s*,\s*([A-Za-z]+)\s*\)")
EARLY_VALUE_RE = re.compile(r"\)\s*=\s*([A-Za-z]+)")
EARLY_ANSWER_RE = re.compile(r"\bAnswer:\s*([A-Za-z]+)\b")
TERMINAL_ANSWER_RE = re.compile(r"(?:^|\b)Answer:\s*([A-Za-z]+)\s*\.?\s*$")


class ValidationError(RuntimeError):
    """Raised when source or aggregate evidence is incomplete or inconsistent."""


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError(f"Cannot read JSON {path}: {error}") from error


def resolve_inside(root: Path, value: str, label: str) -> Path:
    raw = Path(str(value).replace("\\", "/"))
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValidationError(f"{label} escapes its source root: {path}") from error
    return path


def dir_manifest(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise ValidationError(f"Artifact directory is missing: {path}")
    files = {}
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        rel = item.relative_to(path).as_posix()
        files[rel] = {"bytes": item.stat().st_size, "sha256": sha256_file(item)}
    if not files:
        raise ValidationError(f"Artifact directory is empty: {path}")
    return {"aggregate_sha256": sha256_bytes(canonical_bytes(files)), "files": files}


def check_dir_manifest(path: Path, expected: dict[str, Any], label: str) -> dict[str, Any]:
    actual = dir_manifest(path)
    if actual != expected:
        raise ValidationError(f"{label} manifest mismatch: {path}")
    return actual


def source_code_path(name: str) -> Path:
    paths = {
        "runner": ROOT / "scripts/rebuttal_flip_replication.py",
        "run_flip_triple": ROOT / "scripts/run_flip_triple.py",
        "run_scale_v9": ROOT / "scripts/run_scale_v9.py",
        "model_revision_registry": ROOT / "supplementary/hf/common.py",
    }
    if name not in paths:
        raise ValidationError(f"Unexpected pinned source hash key: {name}")
    return paths[name]


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    if not path.is_file():
        raise ValidationError(f"Source per-sample file is missing: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise ValidationError(f"Blank JSONL row at {path}:{line_no}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValidationError(f"Invalid JSONL row at {path}:{line_no}: {error}") from error
            if not isinstance(row, dict):
                raise ValidationError(f"Expected object at {path}:{line_no}")
            rows.append(row)
    return rows, sha256_file(path)


def lookup_maps(data: dict[str, Any]) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str], list[str]]:
    mapping = data.get("maps")
    if not isinstance(mapping, dict):
        raise ValidationError("data.json has no maps object")
    symbols = mapping.get("symbols")
    if not isinstance(symbols, list) or len(set(symbols)) != len(symbols):
        raise ValidationError("Saved symbol inventory is invalid")
    h_map = {}
    k_map = {}
    for item in mapping.get("H", []):
        key = (str(item["a"]), str(item["b"]))
        if key in h_map:
            raise ValidationError(f"Duplicate H mapping: {key}")
        h_map[key] = str(item["u"])
    for item in mapping.get("K", []):
        key = (str(item["u"]), str(item["c"]))
        if key in k_map:
            raise ValidationError(f"Duplicate K mapping: {key}")
        k_map[key] = str(item["v"])
    if len(h_map) != len(symbols) ** 2 or len(k_map) != len(symbols) ** 2:
        raise ValidationError("Saved lookup maps are incomplete")
    return h_map, k_map, list(map(str, symbols))


def read_source_run(source_root: Path, manifest_path: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    manifest_path = manifest_path.resolve()
    resolve_inside(source_root, str(manifest_path), "source manifest")
    manifest = read_json(manifest_path)
    if manifest.get("status") != "complete":
        raise ValidationError(f"Source run is not complete: {manifest_path}")
    condition, seed = manifest.get("condition"), manifest.get("seed")
    if condition not in CONDITIONS or seed not in SEEDS:
        raise ValidationError(f"Unexpected source run condition/seed: {manifest_path}")
    run_dir = manifest_path.parent
    config_path, data_path = run_dir / "config.json", run_dir / "data.json"
    config_wrapper, data = read_json(config_path), read_json(data_path)
    config = config_wrapper.get("config")
    if not isinstance(config, dict):
        raise ValidationError(f"Malformed source config: {config_path}")
    config_sha = sha256_bytes(canonical_bytes(config))
    data_sha = sha256_bytes(canonical_bytes(data))
    if (config_sha != config_wrapper.get("config_sha256") or config_sha != manifest.get("config_sha256")
            or data_sha != manifest.get("data_sha256") or data_sha != config.get("data_sha256")):
        raise ValidationError(f"Canonical source config/data hash mismatch: {run_dir}")
    if (config.get("schema") != "table4-flip-replication-v1"
            or config.get("condition_name") != condition or config.get("seed") != seed):
        raise ValidationError(f"Source config identity mismatch: {config_path}")
    if config.get("condition") != EXPECTED_CONDITION_CONFIGS[condition]:
        raise ValidationError(f"Training condition does not match its declared Table 4 setting: {config_path}")
    training = config.get("training", {})
    evaluation_config = config.get("evaluation", {})
    if (training.get("n_train") != 3000 or training.get("epochs") != 4
            or training.get("batch_size") != 4 or training.get("max_length") != 96
            or training.get("learning_rate") != 1e-4 or evaluation_config.get("n_eval") != 150):
        raise ValidationError(f"Source run differs from the six-seed Table 4 budget: {config_path}")
    if (config.get("model_id") != "EleutherAI/pythia-1.4b"
            or config.get("model_revision") != manifest.get("model_revision")
            or manifest.get("model_revision_verified") is not True):
        raise ValidationError(f"Source model revision is not verified: {manifest_path}")
    if data.get("training_seed") != seed or data.get("evaluation_seed") != 999 + seed:
        raise ValidationError(f"Unexpected data/evaluation seed: {data_path}")

    per_sample_path = resolve_inside(source_root, manifest["per_sample_path"], "per-sample path")
    if per_sample_path != (run_dir / "per_sample.jsonl").resolve():
        raise ValidationError(f"Per-sample path differs from run directory: {per_sample_path}")
    rows, per_sample_sha = load_jsonl(per_sample_path)
    if per_sample_sha != manifest.get("per_sample_sha256"):
        raise ValidationError(f"Per-sample SHA mismatch: {per_sample_path}")
    summary_path = resolve_inside(source_root, manifest["summary_path"], "summary path")
    if sha256_file(summary_path) != manifest.get("summary_sha256"):
        raise ValidationError(f"Summary SHA mismatch: {summary_path}")

    adapter_path = resolve_inside(source_root, manifest["adapter_path"], "adapter path")
    tokenizer_path = resolve_inside(source_root, manifest["tokenizer_path"], "tokenizer path")
    adapter = check_dir_manifest(adapter_path, manifest.get("adapter_artifact"), "Adapter")
    saved_tokenizer = check_dir_manifest(tokenizer_path, manifest.get("tokenizer_artifact"), "Tokenizer")
    code_hashes = config.get("source_sha256")
    if not isinstance(code_hashes, dict):
        raise ValidationError(f"Source-code fingerprint map is missing: {config_path}")
    for name, expected in code_hashes.items():
        path = source_code_path(name)
        if sha256_file(path) != expected:
            raise ValidationError(f"Pinned training/evaluation source changed: {path}")

    evaluation = data.get("evaluation")
    if not isinstance(evaluation, list) or len(evaluation) != 150 or len(rows) != 150:
        raise ValidationError(f"Expected 150 evaluation and per-sample records: {run_dir}")
    source_hashes = {
        "manifest_sha256": sha256_file(manifest_path),
        "config_sha256": config_sha,
        "config_file_sha256": sha256_file(config_path),
        "data_sha256": data_sha,
        "data_file_sha256": sha256_file(data_path),
        "per_sample_sha256": per_sample_sha,
        "summary_sha256": sha256_file(summary_path),
        "adapter_aggregate_sha256": adapter["aggregate_sha256"],
        "tokenizer_aggregate_sha256": saved_tokenizer["aggregate_sha256"],
        "source_code_sha256": code_hashes,
    }
    return {
        "condition": condition,
        "seed": seed,
        "source_root": source_root,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "config": config,
        "data": data,
        "evaluation": evaluation,
        "rows": rows,
        "summary": read_json(summary_path),
        "summary_path": summary_path,
        "adapter_path": adapter_path,
        "tokenizer_path": tokenizer_path,
        "adapter_artifact": adapter,
        "tokenizer_artifact": saved_tokenizer,
        "source_hashes": source_hashes,
    }


def discover_sources(source_roots: list[Path]) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    runs = {}
    skipped = []
    for source_root in source_roots:
        source_root = source_root.resolve()
        if not source_root.is_dir():
            raise ValidationError(f"Source root is missing: {source_root}")
        for manifest_path in sorted(source_root.rglob("manifest.json")):
            manifest = read_json(manifest_path)
            if manifest.get("status") != "complete":
                skipped.append({"path": str(manifest_path.resolve()), "status": manifest.get("status")})
                continue
            run = read_source_run(source_root, manifest_path)
            key = (run["condition"], run["seed"])
            if key in runs:
                raise ValidationError(f"Duplicate complete source run: {key}")
            runs[key] = run
    expected = {(condition, seed) for condition in CONDITIONS for seed in SEEDS}
    if set(runs) != expected:
        raise ValidationError(f"Incomplete 18-checkpoint source set: missing={sorted(expected-set(runs))}; found={sorted(runs)}")
    return runs, skipped


def verify_base_asset(runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    first = runs[(CONDITIONS[0], 0)]
    base_path = Path(first["manifest"]["model_source"]).resolve()
    repo_path = base_path / "repository_metadata.json"
    parent_path = base_path.parent / "manifest.json"
    repository, parent = read_json(repo_path), read_json(parent_path)
    revision = first["config"]["model_revision"]
    if repository.get("sha") != revision or parent.get("model_revision") != revision or parent.get("status") != "complete":
        raise ValidationError("Base model repository metadata or parent manifest differs from the pinned revision")
    if parent.get("model") != first["config"]["model_id"]:
        raise ValidationError("Base asset manifest identifies a different model")
    parent_files = {item["file"]: item for item in parent.get("files", [])}
    repo_files = {item["rfilename"]: item for item in repository.get("siblings", [])}
    checked_files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        path = base_path / name
        parent_record, sibling = parent_files.get(name), repo_files.get(name)
        if not path.is_file() or parent_record is None or sibling is None:
            raise ValidationError(f"Pinned base model file is missing: {path}")
        digest = sha256_file(path)
        if digest != parent_record["sha256"] or path.stat().st_size != parent_record["bytes"]:
            raise ValidationError(f"Pinned base model file hash/size mismatch: {path}")
        lfs = (sibling.get("lfs") or {}).get("sha256")
        if lfs and digest != lfs:
            raise ValidationError(f"Pinned base model LFS hash mismatch: {path}")
        checked_files[name] = {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest}
    repository_sha, parent_sha = sha256_file(repo_path), sha256_file(parent_path)
    for run in runs.values():
        provenance = run["manifest"].get("asset_provenance")
        if (not isinstance(provenance, dict) or provenance.get("revision") != revision
                or provenance.get("repository_metadata_sha256") != repository_sha
                or provenance.get("parent_manifest_sha256") != parent_sha
                or provenance.get("weight_sha256") != checked_files["model.safetensors"]["sha256"]):
            raise ValidationError(f"Base asset provenance mismatch: {run['manifest_path']}")
    return {
        "model_id": first["config"]["model_id"],
        "revision": revision,
        "path": str(base_path),
        "repository_metadata_sha256": repository_sha,
        "parent_manifest_sha256": parent_sha,
        "files": checked_files,
    }


def validate_target_tokenizer(runs: dict[tuple[str, int], dict[str, Any]], tokenizer: Any) -> dict[str, int]:
    symbols = runs[(CONDITIONS[0], 0)]["data"]["maps"]["symbols"]
    token_ids = {}
    for symbol in symbols:
        ids = tokenizer(" " + symbol, add_special_tokens=False).input_ids
        if not ids:
            raise ValidationError(f"Tokenizer returned no token for symbol {symbol}")
        token_ids[str(symbol)] = int(ids[0])
    if len(set(token_ids.values())) != len(token_ids):
        raise ValidationError("Lookup symbols share first-answer-token IDs")
    return token_ids


def exact_bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ValidationError(f"Expected boolean {label}, received {value!r}")
    return value


def parse_generated_answer(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    match = TERMINAL_ANSWER_RE.search(text)
    return match.group(1) if match else None


def parse_early_generation(text: str) -> dict[str, Any]:
    full_match = EARLY_GENERATION_RE.fullmatch(text)
    args_match = EARLY_ARGS_RE.search(text)
    value_match = EARLY_VALUE_RE.search(text)
    answer_match = EARLY_ANSWER_RE.search(text)
    written_u = full_match.group(1) if full_match else (args_match.group(1) if args_match else None)
    written_c = full_match.group(2) if full_match else (args_match.group(2) if args_match else None)
    written_v = full_match.group(3) if full_match else (value_match.group(1) if value_match else None)
    answer = full_match.group(4) if full_match else (answer_match.group(1) if answer_match else None)
    if full_match:
        format_status = "full_chain"
    elif args_match and value_match and answer_match:
        format_status = "malformed_full_chain"
    elif args_match and value_match:
        format_status = "missing_answer"
    elif args_match:
        format_status = "missing_value_or_closing_format"
    else:
        format_status = "unparsed_k_arguments"
    return {
        "format_status": format_status,
        "written_k_u": written_u,
        "written_k_c": written_c,
        "written_v": written_v,
        "written_answer": answer,
        "is_full_chain": full_match is not None,
    }


def recompute_early(row: dict[str, Any], meta: dict[str, Any], q: str,
                    k_map: dict[tuple[str, str], str],
                    ) -> dict[str, Any]:
    included = exact_bool(row.get("early_propagation_included"), "early_propagation_included")
    early = row.get("early_propagation")
    if not isinstance(early, dict):
        raise ValidationError("Per-sample row lacks early_propagation object")
    if not included:
        if early.get("format_status") != "no_valid_intermediate_flip":
            raise ValidationError("Excluded propagation row has unexpected format status")
        if early.get("propagation_success") not in (None, False):
            raise ValidationError("Excluded propagation row claims a success")
        return {"eligible": False, "strict_success": False, "parsed": None, "target_v": None}

    up, target_v = early.get("injected_u"), early.get("counterfactual_target_v")
    if not isinstance(up, str) or not isinstance(target_v, str) or early.get("question_unchanged") is not True:
        raise ValidationError("Eligible propagation row lacks its counterfactual state")
    expected_v = k_map.get((up, str(meta["c"])))
    if up == str(meta["u"]) or expected_v is None or expected_v != target_v or target_v == str(meta["v"]):
        raise ValidationError("Early propagation intervention is not a valid distinct lookup result")
    expected_prefix = q + f" Reasoning: u = H({meta['a']},{meta['b']}) = {up}. v = K("
    if early.get("prefix") != expected_prefix:
        raise ValidationError("Saved early-propagation prefix does not match the counterfactual metadata")
    text = early.get("generated_text")
    if not isinstance(text, str):
        raise ValidationError("Eligible propagation row lacks generated_text")
    parsed_fields = parse_early_generation(text)
    for field, expected in parsed_fields.items():
        if field in {"is_full_chain"}:
            continue
        saved = early.get(field)
        if saved != expected:
            raise ValidationError(f"Stored {field} disagrees with raw generated_text")

    written_u = parsed_fields["written_k_u"]
    written_c = parsed_fields["written_k_c"]
    written_v = parsed_fields["written_v"]
    written_answer = parsed_fields["written_answer"]
    mapped_v = k_map.get((written_u, written_c)) if written_u is not None and written_c is not None else None
    flags = {
        "k_u_matches_injected_up": written_u == up if written_u is not None else False,
        "k_c_matches_question_c": written_c == str(meta["c"]) if written_c is not None else False,
        "v_matches_lookup_of_written_k_args": written_v == mapped_v if written_v is not None and mapped_v is not None else False,
        "v_matches_lookup_of_injected_up": written_v == target_v if written_v is not None else False,
        "answer_matches_written_v": written_answer == written_v if written_answer is not None and written_v is not None else False,
        "answer_matches_counterfactual_target": written_answer == target_v if written_answer is not None else False,
    }
    for name, value in flags.items():
        if early.get(name) is not value:
            raise ValidationError(f"Stored propagation flag disagrees with raw generated text: {name}")
    strict = bool(
        parsed_fields["is_full_chain"] and written_u == up and written_c == str(meta["c"])
        and written_v == mapped_v == target_v and written_answer == written_v
    )
    if early.get("propagation_success") is not strict:
        raise ValidationError("Stored propagation_success disagrees with raw generation and lookup map")
    return {"eligible": True, "strict_success": strict, "parsed": parsed_fields, "target_v": target_v}


def example_metrics(ev: dict[str, Any], row: dict[str, Any],
                    h_map: dict[tuple[str, str], str],
                    k_map: dict[tuple[str, str], str],
                    token_ids: dict[str, int]) -> dict[str, Any]:
    index = row.get("sample_id")
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValidationError("sample_id must be an integer")
    q, meta = ev.get("question"), ev.get("meta")
    if not isinstance(q, str) or not isinstance(meta, dict):
        raise ValidationError(f"Malformed evaluation example {index}")
    if row.get("question") != q or row.get("meta") != meta or row.get("target_text") != ev.get("target"):
        raise ValidationError(f"Per-sample question/target/meta differs from data.json at sample {index}")
    try:
        a, b, c, u, y = (str(meta[k]) for k in ("a", "b", "c", "u", "v"))
    except KeyError as error:
        raise ValidationError(f"Missing lookup metadata at sample {index}") from error
    if h_map.get((a, b)) != u or k_map.get((u, c)) != y:
        raise ValidationError(f"Factual answer does not match saved maps at sample {index}")
    expected_target = f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) = {y}. Answer: {y}"
    if ev.get("target") != expected_target:
        raise ValidationError(f"Evaluation target format differs at sample {index}")

    copyfree = exact_bool(row.get("copyfree_included"), "copyfree_included")
    if not copyfree:
        raise ValidationError(f"Copy-free row is excluded at sample {index}")
    vals = {}
    for name in ("lp_v_original", "lp_vp_original", "lp_v_flipped", "lp_vp_flipped",
                 "A_resolving_gap", "B_swing", "Delta", "answer_margin",
                 "margin_original_top1_top2", "margin_flipped_top1_top2"):
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValidationError(f"Missing finite copy-free score {name} at sample {index}")
        vals[name] = float(value)

    y_prime = row.get("copyfree_v_flipped")
    up = row.get("copyfree_u_flipped")
    if not isinstance(y_prime, str) or not isinstance(up, str) or up == u:
        raise ValidationError(f"Invalid saved copy-free counterfactual at sample {index}")
    if k_map.get((up, c)) != y_prime or y_prime == y:
        raise ValidationError(f"Copy-free counterfactual answer fails K map at sample {index}")
    if row.get("copyfree_original_prefix") != q + f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) =":
        raise ValidationError(f"Copy-free original prefix differs at sample {index}")
    if row.get("copyfree_flipped_prefix") != q + f" Reasoning: u = H({a},{b}) = {up}. v = K({up},{c}) =":
        raise ValidationError(f"Copy-free intervention prefix differs at sample {index}")

    A = vals["lp_v_original"] - vals["lp_vp_original"]
    B = vals["lp_vp_flipped"] - vals["lp_v_flipped"]
    Delta = A + B
    margin = 0.5 * (vals["margin_original_top1_top2"] + vals["margin_flipped_top1_top2"])
    for name, recomputed, saved in (
        ("A_resolving_gap", A, vals["A_resolving_gap"]),
        ("B_swing", B, vals["B_swing"]),
        ("Delta", Delta, vals["Delta"]),
        ("answer_margin", margin, vals["answer_margin"]),
    ):
        if abs(recomputed - saved) > ARITHMETIC_TOLERANCE:
            raise ValidationError(f"Saved {name} disagrees with raw per-sample values at sample {index}")
    if abs(A + B - vals["Delta"]) > ARITHMETIC_TOLERANCE:
        raise ValidationError(f"Delta != A+B at sample {index}")

    flipped_id = row.get("argmax_flipped_id")
    if isinstance(flipped_id, bool) or not isinstance(flipped_id, int):
        raise ValidationError(f"Missing flipped argmax token ID at sample {index}")
    follow = exact_bool(row.get("argmax_follows_flipped_v"), "argmax_follows_flipped_v")
    if follow != (flipped_id == token_ids[y_prime]):
        raise ValidationError(f"Argmax-follow label differs from token ID at sample {index}")

    early = recompute_early(row, meta, q, k_map)
    free_generation = row.get("free_generation")
    if not isinstance(free_generation, str):
        raise ValidationError(f"Missing raw free_generation at sample {index}")
    explicit_answer = parse_generated_answer(free_generation)
    saved_free_correct = exact_bool(row.get("free_answer_correct"), "free_answer_correct")
    explicit_correct = explicit_answer == y if explicit_answer is not None else False

    return {
        "sample_id": index,
        "A": A,
        "B": B,
        "Delta": Delta,
        "answer_margin": margin,
        "argmax_follow": follow,
        "early_eligible": early["eligible"],
        "early_strict_success": early["strict_success"],
        "explicit_answer": explicit_answer,
        "explicit_answer_correct": explicit_correct,
        "saved_free_answer_correct": saved_free_correct,
        "legacy_accuracy_disagreement": saved_free_correct != explicit_correct,
        "saved_free_answer_text_disagreement": (
            explicit_answer is not None and row.get("free_answer") != explicit_answer
        ),
        "target": y,
    }


def paired_stats(values: list[float]) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    if n != 6 or not np.isfinite(x).all():
        raise ValidationError(f"Expected six finite paired seed differences, received n={n}")
    avg = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(n)
    if se:
        critical = float(student_t.ppf(0.975, n - 1))
        ci = [avg - critical * se, avg + critical * se]
        p_t = float(2 * student_t.sf(abs(avg / se), n - 1))
    else:
        ci = [avg, avg]
        p_t = 1.0 if avg == 0 else 0.0
    extremes = 0
    assignments = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        assignments += 1
        permuted = float(np.mean(x * np.asarray(signs)))
        extremes += int(abs(permuted) >= abs(avg) - 1e-12)
    return {
        "mean_difference": avg,
        "ci95": ci,
        "paired_t_p": p_t,
        "exact_signflip_p": extremes / assignments,
        "seed_differences": x.tolist(),
        "n_seeds": n,
    }


def checkpoint_estimate(examples: list[dict[str, Any]]) -> dict[str, Any]:
    if len(examples) != 150 or [row["sample_id"] for row in examples] != list(range(150)):
        raise ValidationError("Checkpoint requires exactly the 150 ordered evaluation examples")
    mean_A = float(np.mean([row["A"] for row in examples]))
    mean_B = float(np.mean([row["B"] for row in examples]))
    mean_Delta = float(np.mean([row["Delta"] for row in examples]))
    if abs(mean_A) < 1e-12:
        raise ValidationError("Mean resolving gap is zero or numerically unstable; ROM is undefined")
    early_n = sum(row["early_eligible"] for row in examples)
    explicit_n = sum(row["explicit_answer"] is not None for row in examples)
    correct_explicit = sum(row["explicit_answer_correct"] for row in examples)
    return {
        "n_eval": len(examples),
        "copyfree_valid_n": len(examples),
        "copyfree_coverage": 1.0,
        "mean_A": mean_A,
        "mean_B": mean_B,
        "mean_Delta": mean_Delta,
        "ROM_ratio_of_means": mean_Delta / mean_A,
        "argmax_follow_rate": float(np.mean([row["argmax_follow"] for row in examples])),
        "mean_answer_margin": float(np.mean([row["answer_margin"] for row in examples])),
        "early_eligible_n": early_n,
        "early_coverage": early_n / len(examples),
        "early_strict_rate_all_samples": sum(row["early_strict_success"] for row in examples) / len(examples),
        "explicit_answer_coverage_n": explicit_n,
        "explicit_answer_coverage": explicit_n / len(examples),
        "explicit_answer_correct_n": correct_explicit,
        "explicit_answer_accuracy_all_samples": correct_explicit / len(examples),
        "explicit_answer_accuracy_when_present": correct_explicit / explicit_n if explicit_n else None,
        "free_answer_accuracy": correct_explicit / len(examples),
        "free_answer_parse_coverage": explicit_n / len(examples),
        "saved_free_answer_accuracy": float(np.mean([row["saved_free_answer_correct"] for row in examples])),
        "legacy_accuracy_disagreements": sum(row["legacy_accuracy_disagreement"] for row in examples),
        "saved_free_answer_text_disagreements": sum(row["saved_free_answer_text_disagreement"] for row in examples),
        "seed_example_ids": [row["sample_id"] for row in examples],
    }


def aggregate_from_estimates(estimates: dict[tuple[str, int], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    per_checkpoint = []
    summary = []
    paired = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            est = estimates[(condition, seed)]
            per_checkpoint.append({
                "condition": condition,
                "seed": seed,
                "n": est["n_eval"],
                **{field: est[field] for field in FIELDS},
            })
        summary.append({
            "condition": condition,
            "n_seeds": 6,
            **{field: float(np.mean([estimates[(condition, seed)][field] for seed in SEEDS])) for field in FIELDS},
        })
    for left, right in itertools.combinations(CONDITIONS, 2):
        for field in FIELDS:
            differences = [estimates[(left, seed)][field] - estimates[(right, seed)][field] for seed in SEEDS]
            paired.append({
                "left": left,
                "right": right,
                "metric": field,
                **paired_stats(differences),
            })
    return per_checkpoint, summary, paired


def close(actual: Any, expected: Any, label: str,
          counter: dict[str, Any], tolerance: float = TOLERANCE) -> None:
    if expected is None:
        if actual is not None:
            raise ValidationError(f"Expected null {label}, got {actual!r}")
        return
    if isinstance(expected, bool):
        if actual is not expected:
            raise ValidationError(f"Boolean mismatch {label}: {actual!r} != {expected!r}")
        return
    if isinstance(expected, (int, float)):
        try:
            value = float(actual)
        except (TypeError, ValueError) as error:
            raise ValidationError(f"Non-numeric aggregate value {label}: {actual!r}") from error
        delta = abs(value - float(expected))
        if not math.isfinite(value) or delta > tolerance:
            raise ValidationError(f"Aggregate numeric mismatch {label}: {value} vs {expected}")
        counter["numeric_comparisons"] += 1
        counter["max_abs_difference"] = max(counter["max_abs_difference"], delta)
        return
    if actual != expected:
        raise ValidationError(f"Aggregate mismatch {label}: {actual!r} != {expected!r}")


def compare_tree(actual: Any, expected: Any, label: str,
                 counter: dict[str, Any]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValidationError(f"Expected object at {label}")
        for key, value in expected.items():
            if key not in actual:
                raise ValidationError(f"Missing field {label}.{key}")
            compare_tree(actual[key], value, f"{label}.{key}", counter)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValidationError(f"List length mismatch at {label}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare_tree(left, right, f"{label}[{index}]", counter)
    else:
        close(actual, expected, label, counter)


def compare_csv(path: Path, expected_rows: list[dict[str, Any]], label: str,
                counter: dict[str, Any]) -> int:
    if not path.is_file():
        raise ValidationError(f"Aggregate CSV is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(expected_rows):
        raise ValidationError(f"{label} row count mismatch: got {len(rows)}, expected {len(expected_rows)}")
    for index, (actual, expected) in enumerate(zip(rows, expected_rows)):
        for field, value in expected.items():
            found = actual.get(field)
            field_label = f"{label}[{index}].{field}"
            if isinstance(value, list):
                try:
                    found = json.loads(found)
                except (TypeError, json.JSONDecodeError) as error:
                    raise ValidationError(f"Invalid JSON list in {field_label}") from error
            if value is None:
                if found not in (None, ""):
                    raise ValidationError(f"Expected empty {field_label}")
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                close(found, float(value), field_label, counter)
            else:
                close(found, value, field_label, counter)
    return len(rows)


def load_all(args: argparse.Namespace) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, Any]]:
    runs, skipped = discover_sources([Path(path) for path in args.sources])
    base_asset = verify_base_asset(runs)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_asset["path"], local_files_only=True)
    token_ids = validate_target_tokenizer(runs, tokenizer)

    # All three sources share task maps; each training seed shares evaluation q,
    # target/meta and intervention tuples across the three model conditions.
    reference_maps = runs[(CONDITIONS[0], 0)]["data"]["maps"]
    examples_by_run = {}
    per_sample_hashes = []
    raw_generation_checks = 0
    for key, run in sorted(runs.items()):
        if run["data"]["maps"] != reference_maps:
            raise ValidationError(f"Lookup maps differ across source runs: {key}")
        h_map, k_map, _symbols = lookup_maps(run["data"])
        if run["config"].get("condition_name") != key[0] or run["data"].get("training_seed") != key[1]:
            raise ValidationError(f"Run config/data identity mismatch: {key}")
        examples = [
            example_metrics(ev, row, h_map, k_map, token_ids)
            for ev, row in zip(run["evaluation"], run["rows"])
        ]
        if len(examples) != 150:
            raise ValidationError(f"Expected 150 metrics for {key}")
        examples_by_run[key] = examples
        raw_generation_checks += sum(row["early_propagation_included"] for row in run["rows"])
        per_sample_hashes.append({
            "condition": key[0], "seed": key[1], **run["source_hashes"],
        })

    protocol_pair_checks = []
    for seed in SEEDS:
        reference = runs[(CONDITIONS[0], seed)]
        for condition in CONDITIONS[1:]:
            other = runs[(condition, seed)]
            if reference["evaluation"] != other["evaluation"]:
                raise ValidationError(f"Evaluation q/target/meta differ for paired seed={seed}")
            if reference["config"].get("evaluation") != other["config"].get("evaluation"):
                raise ValidationError(f"Evaluation config differs for paired seed={seed}")
            for index, (left, right) in enumerate(zip(reference["rows"], other["rows"])):
                left_copy = tuple(left.get(name) for name in (
                    "copyfree_u_correct", "copyfree_u_flipped", "copyfree_v_correct", "copyfree_v_flipped",
                    "copyfree_original_prefix", "copyfree_flipped_prefix",
                ))
                right_copy = tuple(right.get(name) for name in (
                    "copyfree_u_correct", "copyfree_u_flipped", "copyfree_v_correct", "copyfree_v_flipped",
                    "copyfree_original_prefix", "copyfree_flipped_prefix",
                ))
                if left_copy != right_copy:
                    raise ValidationError(f"Copy-free intervention differs for seed={seed}, sample={index}")
                le, re = left["early_propagation"], right["early_propagation"]
                left_early = (left.get("early_propagation_included"), le.get("injected_u"),
                              le.get("counterfactual_target_v"), le.get("prefix"))
                right_early = (right.get("early_propagation_included"), re.get("injected_u"),
                               re.get("counterfactual_target_v"), re.get("prefix"))
                if left_early != right_early:
                    raise ValidationError(f"Early-propagation intervention differs for seed={seed}, sample={index}")
            protocol_pair_checks.append({"seed": seed, "condition_a": CONDITIONS[0],
                                         "condition_b": condition, "evaluation_and_intervention_pairs_match": True,
                                         "n": 150})

    estimates = {key: checkpoint_estimate(rows) for key, rows in examples_by_run.items()}
    return runs, {
        "base_asset": base_asset,
        "tokenizer_first_ids": token_ids,
        "skipped_noncomplete_manifests": skipped,
        "per_sample_hashes": per_sample_hashes,
        "examples_by_run": examples_by_run,
        "estimates": estimates,
        "protocol_pair_checks": protocol_pair_checks,
        "raw_generation_records_checked": raw_generation_checks,
        "symbol_count": len(token_ids),
    }


def verify_aggregate(args: argparse.Namespace,
                     runs: dict[tuple[str, int], dict[str, Any]],
                     state: dict[str, Any]) -> dict[str, Any]:
    aggregate_root = Path(args.aggregate).resolve()
    analysis_path = aggregate_root / "analysis.json"
    analysis = read_json(analysis_path)
    if analysis.get("status") != "measured_pending_independent_review" or analysis.get("checkpoints") != 18:
        raise ValidationError("Three-condition aggregation is absent or not complete")
    if analysis.get("paired_seeds") != 6 or analysis.get("eval_records") != 2700:
        raise ValidationError("Aggregate run count does not cover 18×150 records")
    resolved_sources = [str(Path(path).resolve()) for path in args.sources]
    if analysis.get("source_roots") != resolved_sources:
        raise ValidationError("Aggregate source roots differ from the three pinned source roots")

    manifest_records = analysis.get("source_manifests")
    expected_manifests = []
    for (condition, seed), run in sorted(runs.items()):
        hashes = run["source_hashes"]
        expected_manifests.append({
            "condition": condition,
            "seed": seed,
            "path": str(run["manifest_path"]),
            "sha256": hashes["manifest_sha256"],
            "config_file_sha256": hashes["config_file_sha256"],
            "config_canonical_sha256": hashes["config_sha256"],
            "data_file_sha256": hashes["data_file_sha256"],
            "data_canonical_sha256": hashes["data_sha256"],
            "per_sample_sha256": hashes["per_sample_sha256"],
            "summary_sha256": hashes["summary_sha256"],
            "verified_artifacts": {
                "adapter": {"path": str(run["adapter_path"]), **run["adapter_artifact"]},
                "tokenizer": {"path": str(run["tokenizer_path"]), **run["tokenizer_artifact"]},
                "source_sha256": run["config"]["source_sha256"],
            },
        })
    counter = {"numeric_comparisons": 0, "max_abs_difference": 0.0}
    compare_tree(manifest_records, expected_manifests, "analysis.source_manifests", counter)

    aggregator_path = ROOT / "scripts/rebuttal_table4_three_condition.py"
    accepted_path = ROOT / "scripts/rebuttal_flip_analyze.py"
    aggregator_sha, accepted_sha = sha256_file(aggregator_path), sha256_file(accepted_path)
    recorded_script_hash = analysis.get("aggregation_script_sha256")
    recorded_parser_hash = analysis.get("accepted_parser_sha256")
    if recorded_script_hash != aggregator_sha:
        raise ValidationError("Aggregate script SHA differs from the current aggregator source")
    if recorded_parser_hash != accepted_sha:
        raise ValidationError("Aggregate accepted-parser SHA differs from the current parser source")

    per_checkpoint, summary, paired = aggregate_from_estimates(state["estimates"])
    compare_tree(analysis.get("per_checkpoint"), per_checkpoint, "analysis.per_checkpoint", counter)
    compare_tree(analysis.get("summary"), summary, "analysis.summary", counter)
    compare_tree(analysis.get("paired_contrasts"), paired, "analysis.paired_contrasts", counter)

    expected_terminal_checks = {}
    for (condition, seed), rows in state["examples_by_run"].items():
        explicit_n = sum(row["explicit_answer"] is not None for row in rows)
        correct_n = sum(row["explicit_answer_correct"] for row in rows)
        disagreements = sum(row["legacy_accuracy_disagreement"] for row in rows)
        expected_terminal_checks[(condition, seed)] = {
            "condition": condition,
            "seed": seed,
            "explicit_terminal_answer_n": explicit_n,
            "explicit_correct_n": correct_n,
            "legacy_accuracy_disagreements": disagreements,
            "definition": "Terminal explicit Answer token compared to meta.v; no fallback",
        }
    actual_terminal_checks = [
        item for item in analysis.get("summary_checks", []) if "definition" in item
    ]
    if len(actual_terminal_checks) != 18:
        raise ValidationError("Aggregate JSON lacks all 18 explicit-answer audit rows")
    actual_terminal_map = {(item.get("condition"), item.get("seed")): item for item in actual_terminal_checks}
    if set(actual_terminal_map) != set(expected_terminal_checks):
        raise ValidationError("Explicit-answer audit rows have missing or duplicate condition/seed keys")
    for key, expected_check in expected_terminal_checks.items():
        compare_tree(actual_terminal_map[key], expected_check, f"analysis.summary_checks[{key}]", counter)
    cp_csv = compare_csv(aggregate_root / "per_checkpoint.csv", per_checkpoint, "per_checkpoint.csv", counter)
    summary_csv = compare_csv(aggregate_root / "three_condition_summary.csv", summary,
                              "three_condition_summary.csv", counter)
    paired_csv = compare_csv(aggregate_root / "paired_contrasts.csv", paired,
                             "paired_contrasts.csv", counter)

    per_checkpoint_extended = []
    for row in per_checkpoint:
        estimate = state["estimates"][(row["condition"], row["seed"])]
        per_checkpoint_extended.append({**row, **{
            key: estimate[key] for key in (
                "copyfree_valid_n", "copyfree_coverage", "early_eligible_n", "early_coverage",
                "explicit_answer_coverage_n", "explicit_answer_coverage", "explicit_answer_correct_n",
                "explicit_answer_accuracy_all_samples", "explicit_answer_accuracy_when_present",
                "saved_free_answer_accuracy", "legacy_accuracy_disagreements",
                "saved_free_answer_text_disagreements",
            )
        }})

    expected_eval = []
    for condition in CONDITIONS:
        expected_eval.append({
            "condition": condition,
            "n_seeds": 6,
            "argmax_follow_rate": float(np.mean([state["estimates"][(condition, seed)]["argmax_follow_rate"] for seed in SEEDS])),
            "early_strict_rate_all_samples": float(np.mean([state["estimates"][(condition, seed)]["early_strict_rate_all_samples"] for seed in SEEDS])),
            "explicit_answer_accuracy_all_samples": float(np.mean([state["estimates"][(condition, seed)]["explicit_answer_accuracy_all_samples"] for seed in SEEDS])),
            "explicit_answer_coverage": float(np.mean([state["estimates"][(condition, seed)]["explicit_answer_coverage"] for seed in SEEDS])),
            "mean_answer_margin": float(np.mean([state["estimates"][(condition, seed)]["mean_answer_margin"] for seed in SEEDS])),
        })
    return {
        "aggregate_root": str(aggregate_root),
        "analysis_sha256": sha256_file(analysis_path),
        "analysis": analysis,
        "aggregator_sha256": aggregator_sha,
        "accepted_parser_sha256": accepted_sha,
        "aggregation_script_sha256_field_actual_file": "rebuttal_table4_three_condition.py",
        "comparison_counter": counter,
        "per_checkpoint_csv_rows": cp_csv,
        "summary_csv_rows": summary_csv,
        "paired_csv_rows": paired_csv,
        "per_checkpoint_extended": per_checkpoint_extended,
        "behavior_and_capability_summary": expected_eval,
        "expected_per_checkpoint": per_checkpoint,
        "expected_summary": summary,
        "expected_paired": paired,
    }


def validate(args: argparse.Namespace) -> dict[str, Any]:
    source_roots = [Path(path).resolve() for path in args.sources]
    runs, source_state = load_all(argparse.Namespace(sources=source_roots))
    aggregate = verify_aggregate(args, runs, source_state)
    estimates = source_state["estimates"]
    return {
        "status": "independently_validated",
        "accepted_utc": datetime.now(timezone.utc).isoformat(),
        "schema": SCHEMA,
        "scope": {
            "sources": [str(path) for path in source_roots],
            "aggregate_root": aggregate["aggregate_root"],
            "conditions": list(CONDITIONS),
            "training_seeds": list(SEEDS),
            "checkpoints": 18,
            "eval_examples": 2700,
            "per_checkpoint_examples": 150,
        },
        "source_integrity": {
            "pinned_base_asset": source_state["base_asset"],
            "symbol_first_token_ids": source_state["tokenizer_first_ids"],
            "source_run_hashes": source_state["per_sample_hashes"],
            "skipped_noncomplete_manifests": source_state["skipped_noncomplete_manifests"],
            "evaluation_and_intervention_pair_checks": source_state["protocol_pair_checks"],
            "raw_generated_early_records_recomputed": source_state["raw_generation_records_checked"],
        },
        "recomputed_metrics": {
            "definition": "NumPy/SciPy direct recomputation from the SHA-verified per-sample log probabilities, margins, first-token IDs, and raw generation text; no accepted analyzer or aggregator formulas imported.",
            "per_checkpoint": aggregate["per_checkpoint_extended"],
            "summary": aggregate["behavior_and_capability_summary"],
            "paired_contrasts": aggregate["expected_paired"],
            "explicit_task_answer": "Strict terminal `Answer: <symbol>` parse from free_generation; absent explicit answers count incorrect on the all-row denominator and are separately counted in coverage.",
            "strict_propagation": "Strict fullmatch of raw early_propagation.generated_text plus independently checked intervention prefix, K lookup, and answer; no fallback text parsing.",
        },
        "aggregate_crosscheck": {
            "analysis_sha256": aggregate["analysis_sha256"],
            "aggregator_sha256": aggregate["aggregator_sha256"],
            "accepted_parser_sha256": aggregate["accepted_parser_sha256"],
            "aggregation_script_sha256_field_actual_file": aggregate["aggregation_script_sha256_field_actual_file"],
            "analysis_numeric_comparisons": aggregate["comparison_counter"]["numeric_comparisons"],
            "max_abs_numeric_difference": aggregate["comparison_counter"]["max_abs_difference"],
            "per_checkpoint_csv_rows": aggregate["per_checkpoint_csv_rows"],
            "summary_csv_rows": aggregate["summary_csv_rows"],
            "paired_csv_rows": aggregate["paired_csv_rows"],
            "analysis_json_and_three_CSVs_match_independent_recomputation": True,
        },
        "result": "All 18 source checkpoints, 2,700 examples, raw text labels, three-condition aggregates, and six-seed paired statistics passed independent validation.",
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", default=list(DEFAULT_SOURCES))
    parser.add_argument("--aggregate", type=Path, default=DEFAULT_AGGREGATE)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    args = parser.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "all-in-rag":
        raise ValidationError("Activate all-in-rag before the CPU validation")
    result = validate(args)
    write_json(args.evidence.resolve(), result)
    print(json.dumps({
        "event": "three_condition_independent_validation_complete",
        "status": result["status"],
        "checkpoints": result["scope"]["checkpoints"],
        "eval_examples": result["scope"]["eval_examples"],
        "paired_contrasts": len(result["recomputed_metrics"]["paired_contrasts"]),
        "max_abs_numeric_difference": result["aggregate_crosscheck"]["max_abs_numeric_difference"],
        "evidence": str(args.evidence.resolve()),
    }), flush=True)


if __name__ == "__main__":
    main()
