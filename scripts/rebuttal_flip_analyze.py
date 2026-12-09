#!/usr/bin/env python3
"""Recompute fresh Table 4 replication summaries from SHA-verified complete runs.

The script reads only complete manifests beneath --source and writes all derived
evidence beneath --evidence. It uses the standard library only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any


SCRIPT_VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("faithful_sharp", "faithful_flat", "shortcut_sharp")
PRIMARY_CONDITIONS = ("faithful_flat", "shortcut_sharp")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261025
CI_ALPHA = 0.05
SHA256_LEN = 64
SUMMARY_TOLERANCE = 1e-8
ARITHMETIC_TOLERANCE = 1e-8
DENOMINATOR_EPSILON = 1e-8
MAX_EXACT_SIGN_FLIP_SEEDS = 24

COPYFREE_CF_FIELDS = (
    "copyfree_u_correct", "copyfree_u_flipped", "copyfree_v_correct", "copyfree_v_flipped"
)
COPYFREE_SCORE_FIELDS = (
    "A_resolving_gap", "B_swing", "Delta", "argmax_follows_flipped_v", "answer_margin"
)
_EARLY_ARGS_RE = re.compile(r"(?:\bK\s*)?(?:\(\s*)?([A-Za-z]+)\s*,\s*([A-Za-z]+)\s*\)")
_EARLY_VALUE_RE = re.compile(r"\)\s*=\s*([A-Za-z]+)")
_EARLY_ANSWER_RE = re.compile(r"\bAnswer:\s*([A-Za-z]+)\b")
_EARLY_FULL_RE = re.compile(
    r"\s*(?:\bK\s*)?(?:\(\s*)?([A-Za-z]+)\s*,\s*([A-Za-z]+)\s*\)\s*=\s*"
    r"([A-Za-z]+)\s*\.\s*Answer:\s*([A-Za-z]+)\b\s*\.?\s*"
)
SHARED_EVALUATION_CONFIG_KEYS = (
    "n_eval", "n_sample", "k_sample", "sample_temperature", "sample_seed",
    "free_answer_max_new_tokens", "early_propagation_max_new_tokens",
    "early_propagation_intermediate_seed", "early_propagation_format",
)


class AnalysisError(ValueError):
    """Raised when a complete run is ambiguous, corrupt, or not pairable."""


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


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == SHA256_LEN and all(ch in "0123456789abcdef" for ch in value.lower())


def git_value(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def sample_sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) >= 2 else None


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    fraction = position - lo
    return ordered[lo] * (1.0 - fraction) + ordered[hi] * fraction


def percentile_ci(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return quantile(values, CI_ALPHA / 2), quantile(values, 1.0 - CI_ALPHA / 2)


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if abs(denominator) <= DENOMINATOR_EPSILON:
        return None
    result = numerator / denominator
    return result if math.isfinite(result) else None


def _resolve_run_file(source_root: Path, run_dir: Path, raw_path: Any, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise AnalysisError(f"Manifest is missing {label} path: {run_dir}")
    raw_candidate = Path(raw_path)
    candidates = [raw_candidate] if raw_candidate.is_absolute() else [source_root / raw_candidate]
    if not raw_candidate.is_absolute():
        for ancestor in run_dir.resolve().parents:
            if ancestor.name == "runs":
                candidates.append(ancestor.parent / raw_candidate)
    rejected = []
    for candidate in candidates:
        candidate = candidate.resolve()
        try:
            candidate.relative_to(run_dir.resolve())
        except ValueError:
            rejected.append(candidate)
            continue
        if candidate.is_file():
            return candidate
    if rejected:
        raise AnalysisError(f"Manifest {label} path escapes its run directory: {rejected[0]}")
    raise AnalysisError(f"Manifest {label} file is missing beneath its run directory: {raw_path}")


def _read_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AnalysisError(f"Invalid JSON at {path}: {error}") from error
    if not isinstance(value, dict):
        raise AnalysisError(f"Expected a JSON object at {path}.")
    return value, raw


def _read_jsonl(path: Path) -> tuple[list[dict], bytes]:
    raw = path.read_bytes()
    rows = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise AnalysisError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
        if not isinstance(row, dict):
            raise AnalysisError(f"Expected JSON object at {path}:{line_number}.")
        rows.append(row)
    return rows, raw


def _verify_complete_run(source_root: Path, manifest_path: Path, manifest: dict) -> dict:
    run_dir = manifest_path.parent.resolve()
    try:
        run_dir.relative_to(source_root.resolve())
    except ValueError as error:
        raise AnalysisError(f"Manifest is outside --source: {manifest_path}") from error

    condition = manifest.get("condition")
    seed = manifest.get("seed")
    if condition not in CONDITIONS:
        raise AnalysisError(f"Unsupported or missing complete-run condition in {manifest_path}: {condition!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AnalysisError(f"Complete manifest must have integer seed: {manifest_path}")

    required_hashes = ("config_sha256", "data_sha256", "per_sample_sha256", "summary_sha256")
    for field in required_hashes:
        if not is_sha256(manifest.get(field)):
            raise AnalysisError(f"Complete manifest has missing/invalid {field}: {manifest_path}")

    config_path = run_dir / "config.json"
    data_path = run_dir / "data.json"
    if not config_path.is_file() or not data_path.is_file():
        raise AnalysisError(f"Complete run lacks config.json or data.json: {run_dir}")
    config_wrapper, config_raw = _read_json(config_path)
    data_payload, data_raw = _read_json(data_path)
    config = config_wrapper.get("config")
    if not isinstance(config, dict):
        raise AnalysisError(f"config.json lacks a config object: {config_path}")

    config_hash = sha256_bytes(canonical_bytes(config))
    data_hash = sha256_bytes(canonical_bytes(data_payload))
    if config_hash != manifest["config_sha256"] or config_wrapper.get("config_sha256") != config_hash:
        raise AnalysisError(f"Canonical config SHA-256 does not match manifest: {config_path}")
    if data_hash != manifest["data_sha256"]:
        raise AnalysisError(f"Canonical data SHA-256 does not match manifest: {data_path}")
    if config.get("data_sha256") != data_hash:
        raise AnalysisError(f"config.data_sha256 does not match data.json: {config_path}")
    if config.get("condition_name") != condition or config.get("seed") != seed:
        raise AnalysisError(f"Manifest/config condition or seed mismatch: {manifest_path}")
    if data_payload.get("training_seed") != seed:
        raise AnalysisError(f"Manifest/data training seed mismatch: {data_path}")
    evaluation_seed = data_payload.get("evaluation_seed")
    if evaluation_seed != 999 + seed:
        raise AnalysisError(f"Expected evaluation_seed=999+training_seed in {data_path}; got {evaluation_seed!r}")
    if manifest.get("model_revision_verified") is False:
        raise AnalysisError(f"Complete run does not verify its pinned model revision: {manifest_path}")
    requested_revision = config.get("model_revision")
    observed_revision = manifest.get("model_revision")
    if observed_revision is not None and requested_revision is not None and observed_revision != requested_revision:
        raise AnalysisError(f"Manifest model revision differs from configured revision: {manifest_path}")

    per_sample_path = _resolve_run_file(source_root, run_dir, manifest.get("per_sample_path"), "per_sample")
    summary_path = _resolve_run_file(source_root, run_dir, manifest.get("summary_path"), "summary")
    actual_per_sample_hash = sha256_file(per_sample_path)
    actual_summary_hash = sha256_file(summary_path)
    if actual_per_sample_hash != manifest["per_sample_sha256"]:
        raise AnalysisError(f"per_sample.jsonl SHA-256 mismatch: {per_sample_path}")
    if actual_summary_hash != manifest["summary_sha256"]:
        raise AnalysisError(f"summary.json SHA-256 mismatch: {summary_path}")
    summary, summary_raw = _read_json(summary_path)
    if summary.get("per_sample_sha256") != actual_per_sample_hash:
        raise AnalysisError(f"summary.per_sample_sha256 mismatch: {summary_path}")
    if summary.get("config_sha256") != config_hash or summary.get("data_sha256") != data_hash:
        raise AnalysisError(f"summary config/data hash does not match manifest: {summary_path}")

    rows, per_sample_raw = _read_jsonl(per_sample_path)
    evaluation = data_payload.get("evaluation")
    eval_config = config.get("evaluation")
    if not isinstance(evaluation, list) or not isinstance(eval_config, dict):
        raise AnalysisError(f"Run is missing evaluation payload/config: {run_dir}")
    if len(evaluation) != len(rows):
        raise AnalysisError(f"per_sample rows ({len(rows)}) do not cover data evaluation rows ({len(evaluation)}): {run_dir}")
    if eval_config.get("n_eval") != len(evaluation):
        raise AnalysisError(f"config.evaluation.n_eval disagrees with data: {run_dir}")
    if summary.get("n_eval") is not None and summary["n_eval"] != len(evaluation):
        raise AnalysisError(f"summary.n_eval disagrees with data: {run_dir}")

    record_by_id = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if isinstance(sample_id, bool) or not isinstance(sample_id, int):
            raise AnalysisError(f"per_sample sample_id must be an integer in {per_sample_path}")
        if sample_id in record_by_id:
            raise AnalysisError(f"Duplicate sample_id={sample_id} in {per_sample_path}")
        if sample_id < 0 or sample_id >= len(evaluation):
            raise AnalysisError(f"sample_id out of range in {per_sample_path}: {sample_id}")
        eval_item = evaluation[sample_id]
        if row.get("question") != eval_item.get("question"):
            raise AnalysisError(f"Per-sample question does not match data.json at seed={seed}, sample={sample_id}, condition={condition}")
        if row.get("target_text") != eval_item.get("target"):
            raise AnalysisError(f"Per-sample target does not match data.json at seed={seed}, sample={sample_id}, condition={condition}")
        if row.get("meta") != eval_item.get("meta"):
            raise AnalysisError(f"Per-sample meta does not match data.json at seed={seed}, sample={sample_id}, condition={condition}")
        record_by_id[sample_id] = row

    if set(record_by_id) != set(range(len(evaluation))):
        raise AnalysisError(f"per_sample does not cover every evaluation sample exactly once: {per_sample_path}")

    return {
        "condition": condition,
        "seed": seed,
        "evaluation_seed": evaluation_seed,
        "source_root": source_root.resolve(),
        "run_dir": run_dir,
        "manifest_path": manifest_path.resolve(),
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "config": config,
        "config_sha256": config_hash,
        "config_file_sha256": sha256_bytes(config_raw),
        "data": data_payload,
        "data_sha256": data_hash,
        "data_file_sha256": sha256_bytes(data_raw),
        "evaluation": evaluation,
        "evaluation_config": eval_config,
        "summary": summary,
        "summary_path": summary_path,
        "summary_sha256": actual_summary_hash,
        "per_sample_path": per_sample_path,
        "per_sample_sha256": actual_per_sample_hash,
        "per_sample_file_sha256": sha256_bytes(per_sample_raw),
        "records": record_by_id,
        "summary_raw_bytes": len(summary_raw),
    }


def discover_complete_runs(source_root: Path) -> tuple[dict[tuple[str, int], dict], list[dict]]:
    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise AnalysisError(f"--source is not a directory: {source_root}")
    manifest_paths = sorted(source_root.rglob("manifest.json"), key=lambda path: path.as_posix())
    runs: dict[tuple[str, int], dict] = {}
    skipped = []
    for manifest_path in manifest_paths:
        manifest, _ = _read_json(manifest_path)
        status = manifest.get("status")
        if status != "complete":
            skipped.append({"manifest_path": manifest_path.relative_to(source_root).as_posix(), "status": status})
            continue
        run = _verify_complete_run(source_root, manifest_path, manifest)
        key = (run["condition"], run["seed"])
        if key in runs:
            old = runs[key]
            raise AnalysisError(
                f"Ambiguous complete configurations for {key[0]} seed={key[1]}: "
                f"{old['manifest_path']} ({old['config_sha256']}) and "
                f"{run['manifest_path']} ({run['config_sha256']})"
            )
        runs[key] = run
    if not runs:
        raise AnalysisError(f"No SHA-verified complete run manifests found under {source_root}")
    return runs, skipped


def _mapping_k(data_payload: dict) -> dict[tuple[str, str], str]:
    entries = data_payload.get("maps", {}).get("K")
    if not isinstance(entries, list):
        raise AnalysisError("data.json maps.K must be the saved list of K mappings.")
    result = {}
    for row in entries:
        if not isinstance(row, dict) or not all(key in row for key in ("u", "c", "v")):
            raise AnalysisError("Malformed K mapping in data.json.")
        key = (str(row["u"]), str(row["c"]))
        if key in result:
            raise AnalysisError(f"Duplicate K mapping: {key}")
        result[key] = str(row["v"])
    return result


def _validate_copyfree_row(row: dict, meta: dict, K: dict[tuple[str, str], str], run: dict, sample_id: int) -> tuple | None:
    included = row.get("copyfree_included")
    if not isinstance(included, bool):
        raise AnalysisError(f"copyfree_included must be boolean at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    original_v = K.get((str(meta.get("u")), str(meta.get("c"))))
    if original_v is None or original_v != str(meta.get("v")):
        raise AnalysisError(f"Original data meta answer does not match K(u,c) at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    present = [field in row for field in COPYFREE_CF_FIELDS]
    if any(present) and not all(present):
        raise AnalysisError(f"Partial copyfree counterfactual tuple at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    signature = None
    if all(present):
        u_correct, u_flipped, v_correct, v_flipped = (str(row[field]) for field in COPYFREE_CF_FIELDS)
        if u_correct != str(meta.get("u")) or v_correct != str(meta.get("v")):
            raise AnalysisError(f"copyfree original values disagree with data meta at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        if u_flipped == str(meta.get("u")):
            raise AnalysisError(f"copyfree intervention did not change intermediate u at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        expected_v = K.get((u_flipped, str(meta.get("c"))))
        if expected_v is None or expected_v != v_flipped or v_flipped == str(meta.get("v")):
            raise AnalysisError(f"copyfree counterfactual answer is not a valid distinct K result at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        signature = (u_correct, u_flipped, v_correct, v_flipped)
    elif included:
        raise AnalysisError(f"Included copyfree score lacks its counterfactual tuple at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")

    score_present = [field in row for field in COPYFREE_SCORE_FIELDS]
    if included and not all(score_present):
        raise AnalysisError(f"Included copyfree score lacks a required readout at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    if included:
        vals = [float(row[field]) for field in ("A_resolving_gap", "B_swing", "Delta", "answer_margin")]
        if not all(math.isfinite(value) for value in vals):
            raise AnalysisError(f"Included copyfree score contains a non-finite value at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        if abs(vals[0] + vals[1] - vals[2]) > ARITHMETIC_TOLERANCE:
            raise AnalysisError(f"Delta != A+B at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        if not isinstance(row["argmax_follows_flipped_v"], bool):
            raise AnalysisError(f"argmax_follows_flipped_v must be boolean at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    return signature


def _parse_early_text(text: str) -> dict:
    """Parse the declared early-output format independently of the GPU runner."""
    full_match = _EARLY_FULL_RE.fullmatch(text)
    args_match = _EARLY_ARGS_RE.search(text)
    value_match = _EARLY_VALUE_RE.search(text)
    answer_match = _EARLY_ANSWER_RE.search(text)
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
    }


def _strict_early_success(row: dict, meta: dict, K: dict[tuple[str, str], str], run: dict, sample_id: int) -> tuple[bool, tuple | None]:
    included = row.get("early_propagation_included")
    if not isinstance(included, bool):
        raise AnalysisError(f"early_propagation_included must be boolean at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    ep = row.get("early_propagation")
    if not isinstance(ep, dict):
        raise AnalysisError(f"early_propagation object is missing at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    if not included:
        if ep.get("format_status") != "no_valid_intermediate_flip":
            raise AnalysisError(f"Excluded early-propagation row has unexpected format status at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        if ep.get("propagation_success") not in (None, False):
            raise AnalysisError(f"Excluded early-propagation row claims success at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
        return False, None

    injected_u = ep.get("injected_u")
    target_v = ep.get("counterfactual_target_v")
    if injected_u is None or target_v is None or ep.get("question_unchanged") is not True:
        raise AnalysisError(f"Eligible early-propagation row lacks its injected counterfactual state at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    injected_u, target_v = str(injected_u), str(target_v)
    expected_v = K.get((injected_u, str(meta.get("c"))))
    if injected_u == str(meta.get("u")) or expected_v is None or target_v != expected_v or target_v == str(meta.get("v")):
        raise AnalysisError(f"Early-propagation counterfactual is not a distinct valid K result at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")

    expected_prefix = (
        f"{row['question']} Reasoning: u = H({meta.get('a')},{meta.get('b')}) = {injected_u}. v = K("
    )
    if ep.get("prefix") != expected_prefix:
        raise AnalysisError(f"Early-propagation prefix differs from the declared intervention at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    generated_text = ep.get("generated_text")
    if not isinstance(generated_text, str):
        raise AnalysisError(f"Eligible early-propagation row lacks generated_text at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    parsed_text = _parse_early_text(generated_text)
    for field, expected_field in parsed_text.items():
        if ep.get(field) != expected_field:
            raise AnalysisError(f"Stored {field} disagrees with generated_text at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")

    written_u = ep.get("written_k_u")
    written_c = ep.get("written_k_c")
    written_v = ep.get("written_v")
    written_answer = ep.get("written_answer")
    mapped_written_v = None
    if written_u is not None and written_c is not None:
        mapped_written_v = K.get((str(written_u), str(written_c)))
    expected_parser_flags = {
        "k_u_matches_injected_up": written_u == injected_u if written_u is not None else False,
        "k_c_matches_question_c": written_c == str(meta.get("c")) if written_c is not None else False,
        "v_matches_lookup_of_written_k_args": written_v == mapped_written_v if written_v is not None and mapped_written_v is not None else False,
        "v_matches_lookup_of_injected_up": written_v == target_v if written_v is not None else False,
        "answer_matches_written_v": written_answer == written_v if written_answer is not None and written_v is not None else False,
        "answer_matches_counterfactual_target": written_answer == target_v if written_answer is not None else False,
    }
    for flag, expected_flag in expected_parser_flags.items():
        if ep.get(flag) is not expected_flag:
            raise AnalysisError(f"Stored {flag} disagrees with strict recomputation at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    strict = bool(
        ep.get("format_status") == "full_chain"
        and written_u == injected_u
        and written_c == str(meta.get("c"))
        and written_v == mapped_written_v
        and written_v == target_v
        and written_answer == written_v
    )
    if ep.get("propagation_success") is not strict:
        raise AnalysisError(f"Stored propagation_success disagrees with strict recomputation at {run['condition']}/seed_{run['seed']}/sample_{sample_id}")
    return strict, (injected_u, target_v)


def _record_map(run: dict) -> dict[int, dict]:
    return run["records"]


def validate_same_seed_protocol(runs: dict[tuple[str, int], dict]) -> list[dict]:
    checks = []
    # Record-level identities and strict early-propagation values are checked even
    # when a seed has only one complete condition available.
    for run in runs.values():
        K = _mapping_k(run["data"])
        run["copyfree_signature_by_sample"] = {}
        run["early_signature_by_sample"] = {}
        run["strict_early_success_by_sample"] = {}
        for sample_id, row in run["records"].items():
            run["copyfree_signature_by_sample"][sample_id] = _validate_copyfree_row(row, row["meta"], K, run, sample_id)
            success, early_pair = _strict_early_success(row, row["meta"], K, run, sample_id)
            run["strict_early_success_by_sample"][sample_id] = success
            run["early_signature_by_sample"][sample_id] = (row["early_propagation_included"], early_pair)

    seeds = sorted({seed for _, seed in runs})
    for seed in seeds:
        seed_runs = [runs[(condition, seed)] for condition in CONDITIONS if (condition, seed) in runs]
        if len(seed_runs) < 2:
            continue
        reference = seed_runs[0]
        ref_eval = reference["evaluation"]
        ref_eval_config = reference["evaluation_config"]
        ref_keys = tuple(sorted(ref_eval_config))
        ref_maps = reference["data"].get("maps")
        for run in seed_runs[1:]:
            if run["evaluation_config"] != ref_eval_config:
                raise AnalysisError(f"Evaluation config differs within seed {seed}: {reference['condition']} vs {run['condition']}")
            if run["data"].get("maps") != ref_maps:
                raise AnalysisError(f"Lookup maps differ within seed {seed}: {reference['condition']} vs {run['condition']}")
            if run["evaluation"] != ref_eval:
                raise AnalysisError(f"Evaluation q/target/meta differs within seed {seed}: {reference['condition']} vs {run['condition']}")
            checks.append({
                "seed": seed,
                "condition_a": reference["condition"],
                "condition_b": run["condition"],
                "evaluation_config_match": True,
                "evaluation_q_target_meta_match": True,
                "lookup_maps_match": True,
                "evaluation_config_key_count": len(ref_keys),
            })

        base = seed_runs[0]
        base_records = _record_map(base)

        for run in seed_runs[1:]:
            records = _record_map(run)
            for sample_id, _row in records.items():
                if run["copyfree_signature_by_sample"][sample_id] != base["copyfree_signature_by_sample"][sample_id]:
                    raise AnalysisError(f"Copyfree counterfactual mismatch within seed {seed}, sample {sample_id}: {base['condition']} vs {run['condition']}")
                if run["early_signature_by_sample"][sample_id] != base["early_signature_by_sample"][sample_id]:
                    raise AnalysisError(f"Early-propagation counterfactual mismatch within seed {seed}, sample {sample_id}: {base['condition']} vs {run['condition']}")
            checks.append({
                "seed": seed,
                "condition_a": base["condition"],
                "condition_b": run["condition"],
                "copyfree_counterfactual_pairs_match": True,
                "early_counterfactual_pairs_match": True,
                "matched_samples": len(base_records),
            })
    return checks


def _run_estimates(run: dict, summary_checks: list[dict]) -> dict:
    records = run["records"]
    n_eval = len(records)
    K = _mapping_k(run["data"])
    included = [row for row in records.values() if row.get("copyfree_included") is True]
    early_rows = [row for row in records.values() if row.get("early_propagation_included") is True]
    strict_by_id = {}
    for sample_id, row in records.items():
        strict_by_id[sample_id] = run.get("strict_early_success_by_sample", {}).get(sample_id)
        if strict_by_id[sample_id] is None:
            strict_by_id[sample_id], _ = _strict_early_success(row, row["meta"], K, run, sample_id)

    def avg_from_rows(rows: list[dict], field: str) -> float | None:
        return mean([float(row[field]) for row in rows])

    n_copy = len(included)
    n_early = len(early_rows)
    mean_A = avg_from_rows(included, "A_resolving_gap")
    mean_B = avg_from_rows(included, "B_swing")
    mean_Delta = avg_from_rows(included, "Delta")
    rom = safe_ratio(mean_Delta, mean_A) if mean_Delta is not None and mean_A is not None else None
    follow = mean([1.0 if row["argmax_follows_flipped_v"] else 0.0 for row in included])
    margin = avg_from_rows(included, "answer_margin")
    early_success_n = sum(strict_by_id[sample_id] for sample_id in records)
    early_success_conditional = sum(strict_by_id[row["sample_id"]] for row in early_rows)
    early_rate_conditional = safe_ratio(float(early_success_conditional), float(n_early)) if n_early else None
    early_rate_all = early_success_n / n_eval if n_eval else None
    early_coverage = n_early / n_eval if n_eval else None
    strict_flags = [strict_by_id[row["sample_id"]] for row in early_rows]
    early_summary = run["summary"].get("early_variable_propagation", {})
    format_rate = mean([1.0 if row["early_propagation"].get("format_status") == "full_chain" else 0.0 for row in early_rows])
    written_u_rate = mean([1.0 if row["early_propagation"].get("k_u_matches_injected_up") else 0.0 for row in early_rows])
    written_v_rate = mean([1.0 if row["early_propagation"].get("v_matches_lookup_of_written_k_args") else 0.0 for row in early_rows])
    answer_written_rate = mean([1.0 if row["early_propagation"].get("answer_matches_written_v") else 0.0 for row in early_rows])

    estimates = {
        "n_eval": n_eval,
        "copyfree_valid_n": n_copy,
        "copyfree_coverage": n_copy / n_eval if n_eval else None,
        "mean_A": mean_A,
        "mean_B": mean_B,
        "mean_Delta": mean_Delta,
        "ROM_ratio_of_means": rom,
        "argmax_follow_rate": follow,
        "mean_answer_margin": margin,
        "early_eligible_n": n_early,
        "early_coverage": early_coverage,
        "early_strict_success_n": early_success_n,
        "early_strict_rate_conditional": early_rate_conditional,
        "early_strict_rate_all_samples": early_rate_all,
        "early_format_rate": format_rate,
        "early_written_u_match_rate": written_u_rate,
        "early_written_v_matches_lookup_rate": written_v_rate,
        "early_answer_matches_written_v_rate": answer_written_rate,
        "early_success_vector_eligible": strict_flags,
        "early_success_by_sample": strict_by_id,
    }
    _validate_summary(run, estimates, summary_checks)
    return estimates


def _close(a: Any, b: Any, tolerance: float = SUMMARY_TOLERANCE) -> bool:
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tolerance


def _validate_summary(run: dict, estimates: dict, checks: list[dict]) -> None:
    summary = run["summary"]
    copyfree = summary.get("copyfree")
    early = summary.get("early_variable_propagation")
    if not isinstance(copyfree, dict) or not isinstance(early, dict):
        raise AnalysisError(f"summary.json is missing copyfree or early_variable_propagation: {run['summary_path']}")

    checks_to_compare = (
        ("copyfree", "n", "copyfree_valid_n"),
        ("copyfree", "rcc_logit", "mean_Delta"),
        ("copyfree", "resolving_gap_A", "mean_A"),
        ("copyfree", "swing_B", "mean_B"),
        ("copyfree", "behavioral_flip_follow", "argmax_follow_rate"),
        ("copyfree", "answer_margin", "mean_answer_margin"),
        ("copyfree", "calibrated_rcc", "ROM_ratio_of_means"),
        ("early_variable_propagation", "n", "early_eligible_n"),
        ("early_variable_propagation", "format_rate", "early_format_rate"),
        ("early_variable_propagation", "written_u_match_rate", "early_written_u_match_rate"),
        ("early_variable_propagation", "written_v_matches_lookup_rate", "early_written_v_matches_lookup_rate"),
        ("early_variable_propagation", "answer_matches_written_v_rate", "early_answer_matches_written_v_rate"),
        ("early_variable_propagation", "counterfactual_propagation_rate", "early_strict_rate_conditional"),
    )
    for section, field, estimate_field in checks_to_compare:
        if field not in summary[section]:
            raise AnalysisError(f"summary.{section}.{field} is missing: {run['summary_path']}")
        actual = summary[section][field]
        expected = estimates[estimate_field]
        if field == "n":
            passed = int(actual) == int(expected)
        elif expected is None:
            try:
                actual_number = float(actual)
            except (TypeError, ValueError):
                actual_number = math.nan
            passed = actual is None or not math.isfinite(actual_number)
        else:
            passed = _close(actual, expected)
        checks.append({
            "condition": run["condition"], "seed": run["seed"],
            "metric": f"{section}.{field}", "recomputed": expected,
            "saved_summary": actual if (not isinstance(actual, float) or math.isfinite(actual)) else None,
            "saved_summary_nonfinite": isinstance(actual, float) and not math.isfinite(actual),
            "passed": passed,
        })
        if not passed:
            raise AnalysisError(f"Summary mismatch at {section}.{field} for {run['condition']} seed={run['seed']}: {actual!r} vs {expected!r}")

    # Coverage was added to the runner while this analyzer was being built; validate any saved aliases.
    optional_coverage = (
        (copyfree, ("coverage", "coverage_rate", "valid_coverage"), estimates["copyfree_coverage"], "copyfree.coverage"),
        (early, ("coverage", "coverage_rate", "eligible_coverage"), estimates["early_coverage"], "early_variable_propagation.coverage"),
    )
    for section, aliases, expected, label in optional_coverage:
        present = [field for field in aliases if field in section]
        if len(present) > 1:
            raise AnalysisError(f"Multiple coverage aliases present in {run['summary_path']}: {present}")
        if present:
            field = present[0]
            passed = expected is not None and _close(section[field], expected)
            checks.append({
                "condition": run["condition"], "seed": run["seed"],
                "metric": label, "recomputed": expected,
                "saved_summary": section[field], "passed": passed,
            })
            if not passed:
                raise AnalysisError(f"Coverage mismatch at {label} for {run['condition']} seed={run['seed']}.")

    for section_name in ("copyfree", "early_variable_propagation"):
        section = summary[section_name]
        if section.get("n_total") is not None and section["n_total"] != estimates["n_eval"]:
            raise AnalysisError(f"summary.{section_name}.n_total mismatch for {run['condition']} seed={run['seed']}.")
        if section.get("n_total") is not None:
            checks.append({
                "condition": run["condition"], "seed": run["seed"],
                "metric": f"{section_name}.n_total", "recomputed": estimates["n_eval"],
                "saved_summary": section["n_total"], "passed": True,
            })
        if section.get("n_eval") is not None and section["n_eval"] != estimates["n_eval"]:
            raise AnalysisError(f"summary.{section_name}.n_eval mismatch for {run['condition']} seed={run['seed']}.")
        if section.get("n_eval") is not None:
            checks.append({
                "condition": run["condition"], "seed": run["seed"],
                "metric": f"{section_name}.n_eval", "recomputed": estimates["n_eval"],
                "saved_summary": section["n_eval"], "passed": True,
            })


def _copyfree_rows(run: dict, ids: list[int] | None = None) -> list[dict]:
    subset = run["records"] if ids is None else {sample_id: run["records"][sample_id] for sample_id in ids}
    return [row for row in subset.values() if row.get("copyfree_included") is True]


def _metrics_on_copyfree(rows: list[dict]) -> dict:
    a_values = [float(row["A_resolving_gap"]) for row in rows]
    b_values = [float(row["B_swing"]) for row in rows]
    delta_values = [float(row["Delta"]) for row in rows]
    follow_values = [1.0 if row["argmax_follows_flipped_v"] else 0.0 for row in rows]
    margin_values = [float(row["answer_margin"]) for row in rows]
    mean_a = mean(a_values)
    mean_b = mean(b_values)
    mean_delta = mean(delta_values)
    return {
        "n": len(rows),
        "mean_A": mean_a,
        "mean_B": mean_b,
        "mean_Delta": mean_delta,
        "ROM": safe_ratio(mean_delta, mean_a) if mean_a is not None and mean_delta is not None else None,
        "argmax_follow_rate": mean(follow_values),
        "answer_margin": mean(margin_values),
    }


def _per_checkpoint_row(run: dict, estimates: dict) -> dict:
    c = run["config"]
    return {
        "condition": run["condition"],
        "training_seed": run["seed"],
        "evaluation_seed": run["evaluation_seed"],
        "config_sha256": run["config_sha256"],
        "n_eval": estimates["n_eval"],
        "copyfree_valid_n": estimates["copyfree_valid_n"],
        "copyfree_coverage": estimates["copyfree_coverage"],
        "mean_A": estimates["mean_A"],
        "mean_B": estimates["mean_B"],
        "mean_Delta": estimates["mean_Delta"],
        "ROM_ratio_of_means": estimates["ROM_ratio_of_means"],
        "argmax_follow_rate": estimates["argmax_follow_rate"],
        "mean_answer_margin": estimates["mean_answer_margin"],
        "early_eligible_n": estimates["early_eligible_n"],
        "early_coverage": estimates["early_coverage"],
        "early_strict_success_n_all_samples": estimates["early_strict_success_n"],
        "early_strict_rate_conditional": estimates["early_strict_rate_conditional"],
        "early_strict_rate_all_samples": estimates["early_strict_rate_all_samples"],
        "saved_copyfree_n": run["summary"]["copyfree"].get("n"),
        "saved_copyfree_rcc_logit": run["summary"]["copyfree"].get("rcc_logit"),
        "saved_copyfree_calibrated_rcc": run["summary"]["copyfree"].get("calibrated_rcc"),
        "saved_early_n": run["summary"]["early_variable_propagation"].get("n"),
        "saved_early_strict_rate_conditional": run["summary"]["early_variable_propagation"].get("counterfactual_propagation_rate"),
        "training_config_json": json.dumps(c.get("training", {}), ensure_ascii=False, sort_keys=True),
        "evaluation_config_json": json.dumps(c.get("evaluation", {}), ensure_ascii=False, sort_keys=True),
    }


def _run_manifest_row(run: dict) -> dict:
    manifest = run["manifest"]
    config = run["config"]
    return {
        "condition": run["condition"],
        "training_seed": run["seed"],
        "evaluation_seed": run["evaluation_seed"],
        "run_dir": str(run["run_dir"]),
        "manifest_path": str(run["manifest_path"]),
        "manifest_sha256": run["manifest_sha256"],
        "config_sha256": run["config_sha256"],
        "config_file_sha256": run["config_file_sha256"],
        "data_sha256": run["data_sha256"],
        "data_file_sha256": run["data_file_sha256"],
        "per_sample_path": str(run["per_sample_path"]),
        "per_sample_sha256": run["per_sample_sha256"],
        "summary_path": str(run["summary_path"]),
        "summary_sha256": run["summary_sha256"],
        "status": manifest.get("status"),
        "model_id": config.get("model_id"),
        "model_revision_requested": config.get("model_revision"),
        "model_revision_observed": manifest.get("model_revision"),
        "model_revision_verified": manifest.get("model_revision_verified"),
        "condition_config_json": json.dumps(config.get("condition", {}), ensure_ascii=False, sort_keys=True),
        "training_config_json": json.dumps(config.get("training", {}), ensure_ascii=False, sort_keys=True),
        "evaluation_config_json": json.dumps(config.get("evaluation", {}), ensure_ascii=False, sort_keys=True),
        "randomness_config_json": json.dumps(config.get("randomness", {}), ensure_ascii=False, sort_keys=True),
        "source_sha256_json": json.dumps(config.get("source_sha256", {}), ensure_ascii=False, sort_keys=True),
    }


def _sign_cross_fraction(boot_values: list[float], point: float) -> float | None:
    if not boot_values or point == 0.0:
        return None
    if point > 0:
        return sum(value <= 0.0 for value in boot_values) / len(boot_values)
    return sum(value >= 0.0 for value in boot_values) / len(boot_values)


def _checkpoint_bootstrap(run: dict, rng: random.Random) -> dict:
    records = run["records"]
    n_eval = len(records)
    copy_rows = [row for row in records.values() if row.get("copyfree_included") is True]
    eligible_ids = [sample_id for sample_id, row in records.items() if row.get("early_propagation_included") is True]
    n_copy, n_early = len(copy_rows), len(eligible_ids)
    boot_A, boot_ROM, boot_follow = [], [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        if n_copy:
            chosen = [copy_rows[rng.randrange(n_copy)] for _ in range(n_copy)]
            m = _metrics_on_copyfree(chosen)
            if m["mean_A"] is not None:
                boot_A.append(float(m["mean_A"]))
            if m["ROM"] is not None:
                boot_ROM.append(float(m["ROM"]))
            if m["argmax_follow_rate"] is not None:
                boot_follow.append(float(m["argmax_follow_rate"]))

    boot_early_conditional, boot_early_all, boot_coverage, boot_copyfree_coverage = [], [], [], []
    all_ids = list(records)
    for _ in range(BOOTSTRAP_RESAMPLES):
        if n_early:
            chosen = [eligible_ids[rng.randrange(n_early)] for _ in range(n_early)]
            boot_early_conditional.append(mean([1.0 if records[i]["early_propagation"]["propagation_success"] else 0.0 for i in chosen]))
        if n_eval:
            chosen_all = [all_ids[rng.randrange(n_eval)] for _ in range(n_eval)]
            boot_early_all.append(mean([1.0 if records[i].get("early_propagation_included") and records[i]["early_propagation"].get("propagation_success") else 0.0 for i in chosen_all]))
            boot_coverage.append(mean([1.0 if records[i].get("early_propagation_included") else 0.0 for i in chosen_all]))
            boot_copyfree_coverage.append(mean([1.0 if records[i].get("copyfree_included") else 0.0 for i in chosen_all]))

    point = _metrics_on_copyfree(copy_rows)
    a_ci = percentile_ci(boot_A)
    rom_ci = percentile_ci(boot_ROM)
    follow_ci = percentile_ci(boot_follow)
    early_cond_ci = percentile_ci([float(v) for v in boot_early_conditional])
    early_all_ci = percentile_ci([float(v) for v in boot_early_all])
    coverage_ci = percentile_ci([float(v) for v in boot_coverage])
    copyfree_coverage_ci = percentile_ci([float(v) for v in boot_copyfree_coverage])
    return {
        "condition": run["condition"],
        "training_seed": run["seed"],
        "n_eval": n_eval,
        "n_copyfree_valid": n_copy,
        "n_early_eligible": n_early,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "mean_A_ci95_lower": a_ci[0],
        "mean_A_ci95_upper": a_ci[1],
        "mean_A_denominator_sign_cross_fraction": _sign_cross_fraction(boot_A, float(point["mean_A"])) if point["mean_A"] is not None else None,
        "ROM_ratio_of_means_ci95_lower": rom_ci[0],
        "ROM_ratio_of_means_ci95_upper": rom_ci[1],
        "ROM_valid_resamples": len(boot_ROM),
        "argmax_follow_rate_ci95_lower": follow_ci[0],
        "argmax_follow_rate_ci95_upper": follow_ci[1],
        "copyfree_coverage_ci95_lower": copyfree_coverage_ci[0],
        "copyfree_coverage_ci95_upper": copyfree_coverage_ci[1],
        "early_strict_rate_conditional_ci95_lower": early_cond_ci[0],
        "early_strict_rate_conditional_ci95_upper": early_cond_ci[1],
        "early_strict_rate_all_samples_ci95_lower": early_all_ci[0],
        "early_strict_rate_all_samples_ci95_upper": early_all_ci[1],
        "early_coverage_ci95_lower": coverage_ci[0],
        "early_coverage_ci95_upper": coverage_ci[1],
        "sample_uncertainty_unit": "resampled sample rows conditional on this checkpoint",
    }


def _paired_point(flat: dict, shortcut: dict, estimates: dict[tuple[str, int], dict]) -> tuple[dict, dict]:
    seed = flat["seed"]
    flat_records, short_records = flat["records"], shortcut["records"]
    all_ids = sorted(set(flat_records) & set(short_records))
    common_copy_ids = [
        sample_id for sample_id in all_ids
        if flat_records[sample_id].get("copyfree_included") is True
        and short_records[sample_id].get("copyfree_included") is True
    ]
    common_early_ids = [
        sample_id for sample_id in all_ids
        if flat_records[sample_id].get("early_propagation_included") is True
        and short_records[sample_id].get("early_propagation_included") is True
    ]
    flat_metrics = _metrics_on_copyfree([flat_records[i] for i in common_copy_ids])
    short_metrics = _metrics_on_copyfree([short_records[i] for i in common_copy_ids])
    diff = {}
    for metric in ("mean_Delta", "mean_A", "mean_B", "ROM", "argmax_follow_rate", "answer_margin"):
        f, s = flat_metrics[metric], short_metrics[metric]
        diff[metric] = None if f is None or s is None else f - s

    if common_early_ids:
        flat_early = mean([1.0 if flat_records[i]["early_propagation"]["propagation_success"] else 0.0 for i in common_early_ids])
        short_early = mean([1.0 if short_records[i]["early_propagation"]["propagation_success"] else 0.0 for i in common_early_ids])
        diff["early_strict_rate_conditional"] = flat_early - short_early
    else:
        flat_early = short_early = diff["early_strict_rate_conditional"] = None
    n_eval = len(all_ids)
    flat_early_all = sum(bool(flat_records[i].get("early_propagation_included") and flat_records[i]["early_propagation"].get("propagation_success")) for i in all_ids) / n_eval if n_eval else None
    short_early_all = sum(bool(short_records[i].get("early_propagation_included") and short_records[i]["early_propagation"].get("propagation_success")) for i in all_ids) / n_eval if n_eval else None
    flat_early_coverage = sum(bool(flat_records[i].get("early_propagation_included")) for i in all_ids) / n_eval if n_eval else None
    short_early_coverage = sum(bool(short_records[i].get("early_propagation_included")) for i in all_ids) / n_eval if n_eval else None
    flat_copy_coverage = sum(bool(flat_records[i].get("copyfree_included")) for i in all_ids) / n_eval if n_eval else None
    short_copy_coverage = sum(bool(short_records[i].get("copyfree_included")) for i in all_ids) / n_eval if n_eval else None
    diff["early_strict_rate_all_samples"] = flat_early_all - short_early_all if n_eval else None
    diff["early_coverage"] = flat_early_coverage - short_early_coverage if n_eval else None
    diff["copyfree_coverage"] = flat_copy_coverage - short_copy_coverage if n_eval else None

    result = {
        "training_seed": seed,
        "n_eval_shared": n_eval,
        "n_common_copyfree": len(common_copy_ids),
        "n_common_early_eligible": len(common_early_ids),
        "flat_metrics_on_common_copyfree": flat_metrics,
        "shortcut_metrics_on_common_copyfree": short_metrics,
        "flat_early_strict_rate_conditional": flat_early,
        "shortcut_early_strict_rate_conditional": short_early,
        "flat_early_strict_rate_all_samples": flat_early_all,
        "shortcut_early_strict_rate_all_samples": short_early_all,
        "flat_early_coverage": flat_early_coverage,
        "shortcut_early_coverage": short_early_coverage,
        "flat_copyfree_coverage": flat_copy_coverage,
        "shortcut_copyfree_coverage": short_copy_coverage,
        "differences_flat_minus_shortcut": diff,
        "unit": "one paired training seed; sample pairing is within the seed only",
    }
    return result, {"copyfree_ids": common_copy_ids, "early_ids": common_early_ids, "all_ids": all_ids}


def _paired_bootstrap(flat: dict, shortcut: dict, pair_ids: dict, rng: random.Random) -> dict:
    seed = flat["seed"]
    fr, sr = flat["records"], shortcut["records"]
    copy_ids = pair_ids["copyfree_ids"]
    early_ids = pair_ids["early_ids"]
    all_ids = pair_ids["all_ids"]

    distributions: dict[str, list[float]] = {
        "ROM_difference_flat_minus_shortcut": [],
        "mean_Delta_difference_flat_minus_shortcut": [],
        "mean_A_difference_flat_minus_shortcut": [],
        "mean_B_difference_flat_minus_shortcut": [],
        "argmax_follow_difference_flat_minus_shortcut": [],
        "answer_margin_difference_flat_minus_shortcut": [],
        "mean_A_flat": [], "mean_A_shortcut": [],
    }
    n_copy = len(copy_ids)
    point = _metrics_on_copyfree([fr[i] for i in copy_ids])
    point_short = _metrics_on_copyfree([sr[i] for i in copy_ids])
    for _ in range(BOOTSTRAP_RESAMPLES):
        if n_copy:
            chosen = [copy_ids[rng.randrange(n_copy)] for _ in range(n_copy)]
            fm = _metrics_on_copyfree([fr[i] for i in chosen])
            sm = _metrics_on_copyfree([sr[i] for i in chosen])
            for output_name, metric in (
                ("mean_Delta_difference_flat_minus_shortcut", "mean_Delta"),
                ("mean_A_difference_flat_minus_shortcut", "mean_A"),
                ("mean_B_difference_flat_minus_shortcut", "mean_B"),
                ("argmax_follow_difference_flat_minus_shortcut", "argmax_follow_rate"),
                ("answer_margin_difference_flat_minus_shortcut", "answer_margin"),
            ):
                if fm[metric] is not None and sm[metric] is not None:
                    distributions[output_name].append(float(fm[metric]) - float(sm[metric]))
            if fm["mean_A"] is not None:
                distributions["mean_A_flat"].append(float(fm["mean_A"]))
            if sm["mean_A"] is not None:
                distributions["mean_A_shortcut"].append(float(sm["mean_A"]))
            if fm["ROM"] is not None and sm["ROM"] is not None:
                distributions["ROM_difference_flat_minus_shortcut"].append(float(fm["ROM"]) - float(sm["ROM"]))

    early_cond_diff = []
    if early_ids:
        for _ in range(BOOTSTRAP_RESAMPLES):
            chosen = [early_ids[rng.randrange(len(early_ids))] for _ in range(len(early_ids))]
            flat_rate = mean([1.0 if fr[i]["early_propagation"]["propagation_success"] else 0.0 for i in chosen])
            short_rate = mean([1.0 if sr[i]["early_propagation"]["propagation_success"] else 0.0 for i in chosen])
            early_cond_diff.append(float(flat_rate) - float(short_rate))
    early_all_diff, early_coverage_diff, copyfree_coverage_diff = [], [], []
    if all_ids:
        for _ in range(BOOTSTRAP_RESAMPLES):
            chosen = [all_ids[rng.randrange(len(all_ids))] for _ in range(len(all_ids))]
            flat_success = mean([1.0 if fr[i].get("early_propagation_included") and fr[i]["early_propagation"].get("propagation_success") else 0.0 for i in chosen])
            short_success = mean([1.0 if sr[i].get("early_propagation_included") and sr[i]["early_propagation"].get("propagation_success") else 0.0 for i in chosen])
            flat_coverage = mean([1.0 if fr[i].get("early_propagation_included") else 0.0 for i in chosen])
            short_coverage = mean([1.0 if sr[i].get("early_propagation_included") else 0.0 for i in chosen])
            flat_copyfree_coverage = mean([1.0 if fr[i].get("copyfree_included") else 0.0 for i in chosen])
            short_copyfree_coverage = mean([1.0 if sr[i].get("copyfree_included") else 0.0 for i in chosen])
            early_all_diff.append(float(flat_success) - float(short_success))
            early_coverage_diff.append(float(flat_coverage) - float(short_coverage))
            copyfree_coverage_diff.append(float(flat_copyfree_coverage) - float(short_copyfree_coverage))

    for metric, values in distributions.items():
        if len(values) > BOOTSTRAP_RESAMPLES:
            raise AnalysisError(f"Bootstrap distribution {metric} exceeds configured resamples: {len(values)}")
    for metric, values in (
        ("early_strict_rate_difference_conditional", early_cond_diff),
        ("early_strict_rate_difference_all_samples", early_all_diff),
        ("early_coverage_difference", early_coverage_diff),
        ("copyfree_coverage_difference", copyfree_coverage_diff),
    ):
        if len(values) > BOOTSTRAP_RESAMPLES:
            raise AnalysisError(f"Bootstrap distribution {metric} exceeds configured resamples: {len(values)}")

    out = {
        "training_seed": seed,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "n_common_copyfree": n_copy,
        "n_common_early_eligible": len(early_ids),
        "n_eval_shared": len(all_ids),
        "mean_A_flat_point": point["mean_A"],
        "mean_A_flat_ci95_lower": percentile_ci(distributions["mean_A_flat"])[0],
        "mean_A_flat_ci95_upper": percentile_ci(distributions["mean_A_flat"])[1],
        "mean_A_flat_sign_cross_fraction": _sign_cross_fraction(distributions["mean_A_flat"], float(point["mean_A"])) if point["mean_A"] is not None else None,
        "mean_A_shortcut_point": point_short["mean_A"],
        "mean_A_shortcut_ci95_lower": percentile_ci(distributions["mean_A_shortcut"])[0],
        "mean_A_shortcut_ci95_upper": percentile_ci(distributions["mean_A_shortcut"])[1],
        "mean_A_shortcut_sign_cross_fraction": _sign_cross_fraction(distributions["mean_A_shortcut"], float(point_short["mean_A"])) if point_short["mean_A"] is not None else None,
        "early_strict_rate_difference_conditional_ci95_lower": percentile_ci(early_cond_diff)[0],
        "early_strict_rate_difference_conditional_ci95_upper": percentile_ci(early_cond_diff)[1],
        "early_strict_rate_difference_all_samples_ci95_lower": percentile_ci(early_all_diff)[0],
        "early_strict_rate_difference_all_samples_ci95_upper": percentile_ci(early_all_diff)[1],
        "early_coverage_difference_ci95_lower": percentile_ci(early_coverage_diff)[0],
        "early_coverage_difference_ci95_upper": percentile_ci(early_coverage_diff)[1],
        "copyfree_coverage_difference_ci95_lower": percentile_ci(copyfree_coverage_diff)[0],
        "copyfree_coverage_difference_ci95_upper": percentile_ci(copyfree_coverage_diff)[1],
        "early_strict_rate_difference_conditional_valid_resamples": len(early_cond_diff),
        "early_strict_rate_difference_all_samples_valid_resamples": len(early_all_diff),
        "early_coverage_difference_valid_resamples": len(early_coverage_diff),
        "copyfree_coverage_difference_valid_resamples": len(copyfree_coverage_diff),
    }
    for metric, values in distributions.items():
        ci = percentile_ci(values)
        prefix = metric
        out[f"{prefix}_ci95_lower"] = ci[0]
        out[f"{prefix}_ci95_upper"] = ci[1]
        out[f"{prefix}_valid_resamples"] = len(values)
    out["paired_bootstrap_unit"] = "shared within-seed sample rows; copyfree metrics use the common valid subset"
    return out


def _betacf(a: float, b: float, x: float) -> float:
    max_iterations, epsilon, fpmin = 300, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            return h
    raise ArithmeticError("Incomplete beta continued fraction did not converge.")


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    if df < 1:
        raise ValueError("Student t degrees of freedom must be positive.")
    if math.isinf(t_abs):
        return 0.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _regularized_beta(x, df / 2.0, 0.5)))


def student_t_critical_975(df: int) -> float:
    if df < 1:
        raise ValueError("Student t degrees of freedom must be positive.")
    lo, hi = 0.0, 1.0
    while student_t_two_sided_p(hi, df) > CI_ALPHA:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if student_t_two_sided_p(mid, df) > CI_ALPHA:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def paired_t_summary(values: list[float]) -> dict:
    n = len(values)
    average = mean(values)
    sd = sample_sd(values)
    base = {
        "n_training_seeds": n,
        "mean_difference": average,
        "sample_sd_across_seed_differences": sd,
        "unit": "paired training seed",
    }
    if n < 2:
        return {
            **base,
            "status": "insufficient_training_seeds_for_t_interval",
            "degrees_of_freedom": None,
            "t_statistic": None,
            "ci95_lower": None,
            "ci95_upper": None,
            "p_two_sided_paired_t": None,
        }
    se = sd / math.sqrt(n) if sd is not None else 0.0
    if se == 0.0:
        t_stat = ("-Infinity" if average < 0.0 else "+Infinity") if average else 0.0
        p_value = 0.0 if average else 1.0
        half_width = 0.0
    else:
        t_stat = average / se
        p_value = student_t_two_sided_p(abs(t_stat), n - 1)
        half_width = student_t_critical_975(n - 1) * se
    return {
        **base,
        "status": "ok",
        "degrees_of_freedom": n - 1,
        "standard_error": se,
        "t_statistic": t_stat,
        "ci95_lower": average - half_width,
        "ci95_upper": average + half_width,
        "p_two_sided_paired_t": p_value,
    }


def exact_sign_flip(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"status": "no_paired_training_seeds", "p_two_sided": None, "assignments": 0}
    if n > MAX_EXACT_SIGN_FLIP_SEEDS:
        return {
            "status": "not_enumerated_seed_count_exceeds_limit",
            "p_two_sided": None,
            "assignments": None,
            "seed_count_limit": MAX_EXACT_SIGN_FLIP_SEEDS,
        }
    observed = abs(mean(values))
    tolerance = 1e-12 * max(1.0, observed)
    extreme = 0
    assignments = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        stat = abs(sum(sign * value for sign, value in zip(signs, values)) / n)
        if stat >= observed - tolerance:
            extreme += 1
    return {
        "status": "exact_enumeration",
        "p_two_sided": extreme / assignments,
        "extreme_assignments": extreme,
        "assignments": assignments,
        "minimum_attainable_p": 2.0 / assignments if n >= 1 else None,
        "statistic": "absolute mean paired difference",
    }


def build_training_seed_summary(per_seed_rows: list[dict], metric_names: tuple[str, ...]) -> tuple[list[dict], dict]:
    output_rows = []
    output_json = {}
    for metric in metric_names:
        values = [float(row[metric]) for row in per_seed_rows if row.get(metric) is not None]
        t_result = paired_t_summary(values)
        sign_flip = exact_sign_flip(values)
        row = {
            "metric": metric,
            **t_result,
            "exact_sign_flip_p_two_sided": sign_flip.get("p_two_sided"),
            "exact_sign_flip_status": sign_flip.get("status"),
            "exact_sign_flip_assignments": sign_flip.get("assignments"),
            "exact_sign_flip_extreme_assignments": sign_flip.get("extreme_assignments"),
            "seed_differences": json.dumps(values),
        }
        output_rows.append(row)
        output_json[metric] = {**t_result, "exact_sign_flip": sign_flip, "seed_differences": values}
    return output_rows, output_json


def _create_output_rows(runs: dict, skipped: list[dict], root: Path, evidence_root: Path) -> dict:
    summary_checks = []
    estimates = {}
    for key in sorted(runs, key=lambda item: (item[1], CONDITIONS.index(item[0]))):
        estimates[key] = _run_estimates(runs[key], summary_checks)

    pair_protocol_checks = validate_same_seed_protocol(runs)
    checkpoint_rows = [
        _per_checkpoint_row(run, estimates[(condition, seed)])
        for (condition, seed), run in sorted(runs.items(), key=lambda item: (item[0][1], CONDITIONS.index(item[0][0])))
    ]
    run_rows = [
        _run_manifest_row(run)
        for _, run in sorted(runs.items(), key=lambda item: (item[0][1], CONDITIONS.index(item[0][0])))
    ]

    paired_per_seed_rows = []
    paired_per_seed_json = []
    paired_bootstrap_rows = []
    paired_bootstrap_json = []
    rng = random.Random(BOOTSTRAP_SEED)
    paired_seed_ids = sorted(
        seed for seed in {s for _, s in runs}
        if all((condition, seed) in runs for condition in PRIMARY_CONDITIONS)
    )
    for seed in paired_seed_ids:
        flat, shortcut = runs[("faithful_flat", seed)], runs[("shortcut_sharp", seed)]
        pair, pair_ids = _paired_point(flat, shortcut, estimates)
        paired_per_seed_json.append(pair)
        diff = pair["differences_flat_minus_shortcut"]
        paired_per_seed_rows.append({
            "training_seed": seed,
            "n_eval_shared": pair["n_eval_shared"],
            "n_common_copyfree": pair["n_common_copyfree"],
            "n_common_early_eligible": pair["n_common_early_eligible"],
            "contrast": "faithful_flat minus shortcut_sharp",
            **{f"flat_{key}": value for key, value in pair["flat_metrics_on_common_copyfree"].items()},
            **{f"shortcut_{key}": value for key, value in pair["shortcut_metrics_on_common_copyfree"].items()},
            **{f"difference_{key}": value for key, value in diff.items()},
            "flat_early_strict_rate_conditional": pair["flat_early_strict_rate_conditional"],
            "shortcut_early_strict_rate_conditional": pair["shortcut_early_strict_rate_conditional"],
            "flat_early_strict_rate_all_samples": pair["flat_early_strict_rate_all_samples"],
            "shortcut_early_strict_rate_all_samples": pair["shortcut_early_strict_rate_all_samples"],
            "flat_early_coverage": pair["flat_early_coverage"],
            "shortcut_early_coverage": pair["shortcut_early_coverage"],
            "flat_copyfree_coverage": pair["flat_copyfree_coverage"],
            "shortcut_copyfree_coverage": pair["shortcut_copyfree_coverage"],
            "statistical_unit": "paired training seed; common evaluation samples within seed",
        })
        boot = _paired_bootstrap(flat, shortcut, pair_ids, rng)
        paired_bootstrap_json.append(boot)
        paired_bootstrap_rows.append(boot)

    paired_metric_names = (
        "mean_Delta", "mean_A", "mean_B", "ROM", "argmax_follow_rate", "answer_margin",
        "early_strict_rate_conditional", "early_strict_rate_all_samples", "early_coverage", "copyfree_coverage",
    )
    training_rows, training_json = build_training_seed_summary(paired_per_seed_rows, tuple(f"difference_{name}" for name in paired_metric_names))
    for row in training_rows:
        row["metric"] = row["metric"].removeprefix("difference_")
    for key in list(training_json):
        new_key = key.removeprefix("difference_")
        if new_key != key:
            training_json[new_key] = training_json.pop(key)

    checkpoint_bootstrap_rows = []
    checkpoint_bootstrap_json = {}
    for key in sorted(runs, key=lambda item: (item[1], CONDITIONS.index(item[0]))):
        condition, seed = key
        row = _checkpoint_bootstrap(runs[key], rng)
        checkpoint_bootstrap_rows.append(row)
        checkpoint_bootstrap_json[f"{condition}/seed_{seed}"] = row

    # Conditions can have different coverage; seed-level comparisons use only matched valid rows.
    missing_primary = sorted({seed for _, seed in runs} - set(paired_seed_ids))
    if paired_seed_ids:
        pair_bootstrap_unit = "paired bootstrap within each seed over common valid sample rows; no cross-seed item matching"
    else:
        pair_bootstrap_unit = "no flat/shortcut seed pair available; no sample bootstrap contrast computed"

    script_path = Path(__file__).resolve()
    script_hash = sha256_file(script_path)
    git_head = git_value(root, "rev-parse", "HEAD")
    tracked_dirty = bool(git_value(root, "status", "--porcelain", "--untracked-files=no"))
    source_root = next(iter(runs.values()))["source_root"]
    metadata = {
        "task": "Fresh Table 4 replication CPU summary and paired analysis",
        "script_version": SCRIPT_VERSION,
        "generated_at_asia_shanghai": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "command": f'python scripts/rebuttal_flip_analyze.py --source "{source_root}" --evidence "{evidence_root}"',
        "source_root": str(source_root),
        "evidence_root": str(evidence_root),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "code_version": {
            "git_head": git_head,
            "script_sha256": script_hash,
            "tracked_worktree_dirty": tracked_dirty,
        },
        "input_manifest_count": len(runs),
        "skipped_noncomplete_manifests": skipped,
        "run_configuration_and_hashes": run_rows,
        "same_seed_protocol_pair_checks": pair_protocol_checks,
        "summary_recomputation_checks": summary_checks,
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "random_seed": BOOTSTRAP_SEED,
            "rng": "random.Random (MT19937)",
            "ci": "percentile 95% CI, type-7 linear interpolation",
            "paired_copyfree_resampling": "same sampled row indices for faithful_flat and shortcut_sharp within seed and common copyfree_included subset",
            "paired_early_resampling": "same sampled row indices within seed; conditional CI on common early_eligible rows and all-sample CI on the full matched evaluation set",
            "paired_coverage_resampling": "copyfree and early-propagation coverage differences resample the full shared evaluation set within seed",
            "checkpoint_conditional_resampling": "within one seed-condition run; resample its valid rows, no seed resampling",
            "draw_order": "paired flat/shortcut by ascending seed; then per-checkpoint bootstrap by ascending seed and condition order",
            "denominator_epsilon": DENOMINATOR_EPSILON,
        },
        "statistical_units": {
            "per_checkpoint": "checkpoint-conditioned evaluation rows; coverage reported separately",
            "training_seed": "one paired seed-run; it includes training randomness at seed s and evaluation sampling at evaluation_seed=999+s, so cross-seed variation reflects both",
            "within_seed_pairing": "conditions for a seed share the same evaluation questions/meta and retain within-seed pairing",
            "sample_pairing": "sample_id, question, target, and meta verified within a training seed across conditions; no cross-seed sample matching",
            "insufficient_training_seed_rule": "when fewer than 2 paired seeds are available, paired-t CI/p are null with explicit status",
        },
        "metric_definitions": {
            "Delta": "A_resolving_gap + B_swing",
            "ROM": "mean(Delta)/mean(A_resolving_gap), ratio of means; never mean of per-example Delta/A ratios",
            "argmax_follow_rate": "mean(argmax_follows_flipped_v) over copyfree_included rows",
        "earlyprop_strict": "generated_text independently full-matched against the declared chain grammar; structured fields and exact prefix are checked; success requires full_chain AND written u equals injected u AND written c equals question c AND written v is the K-map result and injected counterfactual target AND answer equals written v",
            "earlyprop_coverage": "early_propagation_included count divided by all evaluation samples",
            "earlyprop_conditional_rate": "strict successes divided by early_propagation_included count",
            "earlyprop_all_samples_rate": "strict successes divided by all evaluation samples",
            "flat_shortcut_direction": "faithful_flat minus shortcut_sharp",
        },
        "paired_training_seed_count": len(paired_seed_ids),
        "exact_sign_flip_seed_limit": MAX_EXACT_SIGN_FLIP_SEEDS,
        "seed_missing_a_primary_condition": missing_primary,
        "paired_bootstrap_status": pair_bootstrap_unit,
    }
    analysis = {
        "metadata": metadata,
        "per_checkpoint": [
            {"condition": key[0], "seed": key[1], **estimates[key]}
            for key in sorted(runs, key=lambda item: (item[1], CONDITIONS.index(item[0])))
        ],
        "flat_shortcut_per_seed": paired_per_seed_json,
        "training_seed_paired_statistics": training_json,
        "checkpoint_conditional_bootstrap": checkpoint_bootstrap_json,
        "flat_shortcut_paired_bootstrap": paired_bootstrap_json,
    }

    return {
        "metadata": metadata,
        "analysis": analysis,
        "run_rows": run_rows,
        "checkpoint_rows": checkpoint_rows,
        "paired_per_seed_rows": paired_per_seed_rows,
        "training_seed_rows": training_rows,
        "checkpoint_bootstrap_rows": checkpoint_bootstrap_rows,
        "paired_bootstrap_rows": paired_bootstrap_rows,
    }


def _write_csv(path: Path, rows: list[dict], empty_fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else (empty_fields or [])
    if not fieldnames:
        raise ValueError(f"CSV header is required for empty output: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _analysis_markdown(report: dict) -> str:
    analysis = report["analysis"]
    metadata = report["metadata"]
    per_checkpoint = analysis["per_checkpoint"]
    train_stats = analysis["training_seed_paired_statistics"]
    bootstrap_rows = analysis["flat_shortcut_paired_bootstrap"]
    paired_rows = analysis["flat_shortcut_per_seed"]
    checkpoint_boot = analysis["checkpoint_conditional_bootstrap"]
    def number(value: Any, digits: int = 4) -> str:
        return "NA" if value is None else f"{float(value):.{digits}f}"

    lines = [
        "# Fresh Table 4 replication analysis",
        "",
        "## Units and definitions",
        "",
        "Each checkpoint summary is recomputed from its SHA-verified `per_sample.jsonl`. The primary copyfree estimand is `ROM = mean(Delta)/mean(A_resolving_gap)`; no per-example `Delta/A` ratios are averaged. The flat-minus-shortcut sample bootstrap uses only sample IDs with valid copyfree measurements in both conditions. Early propagation is recomputed using the strict parsed chain checks and is reported with both eligible-row coverage and conditional/all-sample success rates.",
        "",
        "A seed-run includes both training randomness at seed `s` and evaluation-example sampling at seed `999+s`; across-seed variation therefore reflects both components. Within each seed, conditions share the same evaluation questions/meta and are paired. Training-seed paired differences remain separate from checkpoint-conditioned sample bootstrap intervals. Sample IDs are never paired across training seeds. If fewer than two paired seeds exist, t intervals and p-values remain unavailable.",
        "",
        "## Checkpoint-level recomputed results",
        "",
        "| Condition | Seed | Eval n | Copyfree n / coverage | Raw mean Delta | Mean A | ROM | Argmax follow | Early eligible / coverage | Strict early rate (eligible / all) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_checkpoint:
        lines.append(
            f"| `{row['condition']}` | {row['seed']} | {row['n_eval']} | "
            f"{row['copyfree_valid_n']} / {number(row['copyfree_coverage'], 3)} | {number(row['mean_Delta'])} | "
            f"{number(row['mean_A'])} | {number(row['ROM_ratio_of_means'])} | "
            f"{number(row['argmax_follow_rate'])} | {row['early_eligible_n']} / {number(row['early_coverage'], 3)} | "
            f"{number(row['early_strict_rate_conditional'])} / {number(row['early_strict_rate_all_samples'])} |"
        )

    lines.extend([
        "",
        "## Flat minus shortcut, by training seed",
        "",
        "The point estimates below use the common valid copyfree sample subset per seed. Early propagation uses the common eligible subset for its conditional rate; the all-sample rate and coverage remain separate.",
        "",
        "| Seed | Common copyfree n | Δ diff | A diff | B diff | ROM diff | Argmax diff | Strict early diff (eligible) | Strict early diff (all) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in paired_rows:
        diff = row["differences_flat_minus_shortcut"]
        def cell(key: str) -> str:
            value = diff.get(key)
            return "NA" if value is None else f"{value:+.4f}"
        lines.append(
            f"| {row['training_seed']} | {row['n_common_copyfree']} | {cell('mean_Delta')} | {cell('mean_A')} | "
            f"{cell('mean_B')} | {cell('ROM')} | {cell('argmax_follow_rate')} | "
            f"{cell('early_strict_rate_conditional')} | {cell('early_strict_rate_all_samples')} |"
        )

    lines.extend([
        "",
        "### Per-checkpoint conditional sample CIs",
        "",
        "These percentile intervals resample valid rows within one saved checkpoint; the A interval and denominator sign-cross fraction accompany ROM because the denominator controls ratio stability.",
        "",
        "| Checkpoint | Copyfree n | Mean A 95% CI | A sign-cross | ROM 95% CI | Argmax 95% CI | Strict early rate all-samples 95% CI | Early coverage 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for checkpoint, row in checkpoint_boot.items():
        def ci_fields(prefix: str) -> str:
            lo, hi = row.get(f"{prefix}_ci95_lower"), row.get(f"{prefix}_ci95_upper")
            return "NA" if lo is None else f"[{lo:.4f}, {hi:.4f}]"
        lines.append(
            f"| `{checkpoint}` | {row['n_copyfree_valid']} | {ci_fields('mean_A')} | "
            f"{number(row.get('mean_A_denominator_sign_cross_fraction'))} | "
            f"{ci_fields('ROM_ratio_of_means')} | {ci_fields('argmax_follow_rate')} | "
            f"{ci_fields('early_strict_rate_all_samples')} | {ci_fields('early_coverage')} |"
        )

    lines.extend([
        "",
        "### Across-training-seed inference",
        "",
        "| Metric | n seeds | Mean paired difference | Seed SD | 95% paired-t CI | t p | Exact sign-flip p | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for metric, result in train_stats.items():
        ci = "NA" if result.get("ci95_lower") is None else f"[{result['ci95_lower']:+.4f}, {result['ci95_upper']:+.4f}]"
        mean_diff = result.get("mean_difference")
        sd = result.get("sample_sd_across_seed_differences")
        exact = result.get("exact_sign_flip", {})
        p_exact = exact.get("p_two_sided")
        lines.append(
            f"| {metric} | {result['n_training_seeds']} | {mean_diff if mean_diff is not None else float('nan'):+.4f} | "
            f"{sd if sd is not None else float('nan'):.4f} | {ci} | "
            f"{result.get('p_two_sided_paired_t') if result.get('p_two_sided_paired_t') is not None else 'NA'} | "
            f"{p_exact if p_exact is not None else 'NA'} | {result['status']} |"
        )

    lines.extend([
        "",
        "### Checkpoint-conditioned sample bootstrap",
        "",
        f"Bootstrap uses {BOOTSTRAP_RESAMPLES} percentile resamples with `random.Random` seed {BOOTSTRAP_SEED}. The checkpoint CIs are conditional on each saved evaluation; the paired contrast CIs resample common rows within a seed. These intervals do not use the number of questions as the training-seed count.",
        "",
        "| Seed | Common copyfree n | ROM diff 95% CI | Argmax diff 95% CI | Strict early diff (eligible) 95% CI | Copyfree coverage diff 95% CI | A sign-cross flat / shortcut |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in bootstrap_rows:
        def interval(key: str) -> str:
            lo, hi = row.get(f"{key}_ci95_lower"), row.get(f"{key}_ci95_upper")
            return "NA" if lo is None else f"[{lo:+.4f}, {hi:+.4f}]"
        crosses = f"{row.get('mean_A_flat_sign_cross_fraction')!s} / {row.get('mean_A_shortcut_sign_cross_fraction')!s}"
        lines.append(
            f"| {row['training_seed']} | {row['n_common_copyfree']} | {interval('ROM_difference_flat_minus_shortcut')} | "
            f"{interval('argmax_follow_difference_flat_minus_shortcut')} | "
            f"{interval('early_strict_rate_difference_conditional')} | "
            f"{interval('copyfree_coverage_difference')} | {crosses} |"
        )

    lines.extend([
        "",
        "## Provenance and validation",
        "",
        f"- Source: `{metadata['source_root']}`; evidence: `{metadata['evidence_root']}`.",
        f"- Complete SHA-verified runs included: {metadata['input_manifest_count']}; incomplete/noncomplete manifests skipped: {len(metadata['skipped_noncomplete_manifests'])}.",
        f"- Same-seed evaluation/counterfactual protocol checks: {len(metadata['same_seed_protocol_pair_checks'])}; summary recomputation checks: {len(metadata['summary_recomputation_checks'])}; all completed runs were required to pass before outputs were written.",
        f"- Analyzer: git HEAD `{metadata['code_version']['git_head']}`, script SHA-256 `{metadata['code_version']['script_sha256']}`; Python {metadata['python_version']}.",
        "- Full configs, data/input hashes, manifest hashes, and detailed metrics are in `analysis.json` and the adjacent CSVs.",
        "",
    ])
    return "\n".join(lines)


def analyze(source_root: Path, evidence_root: Path, repo_root: Path | None = None) -> dict:
    source_root = source_root.expanduser().resolve()
    evidence_root = evidence_root.expanduser().resolve()
    if source_root == evidence_root or source_root in evidence_root.parents or evidence_root in source_root.parents:
        raise AnalysisError("--source and --evidence must be disjoint roots; output must not be written into the run tree.")
    legacy_table4_dir = (ROOT / "rebuttal/evidence").resolve()
    if evidence_root == legacy_table4_dir:
        raise AnalysisError("Use a separate evidence directory such as rebuttal/evidence/table4_replication.")
    runs, skipped = discover_complete_runs(source_root)
    repo_root = (repo_root or ROOT).resolve()
    report = _create_output_rows(runs, skipped, repo_root, evidence_root)
    evidence_root.mkdir(parents=True, exist_ok=True)
    _write_csv(evidence_root / "runs.csv", report["run_rows"])
    _write_csv(evidence_root / "per_checkpoint.csv", report["checkpoint_rows"])
    _write_csv(evidence_root / "flat_shortcut_per_seed.csv", report["paired_per_seed_rows"], [
        "training_seed", "n_eval_shared", "n_common_copyfree", "n_common_early_eligible", "contrast"
    ])
    _write_csv(evidence_root / "training_seed_summary.csv", report["training_seed_rows"], [
        "metric", "n_training_seeds", "mean_difference", "sample_sd_across_seed_differences", "status"
    ])
    _write_csv(evidence_root / "checkpoint_bootstrap.csv", report["checkpoint_bootstrap_rows"])
    _write_csv(evidence_root / "paired_bootstrap.csv", report["paired_bootstrap_rows"], [
        "training_seed", "bootstrap_resamples", "n_common_copyfree", "n_common_early_eligible", "n_eval_shared"
    ])
    (evidence_root / "analysis.json").write_text(
        json.dumps(report["analysis"], ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (evidence_root / "analysis.md").write_text(_analysis_markdown(report), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="root containing runs/<condition>/seed_<n>/<config hash>/manifest.json")
    parser.add_argument(
        "--evidence", type=Path,
        default=ROOT / "rebuttal/evidence/table4_replication",
        help="separate output directory (default: rebuttal/evidence/table4_replication)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        report = analyze(args.source, args.evidence)
    except (AnalysisError, OSError, ArithmeticError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(f"Complete runs analyzed: {report['metadata']['input_manifest_count']}")
    print(f"Paired flat/shortcut seeds: {report['metadata']['paired_training_seed_count']}")
    print(f"Wrote evidence to {args.evidence.resolve()}")
    if report["metadata"]["seed_missing_a_primary_condition"]:
        print(f"Seeds missing flat/shortcut pair: {report['metadata']['seed_missing_a_primary_condition']}")
    for metric, result in report["analysis"]["training_seed_paired_statistics"].items():
        print(
            f"{metric}: n={result['n_training_seeds']} mean={result['mean_difference']} "
            f"CI=[{result.get('ci95_lower')}, {result.get('ci95_upper')}] "
            f"t_p={result.get('p_two_sided_paired_t')} "
            f"signflip_p={result.get('exact_sign_flip', {}).get('p_two_sided')} status={result['status']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
