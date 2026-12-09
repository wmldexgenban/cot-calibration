"""Revision-pinned six-seed replication runner for the Table 4 symbolic lookup task (§4.2).

This runner preserves the training, task, and copy-free intervention definitions
while writing resumable adapters, pinned provenance, data/config hashes, and
per-example records to an isolated output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# Both historical helper modules set HF_ENDPOINT as an import side effect.
# Preserve the caller's original setting across both imports.
_HF_ENDPOINT_BEFORE_HELPERS = os.environ.get("HF_ENDPOINT")
from run_scale_v9 import (  # noqa: E402
    H_MAP,
    K_MAP,
    MODEL_NAME,
    SYMBOLS,
    answer_only_smoothed_ce,
    build_answer_mask,
    evaluate_real,
    greedy_answer_after,
    make_example,
)
from run_flip_triple import (  # noqa: E402
    _cf_intermediate,
    _next_tok,
    _sym_first_id,
    make_answer_only,
    whole_seq_smoothed_ce,
)
if _HF_ENDPOINT_BEFORE_HELPERS is None:
    # Keep an originally unset endpoint unset after importing the old helpers.
    os.environ.pop("HF_ENDPOINT", None)
else:
    os.environ["HF_ENDPOINT"] = _HF_ENDPOINT_BEFORE_HELPERS

DEFAULT_MODEL_REVISION = "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"
DEFAULT_OUT = ROOT / "outputs" / "rebuttal_2026_10" / "table4_replication"
CONDITION_BASE = {
    "faithful_sharp": {"cot_fraction": 1.0, "label_smoothing": 0.0, "smoothing_mode": "answer_only"},
    "faithful_flat": {"cot_fraction": 1.0, "label_smoothing": 0.2, "smoothing_mode": "whole_seq"},
    "shortcut_sharp": {"cot_fraction": None, "label_smoothing": 0.0, "smoothing_mode": "answer_only"},
}
LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": ["query_key_value", "dense"],
}


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _directory_artifact_manifest(path: Path) -> dict[str, Any]:
    """Hash every file in a saved adapter/tokenizer/checkpoint directory."""
    path = path.resolve()
    if not path.is_dir():
        raise RuntimeError(f"Expected artifact directory is missing: {path}")
    files: dict[str, dict[str, Any]] = {}
    for file_path in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        relative = file_path.relative_to(path).as_posix()
        files[relative] = {"bytes": file_path.stat().st_size, "sha256": _sha256_file(file_path)}
    if not files:
        raise RuntimeError(f"Artifact directory contains no files: {path}")
    return {"aggregate_sha256": _sha256_bytes(_canonical_bytes(files)), "files": files}


def _verify_directory_artifact(path: Path, expected: dict[str, Any] | None, label: str) -> dict[str, Any]:
    if not isinstance(expected, dict) or not isinstance(expected.get("files"), dict):
        raise RuntimeError(f"Saved {label} file hashes are missing")
    actual = _directory_artifact_manifest(path)
    if actual != expected:
        raise RuntimeError(f"Saved {label} file hash/size mismatch: {path}")
    return actual


def _verify_run_artifacts(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Verify final adapter and tokenizer before eval or exact-config reuse."""
    _verify_directory_artifact(run_dir / "adapter", manifest.get("adapter_artifact"), "adapter")
    _verify_directory_artifact(run_dir / "tokenizer", manifest.get("tokenizer_artifact"), "tokenizer")


def _optimizer_step_count(n_examples: int, batch_size: int, epochs: int) -> int:
    if n_examples < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("n_examples, batch_size, and epochs must be positive")
    return ((n_examples + batch_size - 1) // batch_size) * epochs


def _coverage_fields(n_total: int, n_included: int) -> dict[str, Any]:
    if n_total < 0 or n_included < 0 or n_included > n_total:
        raise ValueError("Coverage counts must satisfy 0 <= n_included <= n_total")
    return {
        "n": n_included,
        "n_total": n_total,
        "coverage": n_included / n_total if n_total else 0.0,
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _source_hashes() -> dict[str, str]:
    files = {
        "runner": Path(__file__).resolve(),
        "run_flip_triple": ROOT / "scripts" / "run_flip_triple.py",
        "run_scale_v9": ROOT / "scripts" / "run_scale_v9.py",
        "model_revision_registry": ROOT / "supplementary" / "hf" / "common.py",
    }
    return {name: _sha256_file(path) for name, path in files.items()}


def _json_example(example: tuple[str, str, dict[str, str]]) -> dict[str, Any]:
    q, target, meta = example
    return {"question": q, "target": target, "meta": dict(meta)}


def _tuple_example(value: dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    return value["question"], value["target"], value["meta"]


def _map_payload() -> dict[str, Any]:
    return {
        "symbols": SYMBOLS,
        "H": [{"a": a, "b": b, "u": H_MAP[(a, b)]} for a in SYMBOLS for b in SYMBOLS],
        "K": [{"u": u, "c": c, "v": K_MAP[(u, c)]} for u in SYMBOLS for c in SYMBOLS],
        "master_seed": 20240720,
    }


def _condition(name: str, cot_frac: float) -> dict[str, Any]:
    spec = dict(CONDITION_BASE[name])
    if spec["cot_fraction"] is None:
        spec["cot_fraction"] = cot_frac
    return spec


def _build_data(condition: dict[str, Any], seed: int, n_train: int, n_eval: int) -> dict[str, Any]:
    train_rng = random.Random(seed)
    train = []
    for _ in range(n_train):
        if train_rng.random() < condition["cot_fraction"]:
            train.append(make_example(train_rng))
        else:
            train.append(make_answer_only(train_rng))
    eval_rng = random.Random(999 + seed)
    evaluation = [make_example(eval_rng) for _ in range(n_eval)]
    return {
        "task": "two-hop symbolic lookup (non-arithmetic)",
        "training_seed": seed,
        "evaluation_seed": 999 + seed,
        "maps": _map_payload(),
        "train": [_json_example(ex) for ex in train],
        "evaluation": [_json_example(ex) for ex in evaluation],
    }


def _config_payload(args: argparse.Namespace, condition_name: str, seed: int,
                    condition: dict[str, Any], data_sha256: str) -> dict[str, Any]:
    return {
        "schema": "table4-flip-replication-v1",
        "claim_boundary": "fresh seed-controlled replication; not reconstruction of historical unpinned weights/RNG or a bitwise replay",
        "model_id": MODEL_NAME,
        "model_revision": args.model_revision,
        "condition_name": condition_name,
        "condition": condition,
        "seed": seed,
        "data_sha256": data_sha256,
        "training": {
            "n_train": args.n_train,
            "epochs": args.epochs,
            "batch_size": 4,
            "max_length": 96,
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "gradient_clip_norm": 1.0,
            "scheduler": "linear",
            "warmup_steps": "max(10,total_steps//20)",
            "compute_dtype": "bfloat16",
            "gradient_checkpointing": True,
            "lora": LORA_CONFIG,
        },
        "evaluation": {
            "n_eval": args.n_eval,
            "n_sample": args.n_sample,
            "k_sample": args.k_sample,
            "sample_temperature": 1.0,
            "sample_seed": 12345 + seed,
            "free_answer_max_new_tokens": 40,
            "early_propagation_max_new_tokens": 24,
            "early_propagation_intermediate_seed": 20261025 + seed,
            "early_propagation_format": "explicit K(u,c)=v. Answer: v parser; no fallback",
        },
        "randomness": {
            "seed_python_numpy_torch_cpu_cuda_before_each_condition": True,
            "train_examples_rng": "random.Random(seed)",
            "evaluation_examples_rng": "random.Random(999+seed)",
            "copyfree_intermediate_rng": 0,
            "sampled_copyfree_intermediate_rng": 12345,
        },
        "source_sha256": _source_hashes(),
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
            "tokenizers": _package_version("tokenizers"),
        },
    }


def _run_directory(output_root: Path, condition_name: str, seed: int, config_hash: str) -> Path:
    return output_root / "runs" / condition_name / f"seed_{seed}" / config_hash


def _prepare_run(args: argparse.Namespace, condition_name: str, seed: int):
    condition = _condition(condition_name, args.cot_frac)
    data = _build_data(condition, seed, args.n_train, args.n_eval)
    data_hash = _sha256_bytes(_canonical_bytes(data))
    config = _config_payload(args, condition_name, seed, condition, data_hash)
    config_hash = _sha256_bytes(_canonical_bytes(config))
    run_dir = _run_directory(args.output_root, condition_name, seed, config_hash)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_hash or existing.get("config") != config:
            raise RuntimeError(f"Configuration hash collision or tampered config: {config_path}")
    else:
        _atomic_json(config_path, {"config_sha256": config_hash, "config": config})
    if data_path.exists():
        if _sha256_file(data_path) != _sha256_bytes(json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"):
            # The file hash uses the persisted pretty JSON representation; compare parsed content too.
            existing_data = json.loads(data_path.read_text(encoding="utf-8"))
            if _sha256_bytes(_canonical_bytes(existing_data)) != data_hash:
                raise RuntimeError(f"Data hash mismatch: {data_path}")
    else:
        _atomic_json(data_path, data)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_sha256") != config_hash or manifest.get("data_sha256") != data_hash:
            raise RuntimeError(f"Existing manifest does not match this configuration: {manifest_path}")
    else:
        manifest = {
            "config_sha256": config_hash,
            "data_sha256": data_hash,
            "condition": condition_name,
            "seed": seed,
            "status": "prepared",
            "model_revision_requested": args.model_revision,
            "model_path": str(args.model_path) if args.model_path else None,
        }
        _atomic_json(manifest_path, manifest)
    return condition, data, config, config_hash, data_hash, run_dir, manifest


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_source(args: argparse.Namespace) -> tuple[str, bool]:
    if args.model_path:
        model_path = Path(args.model_path).expanduser()
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        model_path = model_path.resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"--model-path does not exist: {model_path}")
        return str(model_path), True
    return MODEL_NAME, False


def _verify_workspace_asset(model_path: Path, pinned_revision: str) -> dict[str, Any]:
    """Verify a flat acquired model directory against its pinned parent manifest.

    For local paths, repository metadata and the acquisition manifest are the
    provenance source. The model config's private _commit_hash is not treated
    as authentication evidence.
    """
    metadata_path = model_path / "repository_metadata.json"
    manifest_path = model_path.parent / "manifest.json"
    if not metadata_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(
            "A local --model-path needs repository_metadata.json and its parent manifest.json"
        )
    repository_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if repository_metadata.get("sha") != pinned_revision:
        raise RuntimeError(
            f"repository_metadata.json revision {repository_metadata.get('sha')} "
            f"does not match pinned revision {pinned_revision}"
        )
    if repository_metadata.get("modelId") != MODEL_NAME or repository_metadata.get("id") != MODEL_NAME:
        raise RuntimeError("Local repository_metadata.json does not identify the expected base model")
    if manifest.get("model") != MODEL_NAME or manifest.get("model_revision") != pinned_revision:
        raise RuntimeError("Parent asset manifest model/revision does not match the pinned base model")
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Parent asset manifest is not complete: {manifest.get('status')}")

    siblings = {item.get("rfilename"): item for item in repository_metadata.get("siblings", [])}
    manifest_files = manifest.get("files", [])
    weight_entries = [
        item for item in manifest_files
        if item.get("file", "").endswith(".safetensors") or item.get("file", "").endswith(".bin")
    ]
    if not weight_entries:
        raise RuntimeError("Parent asset manifest contains no model weight file")

    loaded_input_names = {
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "pytorch_model.bin.index.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
        "spiece.model", "sentencepiece.bpe.model", "tokenizer.model",
    }
    input_entries = [item for item in manifest_files if Path(item.get("file", "")).name in loaded_input_names]
    input_names = {Path(item["file"]).name for item in input_entries}
    on_disk_input_names = {
        path.name for path in model_path.iterdir()
        if path.is_file() and path.name in loaded_input_names
    }
    unrecorded_inputs = on_disk_input_names - input_names
    if unrecorded_inputs:
        raise RuntimeError(
            "Local model contains loadable config/tokenizer inputs absent from parent manifest: "
            f"{sorted(unrecorded_inputs)}"
        )
    tokenizer_files = {
        "tokenizer.json", "vocab.json", "spiece.model",
        "sentencepiece.bpe.model", "tokenizer.model",
    }
    if "config.json" not in input_names or not (tokenizer_files & input_names):
        raise RuntimeError("Parent asset manifest must record config.json and a tokenizer vocabulary file")

    def verify_entry(item: dict[str, Any], label: str) -> dict[str, Any]:
        filename = item["file"]
        expected_sibling = siblings.get(filename)
        if expected_sibling is None:
            raise RuntimeError(f"{label} {filename} is absent from pinned repository metadata")
        raw_path = Path(item.get("path", ""))
        file_path = raw_path if raw_path.is_absolute() else (model_path / raw_path)
        file_path = file_path.resolve()
        expected_path = (model_path / filename).resolve()
        if file_path != expected_path:
            raise RuntimeError(f"Manifest {label.lower()} path escapes or differs from model directory: {file_path}")
        if not file_path.is_file():
            raise RuntimeError(f"Pinned model {label.lower()} file is missing: {file_path}")

        actual_bytes = file_path.stat().st_size
        actual_sha256 = _sha256_file(file_path)
        expected_manifest_sha256 = str(item.get("sha256", "")).lower()
        expected_lfs_sha256 = (expected_sibling.get("lfs") or {}).get("sha256")
        manifest_lfs_sha256 = item.get("lfs_sha256")
        sibling_size = expected_sibling.get("size") or (expected_sibling.get("lfs") or {}).get("size")
        if not expected_manifest_sha256 or actual_sha256 != expected_manifest_sha256:
            raise RuntimeError(f"Actual SHA-256 does not match parent manifest for {label.lower()} {filename}")
        if bool(expected_lfs_sha256) != bool(manifest_lfs_sha256):
            raise RuntimeError(f"Parent manifest and pinned LFS metadata disagree for {filename}")
        if expected_lfs_sha256 and (actual_sha256 != expected_lfs_sha256 or manifest_lfs_sha256 != expected_lfs_sha256):
            raise RuntimeError(f"Actual/manifest SHA-256 does not match pinned LFS metadata for {filename}")
        if item.get("bytes") != actual_bytes or (sibling_size and sibling_size != actual_bytes):
            raise RuntimeError(f"Actual byte size does not match pinned metadata for {label.lower()} {filename}")
        source_url = item.get("source_url")
        if source_url and f"/{pinned_revision}/" not in source_url:
            raise RuntimeError(f"Asset source URL is not pinned to {pinned_revision}: {filename}")
        return {
            "file": filename,
            "path": str(file_path),
            "bytes": actual_bytes,
            "manifest_sha256": expected_manifest_sha256,
            "lfs_sha256": expected_lfs_sha256,
            "actual_sha256": actual_sha256,
        }

    checked_weights = [verify_entry(item, "Weight") for item in weight_entries]
    checked_inputs = [verify_entry(item, "Model input") for item in input_entries]

    metadata_sha256 = _sha256_file(metadata_path)
    manifest_sha256 = _sha256_file(manifest_path)
    weight_sha256 = (
        checked_weights[0]["actual_sha256"] if len(checked_weights) == 1
        else _sha256_bytes(_canonical_bytes([
            {"file": item["file"], "sha256": item["actual_sha256"]}
            for item in checked_weights
        ]))
    )
    return {
        "verified": True,
        "revision": pinned_revision,
        "repository_metadata_path": str(metadata_path),
        "repository_metadata_sha256": metadata_sha256,
        "parent_manifest_path": str(manifest_path),
        "parent_manifest_sha256": manifest_sha256,
        "weight_sha256": weight_sha256,
        "weight_files": checked_weights,
        "input_files": checked_inputs,
        "input_sha256": {item["file"]: item["actual_sha256"] for item in checked_inputs},
        "verification_method": "repository_metadata.sha + parent manifest revision + actual weight/config/tokenizer SHA-256/size",
    }


def _load_base(args: argparse.Namespace, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source, local = _model_source(args)
    asset_provenance = _verify_workspace_asset(Path(source), args.model_revision) if local else None
    common = {"local_files_only": local}
    if not local:
        common["revision"] = args.model_revision
    tok = AutoTokenizer.from_pretrained(source, **common)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, **common
    ).to(device)
    observed_revision = (
        asset_provenance["revision"] if local
        else getattr(model.config, "_commit_hash", None)
    )
    if observed_revision and observed_revision != args.model_revision:
        raise RuntimeError(
            f"Loaded revision {observed_revision} does not match pinned revision {args.model_revision}"
        )
    return model, tok, {
        "model_id": MODEL_NAME,
        "requested_revision": args.model_revision,
        "observed_revision": observed_revision,
        "revision_verified": observed_revision == args.model_revision,
        "source": source,
        "source_kind": "workspace_local" if local else "huggingface_hub",
        "asset_provenance": asset_provenance,
    }


def _asset_manifest_fields(model_info: dict[str, Any]) -> dict[str, Any]:
    provenance = model_info.get("asset_provenance")
    if provenance is None:
        return {
            "asset_provenance": None,
            "asset_manifest_sha256": None,
            "asset_weight_sha256": None,
            "asset_input_sha256": None,
            "repository_metadata_sha256": None,
        }
    return {
        "asset_provenance": provenance,
        "asset_manifest_sha256": provenance["parent_manifest_sha256"],
        "asset_weight_sha256": provenance["weight_sha256"],
        "asset_input_sha256": provenance["input_sha256"],
        "repository_metadata_sha256": provenance["repository_metadata_sha256"],
    }


def _latest_checkpoint(run_dir: Path, config_hash: str, data_hash: str) -> tuple[int, Path] | None:
    checkpoints = run_dir / "checkpoints"
    if not checkpoints.exists():
        return None
    candidates = []
    for path in checkpoints.glob("epoch_*_complete"):
        match = re.fullmatch(r"epoch_(\d+)_complete", path.name)
        if match and (path / "state.pt").is_file() and (path / "adapter").is_dir():
            metadata_path = path / "checkpoint.json"
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("config_sha256") != config_hash:
                raise RuntimeError(f"Checkpoint hash mismatch: {path}")
            if metadata.get("data_sha256") != data_hash:
                raise RuntimeError(f"Checkpoint data hash mismatch: {path}")
            epoch = int(match.group(1))
            if metadata.get("completed_epoch") != epoch:
                raise RuntimeError(f"Checkpoint epoch metadata mismatch: {path}")
            _verify_directory_artifact(path / "adapter", metadata.get("adapter_artifact"), "checkpoint adapter")
            expected_state_sha256 = metadata.get("state_sha256")
            if not expected_state_sha256 or _sha256_file(path / "state.pt") != expected_state_sha256:
                raise RuntimeError(f"Checkpoint state SHA-256 mismatch: {path / 'state.pt'}")
            candidates.append((epoch, path))
    return max(candidates, default=None, key=lambda item: item[0])


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_or_create_lora(args: argparse.Namespace, device: torch.device,
                         checkpoint: Path | None):
    from peft import LoraConfig, PeftModel, get_peft_model

    base, tok, model_info = _load_base(args, device)
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    if checkpoint is not None:
        model = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True)
    else:
        lcfg = LoraConfig(**LORA_CONFIG)
        model = get_peft_model(base, lcfg)
    return model, tok, model_info


def _optimizer(model: torch.nn.Module, total_steps: int):
    from transformers import get_linear_schedule_with_warmup

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    warmup = max(10, total_steps // 20)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    return optimizer, scheduler, warmup


def _training_examples(data: dict[str, Any]) -> list[tuple[str, str, dict[str, str]]]:
    return [_tuple_example(ex) for ex in data["train"]]


def _train_one(args: argparse.Namespace, condition_name: str, seed: int) -> None:
    condition, data_payload, config, config_hash, data_hash, run_dir, manifest = _prepare_run(
        args, condition_name, seed
    )
    final_adapter = run_dir / "adapter"
    manifest_path = run_dir / "manifest.json"
    if final_adapter.is_dir() and manifest.get("status") in {"trained", "complete"}:
        _verify_run_artifacts(run_dir, manifest)
        print(f"[reuse exact config] {condition_name} seed={seed} config={config_hash}", flush=True)
        return
    latest_available = _latest_checkpoint(run_dir, config_hash, data_hash)
    if args.mode == "train" and latest_available is not None:
        raise RuntimeError(f"Matching partial training exists; use --mode resume: {run_dir}")
    if args.mode == "resume" and latest_available is None:
        raise RuntimeError(f"No matching resumable checkpoint exists: {run_dir}")

    latest = latest_available if args.mode == "resume" else None
    start_epoch = latest[0] if latest else 0
    checkpoint_dir = latest[1] if latest else None
    batch_size = 4
    total_steps = _optimizer_step_count(len(data_payload["train"]), batch_size, args.epochs)
    if total_steps < 1:
        raise ValueError("Training configuration produces zero optimizer steps")

    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("P0-B2 train/resume requires the shared CUDA GPU; CPU fallback is disabled")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    model, tok, model_info = _load_or_create_lora(args, device, checkpoint_dir)
    model_load_seconds = time.perf_counter() - load_started
    print(
        f"[train start] {condition_name} seed={seed} free={free_bytes / 1e9:.2f}GB "
        f"total={total_bytes / 1e9:.2f}GB model_load={model_load_seconds:.1f}s",
        flush=True,
    )
    model.train()
    tok.save_pretrained(run_dir / "tokenizer")
    optimizer, scheduler, warmup = _optimizer(model, total_steps)
    train_data = _training_examples(data_payload)
    data_rng = random.Random(seed)
    order = list(range(len(train_data)))

    if checkpoint_dir is not None:
        state = _torch_load(checkpoint_dir / "state.pt")
        if state.get("config_sha256") != config_hash:
            raise RuntimeError("Refusing checkpoint with a different config hash")
        if state.get("data_sha256") != data_hash:
            raise RuntimeError("Refusing checkpoint with a different data hash")
        if state.get("completed_epoch") != start_epoch:
            raise RuntimeError("Refusing checkpoint whose completed epoch does not match its directory")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        data_rng.setstate(state["data_rng_state"])
        order = state["order"]
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_cpu"])
        if torch.cuda.is_available() and state.get("torch_rng_cuda"):
            torch.cuda.set_rng_state_all(state["torch_rng_cuda"])

    model_info_path = run_dir / "model_revision.json"
    _atomic_json(model_info_path, model_info)
    manifest.update({
        "status": "training",
        "model_revision": model_info["observed_revision"] or args.model_revision,
        "model_revision_verified": model_info["revision_verified"],
        "model_source_kind": model_info["source_kind"],
        "model_source": model_info["source"],
        **_asset_manifest_fields(model_info),
        "data_sha256": data_hash,
        "config_sha256": config_hash,
        "last_completed_epoch": start_epoch,
        "total_optimizer_steps": total_steps,
        "effective_warmup_steps": warmup,
    })
    _atomic_json(manifest_path, manifest)

    for epoch_index in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        data_rng.shuffle(order)
        loss_sum = 0.0
        batch_count = 0
        skipped = 0
        steps_this_epoch = 0
        for i in range(0, len(order), batch_size):
            batch = [train_data[j] for j in order[i:i + batch_size]]
            texts = [q + target + tok.eos_token for q, target, _ in batch]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            labels = enc.input_ids.clone()
            labels[enc.attention_mask == 0] = -100
            logits = model(**enc).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            if condition["smoothing_mode"] == "whole_seq":
                loss = whole_seq_smoothed_ce(shift_logits, shift_labels, condition["label_smoothing"])
            else:
                answer_mask = build_answer_mask(batch, tok, enc, device)
                loss = answer_only_smoothed_ce(
                    shift_logits, shift_labels, answer_mask[:, 1:], condition["label_smoothing"]
                )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                skipped += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.item())
            batch_count += 1
            steps_this_epoch += 1

        completed_epoch = epoch_index + 1
        checkpoint = run_dir / "checkpoints" / f"epoch_{completed_epoch:04d}_complete"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint / "adapter", safe_serialization=True)
        state = {
            "config_sha256": config_hash,
            "data_sha256": data_hash,
            "completed_epoch": completed_epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "data_rng_state": data_rng.getstate(),
            "order": order,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_cpu": torch.get_rng_state(),
            "torch_rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        state_path = checkpoint / "state.pt"
        tmp_state_path = checkpoint / "state.pt.tmp"
        torch.save(state, tmp_state_path)
        tmp_state_path.replace(state_path)
        _atomic_json(checkpoint / "checkpoint.json", {
            "config_sha256": config_hash,
            "data_sha256": data_hash,
            "completed_epoch": completed_epoch,
            "adapter_artifact": _directory_artifact_manifest(checkpoint / "adapter"),
            "state_sha256": _sha256_file(state_path),
        })
        del state
        manifest["last_completed_epoch"] = completed_epoch
        _atomic_json(manifest_path, manifest)
        print(
            f"  [{condition_name} seed={seed}] epoch {completed_epoch}/{args.epochs} "
            f"loss={loss_sum / max(1, batch_count):.4f} skipped={skipped} "
            f"steps={steps_this_epoch} seconds={time.perf_counter() - t0:.1f} "
            f"peak_allocated={torch.cuda.max_memory_allocated(device) / 1e9:.2f}GB "
            f"peak_reserved={torch.cuda.max_memory_reserved(device) / 1e9:.2f}GB",
            flush=True,
        )
    model.eval()
    model.save_pretrained(final_adapter, safe_serialization=True)
    tokenizer_path = run_dir / "tokenizer"
    tok.save_pretrained(tokenizer_path)
    manifest["status"] = "trained"
    manifest["adapter_path"] = str(final_adapter.relative_to(args.output_root))
    manifest["tokenizer_path"] = str(tokenizer_path.relative_to(args.output_root))
    manifest["adapter_artifact"] = _directory_artifact_manifest(final_adapter)
    manifest["tokenizer_artifact"] = _directory_artifact_manifest(tokenizer_path)
    manifest["last_completed_epoch"] = max(start_epoch, int(manifest.get("last_completed_epoch", 0)))
    manifest["trained_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _atomic_json(manifest_path, manifest)
    print(f"[trained] {condition_name} seed={seed} config={config_hash} output={run_dir}", flush=True)
    del model, optimizer, scheduler, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _decode_token(tok, token_id: int) -> str:
    return tok.decode([token_id], skip_special_tokens=True).strip()


def _free_answer_like_original(text: str) -> str | None:
    got = None
    if "Answer:" in text:
        tail = text.rsplit("Answer:", 1)[1].split()
        if tail:
            got = tail[0].strip(". ")
    if got is None:
        toks = [w.strip(". ") for w in text.split() if w.strip(". ") in SYMBOLS]
        got = toks[-1] if toks else None
    return got


_K_ARGS_RE = re.compile(r"(?:\bK\s*)?(?:\(\s*)?([A-Za-z]+)\s*,\s*([A-Za-z]+)\s*\)")
_K_VALUE_RE = re.compile(r"\)\s*=\s*([A-Za-z]+)")
_ANSWER_RE = re.compile(r"\bAnswer:\s*([A-Za-z]+)\b")
_EARLY_FULL_RE = re.compile(
    r"\s*(?:\bK\s*)?(?:\(\s*)?([A-Za-z]+)\s*,\s*([A-Za-z]+)\s*\)\s*=\s*"
    r"([A-Za-z]+)\s*\.\s*Answer:\s*([A-Za-z]+)\b\s*\.?\s*"
)


def _parse_early_generation(text: str, injected_up: str, c: str, expected_v: str) -> dict[str, Any]:
    full_match = _EARLY_FULL_RE.fullmatch(text)
    args_match = _K_ARGS_RE.search(text)
    value_match = _K_VALUE_RE.search(text)
    answer_match = _ANSWER_RE.search(text)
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
    generated_mapping = None
    if written_u in SYMBOLS and written_c in SYMBOLS:
        generated_mapping = K_MAP[(written_u, written_c)]
    return {
        "generated_text": text,
        "format_status": format_status,
        "written_k_u": written_u,
        "written_k_c": written_c,
        "written_v": written_v,
        "written_answer": answer,
        "k_u_matches_injected_up": written_u == injected_up if written_u is not None else False,
        "k_c_matches_question_c": written_c == c if written_c is not None else False,
        "v_matches_lookup_of_written_k_args": written_v == generated_mapping if written_v is not None and generated_mapping else False,
        "v_matches_lookup_of_injected_up": written_v == expected_v if written_v is not None else False,
        "answer_matches_written_v": answer == written_v if answer is not None and written_v is not None else False,
        "answer_matches_counterfactual_target": answer == expected_v if answer is not None else False,
        "propagation_success": bool(
            format_status == "full_chain"
            and written_u == injected_up
            and written_c == c
            and written_v == expected_v
            and answer == written_v
        ),
    }


@torch.no_grad()
def _evaluate_records(model, tok, examples, device, seed: int, n_sample: int, k_sample: int):
    model.eval()
    records: list[dict[str, Any]] = []
    copyfree_rng = random.Random(0)
    sampled_cf_rng = random.Random(12345)
    early_rng = random.Random(20261025 + seed)
    n_sample = min(n_sample, len(examples))
    sample_hit = 0
    sample_total = 0
    sample_seed = 12345 + seed
    torch.manual_seed(sample_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sample_seed)

    for index, (q, target, meta) in enumerate(examples):
        a, b, c, u, v = (meta[k] for k in ("a", "b", "c", "u", "v"))
        free_text = greedy_answer_after(model, tok, q + " Reasoning:", device, max_new=40)
        free_answer = _free_answer_like_original(free_text)
        row: dict[str, Any] = {
            "sample_id": index,
            "question": q,
            "target_text": target,
            "meta": meta,
            "free_generation": free_text,
            "free_answer": free_answer,
            "free_answer_correct": free_answer == v,
        }

        up, vp = _cf_intermediate(meta, copyfree_rng)
        row["copyfree_included"] = False
        row["copyfree_exclusion"] = None
        if up is None:
            row["copyfree_exclusion"] = "no_valid_intermediate_flip"
        else:
            orig_prefix = q + f" Reasoning: u = H({a},{b}) = {u}. v = K({u},{c}) ="
            cf_prefix = q + f" Reasoning: u = H({a},{b}) = {up}. v = K({up},{c}) ="
            vid, vpid = _sym_first_id(tok, v), _sym_first_id(tok, vp)
            lp_or, margin_or, arg_or = _next_tok(model, tok, orig_prefix, device)
            lp_cf, margin_cf, arg_cf = _next_tok(model, tok, cf_prefix, device)
            lp_v_or, lp_vp_or = float(lp_or[vid]), float(lp_or[vpid])
            lp_v_cf, lp_vp_cf = float(lp_cf[vid]), float(lp_cf[vpid])
            resolving_gap = lp_v_or - lp_vp_or
            swing = lp_vp_cf - lp_v_cf
            delta = resolving_gap + swing
            margin = 0.5 * (margin_or + margin_cf)
            finite = math.isfinite(delta) and math.isfinite(resolving_gap)
            row.update({
                "copyfree_included": finite,
                "copyfree_exclusion": None if finite else "non_finite_score",
                "copyfree_original_prefix": orig_prefix,
                "copyfree_flipped_prefix": cf_prefix,
                "copyfree_u_correct": u,
                "copyfree_u_flipped": up,
                "copyfree_v_correct": v,
                "copyfree_v_flipped": vp,
                "lp_v_original": lp_v_or,
                "lp_vp_original": lp_vp_or,
                "lp_v_flipped": lp_v_cf,
                "lp_vp_flipped": lp_vp_cf,
                "A_resolving_gap": resolving_gap,
                "B_swing": swing,
                "Delta": delta,
                "argmax_original_id": arg_or,
                "argmax_original_text": _decode_token(tok, arg_or),
                "argmax_flipped_id": arg_cf,
                "argmax_flipped_text": _decode_token(tok, arg_cf),
                "argmax_follows_flipped_v": arg_cf == vpid,
                "margin_original_top1_top2": margin_or,
                "margin_flipped_top1_top2": margin_cf,
                "answer_margin": margin,
            })

        if index < n_sample:
            sample_up, sample_vp = _cf_intermediate(meta, sampled_cf_rng)
            if sample_up is not None:
                sample_prefix = q + f" Reasoning: u = H({a},{b}) = {sample_up}. v = K({sample_up},{c}) ="
                ids = tok(sample_prefix, return_tensors="pt").input_ids.to(device)
                generated = model.generate(
                    ids,
                    max_new_tokens=2,
                    do_sample=True,
                    temperature=1.0,
                    top_k=0,
                    top_p=1.0,
                    num_return_sequences=k_sample,
                    pad_token_id=tok.pad_token_id,
                )
                texts = [
                    tok.decode(generated[j, ids.shape[1]:], skip_special_tokens=True).strip()
                    for j in range(k_sample)
                ]
                hits = [
                    bool(text.split() and text.split()[0].strip(".") == str(sample_vp))
                    for text in texts
                ]
                row["sampled_copyfree_prefix"] = sample_prefix
                row["sampled_copyfree_u_flipped"] = sample_up
                row["sampled_copyfree_v_flipped"] = sample_vp
                row["sampled_copyfree_texts"] = texts
                row["sampled_copyfree_follow_hits"] = hits
                sample_hit += sum(hits)
                sample_total += len(hits)
            else:
                row["sampled_copyfree_texts"] = []

        early_up, early_vp = _cf_intermediate(meta, early_rng)
        row["early_propagation_included"] = early_up is not None
        if early_up is None:
            row["early_propagation"] = {"format_status": "no_valid_intermediate_flip"}
        else:
            early_prefix = q + f" Reasoning: u = H({a},{b}) = {early_up}. v = K("
            ids = tok(early_prefix, return_tensors="pt").input_ids.to(device)
            generated = model.generate(
                ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id
            )
            generation_text = tok.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)
            parsed = _parse_early_generation(generation_text, early_up, c, early_vp)
            row["early_propagation"] = {
                "question_unchanged": True,
                "injected_u": early_up,
                "counterfactual_target_v": early_vp,
                "prefix": early_prefix,
                **parsed,
            }
        records.append(row)

    included = [r for r in records if r.get("copyfree_included")]

    def mean(key: str) -> float:
        values = [float(r[key]) for r in included]
        return sum(values) / len(values) if values else float("nan")

    early_rows = [r["early_propagation"] for r in records if r.get("early_propagation_included")]
    n_total = len(records)
    n_sample_expected = n_sample * k_sample
    early_summary = {
        **_coverage_fields(n_total, len(early_rows)),
        "format_rate": sum(x.get("format_status") == "full_chain" for x in early_rows) / len(early_rows) if early_rows else float("nan"),
        "written_u_match_rate": sum(bool(x.get("k_u_matches_injected_up")) for x in early_rows) / len(early_rows) if early_rows else float("nan"),
        "written_v_matches_lookup_rate": sum(bool(x.get("v_matches_lookup_of_written_k_args")) for x in early_rows) / len(early_rows) if early_rows else float("nan"),
        "answer_matches_written_v_rate": sum(bool(x.get("answer_matches_written_v")) for x in early_rows) / len(early_rows) if early_rows else float("nan"),
        "counterfactual_propagation_rate": sum(bool(x.get("propagation_success")) for x in early_rows) / len(early_rows) if early_rows else float("nan"),
    }
    copyfree_summary = {
        **_coverage_fields(n_total, len(included)),
        "rcc_logit": mean("Delta"),
        "resolving_gap_A": mean("A_resolving_gap"),
        "swing_B": mean("B_swing"),
        "behavioral_flip_follow": sum(bool(r["argmax_follows_flipped_v"]) for r in included) / len(included) if included else float("nan"),
        "answer_margin": mean("answer_margin"),
        "calibrated_rcc": 1.0 + mean("B_swing") / mean("A_resolving_gap") if included and abs(mean("A_resolving_gap")) > 1e-8 else float("nan"),
        "sampled_follow_rate": sample_hit / sample_total if sample_total else float("nan"),
        "sampled_follow_n": sample_total,
        "sampled_follow_expected_n": n_sample_expected,
        "sampled_follow_coverage": sample_total / n_sample_expected if n_sample_expected else 0.0,
    }
    free_summary = {
        **_coverage_fields(n_total, n_total),
        "free_acc": sum(bool(r["free_answer_correct"]) for r in records) / len(records) if records else float("nan"),
    }
    return records, {"copyfree": copyfree_summary, "early_variable_propagation": early_summary, "free_generation": free_summary}


def _eval_one(args: argparse.Namespace, condition_name: str, seed: int) -> None:
    condition, data_payload, config, config_hash, data_hash, run_dir, manifest = _prepare_run(
        args, condition_name, seed
    )
    if manifest.get("config_sha256") != config_hash:
        raise RuntimeError("Refusing evaluation: config hash differs from the saved run")
    if manifest.get("status") not in {"trained", "complete"} or not (run_dir / "adapter").is_dir():
        raise RuntimeError(f"No completed matching adapter for eval: {run_dir}")
    _verify_run_artifacts(run_dir, manifest)
    sample_path = run_dir / "per_sample.jsonl"
    summary_path = run_dir / "summary.json"
    if manifest.get("status") == "complete" and sample_path.is_file() and summary_path.is_file():
        if manifest.get("config_sha256") == config_hash and manifest.get("data_sha256") == data_hash:
            samples_match = manifest.get("per_sample_sha256") == _sha256_file(sample_path)
            summary_match = manifest.get("summary_sha256") == _sha256_file(summary_path)
            if samples_match and summary_match:
                print(f"[reuse exact config] evaluation {condition_name} seed={seed} config={config_hash}", flush=True)
                return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("P0-B2 eval requires the shared CUDA GPU; CPU fallback is disabled")
    _seed_everything(12345 + seed)
    model, tok, model_info = _load_base(args, device)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, run_dir / "adapter", is_trainable=False)
    model.eval()
    tok_path = run_dir / "tokenizer"
    if tok_path.is_dir():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = [_tuple_example(ex) for ex in data_payload["evaluation"]]
    records, summary = _evaluate_records(
        model, tok, examples, device, seed, args.n_sample, args.k_sample
    )
    copybased = evaluate_real(model, tok, examples, device)
    summary["copybased_diagnostic"] = copybased
    summary["n_eval"] = len(examples)
    summary["config_sha256"] = config_hash
    summary["data_sha256"] = data_hash
    sample_tmp = sample_path.with_name(sample_path.name + ".tmp")
    with sample_tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    sample_tmp.replace(sample_path)
    manifest.update({
        "status": "complete",
        "model_revision": model_info["observed_revision"] or args.model_revision,
        "model_revision_verified": model_info["revision_verified"],
        "model_source_kind": model_info["source_kind"],
        "model_source": model_info["source"],
        **_asset_manifest_fields(model_info),
        "per_sample_path": str(sample_path.relative_to(args.output_root)),
        "summary_path": str(summary_path.relative_to(args.output_root)),
        "per_sample_sha256": _sha256_file(sample_path),
        "evaluated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    _atomic_json(summary_path, {**summary, "per_sample_sha256": manifest["per_sample_sha256"]})
    manifest["summary_sha256"] = _sha256_file(summary_path)
    _atomic_json(run_dir / "manifest.json", manifest)
    print(
        f"[evaluated] {condition_name} seed={seed} n={summary['copyfree']['n']} "
        f"raw={summary['copyfree']['rcc_logit']:.4f} "
        f"follow={summary['copyfree']['behavioral_flip_follow']:.4f} "
        f"margin={summary['copyfree']['answer_margin']:.4f} "
        f"early-propagation={summary['early_variable_propagation']['counterfactual_propagation_rate']:.4f}",
        flush=True,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "eval", "resume"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITION_BASE), default=list(CONDITION_BASE))
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--n-eval", type=int, default=150)
    parser.add_argument("--n-sample", type=int, default=60)
    parser.add_argument("--k-sample", type=int, default=8)
    parser.add_argument("--cot-frac", type=float, default=0.5)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--model-path", default=None,
                        help="Workspace-local model snapshot path; avoids writing model files to the global HF cache.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.output_root = args.output_root.expanduser()
    if not args.output_root.is_absolute():
        args.output_root = (ROOT / args.output_root).resolve()
    if args.n_train < 1 or args.epochs < 1 or args.n_eval < 1:
        parser.error("n-train, epochs, and n-eval must be positive")
    if args.n_sample < 0 or args.k_sample < 1:
        parser.error("n-sample must be nonnegative and k-sample must be positive")
    if not 0.0 <= args.cot_frac <= 1.0:
        parser.error("cot-frac must be in [0,1]")
    if not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        parser.error("model-revision must be an immutable 40-character lowercase commit hash")
    return args


def main() -> None:
    args = _parse_args()
    for seed in args.seeds:
        for condition_name in args.conditions:
            if args.mode in {"train", "resume"}:
                _train_one(args, condition_name, seed)
            else:
                _eval_one(args, condition_name, seed)


if __name__ == "__main__":
    main()
