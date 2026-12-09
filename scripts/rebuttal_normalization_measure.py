"""Measure all grouped input subsets once; score normalization methods offline.

Protocol (§3.2, Table 2): one frozen Pythia-1.4B, GSM8K gold chains, Q plus three fixed
contiguous rationale spans. Full/Q-only/rationale-only match the paper's E9
templates. No evaluation temperature enters a model forward pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAG = "\nThe final answer is"
MODEL_REVISION = "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify_manifest_asset(path: Path, manifest: dict) -> str:
    """Check the actual input bytes against the completed acquisition record."""
    resolved = path.resolve()
    candidates = [record for record in manifest["files"]
                  if Path(record["path"]).resolve() == resolved]
    if len(candidates) != 1:
        raise RuntimeError(f"Asset not uniquely recorded in pinned manifest: {resolved}")
    record = candidates[0]
    digest = file_sha256(resolved)
    if digest != record["sha256"] or resolved.stat().st_size != record["bytes"]:
        raise RuntimeError(f"Asset checksum/size mismatch: {resolved}")
    if record.get("lfs_sha256") and digest != record["lfs_sha256"]:
        raise RuntimeError(f"Asset LFS checksum mismatch: {resolved}")
    return digest


def dump_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def split_rationale(chain: str, groups: int = 3) -> list[str]:
    """Fixed word-boundary spans; concatenation preserves every original byte."""
    words = list(re.finditer(r"\S+\s*", chain))
    if not words:
        return [chain]
    count = min(groups, len(words))
    word_cuts = [len(words) * i // count for i in range(1, count)]
    cuts = [0] + [words[index].start() for index in word_cuts] + [len(chain)]
    spans = [chain[left:right] for left, right in zip(cuts, cuts[1:])]
    assert "".join(spans) == chain
    return spans


def subset_prompt(question: str, spans: list[str], mask: int) -> str:
    """Bit 0 is Q; bit i+1 is rationale span i. A deleted field is omitted."""
    if not 0 <= mask < 2 ** (len(spans) + 1):
        raise ValueError("Subset mask outside the declared feature set")
    sections = []
    if mask & 1:
        sections.append("Question: " + question)
    rationale = "".join(span for i, span in enumerate(spans) if mask & (1 << (i + 1)))
    if rationale:
        sections.append("Solution: " + rationale)
    return "\n".join(sections) + TAG


def select_examples(rows, seed: int, n: int):
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    chosen = []
    for index in indices:
        row = rows[index]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        if not gold.lstrip("-").isdigit():
            continue
        chosen.append({"dataset_index": index, "question": row["question"].strip(),
                       "rationale": row["answer"].split("####")[0].strip(), "gold": gold})
        if len(chosen) == n:
            break
    if len(chosen) != n:
        raise ValueError(f"Requested {n} integer-answer examples; obtained {len(chosen)}")
    return chosen


def fixed_candidate_ids(full_logits):
    """Canonical argmax and best alternative, with consistent first-ID ties."""
    values = np.asarray(full_logits, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite candidate logits are required")
    predicted = int(np.argmax(values))
    alternatives = values.copy()
    alternatives[predicted] = -np.inf
    return predicted, int(np.argmax(alternatives))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    assets = ROOT / "outputs/rebuttal_2026_10/assets"
    parser.add_argument("--model-dir", type=Path, default=assets / "pythia-1.4b")
    parser.add_argument("--data-file", type=Path, default=assets / "gsm8k/main/test-00000-of-00001.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/rebuttal_2026_10/normalization")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--min-free-gb", type=float, default=3.6)
    args = parser.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "all-in-rag":
        raise RuntimeError("Activate all-in-rag before measuring")
    if args.n <= 0 or not 1 <= args.groups <= 3:
        raise ValueError("Positive sample count and 1..3 rationale groups required")
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("P0 measurement requires the configured CUDA environment")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "forward_cache"
    cache.mkdir(exist_ok=True)
    rows = pq.read_table(args.data_file).to_pylist()
    weights = sorted(args.model_dir.glob("*.safetensors")) or sorted(args.model_dir.glob("pytorch_model*.bin"))
    if not weights:
        raise RuntimeError(f"Model weights not found in {args.model_dir}")
    asset_manifest_path = args.model_dir.parent / "manifest.json"
    asset_manifest = json.loads(asset_manifest_path.read_text(encoding="utf-8"))
    if asset_manifest.get("status") != "complete":
        raise RuntimeError("Wait for the pinned acquisition manifest to complete")
    if asset_manifest["model_revision"] != MODEL_REVISION or asset_manifest["dataset_revision"] != DATASET_REVISION:
        raise RuntimeError("Pinned asset revision differs from protocol")
    dataset_digest = verify_manifest_asset(args.data_file, asset_manifest)
    verified_model_files = {path.name: verify_manifest_asset(path, asset_manifest) for path in weights}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        verified_model_files[name] = verify_manifest_asset(args.model_dir/name, asset_manifest)
    config = {"measurement_version": "p0-grouped-subsets-v1", "model": "EleutherAI/pythia-1.4b",
              "model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION,
              "model_files_sha256": verified_model_files,
              "dataset_sha256": dataset_digest, "groups": args.groups,
              "max_length": args.max_length, "dtype": "bfloat16", "template": "E9-section-deletion",
              "feature_order": "question bit0, rationale spans bit1 onward",
              "spans": "equal word-count contiguous spans; original whitespace retained"}
    digest = canonical_hash(config)
    config_path = args.out / "measurement_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))["config_hash"] != digest:
        raise RuntimeError("Existing output has a different protocol; choose a new --out")
    dump_json(config_path, {"config": config, "config_hash": digest,
                            "source_sha256": file_sha256(Path(__file__)), "assets": asset_manifest,
                            "python": sys.executable, "torch": torch.__version__})
    selected = {seed: select_examples(rows, seed, args.n) for seed in args.seeds}
    unique = {example["dataset_index"]: example for examples in selected.values() for example in examples}
    token = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if token.pad_token is None:
        token.pad_token = token.eos_token
    model = None
    empty_logits = None
    forward_count = 0
    saved_count = 0
    start = time.monotonic()
    progress_path = args.out / "progress.json"
    for done, (index, example) in enumerate(sorted(unique.items()), 1):
        stem = cache / f"gsm8k_test_{index:05d}"
        meta_path = stem.with_suffix(".json")
        logits_path = stem.with_suffix(".npz")
        if meta_path.exists():
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached["config_hash"] != digest:
                raise RuntimeError(f"Cached example configuration differs: {meta_path}")
            if cached["status"] == "excluded_full_context_length" or logits_path.exists():
                continue
        spans = split_rationale(example["rationale"], args.groups)
        n_features = len(spans) + 1
        full_mask = 2**n_features - 1
        prompts = [subset_prompt(example["question"], spans, mask) for mask in range(full_mask + 1)]
        assert prompts[-1] == f"Question: {example['question']}\nSolution: {example['rationale']}{TAG}"
        encodings = [token(prompt, return_tensors="pt", add_special_tokens=True) for prompt in prompts]
        lengths = [int(encoding.input_ids.shape[-1]) for encoding in encodings]
        meta = {**example, "sample_id": f"gsm8k:test:{index}", "config_hash": digest,
                "spans": spans, "n_features": n_features, "prompt_sha256": [hashlib.sha256(p.encode()).hexdigest() for p in prompts],
                "token_lengths": lengths, "gold_first_id": token(" " + example["gold"], add_special_tokens=False).input_ids[0]}
        if max(lengths) > args.max_length:
            meta["status"] = "excluded_full_context_length"
            dump_json(meta_path, meta)
            continue
        if model is None:
            free, total = torch.cuda.mem_get_info()
            if free < args.min_free_gb * 1e9:
                raise RuntimeError(f"GPU free memory {free/1e9:.2f} GB below protocol guard")
            print(json.dumps({"event": "load", "pid": os.getpid(), "gpu": torch.cuda.get_device_name(),
                              "free_gb": free/1e9, "total_gb": total/1e9}), flush=True)
            model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16,
                                                       local_files_only=True).to("cuda").eval()
        collected = []
        for mask, encoding in enumerate(encodings):
            if mask == 0 and empty_logits is not None:
                logits = empty_logits
            else:
                encoding = encoding.to("cuda")
                with torch.inference_mode():
                    logits = model(**encoding, use_cache=False).logits[0, -1].float().cpu().numpy()
                if not np.isfinite(logits).all():
                    raise RuntimeError(f"Non-finite logits for {index}/{mask}")
                forward_count += 1
                if mask == 0:
                    empty_logits = logits.copy()
            collected.append(logits)
        all_logits = np.stack(collected)
        predicted_id, alternative_id = fixed_candidate_ids(all_logits[-1])
        meta.update({"status": "measured", "predicted_id": predicted_id, "alternative_id": alternative_id,
                     "argmax_by_mask": np.argmax(all_logits, axis=1).tolist()})
        temp_path = logits_path.with_suffix(".npz.part")
        with temp_path.open("wb") as handle:
            np.savez_compressed(handle, logits=all_logits)
        os.replace(temp_path, logits_path)
        meta["logits_sha256"] = file_sha256(logits_path)
        dump_json(meta_path, meta)
        saved_count += 1
        progress = {"pid": os.getpid(), "status": "running", "completed_unique": done,
                    "total_unique": len(unique), "newly_measured": saved_count, "forward_calls": forward_count,
                    "elapsed_seconds": time.monotonic()-start, "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "config_hash": digest}
        dump_json(progress_path, progress)
        if saved_count % 5 == 0 or done == len(unique):
            print(json.dumps(progress), flush=True)
    for seed, examples in selected.items():
        dump_json(args.out / f"seed_{seed}_samples.json", {
            "seed": seed, "requested_n": args.n, "config_hash": digest,
            "samples": [{"dataset_index": ex["dataset_index"],
                         "metadata": str((cache / f"gsm8k_test_{ex['dataset_index']:05d}.json").relative_to(args.out)),
                         "logits": str((cache / f"gsm8k_test_{ex['dataset_index']:05d}.npz").relative_to(args.out))} for ex in examples]})
    progress = {"pid": os.getpid(), "status": "complete", "unique_requested": len(unique),
                "seed_samples": args.n*len(args.seeds), "newly_measured": saved_count,
                "forward_calls": forward_count, "elapsed_seconds": time.monotonic()-start,
                "config_hash": digest, "updated_utc": datetime.now(timezone.utc).isoformat()}
    dump_json(progress_path, progress)
    print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
