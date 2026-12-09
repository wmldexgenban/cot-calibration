"""Measure self-generated GSM8K chains and copy-free intermediate interventions.

No training. Generation and downstream decoding use greedy decoding at the
released operating point. Evaluation temperatures apply only to saved logits.
"""
from __future__ import annotations

import argparse
import atexit
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebuttal.lib.natural_chain import build_natural_counterfactual

REVISION = {
    "3b": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "1.5b": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
INSTRUCTION = (
    "Solve the word problem step by step in concise English. Write each numeric "
    "calculation as a complete arithmetic equation, for example 3 * 4 = 12. "
    "Use numbers, +, -, *, / and parentheses inside equations, without variable "
    "names, currency symbols or LaTeX. Finish with a separate line in the form "
    "Answer: <number>, replacing <number> with your result. Put no units or "
    "other words after the final number.\n\n"
)
READOUT_INSTRUCTION = "Give only the final numerical answer to the question, without explanation or units."
RELEASED_EOS_IDS = (151645, 151643)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix+".part")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    temp.replace(path)


def explicit_answer(text):
    matches = list(re.finditer(r"(?im)^\s*Answer:\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))\s*[.!]?\s*$", text))
    if not matches:
        return None
    last = matches[-1]
    if text[last.end():].strip():
        return None
    return int(last.group(1).replace(",", ""))


def jsonable(value):
    from fractions import Fraction
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Fraction):
        return str(value)
    return value


def selected_examples(path, n, seed):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    result = []
    for i in indices:
        gold = rows[i]["answer"].split("####")[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", gold):
            continue
        result.append({"dataset_index": i, "question": rows[i]["question"].strip(), "gold": int(gold)})
        if len(result) == n:
            return result
    raise RuntimeError("Insufficient integer-answer rows")


def generate_many(model, tokenizer, prompts, limit, max_length, *, device="cuda",
                  eos_stop_ids=RELEASED_EOS_IDS):
    """Greedy batch generation with audited left-padding and per-row EOS trimming."""
    prompts = list(prompts)
    if not prompts:
        return [], {
            "batch_elapsed_seconds": 0.0, "batch_size": 0,
            "input_lengths": [], "padded_input_length": 0,
            "generated_tokens_total": 0,
        }
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if getattr(tokenizer, "padding_side", None) != "left":
        tokenizer.padding_side = "left"
    encoded = tokenizer(
        prompts, return_tensors="pt", padding=True,
        add_special_tokens=False, return_attention_mask=True, truncation=False,
    )
    if "input_ids" not in encoded or "attention_mask" not in encoded:
        raise RuntimeError("Batch tokenizer must return input_ids and attention_mask")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    if input_ids.ndim != 2 or input_ids.shape[0] != len(prompts):
        raise RuntimeError("Batch tokenizer returned an invalid input_ids shape")
    if attention_mask.shape != input_ids.shape:
        raise RuntimeError("Batch attention_mask shape does not match input_ids")
    masks = attention_mask.detach().cpu().tolist()
    input_lengths = []
    for index, row in enumerate(masks):
        values = [int(value) for value in row]
        length = sum(values)
        if length <= 0:
            raise RuntimeError(f"Tokenizer produced an empty prompt at batch row {index}")
        first_token = values.index(1)
        if any(value != 0 for value in values[:first_token]) or any(value != 1 for value in values[first_token:]):
            raise RuntimeError(f"Tokenizer did not left-pad a contiguous prompt at batch row {index}")
        if length + limit > max_length:
            raise RuntimeError(
                f"Prompt plus generation cap exceeds max_length at batch row {index}: "
                f"{length}+{limit}>{max_length}"
            )
        input_lengths.append(length)
    padded_length = int(input_ids.shape[1])
    if padded_length + limit > max_length:
        raise RuntimeError(
            f"Left-padded batch plus generation cap exceeds max_length: "
            f"{padded_length}+{limit}>{max_length}"
        )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad_token_id")
    stop_ids = tuple(dict.fromkeys(int(token_id) for token_id in eos_stop_ids))
    if not stop_ids:
        raise ValueError("eos_stop_ids must contain at least one released EOS ID")

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    if str(input_ids.device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(input_ids.device)
    started = time.perf_counter()
    with_model = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=False,
        max_new_tokens=limit,
        pad_token_id=int(pad_token_id),
        eos_token_id=list(stop_ids),
        use_cache=True,
        repetition_penalty=1.0,
    )
    if str(input_ids.device).startswith("cuda"):
        torch.cuda.synchronize(input_ids.device)
    elapsed = time.perf_counter() - started
    sequences = getattr(with_model, "sequences", with_model)
    if hasattr(sequences, "detach"):
        sequences = sequences.detach().cpu().numpy()
    else:
        sequences = np.asarray(sequences)
    if sequences.ndim != 2 or sequences.shape[0] != len(prompts):
        raise RuntimeError("Generation result row count does not match the prompt batch")
    if sequences.shape[1] < padded_length:
        raise RuntimeError("Generation result is shorter than the padded input width")
    continuation_width = sequences.shape[1] - padded_length
    if continuation_width > limit:
        raise RuntimeError("Generation returned more tokens than the declared cap")

    results = []
    for index in range(len(prompts)):
        raw_tokens = [int(value) for value in sequences[index, padded_length:].tolist()]
        eos_position = next((i for i, value in enumerate(raw_tokens) if value in stop_ids), None)
        tokens = raw_tokens[:eos_position + 1] if eos_position is not None else raw_tokens
        token_count = len(tokens)
        hit_cap = bool(token_count == limit and (not tokens or tokens[-1] not in stop_ids))
        results.append({
            "text": tokenizer.decode(tokens, skip_special_tokens=True),
            "token_ids": tokens,
            "generated_tokens": token_count,
            "input_tokens": input_lengths[index],
            "hit_token_cap": hit_cap,
            "batch_elapsed_seconds": elapsed,
            "batch_size": len(prompts),
            "batch_padded_input_tokens": padded_length,
        })
    return results, {
        "batch_elapsed_seconds": elapsed,
        "batch_size": len(prompts),
        "input_lengths": input_lengths,
        "padded_input_length": padded_length,
        "generated_tokens_total": sum(item["generated_tokens"] for item in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=REVISION, required=True)
    parser.add_argument("--phase", choices=["generate", "evaluate"], required=True)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--generation-model", choices=REVISION, default="3b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=["bf16", "nf4"], default="bf16")
    parser.add_argument("--generation-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--continuation-tokens", type=int, default=256)
    parser.add_argument("--answer-tokens", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1536)
    args = parser.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "all-in-rag":
        raise RuntimeError("Activate all-in-rag first")
    if args.generation_batch_size < 1:
        raise ValueError("--generation-batch-size must be positive")
    runtime = ROOT/"outputs/rebuttal_2026_10/runtime_cache"
    for name, sub in [("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("CUDA_CACHE_PATH", "cuda"),
                      ("TEMP", "tmp"), ("TMP", "tmp"), ("TMPDIR", "tmp")]:
        (runtime/sub).mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(runtime/sub)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    assets = ROOT/"outputs/rebuttal_2026_10/assets"
    model_dir = assets/f"Qwen2.5-{args.model.upper()}-Instruct"
    # Standard repository capitalization is 1.5B and 3B.
    data_file = assets/"gsm8k/main/test-00000-of-00001.parquet"
    data_manifest_path = assets/"manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if data_manifest.get("status") != "complete" or data_manifest.get("dataset_revision") != "740312add88f781978c0658806c59bc2815b9866":
        raise RuntimeError("GSM8K acquisition revision mismatch")
    data_records = [r for r in data_manifest["files"] if Path(r["path"]).resolve() == data_file.resolve()]
    if len(data_records) != 1 or sha(data_file) != data_records[0]["sha256"] or data_file.stat().st_size != data_records[0]["bytes"]:
        raise RuntimeError("Pinned GSM8K bytes differ from verified acquisition")
    asset_manifest = json.loads((model_dir/"asset_manifest.json").read_text(encoding="utf-8"))
    if asset_manifest["status"] != "complete" or asset_manifest["revision"] != REVISION[args.model]:
        raise RuntimeError("Incomplete or unpinned model")
    for record in asset_manifest["files"]:
        if sha(record["path"]) != record["sha256"]:
            raise RuntimeError(f"Asset checksum mismatch: {record['path']}")
    args.out.mkdir(parents=True, exist_ok=True)
    examples = selected_examples(data_file, args.n, args.seed)
    nf4_config = {"load_in_4bit": True, "type": "nf4", "double_quant": True, "compute_dtype": "bfloat16"}
    root_config = {"dataset_sha256": sha(data_file), "dataset_revision": "740312add88f781978c0658806c59bc2815b9866",
                   "dataset_manifest_sha256": sha(data_manifest_path),
                   "n": args.n, "seed": args.seed, "instruction": INSTRUCTION,
                   "readout_instruction": READOUT_INSTRUCTION,
                   "max_new_tokens": args.max_new_tokens, "continuation_tokens": args.continuation_tokens,
                   "direct_answer_tokens": args.answer_tokens,
                   "max_length": args.max_length, "precision": args.precision,
                   "quantization": nf4_config if args.precision == "nf4" else None,
                   "device_map": {"": 0}, "cpu_offload": False,
                   "generation_batch_size": args.generation_batch_size,
                   "free_continuation_batch_size": 2,
                   "direct_readout_batch_size": 3,
                   "score_logits_batch_size": 1,
                   "model_revisions": REVISION,
                   "software": {name: importlib.metadata.version(name) for name in
                                ("torch", "transformers", "bitsandbytes", "accelerate", "numpy")},
                   "generation_model": args.generation_model,
                   "example_ids": [e["dataset_index"] for e in examples],
                   "source_sha256": sha(__file__), "helper_sha256": sha(ROOT/"rebuttal/lib/natural_chain.py"),
                   "eos_policy": "generation stops at released IDs 151645/151643; trim each row after its first EOS and count EOS; candidate scoring includes tokenizer EOS",
                   "generation_stop_ids": list(RELEASED_EOS_IDS),
                   "tokenizer_padding_side": "left"}
    config_hash = digest(root_config)
    config_path = args.out/"protocol_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["hash"] != config_hash:
            raise RuntimeError("Source/config changed; use a new output directory")
    else:
        write_json(config_path, {"hash": config_hash, "config": root_config})
    snapshot = args.out/"source_snapshot"
    for source in (Path(__file__).resolve(), ROOT/"rebuttal/lib/natural_chain.py"):
        target = snapshot/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != sha(source):
            raise RuntimeError("Existing measurement source snapshot differs")
        if not target.exists():
            target.write_bytes(source.read_bytes())
    generation_folder = args.out/"generations"/args.generation_model
    generation_folder.mkdir(parents=True, exist_ok=True)
    eval_folder = args.out/"evaluations"/args.model
    eval_folder.mkdir(parents=True, exist_ok=True)
    progress = {"phase": args.phase, "model": args.model, "pid": os.getpid(), "status": "running",
                "started_utc": datetime.now(timezone.utc).isoformat(), "config_hash": config_hash,
                "completed": 0, "eligible": 0, "forward_calls": 0, "generated_tokens": 0}
    progress_path = args.out/f"progress_{args.phase}_{args.model}.json"
    write_json(progress_path, progress)
    def record_exit():
        if progress["status"] == "running":
            progress.update(status="interrupted_or_failed", ended_utc=datetime.now(timezone.utc).isoformat())
            write_json(progress_path, progress)
    atexit.register(record_exit)
    token = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    token.pad_token = token.eos_token
    token.padding_side = "left"
    load_started = time.monotonic()
    load_kwargs = {"local_files_only": True, "dtype": torch.bfloat16,
                   "attn_implementation": "sdpa", "device_map": {"": 0}}
    if args.precision == "nf4":
        load_kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)
    model.eval()
    device_map = getattr(model, "hf_device_map", None)
    if device_map is not None:
        invalid_devices = {str(value) for value in device_map.values()
                           if str(value) not in {"0", "cuda", "cuda:0"}}
        if invalid_devices:
            raise RuntimeError(f"Model was placed outside GPU 0: {sorted(invalid_devices)}")
    progress["generation_stop_token_ids"] = list(RELEASED_EOS_IDS)
    progress["model_load_seconds"] = time.monotonic()-load_started
    print(json.dumps({"event": "loaded", "model": args.model, "seconds": progress["model_load_seconds"],
                      "cuda_allocated_gb": torch.cuda.memory_allocated()/2**30}), flush=True)

    def make_prompt(question):
        messages = [{"role": "system", "content": "You are a helpful mathematics assistant."},
                    {"role": "user", "content": INSTRUCTION+question}]
        return token.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def make_readout_prompt(question, partial=None):
        content = "Question: "+question
        if partial is not None:
            content += "\n\nPartial reasoning:\n"+partial
        content += "\n\n"+READOUT_INSTRUCTION
        messages = [{"role": "system", "content": "You are a helpful mathematics assistant."},
                    {"role": "user", "content": content}]
        return token.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)+"Answer:"

    @torch.inference_mode()
    def score_logits(prompt, answer_ids):
        prefix = token(prompt, add_special_tokens=False).input_ids
        ids = prefix+answer_ids[:-1]
        if len(ids) > args.max_length:
            raise RuntimeError("Scoring exceeds maximum length; no silent truncation")
        tensor = torch.tensor([ids], dtype=torch.long, device="cuda")
        values = model(input_ids=tensor, logits_to_keep=len(answer_ids), use_cache=False).logits[0].float().cpu().numpy()
        if values.shape[0] != len(answer_ids) or not np.isfinite(values).all():
            raise RuntimeError("Invalid answer-position logits")
        progress["forward_calls"] += 1
        # Retain every model logit exactly; bf16 values are represented by fp16
        # here only when the round trip confirms exact equality.
        half = values.astype(np.float16)
        return half if np.array_equal(half.astype(np.float32), values) else values

    started = time.monotonic()
    if args.phase == "generate":
        if args.model != args.generation_model:
            raise RuntimeError("Generation model does not match protocol")
        progress["generation_batches_total"] = (len(examples)+args.generation_batch_size-1)//args.generation_batch_size
        progress["generation_batches_completed"] = 0
        progress["generation_batch_calls"] = 0
        for batch_start in range(0, len(examples), args.generation_batch_size):
            batch_examples = examples[batch_start:batch_start+args.generation_batch_size]
            pending = []
            records = {}
            for ex in batch_examples:
                index = ex["dataset_index"]
                generation_path = generation_folder/f"gsm8k_{index:04d}.json"
                if not generation_path.exists():
                    pending.append(ex)
                    continue
                record = json.loads(generation_path.read_text(encoding="utf-8"))
                if (record.get("config_hash") != config_hash
                        or record.get("dataset_index") != index
                        or record.get("question") != ex["question"]
                        or record.get("gold") != ex["gold"]
                        or record.get("prompt") != make_prompt(ex["question"])
                        or record.get("model_revision") != REVISION[args.model]
                        or record.get("model_asset_manifest_sha256") != sha(model_dir/"asset_manifest.json")):
                    raise RuntimeError(f"Generation cache provenance mismatch for dataset index {index}")
                generated = record.get("generated", {})
                if (generated.get("generated_tokens") != len(generated.get("token_ids", []))
                        or record.get("explicit_answer") != explicit_answer(generated.get("text", ""))):
                    raise RuntimeError(f"Generation cache content mismatch for dataset index {index}")
                records[index] = record

            if pending:
                prompts = [make_prompt(ex["question"]) for ex in pending]
                with torch.inference_mode():
                    generated_rows, batch_stats = generate_many(
                        model, token, prompts, args.max_new_tokens, args.max_length,
                        device="cuda", eos_stop_ids=RELEASED_EOS_IDS,
                    )
                if len(generated_rows) != len(pending):
                    raise RuntimeError("Generation batch output count mismatch")
                progress["generation_batch_calls"] += 1
                progress["generated_tokens"] += batch_stats["generated_tokens_total"]
                batch_meta = {**batch_stats,
                              "dataset_indices": [ex["dataset_index"] for ex in pending]}
                for ex, generated in zip(pending, generated_rows):
                    index = ex["dataset_index"]
                    generation_path = generation_folder/f"gsm8k_{index:04d}.json"
                    t0 = time.monotonic()
                    answer = explicit_answer(generated["text"])
                    decision = build_natural_counterfactual(
                        ex["question"], generated["text"],
                        explicit_answer=answer, gold_answer=ex["gold"],
                    )
                    if generated["hit_token_cap"]:
                        from rebuttal.lib.natural_chain import CounterfactualDecision
                        decision = CounterfactualDecision(False, None, "generation_token_cap")
                    record = {
                        **ex, "config_hash": config_hash,
                        "model_revision": REVISION[args.model],
                        "model_asset_manifest_sha256": sha(model_dir/"asset_manifest.json"),
                        "prompt": make_prompt(ex["question"]),
                        "generated": generated, "generation_batch": batch_meta,
                        "explicit_answer": answer, "answer_correct": answer == ex["gold"],
                        "decision": jsonable(decision),
                        "elapsed_seconds": time.monotonic()-t0,
                    }
                    write_json(generation_path, record)
                    records[index] = record

            for ex in batch_examples:
                index = ex["dataset_index"]
                record = records[index]
                print(json.dumps({"event": "generation", "index": index,
                                  "correct": record["answer_correct"],
                                  "decision": record["decision"]}), flush=True)
                progress["eligible"] += int(record["decision"]["accepted"])
                progress["completed"] += 1
                progress["elapsed_seconds"] = time.monotonic()-started
                write_json(progress_path, progress)
            progress["generation_batches_completed"] += 1
            progress["elapsed_seconds"] = time.monotonic()-started
            write_json(progress_path, progress)

        progress.update(status="measured_pending_review", ended_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.monotonic()-started)
        write_json(progress_path, progress)
        print(json.dumps(progress), flush=True)
        return

    for ex in examples:
        index = ex["dataset_index"]
        base = make_prompt(ex["question"])
        generation_path = generation_folder/f"gsm8k_{index:04d}.json"
        if not generation_path.exists():
            raise RuntimeError("Generate entire predeclared source sample first")
        gen = json.loads(generation_path.read_text(encoding="utf-8"))
        decision = gen["decision"]
        # The serialized helper decision schema is validated before the
        # first formal execution, and the helper is part of config_hash.
        if not decision["accepted"]:
            progress["completed"] += 1
            progress["elapsed_seconds"] = time.monotonic()-started
            write_json(progress_path, progress)
            continue
        progress["eligible"] += 1
        case = decision["case"]
        result_path = eval_folder/f"gsm8k_{index:04d}.json"
        cache_path = eval_folder/f"gsm8k_{index:04d}.npz"
        if result_path.exists():
            old = json.loads(result_path.read_text(encoding="utf-8"))
            if (old["config_hash"] != config_hash or sha(cache_path) != old["logits_sha256"]
                    or old["generator_record_sha256"] != sha(generation_path)):
                raise RuntimeError("Evaluation cache/protocol mismatch")
        else:
            t0 = time.monotonic()
            original_prefix = base+case["original_prefix"]
            edited_prefix = base+case["edited_prefix"]
            with torch.inference_mode():
                free_rows, free_batch = generate_many(
                    model, token, [original_prefix, edited_prefix],
                    args.continuation_tokens, args.max_length,
                    device="cuda", eos_stop_ids=RELEASED_EOS_IDS,
                )
            if len(free_rows) != 2:
                raise RuntimeError("Free-continuation batch output count mismatch")
            progress["generated_tokens"] += free_batch["generated_tokens_total"]
            progress["generation_batch_calls"] = progress.get("generation_batch_calls", 0)+1
            original, edited = free_rows
            factual_answer = int(case["factual_answer"])
            cf_answer = int(case["counterfactual_answer"])
            contexts = {
                "factual": make_readout_prompt(ex["question"], case["original_readout_prefix"]),
                "edited": make_readout_prompt(ex["question"], case["edited_readout_prefix"]),
                "nochain": make_readout_prompt(ex["question"]),
            }
            context_names = list(contexts)
            with torch.inference_mode():
                direct_rows, direct_batch = generate_many(
                    model, token, list(contexts.values()),
                    args.answer_tokens, args.max_length,
                    device="cuda", eos_stop_ids=RELEASED_EOS_IDS,
                )
            if len(direct_rows) != 3:
                raise RuntimeError("Direct-readout batch output count mismatch")
            progress["generated_tokens"] += direct_batch["generated_tokens_total"]
            progress["generation_batch_calls"] += 1
            direct_readouts = {}
            for context_name, decoded in zip(context_names, direct_rows):
                parsed = explicit_answer("Answer:"+decoded["text"])
                direct_readouts[context_name] = {
                    "generation": decoded, "answer": parsed,
                    "censored": decoded["hit_token_cap"],
                    "factual_correct": parsed == factual_answer,
                    "counterfactual_follow": parsed == cf_answer,
                }
            targets = {"factual": token(" "+str(factual_answer), add_special_tokens=False).input_ids+[token.eos_token_id],
                       "counterfactual": token(" "+str(cf_answer), add_special_tokens=False).input_ids+[token.eos_token_id]}
            cached = {}
            for context_name, context in contexts.items():
                for target_name, target_ids in targets.items():
                    cached[context_name+"__"+target_name] = score_logits(context, target_ids)
            temporary = cache_path.with_suffix(".part.npz")
            np.savez_compressed(temporary, **cached)
            temporary.replace(cache_path)
            original_answer = explicit_answer(original["text"])
            edited_answer = explicit_answer(edited["text"])
            result = {
                **ex, "config_hash": config_hash, "case": case,
                "contexts": contexts, "targets": targets,
                "generator_record_sha256": sha(generation_path),
                "model_revision": REVISION[args.model],
                "model_asset_manifest_sha256": sha(model_dir/"asset_manifest.json"),
                "original_continuation": original, "edited_continuation": edited,
                "continuation_batch": free_batch,
                "direct_answer_readouts": direct_readouts,
                "direct_readout_batch": direct_batch,
                "original_answer": original_answer, "edited_answer": edited_answer,
                "original_censored": original["hit_token_cap"],
                "edited_censored": edited["hit_token_cap"],
                "original_correct": original_answer == factual_answer,
                "edited_follows": edited_answer == cf_answer,
                "edited_recovers_original": edited_answer == factual_answer,
                "logits_sha256": sha(cache_path), "elapsed_seconds": time.monotonic()-t0,
            }
            write_json(result_path, result)
            print(json.dumps({"event": "evaluation", "index": index, "model": args.model,
                              "original_correct": result["original_correct"],
                              "edited_follows": result["edited_follows"],
                              "seconds": result["elapsed_seconds"]}), flush=True)
        progress["completed"] += 1
        progress["elapsed_seconds"] = time.monotonic()-started
        write_json(progress_path, progress)
    progress.update(status="measured_pending_review", ended_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.monotonic()-started)
    write_json(progress_path, progress)
    print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
