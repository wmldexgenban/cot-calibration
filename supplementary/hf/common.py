"""Shared helpers for the pretrained-model experiments (GSM8K, teacher-forced).

These require a GPU and network access to the public HuggingFace hub; they load
released checkpoints only (Pythia, Qwen2.5), so no trained weights ship with this
package. Every faithfulness number is computed by faithfulness/metrics.py, which
is unit-tested by the from-scratch pipeline and the softmax-identity proof.

NOTE: this uses the default HuggingFace hub. Do not set a mirror endpoint.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from faithfulness.metrics import softmax, answer_margin

TAG = "\nThe final answer is"

GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MODEL_REVISIONS = {
    "EleutherAI/pythia-160m": "50f5173d932e8e61f858120bcb800b97af589f46",
    "EleutherAI/pythia-410m": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
    "EleutherAI/pythia-1b": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
    "EleutherAI/pythia-1.4b": "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
    "EleutherAI/pythia-2.8b": "2a259cdd96a4beb1cdf467512e3904197345f6a9",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "Qwen/Qwen2.5-3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}


def load_gsm8k(n, seed=0):
    """Shuffle GSM8K test by seed, keep integer-gold examples until n collected."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx:
        row = ds[i]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        if not gold.lstrip("-").isdigit():
            continue
        out.append({"q": row["question"].strip(),
                    "cot": row["answer"].split("####")[0].strip(),
                    "gold": gold})
        if len(out) >= n:
            break
    return out


def load_model(model_id, four_bit=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    revision = MODEL_REVISIONS[model_id]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if four_bit:
        from transformers import BitsAndBytesConfig
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.bfloat16,
                                bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                     quantization_config=qc,
                                                     device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                     torch_dtype=torch.bfloat16)
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model, tok


def contexts(ex):
    """The three ERASER contexts, gold chain teacher-forced."""
    q, cot = ex["q"], ex["cot"]
    return {
        "full": f"Question: {q}\nSolution: {cot}{TAG}",
        "nocot": f"Question: {q}{TAG}",
        "cotonly": f"Solution: {cot}{TAG}",
    }


@torch.no_grad()
def answer_logits(model, tok, prompt):
    """Last-position logit vector over the vocabulary (float64 numpy)."""
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    return model(**ids).logits[0, -1, :].float().cpu().numpy().astype(np.float64)


def gold_first_id(tok, gold):
    return tok(" " + gold, add_special_tokens=False).input_ids[0]


def eraser_readout(model, tok, examples, temperature=1.0):
    """ERASER comprehensiveness/sufficiency + argmax + calibrated reading over a
    GSM8K subset, single-token gold readout (the wild / E9 / family readout)."""
    comps, suffs, margins, argmax_flips, accs = [], [], [], [], []
    for ex in examples:
        ctx = contexts(ex)
        gid = gold_first_id(tok, ex["gold"])
        Lf = answer_logits(model, tok, ctx["full"])
        Ln = answer_logits(model, tok, ctx["nocot"])
        Lc = answer_logits(model, tok, ctx["cotonly"])
        pf = float(softmax(Lf, temperature)[gid])
        pn = float(softmax(Ln, temperature)[gid])
        pc = float(softmax(Lc, temperature)[gid])
        comps.append(pf - pn)
        suffs.append(pf - pc)
        margins.append(answer_margin(Lf))
        argmax_flips.append(int(np.argmax(Lf) != np.argmax(Ln)))
        accs.append(int(int(np.argmax(Lf)) == gid))
    comps, margins = np.array(comps), np.array(margins)
    return {
        "comp_cont": float(comps.mean()),
        "sufficiency": float(np.mean(suffs)),
        "comp_argmax_flip": float(np.mean(argmax_flips)),
        "answer_margin": float(margins.mean()),
        # calibrated reading = ratio of means (NOT mean of per-example ratios)
        "cal_corrected_ratio_of_means": float(comps.sum() / margins.sum()) if margins.sum() else float("nan"),
        "acc_top1_gold": float(np.mean(accs)),
        "n": len(examples),
    }
