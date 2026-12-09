"""Score published probability-baseline and aligned log-gap normalizations from cached subset logits (§3.2, Table 2).

Each method retains its published estimand and direction. The aligned log-gap
control is a separate readout, not a renamed ERASER probability difference.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebuttal.lib.normalization import carton_scores, exact_naopc

TEMPERATURES = (0.5, 1.0, 2.0, 4.0)
METRICS = (
    "eraser_comp", "eraser_suff_drop", "carton_norm_comp", "carton_norm_suff",
    "grouped_aopc_comp", "grouped_naopc_comp", "grouped_aopc_suff", "grouped_naopc_suff",
    "argmax_comp_flip", "aligned_delta", "aligned_delta_over_A",
)


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values):
    defined = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(defined)) if defined else None


def score_sample(meta, logits, temperatures=TEMPERATURES):
    """All subset masks here denote retained input features."""
    logits = np.asarray(logits, dtype=np.float64)
    n_features = meta["n_features"]
    full = (1 << n_features) - 1
    if logits.shape[0] != full + 1 or not np.isfinite(logits).all():
        raise ValueError("Complete finite retained-subset cache is required")
    comp_order = tuple(range(1, n_features)) + (0,)
    suff_order = tuple(reversed(comp_order))
    feature_names = ("Q",) + tuple(f"r{i}" for i in range(1, n_features))
    target_pred = meta["predicted_id"]
    alternative = meta["alternative_id"]
    # This contrast has a fixed full-context top-1 and runner-up at every T.
    base_A = float(logits[full, target_pred] - logits[full, alternative])
    base_B = float(logits[1, alternative] - logits[1, target_pred])
    output = []
    for temperature in temperatures:
        shifted = (logits - logits.max(axis=1, keepdims=True)) / temperature
        normalizers = np.exp(shifted).sum(axis=1)
        for target_role, target in (("predicted", target_pred), ("gold_first", meta["gold_first_id"])):
            probabilities = np.exp(shifted[:, target]) / normalizers
            cart = carton_scores(float(probabilities[full]), float(probabilities[0]),
                                 float(probabilities[full ^ 1]), float(probabilities[1]))
            # The NAOPC library uses removed masks, explicitly converted here.
            removed_probabilities = {removed: float(probabilities[full ^ removed]) for removed in range(full + 1)}
            comp = exact_naopc(removed_probabilities, comp_order, feature_names=feature_names)
            suff = exact_naopc(removed_probabilities, suff_order, feature_names=feature_names,
                               direction="lower_is_better")
            A, B = base_A / temperature, base_B / temperature
            row = {
                "sample_id": meta["sample_id"], "dataset_index": meta["dataset_index"],
                "target_role": target_role, "target_id": target,
                "target_is_full_argmax": int(target == target_pred), "temperature": temperature,
                "n_features": n_features, "p_full": float(probabilities[full]),
                "p_empty": float(probabilities[0]), "p_rationale_only": float(probabilities[full ^ 1]),
                "p_complement": float(probabilities[1]), "null_diff": cart.null_diff,
                "eraser_comp": float(probabilities[full] - probabilities[1]),
                "eraser_suff_drop": float(probabilities[full] - probabilities[full ^ 1]),
                "carton_norm_comp": cart.norm_comp.value, "carton_norm_suff": cart.norm_suff.value,
                "carton_status": cart.norm_comp.status,
                "grouped_aopc_comp": comp.aopc, "grouped_naopc_comp": comp.naopc,
                "grouped_aopc_suff": suff.aopc, "grouped_naopc_suff": suff.naopc,
                "naopc_status": comp.status, "naopc_lower": comp.lower_bound, "naopc_upper": comp.upper_bound,
                "argmax_comp_flip": int(meta["argmax_by_mask"][full] != meta["argmax_by_mask"][1]),
                "aligned_A": A if target_role == "predicted" else None,
                "aligned_B": B if target_role == "predicted" else None,
                "aligned_delta": A+B if target_role == "predicted" else None,
                "aligned_delta_over_A": (A+B)/A if target_role == "predicted" and A != 0 else None,
                "aligned_candidate_y": target_pred, "aligned_candidate_yprime": alternative,
                "subset_forwards_nominal": 1 << n_features, "cpu_permutations": math.factorial(n_features),
            }
            output.append(row)
    return output


def metric_value(rows, metric):
    if metric == "aligned_delta_over_A":
        denominator = finite_mean(row["aligned_A"] for row in rows)
        numerator = finite_mean(row["aligned_delta"] for row in rows)
        return numerator/denominator if denominator not in (None, 0.0) else None
    return finite_mean(row[metric] for row in rows)


def aggregate_rows(rows, sample_ids, temperatures=TEMPERATURES):
    indexed = {(row["sample_id"], row["target_role"], row["temperature"]): row for row in rows}
    results = []
    for role in ("predicted", "gold_first"):
        for metric in METRICS:
            if metric == "aligned_delta_over_A":
                common = [sample_id for sample_id in sample_ids if all(
                    indexed[(sample_id, role, temperature)]["aligned_A"] is not None for temperature in temperatures)]
            else:
                common = [sample_id for sample_id in sample_ids if all(
                    indexed[(sample_id, role, temperature)][metric] is not None for temperature in temperatures)]
            for temperature in temperatures:
                current = [indexed[(sample_id, role, temperature)] for sample_id in sample_ids]
                matched = [indexed[(sample_id, role, temperature)] for sample_id in common]
                if metric == "aligned_delta_over_A":
                    n_defined = len(current) if metric_value(current, metric) is not None else 0
                else:
                    n_defined = sum(row[metric] is not None for row in current)
                changes = []
                for sample_id in common:
                    value = indexed[(sample_id, role, temperature)][metric]
                    baseline = indexed[(sample_id, role, 1.0)][metric]
                    if value is not None and baseline is not None:
                        changes.append(abs(value-baseline))
                results.append({"target_role": role, "metric": metric, "temperature": temperature,
                                "n_total": len(current), "n_defined": n_defined,
                                "coverage": n_defined/len(current) if current else 0,
                                "mean_defined": metric_value(current, metric),
                                "n_common_across_T": len(matched),
                                "common_coverage": len(matched)/len(current) if current else 0,
                                "mean_common_across_T": metric_value(matched, metric),
                                "aligned_mean_A": finite_mean(row["aligned_A"] for row in matched) if metric == "aligned_delta_over_A" else None,
                                "aligned_mean_B": finite_mean(row["aligned_B"] for row in matched) if metric == "aligned_delta_over_A" else None,
                                "aligned_mean_Delta": finite_mean(row["aligned_delta"] for row in matched) if metric == "aligned_delta_over_A" else None,
                                "ratio_status": ("ok" if metric_value(matched, metric) is not None else "undefined") if metric == "aligned_delta_over_A" else "not_ratio_of_means",
                                "mean_abs_item_change_from_T1": finite_mean(changes),
                                "fraction_items_changed_gt_1e_6": finite_mean(value > 1e-6 for value in changes)})
    return results


def summarize(source: Path, evidence: Path):
    config_path = source / "measurement_config.json"
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    all_meta = {}
    seed_sets = {}
    for path in sorted(source.glob("seed_*_samples.json")):
        seed = json.loads(path.read_text(encoding="utf-8"))
        included = []
        excluded = []
        for entry in seed["samples"]:
            meta = json.loads((source / entry["metadata"]).read_text(encoding="utf-8"))
            if meta["config_hash"] != configuration["config_hash"]:
                raise ValueError("Mixed measurement configurations")
            if meta["status"] != "measured":
                excluded.append({"sample_id": meta["sample_id"], "reason": meta["status"]})
                continue
            included.append(meta["sample_id"])
            all_meta[meta["sample_id"]] = (meta, source / entry["logits"])
        seed_sets[seed["seed"]] = {"included": included, "excluded": excluded}
    if not all_meta:
        raise ValueError("No completed measurements found")
    scored = {}
    for index, (sample_id, (meta, path)) in enumerate(sorted(all_meta.items()), 1):
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["logits_sha256"]:
            raise ValueError(f"Cached logits checksum mismatch: {path}")
        with np.load(path, allow_pickle=False) as stored:
            scored[sample_id] = score_sample(meta, stored["logits"])
        if index % 50 == 0:
            print(f"CPU scored {index}/{len(all_meta)} unique examples", flush=True)
    rows = [row for result in scored.values() for row in result]
    evidence.mkdir(parents=True, exist_ok=True)
    write_csv(evidence / "normalization_per_example.csv", rows)
    # Keep the fixed target/candidate identities directly inspectable.
    from tokenizers import Tokenizer
    token_file = next(record for record in configuration["assets"]["files"]
                      if record["file"] == "tokenizer.json")
    token_path = Path(token_file["path"])
    if hashlib.sha256(token_path.read_bytes()).hexdigest() != token_file["sha256"]:
        raise ValueError("Tokenizer checksum differs from the measured asset")
    tokenizer = Tokenizer.from_file(str(token_path))
    targets = []
    for sample_id, (meta, _) in sorted(all_meta.items()):
        target = {"sample_id": sample_id, "gold_answer": meta["gold"]}
        for role, field in (("predicted", "predicted_id"), ("alternative", "alternative_id"),
                            ("gold_first", "gold_first_id")):
            target[role+"_id"] = meta[field]
            target[role+"_decoded"] = tokenizer.decode([meta[field]], skip_special_tokens=False)
        target["predicted_equals_gold_first"] = int(meta["predicted_id"] == meta["gold_first_id"])
        targets.append(target)
    write_csv(evidence / "normalization_target_tokens.csv", targets)
    per_seed = []
    for seed, sample_set in seed_sets.items():
        subset = [row for sample_id in sample_set["included"] for row in scored[sample_id]]
        per_seed.extend({"sampling_seed": seed, **row} for row in aggregate_rows(subset, sample_set["included"]))
    write_csv(evidence / "normalization_per_seed.csv", per_seed)
    summary = []
    for role in ("predicted", "gold_first"):
        for metric in METRICS:
            for temperature in TEMPERATURES:
                subset = [row for row in per_seed if row["target_role"] == role and row["metric"] == metric
                          and row["temperature"] == temperature]
                values = [row["mean_common_across_T"] for row in subset if row["mean_common_across_T"] is not None]
                summary.append({"target_role": role, "metric": metric, "temperature": temperature,
                                "mean_across_sampling_seeds": finite_mean(values),
                                "sample_sd_across_sampling_seeds": float(np.std(values, ddof=1)) if len(values)>1 else 0,
                                "n_sampling_seeds": len(values),
                                "mean_common_n": finite_mean(row["n_common_across_T"] for row in subset),
                                "mean_common_coverage": finite_mean(row["common_coverage"] for row in subset),
                                "mean_per_T_coverage": finite_mean(row["coverage"] for row in subset)})
    write_csv(evidence / "normalization_comparison.csv", summary)
    unique_summary = aggregate_rows(rows, list(scored))
    write_csv(evidence / "normalization_unique_samples.csv", unique_summary)
    movements = []
    for role in ("predicted", "gold_first"):
        for metric in METRICS:
            series = [row for row in summary if row["target_role"] == role and row["metric"] == metric]
            values = [row["mean_across_sampling_seeds"] for row in series]
            baseline = next(row["mean_across_sampling_seeds"] for row in series if row["temperature"] == 1)
            defined = [value for value in values if value is not None]
            value_range = max(defined)-min(defined) if defined else None
            movements.append({"target_role": role, "metric": metric,
                              "score_T1": baseline, "score_min": min(defined) if defined else None,
                              "score_max": max(defined) if defined else None,
                              "absolute_span": value_range,
                              "span_over_abs_T1": value_range/abs(baseline) if baseline else None,
                              "max_over_min_if_positive": max(defined)/min(defined) if defined and min(defined)>0 else None})
    write_csv(evidence / "normalization_temperature_movement.csv", movements)
    audit = {"measurement_config": configuration,
             "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "math_module_sha256": hashlib.sha256((ROOT/"rebuttal/lib/normalization.py").read_bytes()).hexdigest(),
             "temperatures": TEMPERATURES, "n_unique_samples": len(scored), "seed_sets": seed_sets,
             "statistics_unit": "paired examples; sampling seeds select overlapping subsets of one frozen model",
             "carton_aggregation": "mean of per-example clipped ratios; mean common sample set across T is the comparison column",
             "aligned_control_aggregation": "ratio of means of Delta and A; per-item ratios are diagnostic fields",
             "naopc_scope": "exact enumeration over Q plus up to 3 contiguous rationale spans; not token-level beam NAOPC",
             "aligned_control_scope": "full-context fixed predicted top1 vs runner-up, rationale removal contrast; separate from ERASER probabilities",
             "progress": json.loads((source/"progress.json").read_text(encoding="utf-8")),
             "directions": {"eraser_suff_drop": "lower", "grouped_aopc_suff": "lower", "grouped_naopc_suff": "lower",
                            "carton_norm_suff": "higher", "carton_norm_comp": "higher"}}
    (evidence/"normalization_provenance.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return summary, movements, audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"outputs/rebuttal_2026_10/normalization")
    parser.add_argument("--evidence",type=Path,default=ROOT/"rebuttal/evidence")
    args=parser.parse_args()
    started=time.monotonic()
    summary,movements,audit=summarize(args.source,args.evidence)
    print(json.dumps({"event":"scored","unique_samples":audit["n_unique_samples"],
                      "elapsed_seconds":time.monotonic()-started},indent=2))
    for row in movements:
        print(json.dumps(row))


if __name__=="__main__":
    main()
