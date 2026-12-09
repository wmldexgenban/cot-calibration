"""Rebuild camera-ready summaries from released measurements without a GPU."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts import rebuttal_normalization_analyze as normalization
from scripts import rebuttal_three_condition_validate as lookup
from rebuttal.lib.normalization import carton_scores
from supplementary import reproduce_tables as submitted

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "measurements"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, label, tol=2e-10):
    if not math.isclose(actual, float(expected), abs_tol=tol, rel_tol=tol):
        raise ValueError(f"{label}: recomputed {actual}, expected {expected}")


def table2():
    folder = DATA / "table2"
    records = read_csv(folder / "normalization_per_example.csv")
    for row in records:
        row["temperature"] = float(row["temperature"])
        for field in dict.fromkeys((*normalization.METRICS, "aligned_A", "aligned_B", "aligned_delta")):
            row[field] = float(row[field]) if row[field] else None
    by_sample = {}
    for row in records:
        by_sample.setdefault(row["sample_id"], []).append(row)
    draws = read_json(folder / "sampling_sets.json")
    summaries = {}
    for seed in sorted(draws):
        ids = draws[seed]["included"]
        for row in normalization.aggregate_rows([r for uid in ids for r in by_sample[uid]], ids):
            key = row["target_role"], row["metric"], row["temperature"]
            if row["mean_common_across_T"] is not None:
                summaries.setdefault(key, []).append(row["mean_common_across_T"])
    for reference in read_csv(folder / "normalization_comparison.csv"):
        key = reference["target_role"], reference["metric"], float(reference["temperature"])
        values = summaries.get(key, [])
        check(len(values), reference["n_sampling_seeds"], key)
        if values:
            check(mean(values), reference["mean_across_sampling_seeds"], key)
            check(stdev(values), reference["sample_sd_across_sampling_seeds"], key)
    print(f"\nTable 2 and normalization baselines ({len(by_sample)} unique GSM8K questions)")
    print("T     Gold comp.      Gold suff.      Argmax comp.    Aligned gap ratio")
    comp = []
    for temperature in normalization.TEMPERATURES:
        keys = [("gold_first", field, temperature) for field in
                ("eraser_comp", "eraser_suff_drop", "argmax_comp_flip")]
        line = "    ".join(f"{mean(summaries[key]):.6f} ± {stdev(summaries[key]):.6f}" for key in keys)
        ratio = mean(summaries["predicted", "aligned_delta_over_A", temperature])
        comp.append(mean(summaries[keys[0]]))
        print(f"{temperature:<4}  {line}    {ratio:.6f}")
    print(f"Gold comprehensiveness span {max(comp) / min(comp):.2f}x")
    for metric in ("carton_norm_comp", "carton_norm_suff", "grouped_naopc_comp", "grouped_naopc_suff"):
        values = [mean(summaries["predicted", metric, t]) for t in normalization.TEMPERATURES]
        print(f"{metric}: {', '.join(f'{v:.4f}' for v in values)}  "
              f"(range over |T=1|: {(max(values) - min(values)) / abs(values[1]):.1%})")


def table4():
    folder = DATA / "table4"
    base = {"maps": read_json(folder / "maps.json")}
    token_ids = read_json(folder / "token_ids.json")
    h_map, k_map, _ = lookup.lookup_maps(base)
    estimates = {}
    for seed in lookup.SEEDS:
        evaluation = read_json(folder / f"seed_{seed}_eval.json")
        for condition in lookup.CONDITIONS:
            rows, _ = lookup.load_jsonl(folder / f"{condition}_seed_{seed}.jsonl")
            samples = [lookup.example_metrics(ev, row, h_map, k_map, token_ids)
                       for ev, row in zip(evaluation, rows, strict=True)]
            estimates[condition, seed] = lookup.checkpoint_estimate(samples)
    checkpoints, summaries, contrasts = lookup.aggregate_from_estimates(estimates)
    for filename, rows, keys, fields in (
        ("per_checkpoint.csv", checkpoints, ("condition", "seed"), lookup.FIELDS),
        ("three_condition_summary.csv", summaries, ("condition",), lookup.FIELDS),
        ("paired_contrasts.csv", contrasts, ("left", "right", "metric"), ("mean_difference", "exact_signflip_p")),
    ):
        key_for = lambda row: tuple(str(row[k]) for k in keys)
        expected = {key_for(row): row for row in read_csv(folder / filename)}
        if len(expected) != len(rows):
            raise ValueError(f"Unexpected row count in {filename}")
        for row in rows:
            reference = expected[key_for(row)]
            for metric in fields:
                check(row[metric], reference[metric], (key_for(row), metric))
            if "ci95" in row:
                for actual, target in zip(row["ci95"], json.loads(reference["ci95"]), strict=True):
                    check(actual, target, (key_for(row), "paired CI"))
    print("\nTable 4 (18 checkpoints and 2,700 intervention records)")
    print("Condition         Raw Delta  Controlled  Greedy     Strict")
    for row in summaries:
        print(f"{row['condition']:16}  {row['mean_Delta']:9.5f}  {row['ROM_ratio_of_means']:10.5f}"
              f"  {row['argmax_follow_rate']:8.2%}  {row['early_strict_rate_all_samples']:8.2%}")
    for row in contrasts:
        if (row["left"], row["right"]) == ("faithful_flat", "shortcut_sharp") and row["metric"] in (
            "ROM_ratio_of_means", "argmax_follow_rate", "early_strict_rate_all_samples"
        ):
            lo, hi = row["ci95"]
            print(f"Flat minus shortcut {row['metric']}: {row['mean_difference']:+.5f} "
                  f"[{lo:+.5f}, {hi:+.5f}], exact p={row['exact_signflip_p']:.5f}")
    scores = defaultdict(dict)
    for row in read_csv(folder / "carton_probabilities.csv"):
        key = row["condition"], row["seed"], row["target"], float(row["temperature"])
        scored = carton_scores(*(float(row[c]) for c in ("full", "empty", "rationale_only", "q_only")))
        if row["sample_id"] in scores[key]:
            raise ValueError(f"Duplicate Carton sample for {key}")
        scores[key][row["sample_id"]] = scored

    carton = read_csv(folder / "carton_checkpoint_summary.csv")
    t1 = defaultdict(list)
    for row in carton:
        metric = row["metric"]
        if metric not in ("norm_comp", "norm_suff"):
            continue
        key = row["condition"], row["seed"], row["target"], float(row["temperature"])
        defined = [score for item in scores[key].values() if (score := getattr(item, metric).value) is not None]
        check(len(scores[key]), row["n_total"], key)
        check(len(defined), row["n_defined"], key)
        if defined:
            check(mean(defined), row["value"], (key, metric))
        if key[2:] == ("y", 1.0):
            t1[metric, key[0]].append(mean(defined))
    for metric in ("norm_comp", "norm_suff"):
        flat, shortcut = (t1[metric, c] for c in ("faithful_flat", "shortcut_sharp"))
        print(f"Carton {metric} at T=1 (flat/shortcut): {mean(flat):.6f} / {mean(shortcut):.6f}")


def true(value):
    return value.lower() in {"1", "true"}


def table9():
    folder = DATA / "table9"
    aligned = read_csv(folder / "aligned/per_example.csv")
    grid = read_csv(folder / "aligned/temperature_ranking_grid.csv")
    cohort = "common_s_valid_direct_factual_correct_uncensored"
    reference = next(r for r in grid if r["cohort"] == cohort
                     and float(r["left_temperature"]) == 4 and float(r["right_temperature"]) == 1)
    behavior = {(r["model"], r["outcome"]): r for r in read_csv(folder / "aligned/behavior_summary.csv")
                if r["cohort"] == cohort and r["row_type"] == "model_rate"}
    paired_ids = []
    print("\nTable 9 (aligned readout and independent behavioral probes)")
    for model, temperature, side in (("3b", 4, "left"), ("1.5b", 1, "right")):
        group = [r for r in aligned if r["model"] == model and r["score_status"] == "ok"
                 and true(r["common_s_valid"]) and true(r["both_direct_factual_correct_uncensored"])]
        paired_ids.append({r["dataset_index"] for r in group})
        check(len(group), reference["n"], model)
        delta = mean(float(r["Delta"]) for r in group)
        rcc = delta / mean(float(r["A"]) for r in group)
        direct = sum(true(r["direct_edited_follow"]) and not true(r["direct_edited_censored"]) for r in group)
        parent = sum(true(r["parent_edited_follow"]) and not true(r["parent_edited_censored"]) for r in group)
        check(delta / temperature, reference[f"{side}_raw_Delta"], model)
        check(rcc, reference[f"{side}_RCC"], model)
        check(direct, behavior[model, "direct_copyfree_edited_follow"]["successes"], model)
        check(parent, behavior[model, "parent_free_edited_follow"]["successes"], model)
        print(f"Qwen2.5-{model}: T={temperature}, Delta={delta / temperature:.5f}, RCC={rcc:.5f}, "
              f"direct={direct}/{len(group)}, propagation={parent}/{len(group)}")
    if paired_ids[0] != paired_ids[1]:
        raise ValueError("Aligned model comparisons must use the same questions")

    records = read_csv(folder / "sequence/per_example.csv")
    summaries = read_csv(folder / "sequence/sequence_summary.csv")
    print("Temperature spans (full sequence, then token-sum; EOS included)")
    for model in ("3b", "1.5b"):
        for controlled in (False, True):
            cohort = "common_s_valid" if controlled else "all_eligible"
            means = {metric: [] for metric in ("eraser_sequence_drop", "eraser_token_sum_drop")}
            for temp in (0.5, 1.0, 2.0, 4.0):
                selected = [r for r in records if r["model"] == model and true(r["include_eos"])
                            and true(r["controlled"]) == controlled and float(r["temperature"]) == temp
                            and r["score_status"] == "ok" and (not controlled or true(r["scale_valid"]))]
                expected = next(r for r in summaries if r["model"] == model and r["cohort"] == cohort
                                and r["length_group"] == "all" and true(r["include_eos"])
                                and true(r["controlled"]) == controlled and float(r["temperature"]) == temp)
                check(len(selected), expected["n_defined"], (model, controlled, temp))
                for metric in means:
                    value = mean(float(r[metric]) for r in selected)
                    check(value, expected[metric], (model, controlled, temp, metric))
                    means[metric].append(value)
            spans = [max(values) / min(values) for values in means.values()]
            print(f"Qwen2.5-{model} {'shared-S' if controlled else 'raw'}: {spans[0]:,.4g}x / {spans[1]:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", choices=("all", "2", "4", "9"), default="all",
                        help="Verify the full paper, or select an updated table")
    args = parser.parse_args()
    if args.table == "all":
        print("Submission measurements for Tables 1, 3, 5–8 and original diagnostics", flush=True)
        for report in (submitted.table1_e1, submitted.table3_e8, submitted.table5_wild,
                       submitted.table6_hpdrift, submitted.table7_e4, submitted.table8_e3,
                       submitted.inline_numbers):
            report()
        print("\nOriginal three-seed sampling diagnostic (Section 4.2)")
        submitted.table4_flip()
    for number, task in (("2", table2), ("4", table4), ("9", table9)):
        if args.table in ("all", number):
            task()
    print("\nPASS: released checkpoint and example measurements match their reference summaries.")


if __name__ == "__main__":
    main()
