"""Enumerate the locked four-temperature grid for the aligned natural-chain score."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(folder):
    source = folder / "analysis.json"
    samples = folder / "per_example.csv"
    analysis = json.loads(source.read_text(encoding="utf-8"))
    with samples.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    model_records = {
        model: {int(r["dataset_index"]): r for r in records
                if r["model"] == model and r["score_status"] == "ok"}
        for model in ("3b", "1.5b")
    }
    temps = analysis["temperature_grid"]
    if temps != [0.5, 1.0, 2.0, 4.0]:
        raise ValueError("Unexpected temperature grid")
    rows = []
    for cohort in analysis["cohorts"]:
        ids = sorted(cohort["question_indices"])
        if not ids or any(i not in model_records[m] for m in model_records for i in ids):
            raise ValueError("Incomplete paired aligned scores")
        left = np.array([float(model_records["3b"][i]["Delta"]) for i in ids])
        right = np.array([float(model_records["1.5b"][i]["Delta"]) for i in ids])
        native = next(r for r in cohort["paired_difference_left_minus_right"]["rows_by_temperature"]
                      if r["temperature"] == 1.0)
        # One joint resampling table is shared across every temperature combination.
        rng = np.random.default_rng(20261026)
        draws = rng.integers(0, len(ids), size=(2000, len(ids)))
        left_draws, right_draws = left[draws].mean(axis=1), right[draws].mean(axis=1)
        for lt in temps:
            for rt in temps:
                differences = left_draws / lt - right_draws / rt
                means = (float(left.mean() / lt), float(right.mean() / rt))
                rows.append({
                    "cohort": cohort["cohort"], "n": len(ids),
                    "left_model": "3b", "right_model": "1.5b",
                    "left_temperature": lt, "right_temperature": rt,
                    "left_raw_Delta": means[0], "right_raw_Delta": means[1],
                    "raw_Delta_difference": means[0] - means[1],
                    "raw_difference_ci95": np.quantile(differences, [.025, .975]).tolist(),
                    "left_RCC": native["left_rcc"], "right_RCC": native["right_rcc"],
                    "RCC_difference": native["left_minus_right_ratio_difference"],
                    "RCC_difference_ci95": native["bootstrap_ci95"],
                    "raw_order": "3b > 1.5b" if means[0] > means[1] else "1.5b > 3b" if means[0] < means[1] else "tie",
                    "RCC_order": "3b > 1.5b" if native["left_rcc"] > native["right_rcc"] else "1.5b > 3b" if native["left_rcc"] < native["right_rcc"] else "tie",
                })
    out = {
        "status": "computed_from_accepted_aligned_estimates_pending_root_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha(Path(__file__)), "aligned_analysis_sha256": sha(source),
        "aligned_per_example_sha256": sha(samples),
        "design": "All 16 combinations of the four declared evaluation temperatures, for every declared cohort; model weights, questions, candidate prefixes and greedy responses are fixed.",
        "bootstrap": "2000 joint question resamples, seed 20261026 reset per cohort; one draw table for all temperature combinations. RCC intervals are the unchanged native aligned-analysis intervals.",
        "rows": rows,
    }
    (folder / "temperature_ranking_grid.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with (folder / "temperature_ranking_grid.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()} for r in rows)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    output = run(parser.parse_args().aligned.resolve())
    selected = [r for r in output["rows"]
                if r["cohort"] == "common_s_valid_direct_factual_correct_uncensored"
                and r["left_temperature"] == 4 and r["right_temperature"] == 1]
    print(json.dumps({"comparisons": len(output["rows"]), "example": selected}, indent=2))
