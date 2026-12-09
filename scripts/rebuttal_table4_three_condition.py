"""Join the independently saved six-seed Table 4 runs across three conditions."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import rebuttal_flip_analyze as accepted

FIELDS = ("mean_A", "mean_B", "mean_Delta", "ROM_ratio_of_means", "argmax_follow_rate",
          "mean_answer_margin", "early_strict_rate_all_samples", "copyfree_coverage", "early_coverage",
          "free_answer_accuracy", "free_answer_parse_coverage")


def paired(values):
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    avg = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(n))
    if se:
        critical = float(student_t.ppf(.975, n-1))
        ci = [avg-critical*se, avg+critical*se]
        p = float(2*student_t.sf(abs(avg/se), n-1))
    else:
        ci = [avg, avg]
        p = 1.0 if avg == 0 else 0.0
    signed = [abs(float(np.mean(x*np.asarray(signs)))) for signs in itertools.product((-1, 1), repeat=n)]
    p_exact = sum(v >= abs(avg)-1e-12 for v in signed)/len(signed)
    return {"mean_difference": avg, "ci95": ci, "paired_t_p": p, "exact_signflip_p": p_exact,
            "seed_differences": x.tolist(), "n_seeds": n}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})


def verify_artifacts(run):
    result = {}
    for kind in ("adapter", "tokenizer"):
        source = run["source_root"].resolve()
        path = (source/run["manifest"][kind+"_path"]).resolve()
        path.relative_to(source)
        files = {str(p.relative_to(path)).replace("\\", "/"): {"bytes": p.stat().st_size,
                 "sha256": accepted.sha256_file(p)} for p in sorted(path.rglob("*")) if p.is_file()}
        actual = {"aggregate_sha256": accepted.sha256_bytes(accepted.canonical_bytes(files)), "files": files}
        if not files or actual != run["manifest"].get(kind+"_artifact"):
            raise RuntimeError(f"{kind} artifact differs from saved measurement: {path}")
        result[kind] = {"path": str(path), **actual}
    known = {"runner": ROOT/"scripts/rebuttal_flip_replication.py", "run_flip_triple": ROOT/"scripts/run_flip_triple.py",
             "run_scale_v9": ROOT/"scripts/run_scale_v9.py", "model_revision_registry": ROOT/"supplementary/hf/common.py"}
    sources = run["config"]["source_sha256"]
    for name, expected in sources.items():
        if name not in known or accepted.sha256_file(known[name]) != expected:
            raise RuntimeError(f"Measurement source changed: {name}")
    result["source_sha256"] = sources
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for source in args.sources:
        discovered, _ = accepted.discover_complete_runs(source.resolve())
        if set(discovered) & set(runs):
            raise RuntimeError("Ambiguous duplicate checkpoint identity")
        runs.update(discovered)
    if set(runs) != {(condition, seed) for condition in accepted.CONDITIONS for seed in range(6)}:
        raise RuntimeError("Wait for all 18 complete condition/seed runs")
    artifacts = {key: verify_artifacts(run) for key, run in runs.items()}
    protocol_checks = accepted.validate_same_seed_protocol(runs)
    summary_checks = []
    estimates = {key: accepted._run_estimates(run, summary_checks) for key, run in runs.items()}
    for key, run in runs.items():
        parsed = 0
        correct = 0
        legacy_disagreements = 0
        for row in run["records"].values():
            match = re.search(r"\bAnswer:\s*([A-Za-z]+)\s*\.?\s*$", row["free_generation"])
            explicit = match.group(1) if match else None
            parsed += explicit is not None
            is_correct = explicit == row["meta"]["v"]
            correct += is_correct
            legacy_disagreements += bool(row["free_answer_correct"]) != is_correct
        estimates[key]["free_answer_accuracy"] = correct/len(run["records"])
        estimates[key]["free_answer_parse_coverage"] = parsed/len(run["records"])
        summary_checks.append({"condition": key[0], "seed": key[1],
                               "explicit_terminal_answer_n": parsed, "explicit_correct_n": correct,
                               "legacy_accuracy_disagreements": legacy_disagreements,
                               "definition": "Terminal explicit Answer token compared to meta.v; no fallback"})
    checkpoints = [{"condition": condition, "seed": seed, "n": estimates[(condition, seed)]["n_eval"],
                    **{field: estimates[(condition, seed)][field] for field in FIELDS}}
                   for condition in accepted.CONDITIONS for seed in range(6)]
    summary = [{"condition": condition, "n_seeds": 6,
                **{field: float(np.mean([estimates[(condition, seed)][field] for seed in range(6)])) for field in FIELDS}}
               for condition in accepted.CONDITIONS]
    differences = []
    for left, right in itertools.combinations(accepted.CONDITIONS, 2):
        for field in FIELDS:
            differences.append({"left": left, "right": right, "metric": field,
                                **paired([estimates[(left, seed)][field]-estimates[(right, seed)][field] for seed in range(6)])})
    evidence = {"status": "measured_pending_independent_review", "checkpoints": 18, "paired_seeds": 6,
                "eval_records": sum(r["n"] for r in checkpoints),
                "source_roots": [str(source.resolve()) for source in args.sources],
                "aggregation_script_sha256": accepted.sha256_file(Path(__file__)),
                "accepted_parser_sha256": accepted.sha256_file(Path(accepted.__file__)),
                "protocol_checks": protocol_checks, "summary_checks": summary_checks,
                "per_checkpoint": checkpoints, "summary": summary, "paired_contrasts": differences,
                "source_manifests": [{"condition": c, "seed": s, "path": str(run["manifest_path"]),
                                      "sha256": accepted.sha256_file(run["manifest_path"]),
                                      "config_file_sha256": run["config_file_sha256"],
                                      "config_canonical_sha256": run["config_sha256"],
                                      "data_file_sha256": run["data_file_sha256"],
                                      "data_canonical_sha256": run["data_sha256"],
                                      "per_sample_sha256": run["per_sample_sha256"],
                                      "summary_sha256": run["summary_sha256"],
                                      "verified_artifacts": artifacts[(c, s)]}
                                     for (c, s), run in sorted(runs.items())]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"analysis.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    save_csv(args.out/"per_checkpoint.csv", checkpoints)
    save_csv(args.out/"three_condition_summary.csv", summary)
    save_csv(args.out/"paired_contrasts.csv", differences)
    print(json.dumps({"summary": summary, "paired_contrasts": differences}), flush=True)


if __name__ == "__main__":
    main()
