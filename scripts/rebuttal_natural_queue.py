"""Run the fixed natural-chain experiment serially on the local GPU."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "all-in-rag":
        raise RuntimeError("Activate all-in-rag first")
    out, evidence = args.out.resolve(), args.evidence.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    paths = [ROOT / "scripts/rebuttal_natural_measure.py",
             ROOT / "scripts/rebuttal_natural_analyze.py",
             ROOT / "rebuttal/lib/natural_chain.py", Path(__file__).resolve()]
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    for path in paths:
        target = out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != sha(path):
            raise RuntimeError(f"Existing source snapshot differs: {target}")
        if not target.exists():
            target.write_bytes(path.read_bytes())
    shared = ["--generation-model", "3b", "--n", str(args.n), "--seed", str(args.seed),
              "--precision", "bf16", "--generation-batch-size", "4",
              "--max-new-tokens", "384", "--continuation-tokens", "256",
              "--answer-tokens", "32", "--max-length", "1536", "--out", str(out)]
    measure, analyze = str(paths[0]), str(paths[1])
    commands = [("generate_3b", [sys.executable, "-B", "-u", measure, "--phase", "generate", "--model", "3b", *shared]),
                ("evaluate_3b", [sys.executable, "-B", "-u", measure, "--phase", "evaluate", "--model", "3b", *shared]),
                ("evaluate_1.5b", [sys.executable, "-B", "-u", measure, "--phase", "evaluate", "--model", "1.5b", *shared]),
                ("analyze", [sys.executable, "-B", "-u", analyze, "--source", str(out), "--out", str(evidence), "--models", "3b", "1.5b"])]
    budget = {"n": args.n, "seed": args.seed, "precision": "bf16", "generation_batch_size": 4,
              "source_sha256": frozen, "commands": commands}
    budget_path = out / "queue_budget.json"
    if budget_path.exists():
        if json.loads(budget_path.read_text(encoding="utf-8")) != json.loads(json.dumps(budget)):
            raise RuntimeError("Existing formal budget differs")
    else:
        write(budget_path, budget)
    state_path = out / "queue_progress.json"
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        if old.get("status") == "measured_pending_root_review":
            print(json.dumps({"event": "already_complete", "out": str(out)}), flush=True)
            return
        write(out / f"queue_history_{os.getpid()}.json", old)
    state = {"pid": os.getpid(), "status": "running", "started_utc": now(),
             "budget": str(budget_path), "source_sha256": frozen, "completed_jobs": [], "current_job": None}
    write(state_path, state)
    try:
        for phase, command in commands:
            if any(sha(ROOT / path) != digest for path, digest in frozen.items()):
                raise RuntimeError("Frozen formal source changed")
            log_path = logs / (phase + ".log")
            job = {"phase": phase, "command": command, "log": str(log_path), "started_utc": now()}
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps({"queue_job": job}) + "\n")
                log.flush()
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                job["pid"] = child.pid
                state.update(current_job=job, updated_utc=now())
                write(state_path, state)
                print(json.dumps({"event": "phase_started", **job}), flush=True)
                code = child.wait()
            job.update(exit_code=code, ended_utc=now())
            state["completed_jobs"].append(job.copy())
            state.update(current_job=None, updated_utc=now())
            write(state_path, state)
            if code:
                raise RuntimeError(f"{phase} failed; inspect {log_path}")
        state.update(status="measured_pending_root_review", ended_utc=now())
        write(state_path, state)
        print(json.dumps({"event": "formal_measurement_complete", "evidence": str(evidence)}), flush=True)
    except BaseException as error:
        state.update(status="failed", ended_utc=now(), error=repr(error))
        write(state_path, state)
        raise


if __name__ == "__main__":
    main()
