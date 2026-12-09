"""Run a fixed Table 4 replication budget serially on the shared GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/rebuttal_flip_replication.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--conditions", nargs="+", default=["faithful_flat", "shortcut_sharp"],
                        choices=["faithful_sharp", "faithful_flat", "shortcut_sharp"])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--n-eval", type=int, default=150)
    parser.add_argument("--n-sample", type=int, default=60)
    parser.add_argument("--k-sample", type=int, default=8)
    args = parser.parse_args()
    if os.environ.get("CONDA_DEFAULT_ENV") != "all-in-rag":
        raise RuntimeError("Activate all-in-rag before starting the queue")
    # Compiler and temporary files belong to this writable workspace, including
    # optional kernels imported by PEFT's installed quantization dispatchers.
    runtime_root = ROOT / "outputs/rebuttal_2026_10/runtime_cache"
    runtime_environment = {}
    for variable, subdir in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                             ("TORCH_EXTENSIONS_DIR", "extensions"), ("CUDA_CACHE_PATH", "cuda"),
                             ("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp")):
        folder = runtime_root / subdir
        folder.mkdir(parents=True, exist_ok=True)
        runtime_environment[variable] = str(folder)
    child_environment = {**os.environ, **runtime_environment}
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_root / "logs"
    log_dir.mkdir(exist_ok=True)
    budget = {"seeds": args.seeds, "conditions": args.conditions, "n_train": args.n_train,
              "epochs": args.epochs, "n_eval": args.n_eval, "n_sample": args.n_sample,
              "k_sample": args.k_sample, "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
              "model_revision": "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"}
    budget_path = args.output_root / "queue_budget.json"
    if budget_path.exists():
        assert json.loads(budget_path.read_text(encoding="utf-8")) == budget, "Use a separate output root for a new budget/source"
    else:
        write_json(budget_path, budget)
    state = {"pid": os.getpid(), "started_utc": now(), "status": "running", "completed_jobs": [],
             "budget": budget, "runtime_environment": runtime_environment, "current_job": None}
    state_path = args.output_root / "queue_progress.json"
    common = ["--model-path", str(ROOT / "outputs/rebuttal_2026_10/assets/pythia-1.4b"),
              "--output-root", str(args.output_root), "--n-train", str(args.n_train),
              "--epochs", str(args.epochs), "--n-eval", str(args.n_eval),
              "--n-sample", str(args.n_sample), "--k-sample", str(args.k_sample)]
    # Each pair is evaluated as soon as trained; no concurrent model processes.
    for seed in args.seeds:
        for condition in args.conditions:
            manifests = list((args.output_root / "runs" / condition / f"seed_{seed}").glob("*/manifest.json"))
            if len(manifests) > 1:
                raise RuntimeError("Multiple configurations in a queue slot; inspect before resuming")
            mode = "train"
            if manifests:
                saved = json.loads(manifests[0].read_text(encoding="utf-8"))
                if saved["status"] == "training" and saved.get("last_completed_epoch", 0) > 0:
                    mode = "resume"
            for phase in (mode, "eval"):
                if hashlib.sha256(RUNNER.read_bytes()).hexdigest() != budget["runner_sha256"]:
                    raise RuntimeError("Runner changed during the fixed queue")
                command = [sys.executable, "-B", "-u", str(RUNNER), "--mode", phase,
                           "--seeds", str(seed), "--conditions", condition, *common]
                log_path = log_dir / f"seed_{seed}_{condition}_{phase}.log"
                job = {"seed": seed, "condition": condition, "phase": phase,
                       "started_utc": now(), "command": command, "log": str(log_path)}
                with log_path.open("a", encoding="utf-8") as log:
                    log.write("\n"+json.dumps({"queue_job": job})+"\n")
                    log.flush()
                    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                             env=child_environment,
                                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    job["pid"] = child.pid
                    state["current_job"] = job
                    state["updated_utc"] = now()
                    write_json(state_path, state)
                    print(json.dumps({"event": "job_started", **job}), flush=True)
                    code = child.wait()
                job.update(exit_code=code, ended_utc=now())
                if code:
                    state["status"] = "failed"
                    write_json(state_path, state)
                    raise RuntimeError(f"Queue halted; see {log_path}")
                state["completed_jobs"].append(job.copy())
                state["current_job"] = None
                state["updated_utc"] = now()
                write_json(state_path, state)
                print(json.dumps({"event": "job_finished", "seed": seed, "condition": condition, "phase": phase}), flush=True)
    state.update(status="measured_pending_review", ended_utc=now())
    write_json(state_path, state)
    print(json.dumps({"event": "queue_measured", "state": str(state_path)}), flush=True)


if __name__ == "__main__":
    main()
