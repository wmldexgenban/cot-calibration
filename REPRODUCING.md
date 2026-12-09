# Reproducing measurements

## CPU from measured records

`python reproduce.py` prints the paper’s tables and inline diagnostics, including the original three-seed sampling diagnostic and the final six-seed Table 4. Select `--table 2`, `--table 4`, or `--table 9` for a single updated table. Table 2 averages within each sampling draw before averaging across draws. Table 4 pairs by training seed and uses an exact sign-flip test over the six seed contrasts. Table 9 pairs by GSM8K question and uses the same eligibility and direct-answer censoring rules as the paper.

The compact release includes scores, target probabilities and selected tokens for CPU recomputation. The GPU path below rebuilds full-vocabulary caches and LoRA checkpoints locally. The originally submitted experiments and archived commands are in [supplementary/](supplementary). The final CPU checks for Tables 2, 4 and 9 use [measurements/](measurements).

## GPU environment

Use Python 3.12 and a CUDA GPU with BF16 support. The final measurement launches ran serially on a single 8 GB RTX 5070 Laptop. The files for Pythia, Qwen and GSM8K total about 12 GB before caches and training outputs. The commands below assume a fresh checkout and use persistent output directories for resuming interruptions.

```bash
conda create -n all-in-rag python=3.12 pip
conda activate all-in-rag
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python scripts/fetch_assets.py --scope all
```

For Tables 2 and 4 alone, use `--scope pythia`. For Table 9 alone, use `--scope natural`. The downloader checks sizes and SHA-256 digests against [the versioned asset list](scripts/assets.json).

| Asset | Pinned revision |
| --- | --- |
| [Pythia-1.4B](https://huggingface.co/EleutherAI/pythia-1.4b) | `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` |
| [GSM8K test](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |

### Table 2 and normalization comparisons

The first command saves logits from the frozen model. The second computes ERASER, Carton, grouped exact NAOPC and the aligned candidate gap at four temperatures on the same dataset draws.

```bash
python scripts/rebuttal_normalization_measure.py --out outputs/table2 --seeds 0 1 2 --n 100 --groups 3 --max-length 1024
python scripts/rebuttal_normalization_analyze.py --source outputs/table2 --evidence outputs/table2-report
```

### Table 4 ranking reversal

The queue trains and evaluates each condition/seed serially. It uses 3,000 training examples, four epochs, 150 paired evaluation examples per seed, BF16, and LoRA rank 16. The two output roots distinguish the twelve flat/shortcut runs from the six sharp runs.

```bash
python scripts/rebuttal_table4_queue.py --seeds 0 1 2 3 4 5 --conditions faithful_flat shortcut_sharp --output-root outputs/table4-flat --n-train 3000 --epochs 4 --n-eval 150 --n-sample 60 --k-sample 8
python scripts/rebuttal_table4_queue.py --seeds 0 1 2 3 4 5 --conditions faithful_sharp --output-root outputs/table4-sharp --n-train 3000 --epochs 4 --n-eval 150 --n-sample 60 --k-sample 8
python scripts/rebuttal_table4_three_condition.py --sources outputs/table4-flat outputs/table4-sharp --out outputs/table4-report
python scripts/rebuttal_three_condition_validate.py --sources outputs/table4-flat outputs/table4-sharp --aggregate outputs/table4-report --evidence outputs/table4-report/independent_validation.json
```

The four-context Carton extension can be recalculated on CPU from the released probability measurements with `python reproduce.py --table 4`. The [measurement runner](scripts/rebuttal_table4_normalization.py) records how those probabilities were obtained from the 12 audited flat/shortcut checkpoints.

### Table 9 generated natural-language chains

The queue draws 400 GSM8K questions with seed 20261027, generates traces with Qwen2.5-3B-Instruct and evaluates the eligible verified traces on both Qwen models. The aligned and complete-answer analyses use separate score definitions and share the measured intervention outcomes.

```bash
python scripts/rebuttal_natural_queue.py --out outputs/table9 --evidence outputs/table9-initial --n 400 --seed 20261027
python scripts/rebuttal_natural_analyze_stable.py --source outputs/table9 --out outputs/table9-sequence --models 3b 1.5b
python scripts/rebuttal_natural_stable_validate.py --run-root outputs/table9 --analysis-dir outputs/table9-sequence --output outputs/table9-sequence/independent_validation.json --tolerance 1e-8
python scripts/rebuttal_natural_aligned.py --source outputs/table9 --analysis outputs/table9-initial/analysis.json --out outputs/table9-aligned
python scripts/rebuttal_natural_temperature_ranking.py --aligned outputs/table9-aligned
```

### Original small-model and pretrained experiments

Run the original scripts from `supplementary/`. See the [submission package](supplementary/README.md) for exact archival inputs, convenience training/evaluation commands and table mappings.
