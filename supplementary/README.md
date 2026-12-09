# Controlled-substrate and initial pretrained experiments

This directory contains the controlled from-scratch transformer experiments and initial pretrained drivers. Run the [root reproduction command](../README.md#check-the-paper-on-cpu) to verify all nine paper tables (including six-seed Table 4 and self-generated GSM8K Table 9).

## Check the archived measurements and identity

Run from this directory.

```bash
python reproduce_tables.py
python faithfulness/softmax_identity.py
```

The first command reads [the saved results](results/README.md), with per-example recomputation for Table 7. The second is a numerical check of the aligned single-token temperature identity and argmax invariance.

## Run the original experiment drivers

Use the [GPU environment](../REPRODUCING.md#gpu-environment). For the 7B audit, install `bitsandbytes==0.49.0` as well. The original scripts pin upstream model and dataset revisions in [hf/common.py](hf/common.py).

```bash
python -m fromscratch.run_e1_e3 --smoke
python -m fromscratch.run_e1_e3 --seeds 101 102 103 104 105
python -m hf.run_eraser --n 100 --seed 0
python -m hf.run_wild --n 200 --seed 0
python -m hf.run_multitoken --n 40 --seed 0
python -m hf.run_reproduction --exp e8 --seeds 0 1 2
python -m hf.run_flip --seeds 0 1 2
```

The archived drivers are convenience implementations of the original experimental designs. The published original-run numbers, including the Pythia-160M comparison and hyperparameter audit, can be recalculated from the accompanying measurements. The archived Pythia-160M driver’s three-epoch default differs from the original 12-epoch run.
