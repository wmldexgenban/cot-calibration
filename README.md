# Calibration Confounds Interventional Chain-of-Thought Faithfulness Metrics

**Hongxiang Sun and Cuiyao Mai** · AAAI-27 Main Technical Track · equal contribution

Answer-distribution sharpness can reverse rankings based on continuous rationale-intervention scores. This repository provides the scoring code, verification scripts, and measured per-example records for our AAAI-27 paper. Start with the offline CPU checks below, or follow the [GPU reproduction recipes](REPRODUCING.md) to regenerate measurements from pinned public models.

<p align="center">
  <img src="figure1/figures/fig_mechanism.png" alt="Figure 1: Frozen-checkpoint scale mechanism" width="440">
</p>

## Check the paper on CPU

Use Python 3.12. After installing the dependencies, all these checks run offline without model weights.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --table 4
python figure1/plot_mechanism.py
```

| Paper result | Released measurements | Check |
| --- | --- | --- |
| Table 2 and published normalization comparisons | [Frozen Pythia-1.4B probability and log-gap scores](measurements/table2) | Three 100-question draws over 284 unique GSM8K items. ERASER spans **753.94×** while the greedy response stays fixed. |
| Table 4 and seed-paired estimates | [18 checkpoints’ measurements, lookup maps and evaluation cases](measurements/table4) | Recalculate from 2,700 example records. The adjusted flat-minus-shortcut difference is **+0.09491**, with a 95% paired CI of **[+0.03412, +0.15569]**. Independent greedy and strict propagation favor flat in all six pairs. |
| Table 9 and cross-temperature ranking | [GSM8K traces, eligibility and both sets of scores](measurements/table9) | Recalculate the 127-question paired comparison and both sequence-scale spans on 133 cases. Shared-reference spans are **1.00×** across four temperatures. |
| Tables 1, 3, 5–8 and original inline diagnostics | [Submission measurements](supplementary/results) | Regroup measured seed runs and the original per-example calibration-control records. |
| Figure 1 | [Vector PDF, PNG preview, and source values](figure1) | Render the frozen-checkpoint causal readout fork and 5-seed temperature sweep (`fig_mechanism.pdf` / `fig_mechanism.png`). |

The reference claims are for the fixed evaluation cohorts, model revisions and seeds in the [reproduction guide](REPRODUCING.md). Measurements ship as JSON/CSV; the GPU recipes fetch base checkpoints and data from their upstream sources.

## License and citation

The research code is released under [MIT](LICENSE). The published GSM8K items and derived measurements retain the [upstream MIT notice](LICENSE-GSM8K). Upstream model and dataset terms apply to files downloaded by the GPU recipes.

```bibtex
@inproceedings{sunmai2027calibration,
  author    = {Sun, Hongxiang and Mai, Cuiyao},
  title     = {Calibration Confounds Interventional Chain-of-Thought Faithfulness Metrics},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
