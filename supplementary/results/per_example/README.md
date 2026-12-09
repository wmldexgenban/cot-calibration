# Per-example E4 records

These compact JSONL files contain the sample-level records used to compute the
calibration-control result in Table 7. There are 5 seeds, 4 conditions, and 150
different-answer counterfactuals per seed and condition (3,000 records total).
The records were exported from the frozen checkpoints and test examples used for
`E4_calibration_control.json`; they are not reconstructed from the aggregate
means.

Each line contains:

| Field | Meaning |
|---|---|
| `sample_id` | Stable task/split/index identifier |
| `counterfactual_id` | Identifier for the selected intervention |
| `A` | Correct-chain resolving log-probability gap |
| `B` | Flipped-chain counterfactual swing |
| `Delta` | `A + B`, the RCC log-probability difference-in-differences |
| `margin` | Mean top-1 minus top-2 answer-logit gap for the two answer contexts |
| `argmax_outcome` | 1 if greedy parsing follows the counterfactual answer, else 0 |
| `gold_answer` / `counterfactual_answer` | Original and intervened answer labels |
| `parsed_result` | Greedy decoded answer and whether it matches the counterfactual |

Raw vocabulary-sized logits are intentionally not shipped; the records preserve
the derived per-example quantities needed for the reported E4 means while keeping
the anonymous package small. The Tier-1 driver recomputes Table 7 directly from
these JSONL records.
