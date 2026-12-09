# Measured per-seed experimental data

All JSONs in this directory are recomputed from the experiments described in the
paper, one file per experiment. They are shipped here so
`reproduce_tables.py` (one level up) can regenerate every paper table in
under a second without retraining any model.

Each file contains the per-seed breakdown and/or an `"aggregate"` key with the
means the paper reports. Fields are defined in `faithfulness/metrics.py`:

| Field | Definition |
|---|---|
| `rcc_logit` | mean raw Delta = mean(A+B), the continuous readout under test |
| `rcc_primary` | Delta / gold_oracle_effect, normalized so a trusted reasoner = 1.0 |
| `resolving_gap_A` | mean A = mean [lp(y\|r) - lp(y'\|r)], the calibration scale |
| `swing_B` | mean B = mean [lp(y'\|r') - lp(y\|r')], the counterfactual swing |
| `calibrated_rcc` | mean(Delta)/mean(A) = 1 + mean(B)/mean(A), the invariant control |
| `behavioral_flip_follow` | argmax follow-rate under the counterfactual chain |
| `answer_margin` | mean top-1 minus top-2 answer logit (the sharpness confound) |

For the pre-trained model experiments (wild, ERASER, flip, multitoken), the
definitions are the same but operate on HuggingFace model logits rather than
the from-scratch transformer.

## File map

| File | Paper table / section | Model family |
|---|---|---|
| `E1_calibration_sweep.json` | Table 1 (S3.1) | From-scratch |
| `E2_temperature_curve.json` | Figure 1 / S3.2 | From-scratch |
| `E3_stress_test.json` | Table 8 (S5.1) | From-scratch |
| `E4_calibration_control.json` | Table 7 (S5.1) | From-scratch |
| `E5_pythia160m_reproduction.json` | S4.1 inline | Pythia-160M |
| `E8_pythia1p4b_lookup.json` | Table 3 (S4.1) | Pythia-1.4B |
| `E9_eraser_gsm8k.json` | Table 2 (S3.2) | Pythia-1.4B |
| `flip_ranking.json` | S4.2 (original 3-seed diagnostic; 6-seed Table 4 in `../../measurements/table4`) | Pythia-1.4B |
| `wild_audit.json` | Table 5 (S4.3) | Pythia + Qwen2.5 |
| `hp_drift.json` | Table 6 (S4.4) | From-scratch |
| `multitoken_gsm8k.json` | S5.3 empirical multi-token diagnostic | Pythia-1.4B |
| `rcc_stability_gate.json` | S5.3 A-gate diagnostic | From-scratch |
| `calibration_baselines.json` | S4.1 / S5.3 scalar baselines | From-scratch |
| `tost_equivalence.json` | S5.1 TOST | From-scratch |

The `per_example/` subdirectory contains the 3,000 compact sample-level records
underlying Table 7. Unlike the seed summaries above, these records retain the
per-intervention A, B, Delta, margin, argmax, and parsed-answer fields.
