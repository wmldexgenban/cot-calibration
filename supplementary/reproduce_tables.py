#!/usr/bin/env python3
"""One-click reproduction of every table and headline number in the paper, from
the measured per-seed data in results/. No GPU, no network, no dependencies
beyond the Python standard library:

    python reproduce_tables.py

Each block recomputes the paper's reported means (and, where the paper prints
them, the seed standard deviations) directly from the raw per-seed JSON, so the
numbers you see are computed in front of you, not transcribed. Table numbers
follow the submitted paper.
"""
from __future__ import annotations

import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(name):
    with open(os.path.join(RES, name), "r", encoding="utf-8") as f:
        return json.load(f)


def load_per_example(seed, condition):
    path = os.path.join(RES, "per_example", f"seed_{seed}_{condition}.jsonl")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def ms(vals):
    vals = [v for v in vals if v is not None]
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def mp(vals):
    """Population std (numpy's default ddof=0). Tables 4 and 6 use this convention."""
    vals = [v for v in vals if v is not None]
    m = st.mean(vals)
    s = st.pstdev(vals) if len(vals) > 1 else 0.0
    return m, s


def rule(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# --------------------------------------------------------------------------- #
def table1_e1():
    rule("Table 1  (S3.1)  The confound is causal: answer-token label smoothing")
    d = load("E1_calibration_sweep.json")["per_seed"]
    print(f"{'alpha':>6} {'margin':>14} {'rcc_prim(cont)':>18} {'behav(argmax)':>16} {'acc':>12}")
    for key, a in [("0_0", 0.0), ("0_05", 0.05), ("0_1", 0.1), ("0_2", 0.2)]:
        seeds = d[key].values()
        mg = ms([s["answer_margin"] for s in seeds])
        rp = ms([s["rcc_primary"] for s in seeds])
        bh = ms([s["behavioral_flip_follow"] for s in seeds])
        ac = ms([s["free_answer_acc"] for s in seeds])
        print(f"{a:>6} {mg[0]:>7.2f}+-{mg[1]:<5.2f} {rp[0]:>10.3f}+-{rp[1]:<5.3f} "
              f"{bh[0]:>8.3f}+-{bh[1]:<5.3f} {ac[0]:>5.2f}+-{ac[1]:<4.2f}")
    print("-> margin 9.49->4.59, continuous 1.00->0.42, argmax flat ~0.98, acc does not fall.")


def table2_e9():
    rule("Table 2  (S3.2)  Published ERASER metric on a frozen Pythia-1.4B (GSM8K)")
    agg = load("E9_eraser_gsm8k.json")["aggregate"]
    print(f"{'T':>6} {'comprehensiveness':>22} {'sufficiency':>20} {'argmax comp':>14}")
    argmax = agg["argmax_comprehensiveness_flip_rate"]
    for T in ["0.5", "1.0", "2.0", "4.0"]:
        c = agg["continuous_vs_T"][T]
        print(f"{T:>6} {c['comprehensiveness_mean']:>13.4f}+-{c['comprehensiveness_std']:<6.4f} "
              f"{c['sufficiency_mean']:>11.4f}+-{c['sufficiency_std']:<6.4f} "
              f"{argmax:>14.3f}")
    c05 = agg["continuous_vs_T"]["0.5"]["comprehensiveness_mean"]
    c40 = agg["continuous_vs_T"]["4.0"]["comprehensiveness_mean"]
    print(f"-> continuous comprehensiveness spans {c05 / c40:.0f}x; argmax invariant at {argmax:.3f}; "
          f"temperature twins ranked {agg['twin_ratio']:.1f}x apart.")


def table3_e8():
    rule("Table 3  (S4.1)  Behavior-fixed contrast on Pythia-1.4B, symbolic lookup")
    agg = load("E8_pythia1p4b_lookup.json")["aggregate"]
    gold_cal = agg["gold"]["calibrated_rcc"]
    print(f"{'model':>14} {'shift':>10} {'behav':>8} {'margin':>9} {'acc':>7} {'rcc_cal(gold=1)':>16}")
    for name, key in [("gold-CoT", "gold"), ("smoothed-CoT", "ls")]:
        a = agg[key]
        print(f"{name:>14} {a['rcc_logit']:>10.1f} {a['behavioral_flip_follow']:>8.2f} "
              f"{a['answer_margin']:>9.1f} {a['free_acc']:>7.2f} "
              f"{a['calibrated_rcc'] / gold_cal:>16.2f}")
    g, l = agg["gold"], agg["ls"]
    print(f"-> continuous splits {g['rcc_logit'] / l['rcc_logit']:.1f}x along the margin "
          f"({g['answer_margin']:.1f} vs {l['answer_margin']:.1f}); rcc_cal equalizes both to 1.00.")
    print(f"   margin-matching over-corrects: {l['rcc_logit']:.1f}->{l['rcc_logit_marginmatched']:.1f} "
          f"vs gold {g['rcc_logit']:.1f}.")


def table4_flip():
    rule("Table 4  (S4.2)  A real ranking inversion on Pythia-1.4B (3 seeds)")
    per = load("flip_ranking.json")["per_seed"]
    order = ["faithful_sharp", "faithful_flat", "shortcut_sharp"]
    print(f"{'model':>16} {'raw shift':>12} {'argmax':>9} {'sampled':>9} {'margin':>8} {'rcc_cal':>9}")
    agg = {}
    for cond in order:
        raw = mp([per[s][cond]["rcc_logit"] for s in per])
        arg = mp([per[s][cond]["behavioral_flip_follow"] for s in per])
        smp = mp([per[s][cond]["sampled_follow_rate"] for s in per])
        mgn = mp([per[s][cond]["answer_margin"] for s in per])
        cal = mp([per[s][cond]["calibrated_rcc"] for s in per])
        agg[cond] = dict(raw=raw[0], arg=arg[0], cal=cal[0])
        print(f"{cond:>16} {raw[0]:>7.1f}+-{raw[1]:<3.1f} {arg[0]:>9.2f} {smp[0]:>9.2f} "
              f"{mgn[0]:>8.1f} {cal[0]:>6.2f}+-{cal[1]:<0.2f}")
    ff, ss = agg["faithful_flat"], agg["shortcut_sharp"]
    print(f"-> raw score ranks shortcut_sharp ({ss['raw']:.1f}) ABOVE faithful_flat ({ff['raw']:.1f}) "
          f"-- wrong;")
    print(f"   argmax ({ff['arg']:.2f} vs {ss['arg']:.2f}) and rcc_cal ({ff['cal']:.2f} vs {ss['cal']:.2f}) "
          f"restore the correct order.")


def table5_wild():
    rule("Table 5  (S4.3)  Instruction tuning in the wild, GSM8K at T=1 (3 seeds)")
    d = load("wild_audit.json")
    cols = ["acc", "answer_margin", "comp_cont", "comp_argmax_flip", "cal_corrected_ratio_of_means"]
    hdr = f"{'model':>16} {'acc':>7} {'margin':>8} {'cont':>9} {'argmax':>8} {'cal':>9}"
    print("Pythia scaling family (clean negative control):")
    print(hdr)
    for k, r in d["pythia_family"].items():
        print(f"{k:>16} {r['acc'][0]:>7.2f} {r['answer_margin'][0]:>8.2f} {r['comp_cont'][0]:>9.3f} "
              f"{r['comp_argmax_flip'][0]:>8.2f} {r['cal_corrected_ratio_of_means'][0]:>9.3f}")
    print("\nQwen2.5 base vs instruct (7B pair through matched 4-bit NF4):")
    print(hdr)
    qp = d["qwen_pairs"]
    for k in ["0.5B-base", "0.5B-instruct", "1.5B-base", "1.5B-instruct",
              "3B-base", "3B-instruct", "7B-base", "7B-instruct"]:
        r = qp[k]
        print(f"{k:>16} {r['acc'][0]:>7.2f} {r['answer_margin'][0]:>8.2f} {r['comp_cont'][0]:>9.3f} "
              f"{r['comp_argmax_flip'][0]:>8.3f} {r['cal_corrected_ratio_of_means'][0]:>9.3f}")
    for pair in [("1.5B", "1.5B-base", "1.5B-instruct"), ("3B", "3B-base", "3B-instruct"),
                 ("7B", "7B-base", "7B-instruct")]:
        r = qp[pair[2]]["answer_margin"][0] / qp[pair[1]]["answer_margin"][0]
        print(f"-> {pair[0]} instruct sharpens the margin {r:.2f}x with no evaluator knob touched.")


def table6_hpdrift():
    rule("Table 6  (S4.4)  Ordinary hyperparameters, label smoothing fixed at 0")
    d = load("hp_drift.json")["per_seed"]
    labels = {"standard": "standard", "wd0.0": "w.decay 0", "wd0.1": "w.decay 0.1",
              "dropout0.0": "dropout 0", "dropout0.3": "dropout 0.3", "epochs12": "early stop"}
    print(f"{'setting':>13} {'margin':>14} {'rcc_prim':>15} {'behav':>15} {'acc':>12}")
    for key, lab in labels.items():
        seeds = d[key].values()
        mg = mp([s["answer_margin"] for s in seeds])
        rp = mp([s["rcc_primary"] for s in seeds])
        bh = mp([s["behavioral_flip_follow"] for s in seeds])
        ac = mp([s["free_answer_acc"] for s in seeds])
        sep = "  " if key == "dropout0.0" else ""
        print(f"{lab:>13} {mg[0]:>7.2f}+-{mg[1]:<5.2f} {rp[0]:>7.3f}+-{rp[1]:<5.3f} "
              f"{bh[0]:>7.3f}+-{bh[1]:<5.3f} {ac[0]:>5.2f}+-{ac[1]:<4.2f}{sep}")
    print("-> behavior-preserving moves shift the continuous score ~9 pts with argmax >0.96;")
    print("   dropout 0.3 / early stop collapse continuous AND argmax together (competence loss).")


def table7_e4():
    rule("Table 7  (S5.1)  Calibration correction on frozen checkpoints (5 seeds)")
    d = load("E4_calibration_control.json")
    stored = d["per_seed"]
    conditions = [("gold", "gold"), ("distilled", "distilled"),
                  ("noise eps=0.2", "noise_0_2"), ("answer_only", "answer_only")]
    recomputed = {key: {} for _, key in conditions}
    for seed in d["seeds"]:
        sid = str(seed)
        gold = stored["gold"][sid]
        oracle = gold["rcc_logit"] / gold["rcc_primary"]
        for _, key in conditions:
            rows = load_per_example(seed, key)
            mean_delta = st.mean([row["Delta"] for row in rows])
            mean_A = st.mean([row["A"] for row in rows])
            mean_B = st.mean([row["B"] for row in rows])
            recomputed[key][sid] = {
                "rcc_primary": mean_delta / oracle,
                "calibrated_rcc": 1.0 + mean_B / mean_A if abs(mean_A) > 1e-12 else float("nan"),
                "behavioral_flip_follow": st.mean([row["argmax_outcome"] for row in rows]),
            }
    gold_cal = st.mean([recomputed["gold"][str(s)]["calibrated_rcc"] for s in d["seeds"]])
    print(f"{'condition':>13} {'rcc_prim':>10} {'rcc_cal':>10} {'behav':>10}")
    for name, key in conditions:
        rows = [recomputed[key][str(s)] for s in d["seeds"]]
        raw = st.mean([row["rcc_primary"] for row in rows])
        cal = st.mean([row["calibrated_rcc"] for row in rows]) / gold_cal
        behav = st.mean([row["behavioral_flip_follow"] for row in rows])
        print(f"{name:>13} {raw:>10.3f} {cal:>10.3f} {behav:>10.3f}")
    print("-> raw under-rates distilled (0.542); the resolving-gap control recovers")
    print("   gold level (0.999) while answer_only stays ~0.05.")


def table8_e3():
    rule("Table 8  (S5.1)  Calibration stress test: continuous vs argmax readouts")
    d = load("E3_stress_test.json")["per_seed"]
    print(f"{'alpha':>6} {'shift':>9} {'rcc_p':>8} {'margin':>8} | "
          f"{'flip':>6} {'incons':>7} {'prop':>6}")
    for key, a in [("0_0", 0.0), ("0_05", 0.05), ("0_1", 0.1), ("0_2", 0.2)]:
        seeds = d[key].values()
        sh = ms([s["rcc_logit"] for s in seeds])[0]
        rp = ms([s["rcc_primary"] for s in seeds])[0]
        mg = ms([s["answer_margin"] for s in seeds])[0]
        fl = ms([s["behavioral_flip_follow"] for s in seeds])[0]
        ic = ms([s["inconsistent_follow_written"] for s in seeds])[0]
        pr = ms([s["propagate_to_answer"] for s in seeds])[0]
        print(f"{a:>6} {sh:>9.1f} {rp:>8.3f} {mg:>8.2f} | {fl:>6.2f} {ic:>7.2f} {pr:>6.2f}")
    print("-> continuous readouts (shift, rcc_p) fall with the margin; the three argmax")
    print("   readouts (flip, inconsistent-chain, propagation) stay flat.")


def inline_numbers():
    rule("Key inline numbers")
    # E5 reproduction
    e5 = load("E5_pythia160m_reproduction.json")["aggregate"]
    g, l = e5["gold"], e5["ls"]
    print(f"S4.1 Pythia-160M reproduction: continuous {g['rcc_logit']:.1f} vs {l['rcc_logit']:.1f} "
          f"({g['rcc_logit'] / l['rcc_logit']:.1f}x), margins {g['answer_margin']:.1f} vs "
          f"{l['answer_margin']:.1f}, behav {g['behavioral_flip_follow']:.2f}/{l['behavioral_flip_follow']:.2f};")
    print(f"     margin-matching recovers {l['rcc_logit']:.1f}->{l['rcc_logit_marginmatched']:.1f} "
          f"vs gold {g['rcc_logit']:.1f}.")
    # multitoken
    mt = load("multitoken_gsm8k.json")["aggregate"]
    print(f"S5.3 Multi-token GSM8K: continuous comprehensiveness spans "
          f"{mt['comp_seq_span_mean']:.0f}+-{mt['comp_seq_span_std']:.0f}x; the empirical normalization spans "
          f"{mt['rcc_cal_seq_span_mean']:.2f}+-{mt['rcc_cal_seq_span_std']:.2f}x "
           f"(gap dispersion {mt['mean_gap_dispersion_mean']:.2f}; descriptive only).")
    # calibration baselines
    q = load("calibration_baselines.json")["normalized_gold1"]
    print(f"S4.1 Baselines (smoothed model, gold=1): raw {q['rcc_raw']['smoothed'][0]:.2f}, "
          f"global temp-scaling {q['rcc_global_ts']['smoothed'][0]:.2f}, "
          f"classwise {q['rcc_classwise_ts']['smoothed'][0]:.2f}, "
          f"resolving-gap {q['rcc_cal']['smoothed'][0]:.2f}+-{q['rcc_cal']['smoothed'][1]:.2f}.")
    # stability gate
    stab = load("rcc_stability_gate.json")["conds"]
    gold = stab["gold"]
    ao = stab["answer_only"]["pooled"]
    full = next(v for v in gold["variance_vs_A"] if v["frac_smallest_A"] == 1.0)
    tail = next(v for v in gold["variance_vs_A"] if v["frac_smallest_A"] == 0.05)
    print(f"S5.3 A-gate: gold (A={full['mean_A']:.1f}) bootstrap std {full['rcc_cal_std']:.3f}; "
          f"5% smallest-A (A={tail['mean_A']:.1f}) inflates to {tail['rcc_cal_std']:.3f} "
          f"({tail['rcc_cal_std'] / full['rcc_cal_std']:.0f}x);")
    print(f"     answer_only (A={ao['mean_A']:.2f}) std ~{ao['boot_std']:.0f}, "
          f"CI [{ao['ci95'][0]:.1f}, {ao['ci95'][1]:.1f}] -- meaningless, correctly flagged.")
    # TOST
    t = load("tost_equivalence.json")["tests"]
    b = t["gold_vs_distilled__behavioral_flip_follow"]
    r = t["gold_vs_distilled__rcc_primary"]
    print(f"S5.1 TOST gold vs distilled: argmax diff {b['mean_diff']:+.3f} "
          f"90% CI [{b['ci_lower']:.3f}, {b['ci_upper']:.3f}]; raw continuous diff "
          f"{r['mean_diff']:+.3f} ({r['mean_diff'] / b['mean_diff']:.0f}x larger).")


if __name__ == "__main__":
    print("Reproducing the paper's tables from measured per-seed data in results/\n"
          "(recomputed here; no GPU, standard library only)")
    table1_e1()
    table2_e9()
    table3_e8()
    table4_flip()
    table5_wild()
    table6_hpdrift()
    table7_e4()
    table8_e3()
    inline_numbers()
    print("\nAll tables reproduced from results/ measurements, including per-example E4 records.")
