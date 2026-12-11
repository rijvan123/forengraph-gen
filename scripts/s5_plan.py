# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5_plan.py - project the S5 E1 compute from the S4 census and timings (logs/budget_s5.json, bench of batched
sampling) for candidate caps, so the E1 grid fits about 4-8 hours on this 4-vCPU workspace.
Cost model (measured at S4, 4 threads): training step 0.17 + 0.00025 n s; K = 10 x S = 20 sampling 1.0 s for a
subgraph of <= 150 nodes (disjoint-union batching) and 2.9 + 0.0199 n s above; S = 50 costs 2.5 x S = 20.
Usage: python3 -I scripts/s5_plan.py <s4_root> <out_json>"""
import collections, csv, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
root, out = sys.argv[1:3]
rows = [r for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
sizes = collections.defaultdict(list)
for r in rows:
    nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz"); subs, _ = split_subgraphs(nodes, dedup(ev, np.ones(len(ev["t"]), bool)))
    sizes[r["incident_id"], r["split"]] = sorted(len(v) for v in subs)
rng = np.random.default_rng(20261208)
def capped(split, cap):
    out = []
    for (i, s), v in sizes.items():
        if s == split: out += list(rng.choice(v, min(cap, len(v)), replace=False))
    return np.array(out)
train_step = lambda n: 0.17 + 0.00025 * n
samp20 = lambda n: np.where(n <= 150, 1.0, 2.9 + 0.0199 * n)
plans = {}
for name, tcap, ecap, epochs, masks, cfgs, seeds in [("A_recommended", 6, 3, 10, 2, 26, 5), ("B_lighter", 4, 2, 8, 2, 26, 5), ("C_heavier", 10, 5, 12, 2, 26, 5)]:
    tr = np.r_[capped("train", tcap), capped("val", tcap)]; te = capped("test", ecap); ca = capped("cal", ecap)
    train_h = epochs * masks * train_step(tr).sum() / 3600
    eval_h = cfgs * samp20(te).sum() / 3600; cal_h = 4 * samp20(ca).sum() / 3600
    per_seed = train_h + eval_h + cal_h
    plans[name] = {"train_cap": tcap, "test_cap": ecap, "epochs": epochs, "masks_per_subgraph_epoch": masks, "eval_configs": cfgs,
                   "train_subgraphs": int(len(tr)), "test_subgraphs": int(len(te)), "cal_subgraphs": int(len(ca)),
                   "train_h_per_seed": round(train_h, 2), "eval_h_per_seed_K10_S20": round(eval_h, 2), "cal_h_per_seed": round(cal_h, 2),
                   "main_model_h_5_seeds": round(seeds * per_seed, 1),
                   "ablations_and_baselines_h_note": "eight ablations x 5 seeds at rate 0.5 only (14 configs) and one-shot baselines (no K x S sampling)",
                   "ablations_h_5_seeds": round(5 * 8 * (train_h + 14 / cfgs * eval_h), 1)}
# designs for the author's decision: balanced incomplete evaluation (each test subgraph gets a subset of the 26
# mask configurations, assigned so every configuration is seen about equally often)
tr = np.r_[capped("train", 4), capped("val", 4)]; te = capped("test", 2); ca = capped("cal", 2)
T1 = train_step(tr).sum(); S20 = samp20(te).sum(); CAL = 4 * samp20(ca).sum()
def design(name, main_ep, main_cfg, abl_ep, abl_cfg, abl_k_factor, abl_seeds, n_abl=8, base_h=1.0, s50_share=0.2):
    main = 5 * (main_ep * 2 * T1 + main_cfg * S20 + CAL + s50_share * 1.5 * main_cfg * S20) / 3600   # S = 50 sweep: +1.5 x on 20%
    abl = abl_seeds * n_abl * (abl_ep * 2 * T1 + abl_k_factor * abl_cfg * S20) / 3600
    return {"main": {"seeds": 5, "epochs": main_ep, "configs_per_test_subgraph": main_cfg, "K": 10, "S": 20, "S50_sweep_share": s50_share},
            "ablations": {"n": n_abl, "seeds": abl_seeds, "epochs": abl_ep, "configs_per_test_subgraph": abl_cfg, "K": 5 if abl_k_factor < 1 else 10, "S": 20},
            "baselines_R0_R2_h": base_h, "hours_main": round(main, 1), "hours_ablations": round(abl, 1), "hours_total": round(main + abl + base_h, 1)}
plans["designs_for_decision"] = {
    "D1_full_grid": design("full", 10, 26, 10, 26, 1.0, 5, n_abl=6, base_h=2.0),
    "D2_recommended": design("rec", 8, 6, 4, 3, 0.5, 5, n_abl=6, base_h=1.0),
    "D3_within_8h": design("lean", 5, 4, 2, 2, 0.5, 3, n_abl=6, base_h=0.7),
    "D4_lean_5_seeds": design("lean5", 5, 4, 2, 2, 0.5, 5, n_abl=6, base_h=0.7)}
plans["e2_e3_estimate_h"] = {"note": "E2: 4,000 time-stratified test records x 5 mask families x 5 seeds at K = 10, S = 20 (S4: 295 s per 2,000 records at S = 50); training about 10 s per epoch; E3 small", "hours": 2.2}
plans["designs_note"] = ("Six ablations need retraining (no time encoding, single node/edge type, no mask-type conditioning, no "
    "cross-channel context, two-stage lambda = 0, and one extra lambda); the non-diffusion completer, the conformal gate and the "
    "privacy layer are evaluated on already-trained models. Hours are wall-clock on 4 vCPUs.")
plans["cost_inputs"] = {"train_subgraphs_cap4": int(len(tr)), "test_subgraphs_cap2": int(len(te)), "cal_subgraphs_cap2": int(len(ca)),
    "train_step_sum_s": round(float(T1), 1), "test_sampling_K10_S20_sum_s": round(float(S20), 1)}
json.dump(plans, open(out, "w"), indent=1); print(json.dumps(plans, indent=1))
