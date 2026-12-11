# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/analyze_d5.py - D5 PROVCON external attack-path test (all 'measured'; only aggregate numbers leave the
workspace). For each annotated attack step and setting: share of the step's anchor edges that are missing (targets),
that the S2 candidate rule proposes, that each method scores above its calibration threshold, and that conformal BH
acceptance (phi = 0.05) inserts; false insertions on the same subgraphs; rule findings on complete, degraded and
reconstructed subgraphs. Methods: ForenGraph-GEN (5 seeds), R2 HGT one-shot (5 seeds), R1 heuristics.
Writes out/results/d5.json. Usage: python3 -I scripts/run.py s5.analyze_d5"""
import collections, glob, json, os
import numpy as np
from s5.common import OUT, SEEDS, CACHE
from s5 import e1_downstream as D
from s5.e1_scores import scores, ex_of, METHODS_R1
from s5.e1_metrics import example_metrics, tune_threshold, null_scores
from s5 import analyze_e1 as A

D5_GRAPHS = os.environ.get("D5_GRAPHS", "/work/dl/d5_graphs")

def register_d5():
    """make the D5 graphs and their S2 subgraphs visible to the rule-finding helpers (in memory only)."""
    from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
    P = D.plan()
    for f in glob.glob(f"{CACHE}/d5/*.pt"):
        iid = os.path.basename(f)[:5]
        if iid in P["incidents"]: continue
        nodes, ev = load_e1(f"{D5_GRAPHS}/{iid}.npz"); D._G[iid] = (nodes, ev)
        subs, _ = split_subgraphs(nodes, dedup(ev, np.ones(len(ev["t"]), bool)))
        P["incidents"][iid] = {"split": "d5", "subs": [[int(x) for x in s] for s in subs], "first": ""}
    _g = D.graph
    def graph(iid):
        if iid.startswith("D5_"):
            from forengraph_gen.graphs import load_e1
            if iid not in D._G: D._G[iid] = load_e1(f"{D5_GRAPHS}/{iid}.npz")
            return D._G[iid]
        return _g(iid)
    D.graph = graph

def main():
    register_d5()
    res = {"methods": {}}
    for m in ["main", "r2_hgt_oneshot"] + METHODS_R1:
        per = collections.defaultdict(lambda: collections.Counter()); seeds_done = []
        for seed in (SEEDS if m not in METHODS_R1 else SEEDS[:1]):
            cal = scores(m, seed, "cal"); te = scores(m, seed, "d5")
            if not te or not cal: continue
            seeds_done.append(seed); tau = tune_threshold(cal); null = null_scores(cal)
            for f, sc in te.items():
                ex = ex_of(f); row, acc = example_metrics(f, sc, tau, null); a = ex["anchor_slot"]; pred = sc["p_hat"] >= tau
                c = per[ex["family"]]
                c["cases"] += 1; c["anchor_edges"] += ex["anchor_edges"]; c["anchor_targets"] += ex["anchor_targets"]; c["anchor_in_cand"] += int(a.sum())
                c["anchor_thr"] += int((pred & a).sum()); c["anchor_acc"] += int((acc & a).sum())
                c["acc_tp"] += row["acc_tp"]; c["acc_fp"] += row["acc_fp"]; c["tp"] += row["tp"]; c["fp"] += row["fp"]; c["reach"] += row["reach"]; c["n_targets"] += row["n_targets"]
                c["path_tp"] += row["path_tp"]; c["path_n"] += row["path_n"]
                full, deg, rec, dep = A.rec_findings(f, acc, sc)
                c["F_full"] += len(full); c["F_deg_tp"] += len(deg & full); c["F_rec_tp"] += len(rec & full); c["F_deg"] += len(deg); c["F_rec"] += len(rec)
                c["step_recovered_any"] += int((acc & a).any()); c["step_has_target"] += int(ex["anchor_targets"] > 0)
        out = {}
        for fam, c in per.items():
            k = len(seeds_done)
            out[fam] = {"cases_per_seed": c["cases"] / k, "anchor_targets_per_seed": c["anchor_targets"] / k,
                        "anchor_candidate_recall": c["anchor_in_cand"] / max(c["anchor_targets"], 1),
                        "anchor_recall_threshold": c["anchor_thr"] / max(c["anchor_targets"], 1),
                        "anchor_recall_accepted": c["anchor_acc"] / max(c["anchor_targets"], 1),
                        "steps_with_any_anchor_accepted": c["step_recovered_any"] / max(c["step_has_target"], 1),
                        "edge_precision": c["tp"] / max(c["tp"] + c["fp"], 1), "edge_recall_cand": c["tp"] / max(c["reach"], 1),
                        "accepted": (c["acc_tp"] + c["acc_fp"]) / k, "fir": c["acc_fp"] / max(c["acc_tp"] + c["acc_fp"], 1),
                        "path_recall_accepted": c["path_tp"] / max(c["path_n"], 1),
                        "finding_f1_deg": 2 * c["F_deg_tp"] / max(c["F_full"] + c["F_deg"], 1), "finding_f1_rec": 2 * c["F_rec_tp"] / max(c["F_full"] + c["F_rec"], 1),
                        "raw": dict(c)}
        res["methods"][m] = {"seeds": seeds_done, "by_setting": out}
        print(m, json.dumps({f: {k: round(v, 3) for k, v in d.items() if k != "raw"} for f, d in out.items()}), flush=True)
    json.dump(res, open(f"{OUT}/results/d5.json", "w"), indent=1)

if __name__ == "__main__":
    main()
