# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/mondrian.py - Mondrian (label-conditional) conformal type sets for E1 slots, the S5 follow-up to the
class-conditional coverage failure of the marginal LAC sets. Slots are split into two Mondrian classes by their
true state: 'edge' (any of the 20 edge types) and 'absent'. Each class gets its own LAC threshold from calibration
slots of that class; a state enters the set when 1 - p(state) is within the threshold of the state's class. Coverage
then holds within each class (Vovk's label-conditional guarantee). Reported for the 2024 calibration (shift) and
within period (20 half splits of the test incidents), five seeds; every number 'measured'.
Usage: python3 -I scripts/run.py s5.mondrian"""
import json, time
import numpy as np
from s5.common import OUT, SEEDS, ABSENT
from s5.e1_scores import scores
from s5.analyze_uq import slot_table, subset, ALPHA
from s5 import stats5 as ST

def qhat(s, a=ALPHA):
    n = len(s); return float(np.quantile(s, min(np.ceil((n + 1) * (1 - a)) / n, 1.0), method="higher")) if n else 1.0

def block(cal, te):
    qe = qhat(cal["s_state"][cal["edge"]]); qa = qhat(cal["s_state"][~cal["edge"]]); qm = qhat(cal["s_state"])
    cov = te["s_state"] <= np.where(te["edge"], qe, qa)
    s = 1 - te["probs"]; inset = np.zeros_like(s, bool); inset[:, :ABSENT] = s[:, :ABSENT] <= qe; inset[:, ABSENT] = s[:, ABSENT] <= qa
    sz = inset.sum(1); ei = inset[:, :ABSENT].any(1); ms = (s <= qm).sum(1)
    e = te["edge"]; ke, ne = int(cov[e].sum()), int(e.sum()); ka, na = int(cov[~e].sum()), int((~e).sum())
    return {"q_edge": qe, "q_absent": qa, "q_marginal": qm,
            "coverage_edge": ke / max(ne, 1), "n_edge": ne, "p_below_0.90_edge": ST.binom_below(ke, ne, 0.9),
            "coverage_absent": ka / max(na, 1), "n_absent": na, "coverage_all": float(cov.mean()),
            "coverage_edge_by_group": {g: float(cov[e & (te["grp"] == g)].mean()) if (e & (te["grp"] == g)).any() else None for g in ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")},
            "mean_set_size": float(sz.mean()), "mean_set_size_marginal": float(ms.mean()),
            "share_sets_with_an_edge_state": float(ei.mean()), "share_sets_with_an_edge_state_on_absent_slots": float(ei[~e].mean()),
            "empty_sets": float((sz == 0).mean())}

def main():
    t0 = time.time(); res = {"label": "measured", "alpha": ALPHA, "seeds": {}}
    for seed in SEEDS:
        cal_sc = scores("main", seed, "cal"); te_sc = scores("main", seed, "test")
        if not te_sc: continue
        cal = slot_table(cal_sc); te = slot_table(te_sc); te["probs"] = np.concatenate(te["probs"]).astype(np.float32); rng = np.random.default_rng(seed); r = {"shift_cal2024": block(cal, te)}
        incs = np.unique(te["inc"]); wp = []
        for rep in range(20):
            half = set(rng.choice(incs, len(incs) // 2, replace=False).tolist()); m = np.array([i in half for i in te["inc"]])
            wp.append(block(subset(te, m), subset(te, ~m)))
        r["within_period"] = {k: float(np.mean([b[k] for b in wp])) for k in ("coverage_edge", "coverage_absent", "coverage_all", "mean_set_size",
                                                                                "share_sets_with_an_edge_state", "share_sets_with_an_edge_state_on_absent_slots")}
        r["within_period"]["coverage_edge_min"] = float(np.min([b["coverage_edge"] for b in wp]))
        res["seeds"][str(seed)] = r; print("seed", seed, round(time.time() - t0), r["shift_cal2024"]["coverage_edge"], r["within_period"]["coverage_edge"], flush=True)
    S = res["seeds"].values()
    res["mean"] = {"shift": {k: float(np.mean([s["shift_cal2024"][k] for s in S])) for k in ("coverage_edge", "coverage_absent", "coverage_all", "mean_set_size", "mean_set_size_marginal",
                                                                                         "share_sets_with_an_edge_state", "share_sets_with_an_edge_state_on_absent_slots")},
                   "within_period": {k: float(np.mean([s["within_period"][k] for s in S])) for k in next(iter(S))["within_period"]}}
    json.dump(res, open(f"{OUT}/results/e1_mondrian.json", "w"), indent=1, default=float); print("done", json.dumps(res["mean"]), flush=True)

if __name__ == "__main__":
    main()
