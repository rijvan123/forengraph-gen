# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/p6.py - E1 prediction P6 as approved at S4 (decision 2): permutation test on the composition-matched cohort.
Cohort: every evidence-destroying D1 incident with five incidents of the same channel set and nearest size (S4 rule).
Each cohort incident gets 6 masks drawn from the 14 families x 5 rates whatever its class; a LightGBM classifier on
the composition-free mask features (forengraph_gen.leakage) is scored by 5-fold group-aware cross-validation.
Null: 500 permutations of the incident labels (whole incidents), same cross-validation. Pass: the observed AUC lies
inside the central 95% of the null and the two-sided permutation P >= 0.05. All numbers 'measured'.
Writes out/results/p6.json. Usage: python3 -I scripts/run.py s5.p6 <s4_root>"""
import csv, json, sys, time
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from forengraph_gen.schema import SEED, E1_EDGE_TYPES, E1_CHANNELS
from forengraph_gen.graphs import load_e1
from forengraph_gen.masks import E1_FAMILIES, RATES, e1_mask, add_clear_event_variant
from forengraph_gen.leakage import mask_features
from forengraph_gen.stats import delong_auc
from s5.common import OUT

def cv_scores(X, y, groups, seed):
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1)
        clf.fit(X[tr], y[tr]); s[te] = clf.predict_proba(X[te])[:, 1]
    return s

def main():
    root = sys.argv[1]; NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 500; t0 = time.time()
    rng = np.random.default_rng(SEED + 5)
    rows = [r for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
    ev_n = {x["incident_id"]: int(x["events"]) for x in csv.DictReader(open(f"{root}/out/e1_summary.csv"))}
    pos = [r for r in rows if r["evidence_destroying"] == "True"]; neg = [r for r in rows if r["evidence_destroying"] != "True"]
    used, cohort = set(), []
    for r in pos:
        c = [q for q in neg if q["channels"] == r["channels"] and q["incident_id"] not in used] or [q for q in neg if q["incident_id"] not in used]
        c.sort(key=lambda q: abs(np.log1p(ev_n[q["incident_id"]]) - np.log1p(ev_n[r["incident_id"]])))
        for q in c[:5]: used.add(q["incident_id"])
        cohort += [r] + c[:5]
    nc, ne = len(E1_CHANNELS), len(E1_EDGE_TYPES); X, y, g, inc = [], [], [], []
    for r in cohort:
        _, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz")
        if len(ev["t"]) > 200000:
            keep = np.sort(rng.choice(len(ev["t"]), 200000, replace=False)); ev = {k: v[keep] for k, v in ev.items()}
        for _ in range(6):
            fam = E1_FAMILIES[rng.integers(len(E1_FAMILIES))]; rate = RATES[rng.integers(len(RATES))]
            f = mask_features(ev, add_clear_event_variant(ev, e1_mask(ev, fam, rate, rng)))
            X.append([f[0]] + f[1 + nc + ne:]); y.append(int(r["evidence_destroying"] == "True")); g.append(r["group"]); inc.append(r["incident_id"])
    X = np.array(X, np.float32); y = np.array(y); g = np.array(g); inc = np.array(inc)
    s = cv_scores(X, y, g, SEED); obs = delong_auc(y, s)
    uinc = np.unique(inc); lab = {i: int(y[inc == i][0]) for i in uinc}; null = []
    for k in range(NPERM):
        perm = dict(zip(uinc, rng.permutation([lab[i] for i in uinc]))); yp = np.array([perm[i] for i in inc])
        null.append(roc_auc_score(yp, cv_scores(X, yp, g, SEED + 1 + k)))
        if k % 100 == 0: print(k, round(time.time() - t0), flush=True)
    null = np.array(null); a = float(obs[0]); m = float(null.mean())
    p = float((1 + (np.abs(null - m) >= abs(a - m)).sum()) / (NPERM + 1))
    res = {"cohort_incidents": int(len(uinc)), "positives": int(sum(lab.values())), "masks": int(len(y)), "auc": a, "delong_ci": [float(obs[2]), float(obs[3])],
           "null_mean": m, "null_sd": float(null.std()), "null_p2.5": float(np.percentile(null, 2.5)), "null_p97.5": float(np.percentile(null, 97.5)),
           "n_perm": NPERM, "two_sided_p": p, "P6_pass": bool(np.percentile(null, 2.5) <= a <= np.percentile(null, 97.5) and p >= 0.05),
           "label": "measured", "sec": round(time.time() - t0, 1)}
    json.dump(res, open(f"{OUT}/results/p6.json", "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
