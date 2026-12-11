# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""leakage.py - missingness-leakage check (prediction P6): can a classifier that sees ONLY the mask tell the classes
apart? Each graph gets masks drawn from the same families and rates whatever its class (matched rates). Features of
the mask m alone: share of events removed overall, per channel and per edge type; whether the loss is a prefix,
suffix or interior span; longest removed span relative to the incident span; share of time-shifted events; share
of nodes left without edges. LightGBM, 5-fold group-aware cross-validation, ROC-AUC with a DeLong 95% CI.
Two views for E1: 'matched' uses the composition-free mask features (overall loss share, prefix/suffix flags,
longest span, run count, shifted share, orphaned-node share); 'matched_full_footprint' adds the per-channel and
per-type shares, and 'composition_only' shows how much the channel and event-type make-up alone separates classes.
The E1 pass test uses the composition-matched cohort (each evidence-destroying incident with five incidents of the
same channel set and nearest size).
Pass rule (S3): CI contains 0.5 and |AUC - 0.5| <= 0.05. A positive control (label-dependent masks: technique masks
only on the positive class, benign-loss masks only on the other) shows that the test can detect leakage.
E1 target: evidence-destroying incident (D1 labels); E2 target: malicious memory record.
Usage: python3 -I scripts/run.py forengraph_gen.leakage <s4_root> <out_json> [masks_per_graph]"""
import csv, json, sys
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from forengraph_gen.schema import SEED, E1_EDGE_TYPES, E1_CHANNELS
from forengraph_gen.graphs import load_e1
from forengraph_gen.masks import E1_FAMILIES, RATES, e1_mask, add_clear_event_variant, E2_FAMILIES, e2_mask
from forengraph_gen.stats import delong_auc

TECH = [f for f in E1_FAMILIES if f.startswith("T")]; BEN = [f for f in E1_FAMILIES if f.startswith("benign")]

def mask_features(ev, m):
    rem = m.removed; n = len(rem); f = [rem.mean() if n else 0.0]
    for c in range(len(E1_CHANNELS)):
        sel = ev["chan"] == c; f.append(rem[sel].mean() if sel.any() else -1)
    for e in range(len(E1_EDGE_TYPES)):
        sel = ev["etype"] == e; f.append(rem[sel].mean() if sel.any() else -1)
    if rem.any():
        idx = np.where(rem)[0]; f += [float(idx[0] == 0), float(idx[-1] == n - 1)]
        brk = np.where(np.diff(idx) > 1)[0]; runs = np.split(idx, brk + 1)
        span = max(ev["t"][-1] - ev["t"][0], 1.0)
        f += [max(ev["t"][r[-1]] - ev["t"][r[0]] for r in runs) / span, len(runs) / n]
    else:
        f += [0, 0, 0, 0]
    f.append(m.shifted.mean() if n else 0.0)
    keep = ~rem
    alive = np.zeros(int(max(ev["src"].max(), ev["dst"].max())) + 1 if n else 1, bool)
    alive[ev["src"][keep]] = True; alive[ev["dst"][keep]] = True
    allnodes = np.unique(np.r_[ev["src"], ev["dst"]]) if n else np.zeros(0, int)
    f.append(1 - alive[allnodes].mean() if len(allnodes) else 0)
    return f

def cv_auc(X, y, groups, seed):
    s = np.zeros(len(y)); X = np.asarray(X, np.float32)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
        clf.fit(X[tr], y[tr]); s[te] = clf.predict_proba(X[te])[:, 1]
    return delong_auc(y, s)

def main():
    root, out = sys.argv[1:3]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    rng = np.random.default_rng(SEED)
    rows = [r for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
    # matched cohort: every evidence-destroying incident with 5 other incidents of the same channel set and the
    # nearest size (log events), drawn without replacement - the comparison group for P6 (composition matched)
    ev_n = {r["incident_id"]: int(x["events"]) for x in csv.DictReader(open(f"{root}/out/e1_summary.csv")) for r in [x]}
    pos = [r for r in rows if r["evidence_destroying"] == "True"]; neg = [r for r in rows if r["evidence_destroying"] != "True"]
    used, cohort = set(), []
    for r in pos:
        cands = [q for q in neg if q["channels"] == r["channels"] and q["incident_id"] not in used] or [q for q in neg if q["incident_id"] not in used]
        cands.sort(key=lambda q: abs(np.log1p(ev_n[q["incident_id"]]) - np.log1p(ev_n[r["incident_id"]])))
        for q in cands[:5]: used.add(q["incident_id"])
        cohort += [r] + cands[:5]
    cohort_ids = {r["incident_id"] for r in cohort}
    Xm, Xp, y, g = [], [], [], []
    for r in rows:
        _, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz")
        if len(ev["t"]) > 200000:  # cap very large incidents for this check (time-stratified event subsample, stated)
            keep = np.sort(rng.choice(len(ev["t"]), 200000, replace=False)); ev = {k: v[keep] for k, v in ev.items()}
        lab = int(r["evidence_destroying"] == "True")
        for _ in range(per):
            fam = E1_FAMILIES[rng.integers(len(E1_FAMILIES))]; rate = RATES[rng.integers(len(RATES))]
            m = add_clear_event_variant(ev, e1_mask(ev, fam, rate, rng))
            Xm.append(mask_features(ev, m))
            fam2 = (TECH if lab else BEN)[rng.integers(len(TECH if lab else BEN))]   # positive control
            Xp.append(mask_features(ev, add_clear_event_variant(ev, e1_mask(ev, fam2, rate, rng))))
            y.append(lab); g.append(r["group"])
    y = np.array(y); g = np.array(g); inc_of = np.repeat([r["incident_id"] for r in rows], per)
    in_cohort = np.isin(inc_of, list(cohort_ids)); Xm = np.array(Xm, np.float32); Xp = np.array(Xp, np.float32)
    # composition-free view: drop the per-channel and per-edge-type shares, whose -1 'absent' entries reveal which
    # channels and event types the incident has (a property any detector already sees in the observed graph)
    nc, ne = len(E1_CHANNELS), len(E1_EDGE_TYPES)
    free = [0] + list(range(1 + nc + ne, Xm.shape[1]))
    comp = (Xm[:, 1:1 + nc + ne] >= 0).astype(np.float32)          # composition only (no mask information)
    res = {"e1": {"graphs": len(rows), "masks": len(y), "positives": int(y.sum()), "matched": cv_auc(Xm[:, free], y, g, SEED),
                  "matched_full_footprint": cv_auc(Xm, y, g, SEED), "composition_only": cv_auc(comp, y, g, SEED),
                  "positive_control": cv_auc(Xp[:, free], y, g, SEED),
                  "matched_cohort_incidents": len(cohort_ids),
                  "matched_cohort": cv_auc(Xm[in_cohort][:, free], y[in_cohort], g[in_cohort], SEED),
                  "matched_cohort_composition_only": cv_auc(comp[in_cohort], y[in_cohort], g[in_cohort], SEED)}}
    # permutation null for the cohort test: incident labels permuted (whole incidents), same CV; 30 permutations
    yc, gc, Xc = y[in_cohort], g[in_cohort], Xm[in_cohort][:, free]; ic = inc_of[in_cohort]
    uinc = np.unique(ic); lab_of = {i: int(yc[ic == i][0]) for i in uinc}; null = []
    for k in range(30):
        perm = dict(zip(uinc, rng.permutation([lab_of[i] for i in uinc])))
        null.append(cv_auc(Xc, np.array([perm[i] for i in ic]), gc, SEED + k)[0])
    obs = res["e1"]["matched_cohort"][0]
    res["e1"]["cohort_permutation_null"] = {"mean": float(np.mean(null)), "sd": float(np.std(null)), "p2.5": float(np.percentile(null, 2.5)),
        "p97.5": float(np.percentile(null, 97.5)), "two_sided_p": float((1 + sum(abs(a - np.mean(null)) >= abs(obs - np.mean(null)) for a in null)) / 31)}
    # ---- E2 ----
    z = np.load(f"{root}/out/e2_graphs.npz"); X2, mal = z["X"], z["is_malicious"]; grp = z["group"]
    split = np.load(f"{root}/out/splits/e2_split.npy")
    ben_ref = X2[(split == "train") & (mal == 0)]
    idx = rng.choice(len(X2), 20000, replace=False)
    Fm, Fp = [], []
    for i in idx:
        fam = E2_FAMILIES[rng.integers(len(E2_FAMILIES))]
        miss, tam, _ = e2_mask(grp, fam, rng, ben_ref); Fm.append(np.r_[miss, [tam[grp == k].mean() for k in range(9)]])
        fam2 = E2_FAMILIES[1 + rng.integers(4)] if mal[i] else "group-loss"
        miss, tam, _ = e2_mask(grp, fam2, rng, ben_ref); Fp.append(np.r_[miss, [tam[grp == k].mean() for k in range(9)]])
    res["e2"] = {"records": len(idx), "positives": int(mal[idx].sum()), "matched": cv_auc(Fm, mal[idx], idx, SEED),
                 "positive_control": cv_auc(Fp, mal[idx], idx, SEED)}
    for k in ("e1", "e2"):
        a, se, lo, hi, p = res[k]["matched_cohort" if k == "e1" else "matched"]
        res[k]["P6_pass"] = bool(lo <= 0.5 <= hi and abs(a - 0.5) <= 0.05)
        res[k]["matched"] = dict(zip(["auc", "se", "ci_lo", "ci_hi", "p_vs_0.5"], res[k]["matched"]))
        for kk in ("positive_control", "matched_full_footprint", "composition_only", "matched_cohort", "matched_cohort_composition_only"):
            if kk in res[k]: res[k][kk] = dict(zip(["auc", "se", "ci_lo", "ci_hi", "p_vs_0.5"], res[k][kk]))
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
