# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/gap_tamper.py - gap and tamper detection (Fig. 9a). E1: LightGBM on gap/tamper cues of the observed evidence
(per-channel silence at the start and end, longest internal gap against the median inter-event gap, EventRecordID
gaps, clearing events, log-control edges, causal-order violations, orphan processes, event-rate dispersion), trained on
training incidents (complete = 0, degraded by any of the 14 families at 10-90% = 1) and tested per technique on test
incidents (degraded at 50%, the evaluation masks of the reconstruction pools, against the same incidents complete);
five seeds. E2 memory hiding (T1014, T1055, T1055.012, T1564 tampering: groups pushed to benign values) and E3
packing/obfuscation/header tampering: LightGBM on the artefact features, tampered vs untouched, test records only.
ROC-AUC with DeLong 95% CIs. Usage: python3 -I scripts/run.py s5.gap_tamper"""
import json, os, sys, time
import numpy as np
import lightgbm as lgb
from forengraph_gen.schema import ET, CH, E3_NODE_TYPES
from forengraph_gen.graphs import dedup
from forengraph_gen.data import tamper_flags
from forengraph_gen.masks import E1_FAMILIES, RATES, E2_FAMILIES, e2_mask, E3_FAMILIES
from forengraph_gen.stats import delong_auc
from s5.common import OUT, SETTINGS, SEEDS, rng_for, make_mask
from s5 import e1_downstream as D

def gap_features(nodes, ev, keep, t_obs, present):
    t = (t_obs if t_obs is not None else ev["t"])[keep]; ch = ev["chan"][keep]; rid = ev["rid"][keep].astype(np.int64); eid = ev["eid"][keep]
    t_all = ev["t"]; T0, T1 = float(t_all.min()), float(t_all.max()); span = max(T1 - T0, 1.0)
    if len(t):
        T0o, T1o = float(t.min()), float(t.max())
    else: T0o = T1o = T0
    f = []
    for c in range(4):
        sel = ch == c
        if c not in present: f += [-1] * 6; continue
        if not sel.any(): f += [1, 1, 1, 0, 1, 0]; continue
        tc = np.sort(t[sel]); gaps = np.diff(tc) if len(tc) > 1 else np.zeros(1)
        med = np.median(gaps[gaps > 0]) if (gaps > 0).any() else 1.0
        r = np.sort(rid[sel]); rgap = (r[-1] - r[0] + 1 - len(np.unique(r))) / max(len(r), 1) if len(r) > 1 and r[-1] > 0 else 0.0
        f += [(tc[0] - T0o) / span, (T1o - tc[-1]) / span, np.log1p(gaps.max() / max(med, 1e-3)), np.log1p(len(tc)), float(np.clip(rgap, 0, 50)), sel.mean()]
    clr = (((ch == CH["Security"]) & (eid == 1102)) | ((ch == CH["System"]) & (eid == 104))).sum()
    E = dedup(ev, keep, t_obs); fl = tamper_flags(nodes["type"], E) if len(E["src"]) else np.zeros(0, bool)
    ptype = nodes["type"]
    has_in = set(E["dst"][np.isin(E["etype"], [ET["PROC_CREATE"]])].tolist()) | set(E["src"][E["etype"] == ET["EXEC"]].tolist())
    acting = set(E["src"][ptype[E["src"]] == 0].tolist()) if len(E["src"]) else set()
    orphan = len(acting - has_in) / max(len(acting), 1)
    if len(t) > 2:
        mins = ((t - T0o) // 60).astype(np.int64); cnt = np.bincount(mins); disp = cnt.std() / max(cnt.mean(), 1e-6); zero = (cnt == 0).mean()
    else: disp, zero = 0.0, 1.0
    f += [float(clr > 0), float((E["etype"] == ET["LOG_CONTROL"]).sum() > 0), float(fl.sum()), float(fl.mean()) if len(fl) else 0.0, orphan, disp, zero,
          np.log1p(keep.sum()), (T1o - T0o) / span]
    return np.array(f, np.float32)

def e1(res):
    P = D.plan(); inc = P["incidents"]
    tr = [i for i, v in inc.items() if v["split"] == "train"]; te = [i for i, v in inc.items() if v["split"] == "test"]
    X, y = [], []
    for i in tr:
        nodes, ev = D.graph(i); pres = set(ev["chan"].tolist())
        X.append(gap_features(nodes, ev, np.ones(len(ev["t"]), bool), None, pres)); y.append(0)
        for k in range(2):
            rg = rng_for(i, "gap", k); fam = E1_FAMILIES[rg.integers(len(E1_FAMILIES))]; rate = float(RATES[rg.integers(len(RATES))])
            m = make_mask(ev, fam, rate, rg); X.append(gap_features(nodes, ev, ~m.removed, m.t_obs, pres)); y.append(1)
    X, y = np.array(X), np.array(y)
    full = {}; deg = {}
    for i in te:
        nodes, ev = D.graph(i); pres = set(ev["chan"].tolist()); full[i] = gap_features(nodes, ev, np.ones(len(ev["t"]), bool), None, pres)
        for s, (fam, rate) in enumerate(SETTINGS):
            if rate != 0.5: continue
            m = make_mask(ev, fam, rate, rng_for(i, "eval", s)); deg[(i, fam)] = gap_features(nodes, ev, ~m.removed, m.t_obs, pres)
    out = {}
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1).fit(X, y)
        s0 = clf.predict_proba(np.stack([full[i] for i in te]))[:, 1]
        for fam in E1_FAMILIES:
            if fam in ("MAR",): continue
            s1 = clf.predict_proba(np.stack([deg[(i, fam)] for i in te]))[:, 1]
            yy = np.r_[np.zeros(len(te)), np.ones(len(te))]; ss = np.r_[s0, s1]
            out.setdefault(fam, []).append({"seed": seed, "delong": delong_auc(yy, ss), "scores_pos": s1.tolist(), "scores_neg": s0.tolist()})
    res["E1"] = {f: {"auc_mean": float(np.mean([r["delong"][0] for r in v])), "auc_sd": float(np.std([r["delong"][0] for r in v])),
                     "seed0_delong": v[0]["delong"], "n_pos": len(te), "n_neg": len(te), "roc_scores_seed0": {"pos": v[0]["scores_pos"], "neg": v[0]["scores_neg"]}} for f, v in out.items()}

def e2(res):
    from s5.e23_run import e2_data, e2_sets
    Dd = e2_data(); te_idx, _ = e2_sets(Dd); tr = np.where(Dd["split"] == "train")[0]
    ben_ref = Dd["Xs"][(Dd["split"] == "train") & (Dd["mal"] == 0)]
    def tampered(idx, fam_list, tag):
        X = Dd["Xs"][idx].copy()
        for j, (i, f) in enumerate(zip(idx, fam_list)):
            rg = rng_for("E2tamper", tag, int(i), f); gi = [k for k in range(9)]
            from forengraph_gen.masks import E2_TARGET, E2_GROUPS
            g = [E2_GROUPS.index(x) for x in E2_TARGET[E2_FAMILIES[f]]]; tam = np.isin(Dd["grp"], g)
            X[j, tam] = ben_ref[rg.integers(len(ben_ref))][tam]
        return X
    rng = np.random.default_rng(20261208); trs = rng.choice(tr, 6000, replace=False)
    fams = rng.integers(1, 5, size=len(trs)); Xt = np.r_[Dd["Xs"][trs], tampered(trs, fams, "tr")]; yt = np.r_[np.zeros(len(trs)), np.ones(len(trs))]
    out = {}
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1).fit(Xt, yt)
        s0 = clf.predict_proba(Dd["Xs"][te_idx])[:, 1]
        for f in range(1, 5):
            s1 = clf.predict_proba(tampered(te_idx, [f] * len(te_idx), "te"))[:, 1]
            out.setdefault(E2_FAMILIES[f], []).append({"delong": delong_auc(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]), "pos": s1[:2000].tolist(), "neg": s0[:2000].tolist()})
    res["E2"] = {f: {"auc_mean": float(np.mean([r["delong"][0] for r in v])), "auc_sd": float(np.std([r["delong"][0] for r in v])), "seed0_delong": v[0]["delong"],
                     "n_pos": len(te_idx), "n_neg": len(te_idx), "roc_scores_seed0": {"pos": v[0]["pos"], "neg": v[0]["neg"]}} for f, v in out.items()}

def e3(res):
    from s5.e23_run import e3_data, e3_mask_graph
    Dd = e3_data(); split = Dd["split"]
    def agg(g, new=None):
        nodes = Dd["nodes_of"][g]; parts = []
        for k, t in enumerate(E3_NODE_TYPES):
            sel = [j for j, n in enumerate(nodes) if Dd["ntype"][n] == k]
            if sel:
                M = np.stack([new[j] if new is not None else Dd["Fs"][t][Dd["nrow"][nodes[j]]] for j in sel]); parts.append(M.mean(0)); parts.append([len(sel)])
            else: parts.append(np.zeros(Dd["Fs"][t].shape[1])); parts.append([0])
        return np.concatenate(parts).astype(np.float32)
    def tam_vec(g, f, tag):
        m, tam, new = e3_mask_graph(Dd, g, f, tag); keepn = [n for j, n in enumerate(new)]
        # tampered (not missing) view: tampered nodes take their new values; missing nodes stay as they were (tamper only)
        return agg(g, new)
    tr = np.where(split == "train")[0]; te = np.where(split == "test")[0]
    rng = np.random.default_rng(20261208)
    Xt = [agg(g) for g in tr] + [tam_vec(g, int(rng.integers(1, 4)), "tr") for g in tr]; yt = np.r_[np.zeros(len(tr)), np.ones(len(tr))]
    X0 = np.stack([agg(g) for g in te]); out = {}
    X1 = {f: np.stack([tam_vec(g, f, "te") for g in te]) for f in range(1, 4)}
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed, verbose=-1, n_jobs=1).fit(np.stack(Xt), yt)
        s0 = clf.predict_proba(X0)[:, 1]
        for f in range(1, 4):
            s1 = clf.predict_proba(X1[f])[:, 1]
            out.setdefault(E3_FAMILIES[f], []).append({"delong": delong_auc(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]), "pos": s1.tolist(), "neg": s0.tolist()})
    res["E3"] = {f: {"auc_mean": float(np.mean([r["delong"][0] for r in v])), "auc_sd": float(np.std([r["delong"][0] for r in v])), "seed0_delong": v[0]["delong"],
                     "n_pos": len(te), "n_neg": len(te), "roc_scores_seed0": {"pos": v[0]["pos"], "neg": v[0]["neg"]}} for f, v in out.items()}

def main():
    t0 = time.time(); res = {}
    for name, fn in (("E1", e1), ("E2", e2), ("E3", e3)):
        fn(res); print(name, {k: round(v["auc_mean"], 3) for k, v in res[name].items()}, round(time.time() - t0), flush=True)
    json.dump(res, open(f"{OUT}/results/gap_tamper.json", "w"))

if __name__ == "__main__":
    main()
