# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/e1_downstream.py - incident-level forensic findings on complete, degraded and reconstructed E1 evidence.
R0 detectors (LightGBM 4.7.0 and XGBoost 3.4.1, five seeds with row/column subsampling) on the 38 graph-summary
features of baselines.summary_features: (i) trained on complete training graphs ('fixed detectors', applied to
complete, degraded and reconstructed test graphs - like for like); (ii) trained on complete plus degraded training
graphs with NaN for lost channels and missing indicators ('native missing-value handling'). Targets: evidence-
destroying incident (detection) and ATT&CK v20.1 tactics (multi-label attribution; macro-F1 over tactics with at least
3 positive test incidents; per-tactic thresholds tuned on validation + calibration). Reconstructed graph = degraded
graph + the accepted inferred edges of every reconstructed subgraph of the incident (labelled inferred; channel = the
edge type's most frequent training channel; placeholder nodes get their sampled type)."""
import collections, json, os, sys
import numpy as np
from forengraph_gen.schema import ET, CH, N_EDGE_STATES
from forengraph_gen.graphs import load_e1, ALLOWED
from forengraph_gen.model import N_NODE_STATES
from forengraph_gen import baselines as B
from s5.common import CACHE, OUT, SETTINGS, SEEDS, rng_for, make_mask, graph_path, load_json, ABSENT
from s5.e1_scores import ex_of

PLAN = None
def plan():
    global PLAN
    if PLAN is None: PLAN = json.load(open(f"{CACHE}/plan.json"))
    return PLAN

_G = {}
def graph(iid):
    if iid not in _G:
        if len(_G) > 40: _G.clear()
        _G[iid] = load_e1(graph_path({"incident_id": iid}))
    return _G[iid]

def chan_of_type():
    p = f"{CACHE}/chan_of_type.json"
    if os.path.exists(p): return {int(k): v for k, v in json.load(open(p)).items()}
    c = collections.defaultdict(collections.Counter)
    for iid, v in plan()["incidents"].items():
        if v["split"] != "train": continue
        _, ev = graph(iid)
        for e, ch in zip(ev["etype"][::50].tolist(), ev["chan"][::50].tolist()): c[e][ch] += 1
    out = {e: (c[e].most_common(1)[0][0] if c[e] else CH["Sysmon"]) for e in range(N_EDGE_STATES - 1)}
    json.dump(out, open(p, "w")); return out

def degraded_keep(iid, s):
    nodes, ev = graph(iid); fam, rate = SETTINGS[s]
    m = make_mask(ev, fam, rate, rng_for(iid, "eval", s))
    return ~m.removed

def inferred_edges(files_acc):
    """files_acc: list of (example file, accepted bool array, per-slot summary) -> inferred edges
    (etype, src global id or None, dst global id or None, absolute time, src placeholder key, dst placeholder key);
    a placeholder key is (file, local id, sampled node type), so one placeholder becomes one new node."""
    out = []
    for f, acc, sc in files_acc:
        ex = ex_of(f); cand = ex["cand"].numpy(); obs = ex["obs_nodes"]; nO = len(obs); L = np.log1p(ex["span"]); ptype = sc["ptype"]
        phtype = None
        if sc.get("node_samples") is not None and sc["node_samples"].shape[1]:
            ns = sc["node_samples"]; cnt = np.stack([(ns == j).sum(0) for j in range(N_NODE_STATES)], 1); cnt[:, -1] = -1; phtype = cnt.argmax(1)
        for i in np.where(acc)[0]:
            a, b, e = int(cand[i, 0]), int(cand[i, 1]), int(ptype[i])
            pairs = [p for p in ALLOWED if e in ALLOWED[p]] or [(0, 0)]
            def node(u, pos):
                if u < nO: return int(obs[u]), None
                ty = int(phtype[u - nO]) if phtype is not None and u - nO < len(phtype) else int(pairs[0][pos])
                return None, (f, u, ty)
            gs, ks = node(a, 0); gd, kd = node(b, 1)
            out.append((e, gs, gd, ex["t0"] + float(np.expm1(np.clip(sc["t"][i], 0, 1) * L)), ks, kd))
    return out

def feats_rec(iid, keep, extra):
    """wrapper that turns placeholder keys (file, local, type) into new nodes with their type."""
    nodes, ev = graph(iid); present = set(ev["chan"].tolist())
    if not extra: return B.summary_features(nodes, ev, keep, present)
    cot = chan_of_type(); types = list(nodes["type"]); newid = {}; rows = []
    for e, gs, gd, t, ks, kd in extra:
        ids = []
        for g, k in ((gs, ks), (gd, kd)):
            if g is not None: ids.append(g)
            else:
                kk = (k[0], k[1])
                if kk not in newid: newid[kk] = len(types); types.append(int(k[2]))
                ids.append(newid[kk])
        rows.append((t, e, ids[0], ids[1], cot[e]))
    nodes2 = dict(nodes); nodes2["type"] = np.array(types, np.int64); R = np.array(rows, dtype=float)
    ev2 = {"t": np.r_[ev["t"][keep], R[:, 0]], "etype": np.r_[ev["etype"][keep], R[:, 1].astype(np.int64)],
           "src": np.r_[ev["src"][keep], R[:, 2].astype(np.int64)], "dst": np.r_[ev["dst"][keep], R[:, 3].astype(np.int64)],
           "chan": np.r_[ev["chan"][keep], R[:, 4].astype(np.int64)]}
    return B.summary_features(nodes2, ev2, np.ones(len(ev2["t"]), bool), present)

# ---------------- detectors ----------------
def labels(iid):
    v = plan()["incidents"][iid]; nt = len(plan()["tactics"]); return int(v["y_det"]), np.array(v["y"][:nt], int)

def fit_detectors(seed, Xtr, ydet, Ytac, kind="lightgbm"):
    import lightgbm as lgb, xgboost as xgb
    def mk():
        if kind == "lightgbm": return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, subsample=0.8, subsample_freq=1,
                                                        colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1)
        return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                 tree_method="hist", n_jobs=1, eval_metric="logloss")
    det = mk().fit(Xtr, ydet); tac = []
    for j in range(Ytac.shape[1]):
        tac.append(mk().fit(Xtr, Ytac[:, j]) if Ytac[:, j].sum() >= 2 else None)
    return det, tac

def predict(models, X):
    det, tac = models
    pd = det.predict_proba(X)[:, 1]
    pt = np.stack([m.predict_proba(X)[:, 1] if m is not None else np.zeros(len(X)) for m in tac], 1)
    return pd, pt

def tune_tac_thresholds(pt, Y):
    th = []
    for j in range(Y.shape[1]):
        best, bt = -1, 0.5
        for t in np.linspace(0.05, 0.95, 19):
            pr = pt[:, j] >= t; tp = (pr & (Y[:, j] == 1)).sum(); f1 = 2 * tp / max(pr.sum() + Y[:, j].sum(), 1)
            if f1 > best: best, bt = f1, t
        th.append(bt)
    return np.array(th)

def macro_f1(pt, Y, th, cols):
    f = []
    for j in cols:
        pr = pt[:, j] >= th[j]; tp = (pr & (Y[:, j] == 1)).sum(); f.append(2 * tp / max(pr.sum() + Y[:, j].sum(), 1))
    return float(np.mean(f)) if f else np.nan
