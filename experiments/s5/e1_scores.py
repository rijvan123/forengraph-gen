# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/e1_scores.py - per-slot scores of every E1 method on the same candidate slots (one protocol for all tiers):
p_hat (edge-existence score), state probabilities (for LAC sets), predicted edge type, predicted edge time with an
interval, and per-sample finding-head outputs. Sources: ForenGraph-GEN and ablations (K sampled completions,
equation (14)); one-shot R2 models (softmax); R1 heuristics (common neighbours, Adamic-Adar, last-seen parent-child;
deterministic). All 'measured'."""
import collections, glob, os
import numpy as np
import torch
from forengraph_gen.schema import N_EDGE_STATES
from forengraph_gen.model import N_NODE_STATES
from forengraph_gen import baselines as B
from s5.common import CACHE, OUT, ABSENT

_EX = {}
def ex_of(f):
    if f not in _EX: _EX[f] = torch.load(f, weights_only=False)
    return _EX[f]

def examples(which):
    if which == "test_abl": return [f for f in sorted(glob.glob(f"{CACHE}/test/*.pt")) if ex_of(f)["abl"]]
    return sorted(glob.glob(f"{CACHE}/{which}/*.pt"))

def load_samples(v, seed, which):
    out = {}
    for p in sorted(glob.glob(f"{OUT}/samples/{v}_s{seed}_{which}_p*.pt")):
        for r in torch.load(p, weights_only=False): out[(r["file"], r["S"])] = r
    return out

def from_record(r, K=None):
    """per-slot summaries from one sampled or one-shot record."""
    if "states" in r:
        s = r["states"].numpy().astype(np.int64); tt = r["times"].float().numpy()
        if K: s, tt = s[:K], tt[:K]
        k = s.shape[0]; C = np.stack([(s == j).sum(0) for j in range(N_EDGE_STATES)], 1)
        p_hat = 1 - C[:, ABSENT] / k
        probs = (C + 0.05) / (k + 0.05 * N_EDGE_STATES)
        Cn = C.copy(); Cn[:, ABSENT] = -1; ptype = Cn.argmax(1)
        present = s != ABSENT
        tw = np.where(present, tt, np.nan); has = present.any(0)
        tmed = np.where(has, np.nanmedian(np.where(has[None], tw, 0), 0), np.median(tt, 0))
        q05, q95 = np.quantile(tt, 0.05, axis=0), np.quantile(tt, 0.95, axis=0)
        det = r["det"].float().numpy()[:k]; tech = r["tech"].float().numpy()[:k]
        nodes = r["nodes"].numpy().astype(np.int64)[:k]
        return {"p_hat": p_hat, "probs": probs, "ptype": ptype, "t": tmed, "q05": q05, "q95": q95, "t_samples": tt, "s_samples": s,
                "det": det, "tech": tech, "node_samples": nodes, "K": k}
    pr = r["probs"].float().numpy(); p_hat = 1 - pr[:, ABSENT]; pn = pr.copy(); pn[:, ABSENT] = -1
    t = r["time"].float().numpy()
    return {"p_hat": p_hat, "probs": pr, "ptype": pn.argmax(1), "t": t, "q05": t, "q95": t, "t_samples": t[None], "s_samples": None,
            "det": None if r["det"] is None else r["det"].float().numpy(), "tech": None if r["tech"] is None else r["tech"].float().numpy(),
            "node_probs": None if r.get("node_probs") is None else r["node_probs"].float().numpy(), "K": 1}

_HT = None
def heuristic_types():
    global _HT
    if _HT is None:
        c = collections.defaultdict(collections.Counter)
        for f in sorted(glob.glob(f"{CACHE}/train/*.pt"))[::3]:
            for ex in torch.load(f, weights_only=False):
                if ex is None: continue
                y = ex["y_slot"].numpy(); cand = ex["cand"].numpy(); nt = ex["ntype"].numpy()
                for (a, b), s in zip(cand, y):
                    if s != ABSENT: c[(int(nt[a]), int(nt[b]))][int(s)] += 1; c[(int(nt[a]), -1)][int(s)] += 1; c[(-1, int(nt[b]))][int(s)] += 1
                    if s != ABSENT: c[(-1, -1)][int(s)] += 1
        _HT = {k: v.most_common(1)[0][0] for k, v in c.items()}
    return _HT

def heuristic(f, kind):
    ex = ex_of(f); sc = B.heuristic_scores(ex, kind); ht = heuristic_types(); nt = ex["ntype"].numpy()
    PH = N_NODE_STATES - 1
    key = lambda a, b: (int(nt[a]) if nt[a] != PH else -1, int(nt[b]) if nt[b] != PH else -1)
    ptype = np.array([ht.get(key(a, b), ht.get((-1, -1))) for a, b in ex["cand"].numpy()], np.int64)
    nt_ = ex["ntime"].numpy(); span = ex["span"]
    t = np.array([np.log1p(max(min(nt_[a], nt_[b]), 0)) / np.log1p(span) for a, b in ex["cand"].numpy()])
    probs = np.full((len(sc), N_EDGE_STATES), 1e-3); probs[np.arange(len(sc)), ptype] = 0.5; probs[:, ABSENT] = 0.5
    return {"p_hat": sc, "probs": probs, "ptype": ptype, "t": t, "q05": t, "q95": t, "t_samples": t[None], "s_samples": None, "det": None, "tech": None, "K": 1}

METHODS_R1 = ["r1_cn", "r1_aa", "r1_lastseen"]

def scores(method, seed, which, S=20, K=None):
    """dict file -> per-slot summary, for every example of `which` that the method scored."""
    if method in METHODS_R1:
        return {f: heuristic(f, method[3:]) for f in examples(which)}
    rec = load_samples(method, seed, which)
    # one-shot models are stored with S = 1 (no reverse steps); diffusion samples are selected by S
    return {f: from_record(r, K) for (f, s_), r in rec.items() if s_ == S or (S is None) or "probs" in r}
