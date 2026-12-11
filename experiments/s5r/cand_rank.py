# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5r/cand_rank.py - revision candidate rule: every schema-allowed ordered pair is a candidate when that fits the
budget (factor x |V|); in larger subgraphs a gradient-boosted pair ranker fitted on the validation split (2023-07 to
2023-12, disjoint from calibration and test) orders a pool of schema-allowed pairs (observed pairs within three
hops or 64 time ranks, every observed-placeholder pair, every placeholder-placeholder pair) and the top pairs are kept.
Pair features use only observed evidence: node types, placeholder flags, degrees, first/last observed times,
time distances to each other and to the gap, hop distance and common neighbours. Placeholder order is never used."""
import collections, glob, os, pickle, sys
import numpy as np, torch
from forengraph_gen.graphs import ALLOWED_PAIRS
OUTD = os.environ.get("S5_OUT", os.environ.get("S5_ROOT", "/work/s5") + "/out_r"); os.makedirs(OUTD, exist_ok=True)
NT = 9
ALLOWED = np.zeros((NT + 1, NT + 1), bool)
for a, b in ALLOWED_PAIRS: ALLOWED[a, b] = True
ALLOWED[NT, :] = True; ALLOWED[:, NT] = True   # index NT = placeholder (unknown type)

def hops(n, src, dst, maxh=3):
    """hop distance (capped at maxh + 1) and binary undirected adjacency of the observed graph (C routines)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    Ab = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)).tocsr(); Ab = ((Ab + Ab.T) > 0).astype(np.float32)
    D = dijkstra(Ab, directed=False, unweighted=True, limit=maxh)
    H = np.where(np.isfinite(D), D, maxh + 1).astype(np.int8)
    iso = np.asarray(Ab.sum(1)).ravel() == 0; H[iso, iso] = maxh + 1
    return H, Ab

def pool(ex):
    nt = np.asarray(ex["ntype"]); isph = np.asarray(ex["is_ph"]).astype(bool); n = len(nt)
    lt = np.where(isph, NT, np.minimum(nt, NT - 1))
    src, dst = np.asarray(ex["osrc"]), np.asarray(ex["odst"])
    H, adj = hops(n, src, dst)
    nt_time = np.asarray(ex["ntime"], np.float64) / ex["span"]; num = np.asarray(ex["num"])
    gap = nt_time[isph][0] if isph.any() else np.median(nt_time)
    order = np.argsort(nt_time, kind="stable"); rank = np.empty(n, int); rank[order] = np.arange(n)
    A, B = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); A = A.ravel(); B = B.ravel()
    m = (A != B) & ALLOWED[lt[A], lt[B]]
    if n > 150:
        near = (np.abs(rank[A] - rank[B]) <= 64) | (H[A, B] <= 3) | isph[A] | isph[B]
        m &= near
    obs = np.zeros((n, n), bool); obs[src, dst] = True
    m &= ~obs[A, B]
    A, B = A[m], B[m]
    deg = num[:, 0]; tf = num[:, 1]; tl = num[:, 2]
    C2 = (adj @ adj).tocsr() if len(A) < 400000 else None
    cn = np.asarray(C2[A, B]).ravel() if C2 is not None else np.zeros(len(A))
    outdeg = np.bincount(src, minlength=n); indeg = np.bincount(dst, minlength=n)
    X = np.stack([lt[A], lt[B], deg[A], deg[B], outdeg[A], indeg[B], tf[A], tl[A], tf[B], tl[B],
                  np.abs(nt_time[A] - nt_time[B]), np.abs(nt_time[A] - gap), np.abs(nt_time[B] - gap),
                  np.abs(rank[A] - rank[B]) / n, H[A, B], cn, np.full(len(A), np.log(n)), np.full(len(A), isph.mean())], 1).astype(np.float32)
    return np.stack([A, B], 1), X

def labels(ex, pairs):
    tl = ex["tgt_local"]; tl = tl[(tl[:, 0] >= 0) & (tl[:, 1] >= 0)]
    tg = set(map(tuple, tl[:, :2].tolist()))
    return np.array([tuple(p) in tg for p in pairs.tolist()], np.int8), tg

def fit(split="val"):
    import lightgbm as lgb
    Xs, ys = [], []
    for f in sorted(glob.glob(f"{os.environ.get('S5_ROOT', '/work/s5')}/cache/{split}/*_*.pt")):
        ex = torch.load(f, weights_only=False); P, X = pool(ex); y, _ = labels(ex, P)
        if len(P) > 60000:   # subsample negatives of very large pools
            keep = (y == 1) | (np.random.default_rng(0).random(len(y)) < 60000 / len(y)); P, X, y = P[keep], X[keep], y[keep]
        Xs.append(X); ys.append(y)
    X = np.concatenate(Xs); y = np.concatenate(ys)
    mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, n_jobs=1, verbose=-1, random_state=20261208).fit(X, y)
    pickle.dump(mdl, open(f"{OUTD}/cand_ranker.pkl", "wb")); print("fit", split, X.shape, int(y.sum()), flush=True); return mdl

def select(ex, mdl, factor=24, targets=None, rng=None):
    """candidate slots for one example; training examples (targets given) keep every target pair, shuffled."""
    P, X = pool(ex); n = len(ex["ntype"]); cap = factor * n
    if len(P) > cap:
        s = mdl.predict_proba(X)[:, 1]; P = P[np.argsort(-s, kind="stable")[:cap]]
    if targets is not None:
        have = set(map(tuple, P.tolist())); extra = [t for t in targets if t not in have]
        if extra: P = np.concatenate([np.array(extra, np.int64).reshape(-1, 2), P])[:max(cap, len(extra))]
        rng.shuffle(P)
    return P.astype(np.int64)

def evaluate(split="test", factors=(12, 24, 40)):
    mdl = pickle.load(open(f"{OUTD}/cand_ranker.pkl", "rb"))
    exs = [torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{os.environ.get('S5_ROOT', '/work/s5')}/cache/{split}/*_*.pt"))]
    for F in factors:
        hit = tot = 0; ratio = []
        for ex in exs:
            c = select(ex, mdl, F); _, tg = labels(ex, c[:0]); cs = set(map(tuple, c.tolist()))
            hit += len(tg & cs); tot += len(tg); ratio.append(len(c) / len(ex["ntype"]))
        print(split, "ranker factor", F, "recall %.3f slots/|V| median %.1f mean %.1f" % (hit / tot, np.median(ratio), np.mean(ratio)), flush=True)

def main():
    if not os.path.exists(f"{OUTD}/cand_ranker.pkl"): fit("val")
    evaluate(sys.argv[2] if len(sys.argv) > 2 else "test")

_MDL = None
def hook(ntype, is_ph, osrc, odst, ntime, span, num, E_tgt, rng, train, factor=24):
    """called by s5.common.make_example_s5 when S5_CAND=ranker"""
    global _MDL
    if _MDL is None: _MDL = pickle.load(open(f"{OUTD}/cand_ranker.pkl", "rb"))
    ex = {"ntype": ntype, "is_ph": is_ph, "osrc": osrc, "odst": odst, "ntime": ntime, "span": span, "num": num}
    tg = list(dict.fromkeys(zip(E_tgt["src"].tolist(), E_tgt["dst"].tolist()))) if train else None
    return select(ex, _MDL, factor, tg, rng)
