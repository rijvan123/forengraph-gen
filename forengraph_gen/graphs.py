# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""graphs.py - load E1 incident graphs, apply event masks, deduplicate, and cut subgraphs (S2 rule): the whole
incident if it has at most N_MAX = 2,000 nodes; otherwise W = 300-s windows; any window above 2,000 nodes is split
into 2-hop neighbourhoods capped at 2,000 nodes. Each subgraph keeps its observed edges, its masked ground-truth
edges and its candidate pairs C (schema-allowed type pairs inside the window, nearest in time first, |C| <= 6|V_s|)."""
import collections
import numpy as np
from forengraph_gen.schema import N_MAX, WINDOW_S, CAND_FACTOR, E1_EDGE_TYPES, ET, NT

# schema-allowed (src type, dst type) per edge type (S2 schema table)
ALLOWED = collections.defaultdict(set)
for e, pairs in {"PROC_CREATE": ["PP"], "EXEC": ["PF"], "RUNS_AS": ["PU"], "PROC_END": ["PH"], "PROC_ACCESS": ["PP"],
                 "IMAGE_LOAD": ["PF", "HF"], "FILE_WRITE": ["PF"], "FILE_TIME": ["PF"], "FILE_DELETE": ["PF"], "PIPE": ["PF"],
                 "REG_WRITE": ["PR"], "NET_CONNECT": ["PN", "NF"], "NET_RESOLVE": ["PN"], "LOGON": ["UH"], "ACCOUNT": ["UU"],
                 "OBJ_ACCESS": ["PF"], "SERVICE_TASK": ["UF", "HF"], "SCRIPT": ["PC"], "SCRIPT_HOST": ["PC"],
                 "LOG_CONTROL": ["HC", "UC"]}.items():
    for p in pairs: ALLOWED[(NT[p[0]], NT[p[1]])].add(ET[e])
ALLOWED_PAIRS = set(ALLOWED)

def load_e1(path):
    z = np.load(path)
    ev = {"t": z["edge_t"], "etype": z["edge_type"].astype(np.int64), "src": z["edge_src"].astype(np.int64),
          "dst": z["edge_dst"].astype(np.int64), "chan": z["edge_chan"].astype(np.int64), "eid": z["edge_eid"], "rid": z["edge_rid"]}
    nodes = {"type": z["node_type"].astype(np.int64), "a1": z["node_a1"].astype(np.int64), "a2": z["node_a2"].astype(np.int64),
             "token": z["node_token"], "pseudo": z["node_pseudo"]}
    return nodes, ev

def dedup(ev, keep, t_obs=None):
    """Deduplicate kept events to edges (type, src, dst): first observed time, last time, count, channel."""
    t = ev["t"] if t_obs is None else t_obs
    idx = np.where(keep)[0]
    if len(idx) == 0:
        return {k: np.zeros(0, np.int64) for k in ("src", "dst", "etype", "count", "chan")} | {"t": np.zeros(0), "t_last": np.zeros(0)}
    key = ev["etype"][idx] * (1 << 42) + ev["src"][idx] * (1 << 21) + ev["dst"][idx]
    order = np.lexsort((t[idx], key)); idx, key = idx[order], key[order]
    first = np.r_[True, key[1:] != key[:-1]]; grp = np.cumsum(first) - 1
    cnt = np.bincount(grp); last_t = np.zeros(len(cnt)); np.maximum.at(last_t, grp, t[idx])
    f = idx[first]
    return {"src": ev["src"][f], "dst": ev["dst"][f], "etype": ev["etype"][f], "t": t[f], "t_last": last_t,
            "count": cnt, "chan": ev["chan"][f]}

def edge_keys(E):
    return set(zip(E["etype"].tolist(), E["src"].tolist(), E["dst"].tolist()))

def split_subgraphs(nodes, E_full, t0=None):
    """Return a list of node-index arrays (subgraphs) by the S2 rule, computed on the complete graph's edges."""
    n_nodes = len(np.unique(np.r_[E_full["src"], E_full["dst"]])) if len(E_full["src"]) else 0
    if n_nodes <= N_MAX:
        return [np.unique(np.r_[E_full["src"], E_full["dst"]])], ["whole"]
    t = E_full["t"]; t0 = t.min() if t0 is None else t0
    w = ((t - t0) // WINDOW_S).astype(np.int64)
    subs, kinds = [], []
    for wi in np.unique(w):
        sel = w == wi; vs = np.unique(np.r_[E_full["src"][sel], E_full["dst"][sel]])
        if len(vs) <= N_MAX:
            subs.append(vs); kinds.append("window"); continue
        # 2-hop neighbourhoods capped at N_MAX, seeded at the highest-degree uncovered nodes
        s, d = E_full["src"][sel], E_full["dst"][sel]
        adj = collections.defaultdict(set)
        for a, b in zip(s.tolist(), d.tolist()): adj[a].add(b); adj[b].add(a)
        deg = sorted(adj, key=lambda v: -len(adj[v])); covered = set()
        for seed in deg:
            if seed in covered: continue
            hood = [seed]; seen = {seed}
            for hop in range(2):
                nxt = []
                for v in hood if hop == 0 else frontier:
                    for u in sorted(adj[v], key=lambda u: u in covered):
                        if u not in seen and len(seen) < N_MAX: seen.add(u); nxt.append(u)
                frontier = nxt
                if hop == 0: hood = nxt + [seed]
            covered |= seen; subs.append(np.array(sorted(seen))); kinds.append("2hop")
    return subs, kinds

def candidate_pairs(nodes_type, vs, E_obs_sub, E_tgt_sub, rng, factor=CAND_FACTOR, include_targets=True):
    """Candidate node pairs inside a subgraph: schema-allowed type pairs, nearest in time first, |C| <= factor*|V_s|.
    The masked ground-truth pairs are included in training (teacher forcing); at test time the same rule is applied
    without looking at the targets (include_targets=False) and the recall of C is reported."""
    cap = factor * len(vs)
    pos = {}
    for E in (E_obs_sub, E_tgt_sub):
        for a, b, t in zip(E["src"].tolist(), E["dst"].tolist(), E["t"].tolist()):
            pos.setdefault(a, []).append(t); pos.setdefault(b, []).append(t)
    tmid = {v: float(np.median(ts)) for v, ts in pos.items()}
    vlist = [v for v in vs.tolist() if v in tmid]
    vlist.sort(key=lambda v: tmid[v])
    obs = set(zip(E_obs_sub["src"].tolist(), E_obs_sub["dst"].tolist()))
    cand = []
    if include_targets:
        cand = list(dict.fromkeys(zip(E_tgt_sub["src"].tolist(), E_tgt_sub["dst"].tolist())))
    seen = set(cand) | obs
    # nearest in time first: slide over the time-ordered nodes with growing offsets
    for off in range(1, len(vlist)):
        if len(cand) >= cap: break
        for i in range(len(vlist) - off):
            a, b = vlist[i], vlist[i + off]
            for x, y in ((a, b), (b, a)):
                if (nodes_type[x], nodes_type[y]) in ALLOWED_PAIRS and (x, y) not in seen:
                    seen.add((x, y)); cand.append((x, y))
                    if len(cand) >= cap: break
            if len(cand) >= cap: break
    return np.array(cand[:cap], np.int64).reshape(-1, 2)
