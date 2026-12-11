# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""data.py - turn (incident graph, event mask, subgraph) into one training or test example for the reconstructor.
Observed part: the deduplicated edges that survive the mask (times as observed, so timestomped times stay
altered and are flagged by the tamper rule). Targets: complete-graph edges inside the subgraph that the mask removed
(masked ground truth). Nodes that lost every edge become typed placeholders (budget P = clip(0.25 |V_obs|, 8, 256));
the reconstructor never receives their identities. Candidate slots follow the S2 rule (|C| <= 6 |V_s|)."""
import numpy as np
import torch
from forengraph_gen.graphs import dedup, candidate_pairs
from forengraph_gen.schema import N_EDGE_STATES, ET
from forengraph_gen.model import N_NODE_STATES, N_TOK, N_A1, N_A2

ABSENT = N_EDGE_STATES - 1

def tamper_flags(nodes_type, E):
    """causal-order rule: a file used (EXEC / IMAGE_LOAD) before any write to it is flagged (timestomp cue)."""
    first_write = {}
    for d, t, e in zip(E["dst"].tolist(), E["t"].tolist(), E["etype"].tolist()):
        if e in (ET["FILE_WRITE"], ET["FILE_TIME"]): first_write[d] = min(first_write.get(d, t), t)
    return np.array([e in (ET["EXEC"], ET["IMAGE_LOAD"]) and d in first_write and t < first_write[d] - 1
                     for d, t, e in zip(E["dst"].tolist(), E["t"].tolist(), E["etype"].tolist())], bool)

def make_example(nodes, ev, mask, vs, vocab, cond_id, y_det, y_tech, rng, train=True):
    keep = ~mask.removed
    Ef = dedup(ev, np.ones(len(ev["t"]), bool)); Eo = dedup(ev, keep, mask.t_obs)
    inset = np.zeros(len(nodes["type"]), bool); inset[vs] = True
    sub = lambda E: {k: v[inset[E["src"]] & inset[E["dst"]]] for k, v in E.items()}
    Ef, Eo = sub(Ef), sub(Eo)
    # timestomp: observed edges that break causal order are treated as missing (their times are untrusted)
    flag = tamper_flags(nodes["type"], Eo)
    okey = set(zip(Eo["etype"][~flag].tolist(), Eo["src"][~flag].tolist(), Eo["dst"][~flag].tolist()))
    Eo = {k: v[~flag] for k, v in Eo.items()}
    tgt = np.array([(e, s, d) not in okey for e, s, d in zip(Ef["etype"].tolist(), Ef["src"].tolist(), Ef["dst"].tolist())], bool)
    Et = {k: v[tgt] for k, v in Ef.items()}
    obs_nodes = np.unique(np.r_[Eo["src"], Eo["dst"]]).astype(np.int64)
    miss_nodes = np.setdiff1d(vs, obs_nodes)
    P = int(np.clip(round(0.25 * len(obs_nodes)), 8, 256))
    t0 = float(Ef["t"].min()) if len(Ef["t"]) else 0.0; span = max(float(Ef["t"].max()) - t0, 1.0) if len(Ef["t"]) else 1.0
    gap_t = float(np.median(Et["t"])) if len(Et["t"]) else t0      # the gap detector reports the gap span
    # order missing nodes by first target time; first P become placeholders
    first_t = {}; miss_set = set(miss_nodes.tolist())
    for s, d, t in zip(Et["src"].tolist(), Et["dst"].tolist(), Et["t"].tolist()):
        for v in (s, d):
            if v in miss_set: first_t[v] = min(first_t.get(v, t), t)
    miss_sorted = sorted(first_t, key=first_t.get)[:P]
    local = {int(v): i for i, v in enumerate(obs_nodes.tolist())}
    ph_ids = list(range(len(obs_nodes), len(obs_nodes) + P))
    for i, v in enumerate(miss_sorted): local[int(v)] = ph_ids[i]
    n = len(obs_nodes) + P
    ntype = np.full(n, N_NODE_STATES - 1); ntype[:len(obs_nodes)] = nodes["type"][obs_nodes]
    y_node = np.full(P, N_NODE_STATES - 1); y_node[:len(miss_sorted)] = nodes["type"][miss_sorted] if miss_sorted else []
    a1 = np.zeros(n, np.int64); a2 = np.zeros(n, np.int64); tok = np.zeros(n, np.int64)
    a1[:len(obs_nodes)] = np.clip(nodes["a1"][obs_nodes], 0, N_A1 - 1); a2[:len(obs_nodes)] = np.clip(nodes["a2"][obs_nodes], 0, N_A2 - 1)
    tok[:len(obs_nodes)] = [vocab.get(str(x), 0) for x in nodes["token"][obs_nodes]]
    # node time and numeric features
    ntime = np.full(n, gap_t - t0); deg = np.zeros(n); tf = np.full(n, np.nan); tl = np.full(n, np.nan)
    osrc = np.array([local[v] for v in Eo["src"].tolist()], np.int64); odst = np.array([local[v] for v in Eo["dst"].tolist()], np.int64)
    ot = Eo["t"] - t0
    for arr in (osrc, odst):
        np.add.at(deg, arr, 1); tf[arr] = np.fmin(tf[arr], ot) if len(arr) else tf[arr]; tl[arr] = np.fmax(tl[arr], ot) if len(arr) else tl[arr]
    has = ~np.isnan(tf); ntime[has] = (tf[has] + tl[has]) / 2
    num = np.stack([np.log1p(deg), np.nan_to_num(tf / span, nan=-1), np.nan_to_num(tl / span, nan=-1), np.r_[np.zeros(len(obs_nodes)), np.ones(P)]], 1)
    # candidate slots over local ids: types for placeholders are unknown -> all schema pairs allowed via 'any' type
    ltype = ntype.copy()
    E_obs_local = {"src": osrc, "dst": odst, "t": ot}
    tsrc = np.array([local.get(v, -1) for v in Et["src"].tolist()], np.int64); tdst = np.array([local.get(v, -1) for v in Et["dst"].tolist()], np.int64)
    okt = (tsrc >= 0) & (tdst >= 0)
    E_tgt_local = {"src": tsrc[okt], "dst": tdst[okt], "t": (Et["t"] - t0)[okt]}
    ntype_for_rule = np.where(ltype == N_NODE_STATES - 1, -1, ltype)
    cand = candidate_pairs_any(ntype_for_rule, np.arange(n), E_obs_local, E_tgt_local, ntime, rng, include_targets=train)
    # slot labels
    lab = {}
    for s, d, e, t in sorted(zip(E_tgt_local["src"].tolist(), E_tgt_local["dst"].tolist(), Et["etype"][okt].tolist(), E_tgt_local["t"].tolist()), key=lambda x: x[3]):
        lab.setdefault((s, d), (e, t))
    y_slot = np.array([lab.get((a, b), (ABSENT, 0))[0] for a, b in cand.tolist()], np.int64)
    y_time = np.array([np.log1p(max(lab.get((a, b), (ABSENT, 0))[1], 0)) / np.log1p(span) for a, b in cand.tolist()], np.float32)
    informed = np.array([deg[a] > 0 or deg[b] > 0 for a, b in cand.tolist()], bool)
    T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt)
    return {"ntype": T(ntype), "a1": T(a1), "a2": T(a2), "tok": T(np.clip(tok, 0, N_TOK - 1)), "num": T(num, torch.float32),
            "is_ph": T(np.r_[np.zeros(len(obs_nodes)), np.ones(P)].astype(np.int64)), "ph_idx": T(ph_ids),
            "osrc": T(osrc), "odst": T(odst), "otype": T(Eo["etype"]), "otime": T(ot, torch.float32),
            "ntime": T(ntime, torch.float32), "span": float(span), "cand": T(cand.reshape(-1, 2)),
            "y_slot": T(y_slot), "y_time": T(y_time, torch.float32), "y_node": T(y_node),
            "cond": T(cond_id), "y_det": torch.tensor(float(y_det)), "y_tech": T(y_tech, torch.float32),
            "informed": informed, "n_targets": int(len(Et["t"])), "n_targets_reachable": int(okt.sum()),
            "n_missing_nodes": int(len(first_t)), "n_obs_nodes": int(len(obs_nodes)), "n_obs_edges": int(len(osrc)),
            "target_keys": set(lab), "t0": t0, "lab": lab}

def candidate_pairs_any(ltype, vs, E_obs, E_tgt, ntime, rng, include_targets):
    """S2 candidate rule on local ids; placeholder nodes (type -1) may pair with any node type."""
    from forengraph_gen.graphs import ALLOWED_PAIRS
    from forengraph_gen.schema import CAND_FACTOR
    cap = CAND_FACTOR * len(vs)
    order = np.argsort(ntime, kind="stable"); vlist = vs[order].tolist()
    obs = set(zip(E_obs["src"].tolist(), E_obs["dst"].tolist()))
    cand = list(dict.fromkeys(zip(E_tgt["src"].tolist(), E_tgt["dst"].tolist()))) if include_targets else []
    seen = set(cand) | obs
    ok = lambda a, b: (ltype[a] == -1 or ltype[b] == -1 or (ltype[a], ltype[b]) in ALLOWED_PAIRS) and a != b
    for off in range(1, len(vlist)):
        if len(cand) >= cap: break
        for i in range(len(vlist) - off):
            a, b = vlist[i], vlist[i + off]
            for x, y in ((a, b), (b, a)):
                if (x, y) not in seen and ok(x, y):
                    seen.add((x, y)); cand.append((x, y))
            if len(cand) >= cap: break
    cand = cand[:cap]
    if include_targets: rng.shuffle(cand)     # targets must not sit at fixed positions
    return np.array(cand, np.int64).reshape(-1, 2)

def union(examples):
    """disjoint union of examples (several subgraphs, or K copies of one subgraph for batched K-sample draws); node
    and slot indices are offset, so one denoiser pass serves all of them. Returns (batched example, slot offsets)."""
    out = {k: [] for k in ("ntype", "a1", "a2", "tok", "num", "is_ph", "ph_idx", "osrc", "odst", "otype", "otime", "ntime", "cand",
                           "y_slot", "y_time", "y_node")}
    off = 0; slot_off = [0]
    for ex in examples:
        for k in ("ntype", "a1", "a2", "tok", "num", "is_ph", "otype", "otime", "y_slot", "y_time", "y_node"): out[k].append(ex[k])
        out["ntime"].append(ex["ntime"] / ex["span"])        # times on a common relative scale
        out["otime"][-1] = ex["otime"] / ex["span"]
        for k in ("ph_idx", "osrc", "odst"): out[k].append(ex[k] + off)
        out["cand"].append(ex["cand"] + off)
        off += len(ex["ntype"]); slot_off.append(slot_off[-1] + len(ex["cand"]))
    b = {k: torch.cat(v) for k, v in out.items()}
    b.update({"span": 1.0, "cond": examples[0]["cond"], "y_det": examples[0]["y_det"], "y_tech": examples[0]["y_tech"]})
    return b, slot_off
