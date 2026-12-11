# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/common.py - shared settings of the S5 experiments (lean five-seed design approved on 9 December 2026).
Paths, the 26 E1 mask settings, deterministic per-(incident, setting, draw) mask seeds, label spaces fitted on the
training split, and the S5 example builder (data.make_example plus the bookkeeping needed for scoring)."""
import collections, csv, hashlib, json, os
import numpy as np
import torch
from forengraph_gen.schema import SEED, N_EDGE_STATES, ET, CH, E1_EDGE_TYPES
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
from forengraph_gen.masks import E1_FAMILIES, e1_mask, add_clear_event_variant, EventMask
from forengraph_gen.data import tamper_flags, candidate_pairs_any
from forengraph_gen.model import N_NODE_STATES, N_TOK, N_A1, N_A2

ROOT = os.environ.get("S5_ROOT", "/work/s5")
S4OUT = f"{ROOT}/s4out"; CACHE = os.environ.get("S5_CACHE", f"{ROOT}/cache"); OUT = os.environ.get("S5_OUT", f"{ROOT}/out")
SEEDS = [SEED + i for i in range(5)]                     # five seeds (lean design)
ABSENT = N_EDGE_STATES - 1
RATES_SWEEP = (0.1, 0.3, 0.7, 0.9)
# 26 settings: the 14 E1 families at 50% plus MCAR, MAR and MNAR at the other four rates (S4 plan)
SETTINGS = [(f, 0.5) for f in E1_FAMILIES] + [(m, r) for m in ("MCAR", "MAR", "MNAR") for r in RATES_SWEEP]
SET_ID = {s: i for i, s in enumerate(SETTINGS)}
REPLAY_IDS = ["D1_0223", "D1_0612", "D1_0616", "D1_0619", "D1_0631", "D1_0632"]   # held out of training (S4 decision 3)
CAP = {"train": 4, "cal": 2, "test": 2, "val": 1, "d3": 1, "replay": 4}
N_DRAWS_TRAIN = int(os.environ.get("S5_DRAWS", "10"))                                        # 5 epochs x 2 masks per subgraph per epoch
TECHNIQUE_FAMILIES = [f for f in E1_FAMILIES if f.startswith("T")]
BENIGN_FAMILIES = [f for f in E1_FAMILIES if f.startswith("benign")]

def group_of(fam):
    if fam in ("MCAR", "MAR", "MNAR"): return fam
    if fam.startswith("benign"): return "benign-loss"
    return "anti-forensic"

def rng_for(*parts):
    """deterministic generator from (incident, setting, draw, ...) - identical for every seed and method."""
    h = hashlib.sha256(("|".join(map(str, (SEED,) + parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))

def splits():
    rows = [r for r in csv.DictReader(open(f"{S4OUT}/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
    for r in rows:
        if r["incident_id"] in REPLAY_IDS: r["split"] = "replay"
    return rows

def tactics_map():
    act = {r["technique_id"]: r["tactics"].split(";") for r in csv.DictReader(open(f"{ROOT}/inputs/attack_v20_1_active.csv"))}
    return act

def label_space(rows):
    """finding targets fitted on training incidents only: ATT&CK v20.1 tactics (>= 5 training incidents) followed by
    the most frequent techniques, 32 outputs in all."""
    act = tactics_map(); tr = [r for r in rows if r["split"] == "train"]
    tc = collections.Counter(); kc = collections.Counter()
    for r in tr:
        ids = [t for t in r["attack_v20_1_ids"].split(";") if t]
        kc.update(ids); tc.update({ta for t in ids for ta in act.get(t, [])})
    tacs = sorted([t for t, c in tc.items() if c >= 5]); techs = [t for t, c in kc.most_common() if c >= 5][:32 - len(tacs)]
    return tacs, techs

def y_findings(r, tacs, techs, act):
    ids = [t for t in r["attack_v20_1_ids"].split(";") if t]; ta = {x for t in ids for x in act.get(t, [])}
    return np.array([t in ta for t in tacs] + [t in ids for t in techs] + [False] * (32 - len(tacs) - len(techs)), np.float32)

def graph_path(r):
    iid = r["incident_id"]
    return f"{S4OUT}/e1_graphs_d3/{iid}.npz" if iid.startswith("D3_") else f"{S4OUT}/e1_graphs/{iid}.npz"

def make_mask(ev, fam, rate, rng):
    return add_clear_event_variant(ev, e1_mask(ev, fam, rate, rng))

def restrict_channels(ev, mask):
    """'no cross-channel context' ablation: keep only the channels that lost events, so the observed context comes from
    the same channels as the masked evidence (the targets are unchanged)."""
    lost = np.unique(ev["chan"][mask.removed | mask.shifted])
    keep = np.isin(ev["chan"], lost) if len(lost) else np.ones(len(ev["t"]), bool)
    ev2 = {k: v[keep] for k, v in ev.items()}
    m2 = EventMask(mask.family, mask.rate, mask.removed[keep], mask.shifted[keep], mask.t_obs[keep], mask.params)
    return ev2, m2

def make_example_s5(nodes, ev, mask, vs, vocab, cond_id, y_det, y_tech, rng, train, Ef=None, keep_eval=True):
    """data.make_example (S4) with the extra fields S5 needs for scoring: global ids of observed nodes and of the
    true nodes behind placeholders (scoring only; the model never sees them), target edges with channels, and
    candidate recall. Mirrors the S4 function line by line for the model inputs."""
    keep = ~mask.removed
    Ef = dedup(ev, np.ones(len(ev["t"]), bool)) if Ef is None else Ef
    Eo = dedup(ev, keep, mask.t_obs)
    inset = np.zeros(len(nodes["type"]), bool); inset[vs] = True
    sub = lambda E: {k: v[inset[E["src"]] & inset[E["dst"]]] for k, v in E.items()}
    Ef, Eo = sub(Ef), sub(Eo)
    flag = tamper_flags(nodes["type"], Eo)
    okey = set(zip(Eo["etype"][~flag].tolist(), Eo["src"][~flag].tolist(), Eo["dst"][~flag].tolist()))
    n_flagged = int(flag.sum())
    Eo = {k: v[~flag] for k, v in Eo.items()}
    tgt = np.array([(e, s, d) not in okey for e, s, d in zip(Ef["etype"].tolist(), Ef["src"].tolist(), Ef["dst"].tolist())], bool)
    Et = {k: v[tgt] for k, v in Ef.items()}
    obs_nodes = np.unique(np.r_[Eo["src"], Eo["dst"]]).astype(np.int64)
    miss_nodes = np.setdiff1d(vs, obs_nodes)
    P = int(np.clip(round(0.25 * len(obs_nodes)), 8, 256))
    t0 = float(Ef["t"].min()) if len(Ef["t"]) else 0.0; span = max(float(Ef["t"].max()) - t0, 1.0) if len(Ef["t"]) else 1.0
    gap_t = float(np.median(Et["t"])) if len(Et["t"]) else t0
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
    ntime = np.full(n, gap_t - t0); deg = np.zeros(n); tf = np.full(n, np.nan); tl = np.full(n, np.nan)
    osrc = np.array([local[v] for v in Eo["src"].tolist()], np.int64); odst = np.array([local[v] for v in Eo["dst"].tolist()], np.int64)
    ot = Eo["t"] - t0
    for arr in (osrc, odst):
        np.add.at(deg, arr, 1); tf[arr] = np.fmin(tf[arr], ot) if len(arr) else tf[arr]; tl[arr] = np.fmax(tl[arr], ot) if len(arr) else tl[arr]
    has = ~np.isnan(tf); ntime[has] = (tf[has] + tl[has]) / 2
    num = np.stack([np.log1p(deg), np.nan_to_num(tf / span, nan=-1), np.nan_to_num(tl / span, nan=-1), np.r_[np.zeros(len(obs_nodes)), np.ones(P)]], 1)
    E_obs_local = {"src": osrc, "dst": odst, "t": ot}
    tsrc = np.array([local.get(v, -1) for v in Et["src"].tolist()], np.int64); tdst = np.array([local.get(v, -1) for v in Et["dst"].tolist()], np.int64)
    okt = (tsrc >= 0) & (tdst >= 0)
    E_tgt_local = {"src": tsrc[okt], "dst": tdst[okt], "t": (Et["t"] - t0)[okt]}
    ntype_for_rule = np.where(ntype == N_NODE_STATES - 1, -1, ntype)
    if os.environ.get("S5_CAND") == "ranker":    # revision experiment: ranked schema-allowed pairs (s5r/cand_rank.py)
        from s5r.cand_rank import hook
        cand = hook(ntype, np.r_[np.zeros(len(obs_nodes)), np.ones(P)].astype(np.int64), osrc, odst, ntime, float(span), num, E_tgt_local, rng, train)
    else:
        cand = candidate_pairs_any(ntype_for_rule, np.arange(n), E_obs_local, E_tgt_local, ntime, rng, include_targets=train)
    lab = {}
    for s, d, e, t, c in sorted(zip(E_tgt_local["src"].tolist(), E_tgt_local["dst"].tolist(), Et["etype"][okt].tolist(),
                                    E_tgt_local["t"].tolist(), Et["chan"][okt].tolist()), key=lambda x: x[3]):
        lab.setdefault((s, d), (e, t, c))
    y_slot = np.array([lab.get((a, b), (ABSENT, 0, 0))[0] for a, b in cand.tolist()], np.int64)
    y_time = np.array([np.log1p(max(lab.get((a, b), (ABSENT, 0, 0))[1], 0)) / np.log1p(span) for a, b in cand.tolist()], np.float32)
    informed = np.array([deg[a] > 0 or deg[b] > 0 for a, b in cand.tolist()], bool)
    T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt)
    ex = {"ntype": T(ntype), "a1": T(a1), "a2": T(a2), "tok": T(np.clip(tok, 0, N_TOK - 1)), "num": T(num, torch.float32),
          "is_ph": T(np.r_[np.zeros(len(obs_nodes)), np.ones(P)].astype(np.int64)), "ph_idx": T(ph_ids),
          "osrc": T(osrc), "odst": T(odst), "otype": T(Eo["etype"]), "otime": T(ot, torch.float32),
          "ntime": T(ntime, torch.float32), "span": float(span), "cand": T(cand.reshape(-1, 2)),
          "y_slot": T(y_slot), "y_time": T(y_time, torch.float32), "y_node": T(y_node),
          "cond": T(cond_id), "y_det": torch.tensor(float(y_det)), "y_tech": T(y_tech, torch.float32),
          "n_targets": int(len(Et["t"])), "n_targets_reachable": int(okt.sum())}
    if keep_eval:
        ex.update({"informed": informed, "n_missing_nodes": int(len(first_t)), "n_obs_nodes": int(len(obs_nodes)),
                   "n_obs_edges": int(len(osrc)), "t0": t0, "n_flagged": n_flagged,
                   "obs_nodes": obs_nodes, "ph_nodes": np.array(miss_sorted, np.int64),
                   "tgt_local": np.stack([tsrc, tdst, Et["etype"], Et["chan"]], 1).astype(np.int64),
                   "tgt_t": (Et["t"] - t0).astype(np.float64),
                   "obs_chan": Eo["chan"].astype(np.int64),
                   "n_complete_edges": int(len(Ef["t"])), "complete_etype_hist": np.bincount(Ef["etype"], minlength=len(E1_EDGE_TYPES))})
    return ex

def load_json(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default

def atomic_save(obj, path):
    tmp = path + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)
