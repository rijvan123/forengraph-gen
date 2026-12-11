# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/pub_tgn.py - reproduced published baseline: TGN (Rossi et al., arXiv:2006.10637), official code
github.com/twitter-research/tgn @ d55bbe67 used unchanged (model/, modules/, utils/), on the S5 E1 protocol.
Adapter only: each S5 example (one masked subgraph) becomes a TGN interaction stream - observed edges in time order,
1-based node and edge ids (index 0 is TGN's padding), node features = one-hot node type + the 4 S5 numeric node
features (zero-padded to the memory width), edge features = one-hot edge type. Training per example, as in the
official train_self_supervised.py (batch 200, 10 most recent temporal neighbours, 1 graph-attention layer, 2 heads,
memory with GRU updater, 'last' aggregator, Adam lr 1e-4), followed by the shared S5 slot loss (BCE on the
candidate slots, absent weight 0.3) on the TGN affinity head at query time t_q = last observed time + 1 s.
Edge type and time of a slot come from the training-split node-type-pair heuristic (TGN predicts existence only).
Output records use the S5 one-shot format, so s5.analyze_e1 scores them exactly like every other method.
Usage: python3 -I scripts/run.py s6.pub_tgn train|eval <seed> [cal|test]"""
import glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
TGN_DIR = os.environ.get("TGN_DIR", "/work/ext/tgn")
sys.path.append(TGN_DIR)
from model.tgn import TGN                    # official code
from utils.utils import NeighborFinder       # official code
from forengraph_gen.schema import N_EDGE_STATES, E1_EDGE_TYPES
from forengraph_gen.model import N_NODE_STATES
from s5.common import CACHE, OUT, ABSENT, atomic_save
from s5 import e1_scores as ES

D = 100; NE = len(E1_EDGE_TYPES); BS = 200; NNB = 10; EPOCHS = 5; NAME = "pub_tgn"
N_MAX = 2600

def build(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    nf = np.zeros((N_MAX, D), np.float32); ef = np.zeros((2, NE), np.float32)
    m = TGN(neighbor_finder=NeighborFinder([[] for _ in range(N_MAX)]), node_features=nf, edge_features=ef, device=torch.device("cpu"),
            n_layers=1, n_heads=2, dropout=0.1, use_memory=True, message_dimension=100, memory_dimension=D,
            embedding_module_type="graph_attention", message_function="identity", aggregator_type="last",
            memory_updater_type="gru", n_neighbors=NNB)
    return m

def load_example(m, ex):
    n = len(ex["ntype"]) + 1
    nf = np.zeros((n, D), np.float32)
    nf[np.arange(1, n), ex["ntype"].numpy()] = 1.0; nf[1:, N_NODE_STATES:N_NODE_STATES + 4] = ex["num"].numpy()
    o = np.argsort(ex["otime"].numpy(), kind="stable")
    src = ex["osrc"].numpy()[o] + 1; dst = ex["odst"].numpy()[o] + 1; et = ex["otype"].numpy()[o]
    t = np.floor(ex["otime"].numpy()[o].astype(np.float64)); t = t - min(t.min(), 0.0) if len(t) else t   # timestomped events can precede t0; TGN memory starts at time 0
    eidx = np.arange(1, len(src) + 1)
    ef = np.zeros((len(src) + 1, NE), np.float32); ef[eidx, et] = 1.0
    adj = [[] for _ in range(n)]
    for s, d_, i, tt in zip(src, dst, eidx, t): adj[s].append((d_, i, tt)); adj[d_].append((s, i, tt))
    nfinder = NeighborFinder(adj, uniform=False)
    m.node_raw_features = torch.from_numpy(nf); m.edge_raw_features = torch.from_numpy(ef)
    m.embedding_module.node_features = m.node_raw_features; m.embedding_module.edge_features = m.edge_raw_features
    m.n_nodes = n; m.memory.n_nodes = n; m.memory.__init_memory__()
    m.neighbor_finder = nfinder; m.embedding_module.neighbor_finder = nfinder
    return src, dst, t, eidx, n

def stream(m, opt, src, dst, t, eidx, n, rng, train):
    losses = []
    for i in range(0, len(src), BS):
        s, d_, tt, ii = src[i:i + BS], dst[i:i + BS], t[i:i + BS], eidx[i:i + BS]
        neg = rng.integers(1, n, len(s))
        if train:
            pp, pn = m.compute_edge_probabilities(s, d_, neg, tt, ii, NNB)
            loss = F.binary_cross_entropy(pp.squeeze(-1).clamp(1e-6, 1 - 1e-6), torch.ones(len(s))) + \
                   F.binary_cross_entropy(pn.squeeze(-1).clamp(1e-6, 1 - 1e-6), torch.zeros(len(s)))
            opt.zero_grad(); loss.backward(); opt.step(); m.memory.detach_memory(); losses.append(float(loss.detach()))
        else:
            with torch.no_grad(): m.compute_edge_probabilities(s, d_, neg, tt, ii, NNB)
    return losses

def slot_probs(m, ex, tq):
    """TGN affinity for every candidate slot at query time tq, with the memory as it stands after the stream."""
    cand = ex["cand"].numpy() + 1
    memory, last_update = m.get_updated_memory(list(range(m.n_nodes)), m.memory.messages)
    out = []
    for i in range(0, len(cand), 1000):
        u, v = cand[i:i + 1000, 0], cand[i:i + 1000, 1]; nodes = np.r_[u, v]; ts = np.full(len(nodes), tq)
        td = (torch.full((len(nodes),), tq) - last_update[nodes]).float()
        emb = m.embedding_module.compute_embedding(memory=memory, source_nodes=nodes, timestamps=ts, n_layers=m.n_layers,
                                                   n_neighbors=NNB, time_diffs=td)
        out.append(torch.sigmoid(m.affinity_score(emb[:len(u)], emb[len(u):]).squeeze(-1)))
    return torch.cat(out) if out else torch.zeros(0)

def ckpt(seed, ep): return f"{OUT}/models/{NAME}_s{seed}_ep{ep}.pt"

def train(seed):
    os.makedirs(f"{OUT}/models", exist_ok=True)
    m = build(seed); opt = torch.optim.Adam(m.parameters(), lr=1e-4); rng = np.random.default_rng(seed); start = 0
    for ep in range(EPOCHS, 0, -1):
        if os.path.exists(ckpt(seed, ep)):
            st = torch.load(ckpt(seed, ep), weights_only=False); m.load_state_dict({k: v for k, v in st["model"].items() if ".memory." not in k and not k.startswith("memory.")}, strict=False); opt.load_state_dict(st["opt"])
            rng.bit_generator.state = st["rng"]; start = ep; break
    files = sorted(glob.glob(f"{CACHE}/train/*.pt"))
    for ep in range(start, EPOCHS):
        t0 = time.time(); pool = []
        for f in files:
            x = torch.load(f, weights_only=False); pool += [x[d] for d in (2 * ep, 2 * ep + 1) if d < len(x) and x[d] is not None]
        sl, sk = [], 0
        for i in rng.permutation(len(pool)):
            ex = pool[i]
            if len(ex["cand"]) == 0 or len(ex["osrc"]) == 0: continue
            m.train(); src, dst, t, eidx, n = load_example(m, ex)
            stream(m, opt, src, dst, t, eidx, n, rng, True)
            p = slot_probs(m, ex, float(t.max()) + 1).clamp(1e-6, 1 - 1e-6)
            y = (ex["y_slot"] != ABSENT).float(); w = torch.where(y > 0, 1.0, 0.3)
            loss = F.binary_cross_entropy(p, y, weight=w)
            opt.zero_grad(); loss.backward()
            if not all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None): sk += 1; continue
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); m.memory.detach_memory(); sl.append(float(loss.detach()))
        rec = {"variant": NAME, "seed": seed, "epoch": ep + 1, "examples": len(pool), "skipped": sk, "slot_loss": float(np.mean(sl)), "s": round(time.time() - t0, 1)}
        print(rec, flush=True)
        st = {k: v for k, v in m.state_dict().items() if not k.startswith("memory.") and ".memory." not in k}
        atomic_save({"model": st, "opt": opt.state_dict(), "rng": rng.bit_generator.state, "log": rec}, ckpt(seed, ep + 1))
        with open(f"{OUT}/models/train_log_s6.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")

def evaluate(seed, which):
    outp = f"{OUT}/samples/{NAME}_s{seed}_{which}_p0of1.pt"
    if os.path.exists(outp): return
    m = build(seed); st = {k: v for k, v in torch.load(ckpt(seed, EPOCHS), weights_only=False)["model"].items() if ".memory." not in k and not k.startswith("memory.")}
    m.load_state_dict(st, strict=False); m.eval()   # per-node memory is rebuilt for every example; only weights are loaded
    rng = np.random.default_rng(seed + 99); res = []
    fs = sorted(glob.glob(f"{CACHE}/{which}/*.pt"))
    ht = ES.heuristic_types()
    for f in fs:
        ex = torch.load(f, weights_only=False); t0 = time.time(); C = len(ex["cand"])
        if C and len(ex["osrc"]):
            src, dst, t, eidx, n = load_example(m, ex); stream(m, None, src, dst, t, eidx, n, rng, False)
            with torch.no_grad(): p = slot_probs(m, ex, float(t.max()) + 1).float()
        else: p = torch.zeros(C)
        h = ES.heuristic(f, "cn")          # type and time from the training-split node-type-pair heuristic (shared with R1)
        probs = torch.full((C, N_EDGE_STATES), 1e-4); probs[torch.arange(C), torch.as_tensor(h["ptype"])] = p; probs[:, ABSENT] = 1 - p
        res.append({"probs": probs.half(), "time": torch.as_tensor(h["t"]).half(), "node_probs": None, "det": None, "tech": None,
                    "file": f, "S": 1, "sec": round(time.time() - t0, 3), "n_nodes": int(len(ex["ntype"])), "n_slots": int(C)})
    atomic_save(res, outp)

def main():
    torch.set_num_threads(int(os.environ.get("S5_THREADS", "1")))
    kind, seed = sys.argv[1], int(sys.argv[2])
    if kind == "train": train(seed)
    else: evaluate(seed, sys.argv[3])

if __name__ == "__main__":
    main()
