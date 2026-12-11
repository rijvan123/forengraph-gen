# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/pub_magic.py - reproduced published baseline: MAGIC (Jia et al., USENIX Security 2024), official code
github.com/FDUDSDE/MAGIC @ aa0b647e used unchanged (model/autoencoder.py, model/gat.py, model/loss_func.py,
utils/utils.py), run in its own environment (Python 3.11, PyTorch 2.2.1, DGL 2.1.0 - the repository pins DGL 1.0.0
and PyTorch 1.12.1, which have no wheels for the workspace's Python versions).
Entity-level configuration of the paper's DARPA runs (num_hidden 64, num_layers 3, 4 heads, mask rate 0.5,
alpha_l 3, Adam lr 1e-3, weight decay 5e-4). Adapter only: each S5 example becomes a DGL graph of its observed edges
(node attribute = one-hot node type, placeholders keep the 'unknown' type; edge attribute = one-hot edge type) plus
one self-loop per node with an extra edge type, so placeholder nodes have an in-edge (MAGIC's GAT refuses zero
in-degree) and MAGIC's structural loss can sample min(10,000, |V|) positive edges. Training per example: MAGIC's own
loss (masked feature reconstruction + structural reconstruction) plus the shared S5 slot loss (BCE on the candidate
slots, absent weight 0.3) on MAGIC's edge-reconstruction head. Scores = edge_recon_fc on the concatenated encoder
layers of the two slot nodes. Writes per-file slot scores (npz); s6/wrap_scores.py turns them into S5 records.
Usage (MAGIC env): DGLBACKEND=pytorch python -I s6/pub_magic.py train|eval <seed> [cal|test|d3]"""
import glob, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.append(os.environ.get("MAGIC_DIR", "/work/ext/MAGIC"))
import dgl
from model.autoencoder import build_model     # official code
ROOT = os.environ.get("S5_ROOT", "/work/s5"); CACHE = f"{ROOT}/cache"; OUT = f"{ROOT}/out"
N_NODE_STATES, N_ETYPE, ABSENT = 8, 20, 20
EPOCHS = 5; NAME = "pub_magic"

class Args: num_hidden = 64; num_layers = 3; negative_slope = 0.2; mask_rate = 0.5; alpha_l = 3; n_dim = N_NODE_STATES; e_dim = N_ETYPE + 1

def graph(ex):
    n = len(ex["ntype"]); s = ex["osrc"]; d = ex["odst"]; ar = torch.arange(n)
    g = dgl.graph((torch.cat([s, ar]), torch.cat([d, ar])), num_nodes=n)
    g.ndata["attr"] = F.one_hot(ex["ntype"], N_NODE_STATES).float()
    g.edata["attr"] = F.one_hot(torch.cat([ex["otype"], torch.full((n,), N_ETYPE)]), N_ETYPE + 1).float()
    return g

def slot_scores(m, g, cand):
    _, hid = m.encoder(g, g.ndata["attr"], return_hidden=True); rep = torch.cat(hid, 1)
    return m.edge_recon_fc(torch.cat([rep[cand[:, 0]], rep[cand[:, 1]]], -1)).squeeze(-1)

def ckpt(seed, ep): return f"{OUT}/models/{NAME}_s{seed}_ep{ep}.pt"

def train(seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); dgl.seed(seed)
    m = build_model(Args); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=5e-4); rng = np.random.default_rng(seed); start = 0
    for ep in range(EPOCHS, 0, -1):
        if os.path.exists(ckpt(seed, ep)):
            st = torch.load(ckpt(seed, ep)); m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = ep; break
    files = sorted(glob.glob(f"{CACHE}/train/*.pt"))
    for ep in range(start, EPOCHS):
        t0 = time.time(); pool = []
        for f in files:
            x = torch.load(f, weights_only=False); pool += [x[d] for d in (2 * ep, 2 * ep + 1) if d < len(x) and x[d] is not None]
        ls, ss = [], []
        for i in rng.permutation(len(pool)):
            ex = pool[i]
            if len(ex["cand"]) == 0: continue
            m.train(); g = graph(ex)
            loss = m(g)
            p = slot_scores(m, g, ex["cand"]).clamp(1e-6, 1 - 1e-6); y = (ex["y_slot"] != ABSENT).float()
            sl = F.binary_cross_entropy(p, y, weight=torch.where(y > 0, 1.0, 0.3))
            tot = loss + sl
            opt.zero_grad(); tot.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            ls.append(float(loss.detach())); ss.append(float(sl.detach()))
        rec = {"variant": NAME, "seed": seed, "epoch": ep + 1, "examples": len(pool), "magic_loss": float(np.mean(ls)), "slot_loss": float(np.mean(ss)), "s": round(time.time() - t0, 1)}
        print(rec, flush=True)
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "log": rec}, ckpt(seed, ep + 1))
        with open(f"{OUT}/models/train_log_s6.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")

def evaluate(seed, which):
    outp = f"{OUT}/s6_scores/{NAME}_s{seed}_{which}.npz"; os.makedirs(os.path.dirname(outp), exist_ok=True)
    if os.path.exists(outp): return
    m = build_model(Args); m.load_state_dict(torch.load(ckpt(seed, EPOCHS))["model"]); m.eval()
    out = {}; sec = {}
    for f in sorted(glob.glob(f"{CACHE}/{which}/*.pt")):
        ex = torch.load(f, weights_only=False); t0 = time.time()
        with torch.no_grad(): p = slot_scores(m, graph(ex), ex["cand"]).numpy() if len(ex["cand"]) else np.zeros(0)
        out[f] = p.astype(np.float32); sec[f] = time.time() - t0
    np.savez_compressed(outp, files=np.array(list(out)), **{f"p{i}": v for i, v in enumerate(out.values())}, sec=np.array(list(sec.values())))

if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("S5_THREADS", "1")))
    if sys.argv[1] == "train": train(int(sys.argv[2]))
    else: evaluate(int(sys.argv[2]), sys.argv[3])
