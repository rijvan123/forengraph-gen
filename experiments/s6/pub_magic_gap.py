# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/pub_magic_gap.py - MAGIC (official code @ aa0b647e) in its own batch-level (graph-level) anomaly-detection
protocol, applied to E1 gap detection: the masked graph autoencoder is trained only on complete training subgraphs
(the 'normal' class). Test set = the S5 gap/tamper test (s5/gap_tamper.py e1): every test incident complete and
degraded by each mask family at rate 0.5 with the same mask seeds (rng_for(incident, 'eval', setting)). Each test
subgraph of an incident is embedded with MAGIC's mean pooling and scored with MAGIC's kNN distance rule
(evaluate_batch_level_using_knn: mean distance to the k nearest training embeddings over the mean training kNN
distance, k = 10, z-scored on training embeddings); the incident score is the mean over its test subgraphs.
ROC-AUC (degraded = positive, n = 134 + 134 per family) is directly comparable with the S5 gap/tamper detector. MAGIC's DARPA configuration (hidden 64, 3 layers); 5 epochs.
Usage (MAGIC env): DGLBACKEND=pytorch python -I s6/pub_magic_gap.py <seed>"""
import glob, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, "/work/s5"); sys.path.append(os.environ.get("MAGIC_DIR", "/work/ext/MAGIC"))
import dgl
from model.autoencoder import build_model      # official code
from forengraph_gen.graphs import load_e1, dedup
from forengraph_gen.masks import E1_FAMILIES
from s5.common import make_mask, rng_for, SETTINGS
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
ROOT = os.environ.get("S5_ROOT", "/work/s5"); CACHE = f"{ROOT}/cache"; OUT = f"{ROOT}/out"; NN_, NE = 8, 20

class Args: num_hidden = 64; num_layers = 3; negative_slope = 0.2; mask_rate = 0.5; alpha_l = 3; n_dim = NN_; e_dim = NE + 1

def to_graph(ntype, s, d, et):
    n = len(ntype); ar = np.arange(n)
    g = dgl.graph((torch.as_tensor(np.r_[s, ar]), torch.as_tensor(np.r_[d, ar])), num_nodes=n)
    g.ndata["attr"] = F.one_hot(torch.as_tensor(ntype).long(), NN_).float()
    g.edata["attr"] = F.one_hot(torch.as_tensor(np.r_[et, np.full(n, NE)]).long(), NE + 1).float()
    return g

_E = {}
def events(iid):
    if iid not in _E:
        path = f"{ROOT}/s4out/e1_graphs_d3/{iid}.npz" if iid.startswith("D3_") else f"{ROOT}/s4out/e1_graphs/{iid}.npz"
        _E[iid] = load_e1(path)
    return _E[iid]

def sub_graph(nodes, E, vs):
    ins = np.zeros(len(nodes["type"]), bool); ins[vs] = True
    k = ins[E["src"]] & ins[E["dst"]]; s, d, et = E["src"][k], E["dst"][k], E["etype"][k]
    used = np.unique(np.r_[s, d]); loc = np.full(len(nodes["type"]), -1); loc[used] = np.arange(len(used))
    return nodes["type"][used], loc[s], loc[d], et

_G = {}
def complete(iid, sub, P):
    if (iid, sub) not in _G:
        nodes, ev = events(iid); Ef = dedup(ev, np.ones(len(ev["t"]), bool))
        _G[(iid, sub)] = sub_graph(nodes, Ef, np.array(P["incidents"][iid]["subs"][sub]))
    return _G[(iid, sub)]

def degraded(iid, P, fam, s_id):
    nodes, ev = events(iid); m = make_mask(ev, fam, 0.5, rng_for(iid, "eval", s_id)); Eo = dedup(ev, ~m.removed, m.t_obs)
    return [sub_graph(nodes, Eo, np.array(v)) for v in P["incidents"][iid]["subs"]]

def pool(m, g):
    with torch.no_grad(): return m.embed(g).mean(0).numpy()

def main():
    torch.set_num_threads(1); seed = int(sys.argv[1]); out = f"{OUT}/s6_scores/pub_magic_gap_s{seed}.json"
    if os.path.exists(out): return
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); dgl.seed(seed)
    P = json.load(open(f"{CACHE}/plan.json"))
    tr = [(i, s) for i, v in P["incidents"].items() if v["split"] == "train" for s in range(len(v["subs"]))]
    m = build_model(Args); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=5e-4); rng = np.random.default_rng(seed)
    for ep in range(5):
        t0 = time.time(); ls = []
        for j in rng.permutation(len(tr)):
            nt, s, d, et = complete(*tr[j], P)
            if len(s) < 2: continue
            m.train(); loss = m(to_graph(nt, s, d, et)); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss))
        print("magic-gap", seed, ep, round(float(np.mean(ls)), 4), round(time.time() - t0), flush=True)
    m.eval()
    Xtr = np.stack([pool(m, to_graph(*complete(i, s, P))) for i, s in tr if len(complete(i, s, P)[1]) >= 2])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Ztr = (Xtr - mu) / sd
    k = 10; nn = NearestNeighbors(n_neighbors=k).fit(Ztr); dtr, _ = nn.kneighbors(Ztr, n_neighbors=k); mean_d = dtr.mean() * k / (k - 1)
    score = lambda x: float(nn.kneighbors(((x - mu) / sd)[None], n_neighbors=k)[0].mean() / mean_d)
    def inc_score(graphs):
        v = [score(pool(m, to_graph(*g))) for g in graphs if len(g[0]) >= 2]
        return float(np.mean(v)) if v else float("nan")
    te = sorted(i for i, v in P["incidents"].items() if v["split"] == "test")
    full = {i: inc_score([complete(i, s, P) for s in range(len(P["incidents"][i]["subs"]))]) for i in te}
    res = {"seed": seed, "per_family": {}, "scores": {"complete": full}}
    for s_id, (fam, rate) in enumerate(SETTINGS):
        if rate != 0.5 or fam == "MAR": continue
        deg = {i: inc_score(degraded(i, P, fam, s_id)) for i in te}
        ok = [i for i in te if np.isfinite(full[i]) and np.isfinite(deg[i])]
        y = np.r_[np.zeros(len(ok)), np.ones(len(ok))]; sc = np.r_[[full[i] for i in ok], [deg[i] for i in ok]]
        res["per_family"][fam] = {"n_pos": len(ok), "auc": float(roc_auc_score(y, sc))}; res["scores"][fam] = deg
        print(fam, res["per_family"][fam], flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(res, open(out, "w"))

if __name__ == "__main__":
    main()
