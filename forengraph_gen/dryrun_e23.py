# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""dryrun_e23.py - dry run of the E2 (memory) and E3 (PE structure) reconstructors on 5% time-stratified subsets:
masks at matched rates, AttrGEN training (2 epochs, lambda = 0.3), K = 10 x S = 50 sampling, run time and peak RAM,
compared with the S0 tabular timing. Printed errors are SMOKE-TEST values, not results.
Usage: python3 -I scripts/run.py forengraph_gen.dryrun_e23 <s4_root> <out_dir>"""
import collections, json, resource, sys, time
import numpy as np
import torch
from forengraph_gen.schema import SEED, E2_GROUPS, E3_NODE_TYPES
from forengraph_gen.masks import E2_FAMILIES, e2_mask, E3_FAMILIES, e3_mask
from forengraph_gen.model_attr import AttrGEN
torch.set_num_threads(4)

def strat(split, keys, frac, rng):
    idx = []
    for sp in ("train", "cal", "test"):
        for k in np.unique(keys[split == sp]):
            g = np.where((split == sp) & (keys == k))[0]; n = max(1, int(round(frac * len(g)))); idx += rng.choice(g, n, replace=False).tolist()
    return np.array(sorted(idx))

def batch_e2(X, grp, edges, masks, conds):
    G = len(X); nt = np.tile(np.arange(9), G); graph = np.repeat(np.arange(G), 9)
    x0 = [torch.tensor(X[:, grp == k], dtype=torch.float32) for k in range(9)]
    idx = [torch.tensor(np.where(nt == k)[0]) for k in range(9)]
    src = np.concatenate([edges[:, 0] + 9 * g for g in range(G)]); dst = np.concatenate([edges[:, 1] + 9 * g for g in range(G)])
    rel = np.tile(edges[:, 2], G)
    return {"ntype": torch.tensor(nt), "graph": torch.tensor(graph), "n_graphs": G, "x0": x0, "idx": idx,
            "masked": torch.tensor(masks.reshape(-1)), "src": torch.tensor(src).long(), "dst": torch.tensor(dst).long(),
            "rel": torch.tensor(rel).long(), "cond": torch.tensor(conds)}

def e2(root, rng, gen):
    z = np.load(f"{root}/out/e2_graphs.npz"); split = np.load(f"{root}/out/splits/e2_split.npy")
    X, grp, mal, yr = z["X"], z["group"], z["is_malicious"], z["year"]; edges = z["edges"].astype(np.int64)
    tr_all = split == "train"; mu, sd = np.log1p(np.maximum(X[tr_all], 0)).mean(0), np.log1p(np.maximum(X[tr_all], 0)).std(0) + 1e-6   # train-only scaling
    Xs = (np.log1p(np.maximum(X, 0)) - mu) / sd
    sub = strat(split, mal.astype(np.int64) * 10000 + yr.astype(np.int64), 0.05, rng); ben_ref = Xs[tr_all & (mal == 0)]
    masks, Xin, conds = [], Xs[sub].copy(), []
    for j, i in enumerate(sub):
        fam = E2_FAMILIES[rng.integers(len(E2_FAMILIES))]; miss, tam, repl = e2_mask(grp, fam, rng, ben_ref)
        m = miss.copy()
        if repl is not None: m |= np.array([tam[grp == k].any() for k in range(9)])
        masks.append(m); conds.append(E2_FAMILIES.index(fam))
    masks = np.array(masks); conds = np.array(conds)
    dims = [int((grp == k).sum()) for k in range(9)]
    model = AttrGEN(dims, len(edges), 1); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = np.where(split[sub] == "train")[0]; te = np.where(split[sub] == "test")[0]; log = {"subset": {s: int((split[sub] == s).sum()) for s in ("train", "cal", "test")}, "params": model.n_params()}
    ep = []
    for e in range(2):
        t0 = time.time()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
            bt = batch_e2(Xin[b], grp, edges, masks[b], conds[b]); l, a, f = model.loss(bt, 0.3, gen, torch.tensor(mal[sub][b]))
            opt.zero_grad(); l.backward(); opt.step()
        ep.append(time.time() - t0)
    log["train_epoch_s"] = [round(x, 2) for x in ep]
    bt = batch_e2(Xin[te[:2000]], grp, edges, masks[te[:2000]], conds[te[:2000]])
    t0 = time.time(); outs, heads = model.sample(bt, K=10, S=50, gen=gen); log["sample_s_2000_records_K10_S50"] = round(time.time() - t0, 1)
    err = []
    for k in range(9):
        m = bt["masked"][bt["idx"][k]]
        if m.any(): err.append(((torch.stack([o[k] for o in outs]).median(0).values[m] - bt["x0"][k][m]) ** 2).mean().item())
    log["smoke_masked_group_mse_std_units"] = float(np.mean(err)); log["s0_reference"] = "E2-like tabular: 0.67 s per epoch (58,168 records), 2.7 s to sample 2,000 records"
    return log

def e3(root, rng, gen):
    z = np.load(f"{root}/out/e3_graphs.npz"); split = np.load(f"{root}/out/splits/e3_split.npy")
    ng = len(z["family_label"]); feats = {t: z[f"feat_{t}"] for t in E3_NODE_TYPES}
    ntype, nrow, ngraph, E = z["node_type"], z["node_row"], z["node_graph"], z["edges"]
    trn = np.isin(ngraph, np.where(split == "train")[0])
    stats = {}
    for k, t in enumerate(E3_NODE_TYPES):
        rows = nrow[(ntype == k) & trn]; F_ = feats[t][rows]; stats[t] = (F_.mean(0), F_.std(0) + 1e-6)   # train-only scaling
    yrs = np.array([int(a[:4]) for a in z["appeared"]]); sub = strat(split, yrs, 0.05, rng)
    fam_map = {f: i for i, f in enumerate(np.unique(z["family_label"][split == "train"]))}
    def build(gids):
        sel = np.isin(ngraph, gids); nodes = np.where(sel)[0]; loc = -np.ones(len(ngraph), np.int64); loc[nodes] = np.arange(len(nodes))
        gl = {g: i for i, g in enumerate(gids)}; nt = ntype[nodes]; masked = np.zeros(len(nodes), bool); conds = []
        x0 = [None] * len(E3_NODE_TYPES)
        newf = {k: [] for k in range(len(E3_NODE_TYPES))}
        for g in gids:
            ix = np.where(ngraph[nodes] == g)[0]; fam = E3_FAMILIES[rng.integers(len(E3_FAMILIES))]; conds.append(E3_FAMILIES.index(fam))
            fv = [(feats[E3_NODE_TYPES[ntype[nodes[i]]]][nrow[nodes[i]]] - stats[E3_NODE_TYPES[ntype[nodes[i]]]][0]) / stats[E3_NODE_TYPES[ntype[nodes[i]]]][1] for i in ix]
            miss, tam, _ = e3_mask(nt[ix], fv, fam, rng, list(E3_NODE_TYPES)); masked[ix] = miss | tam
        idx = [torch.tensor(np.where(nt == k)[0]) for k in range(len(E3_NODE_TYPES))]
        for k, t in enumerate(E3_NODE_TYPES):
            r = nrow[nodes[nt == k]]; x0[k] = torch.tensor((feats[t][r] - stats[t][0]) / stats[t][1], dtype=torch.float32)
        es = E[np.isin(E[:, 0], gids)]
        return {"ntype": torch.tensor(nt.astype(np.int64)), "graph": torch.tensor([gl[g] for g in ngraph[nodes]]), "n_graphs": len(gids), "x0": x0, "idx": idx,
                "masked": torch.tensor(masked), "src": torch.tensor(loc[es[:, 1]]), "dst": torch.tensor(loc[es[:, 2]]), "rel": torch.tensor(es[:, 3].astype(np.int64)),
                "cond": torch.tensor(conds)}
    dims = [feats[t].shape[1] for t in E3_NODE_TYPES]
    model = AttrGEN(dims, 7, len(fam_map)); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = sub[split[sub] == "train"]; te = sub[split[sub] == "test"]
    log = {"subset": {s: int((split[sub] == s).sum()) for s in ("train", "cal", "test")}, "params": model.n_params()}
    ep = []
    for e in range(2):
        t0 = time.time()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 32)):
            bt = build(b); y = torch.tensor([fam_map.get(f, 0) for f in z["family_label"][b]])
            l, a, f = model.loss(bt, 0.3, gen, y, task="multi"); opt.zero_grad(); l.backward(); opt.step()
        ep.append(time.time() - t0)
    log["train_epoch_s"] = [round(x, 2) for x in ep]
    bt = build(te); t0 = time.time(); outs, heads = model.sample(bt, K=10, S=50, gen=gen)
    log["sample_s_test_subset_K10_S50"] = round(time.time() - t0, 1); log["test_graphs_sampled"] = int(len(te))
    log["s0_reference"] = "E3-like tabular: 0.42 s per epoch (3,095 x 2,381), 16.2 s to sample 600 records"
    return log

def main():
    root, out = sys.argv[1:3]; rng = np.random.default_rng(SEED); gen = torch.Generator().manual_seed(SEED); torch.manual_seed(SEED)
    log = {"E2": e2(root, rng, gen), "E3": e3(root, rng, gen), "peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
    json.dump(log, open(f"{out}/dryrun_e23.json", "w"), indent=1); print(json.dumps(log, indent=1))

if __name__ == "__main__":
    main()
