# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/e23_run.py - E2 (memory, D2) and E3 (PE structure, D4) reconstructors, one job per modality x seed, resumable.
E2: AttrGEN on the 9 plugin-group nodes; 10 epochs over the training records with a fresh mask per record and epoch
(the 5 E2 families, matched across classes); jointly trained malicious/benign head (lambda = 0.3). Test: 4,000
time-stratified test records x 5 families, K = 10, S = 20; calibration: 2,000 records x 1 random family.
E3: AttrGEN on PE-structure graphs; 20 epochs; family head; test: every test file x 4 families; calibration: every
calibration file x 1 family. Tampered groups are reconstructed as missing (the tamper flag is taken as given here;
tamper detection is scored separately). Masks are fixed per (record, family) for every seed and method.
Usage: python3 -I scripts/run.py s5.e23_run <e2|e3> <seed> | prep"""
import os, sys, time
import numpy as np
import torch
from forengraph_gen.schema import SEED, E2_GROUPS, E3_NODE_TYPES
from forengraph_gen.masks import E2_FAMILIES, e2_mask, E3_FAMILIES, e3_mask
from forengraph_gen.model_attr import AttrGEN
from s5.common import S4OUT, CACHE, OUT, rng_for, atomic_save

def e2_data():
    z = np.load(f"{S4OUT}/e2_graphs.npz"); split = np.load(f"{S4OUT}/splits/e2_split.npy")
    X, grp, mal = z["X"], z["group"].astype(np.int64), z["is_malicious"].astype(np.int64)
    tr = split == "train"; L = np.log1p(np.maximum(X, 0)); mu, sd = L[tr].mean(0), L[tr].std(0) + 1e-6
    return {"Xs": ((L - mu) / sd).astype(np.float32), "grp": grp, "mal": mal, "split": split, "year": z["year"], "month": z["month"],
            "cat": z["category"], "fam": z["family"], "edges": z["edges"].astype(np.int64), "mu": mu, "sd": sd}

def e2_masks(D, idx, fams, tag):
    """(masked groups [n, 9] bool, observed input [n, 55] with tampered values, family ids) - fixed per record and family."""
    ben_ref = D["Xs"][(D["split"] == "train") & (D["mal"] == 0)]
    M = np.zeros((len(idx), 9), bool); Xin = D["Xs"][idx].copy(); T = np.zeros(len(idx), bool)
    for j, (i, f) in enumerate(zip(idx, fams)):
        rg = rng_for("E2", tag, int(i), f)
        miss, tam, repl = e2_mask(D["grp"], E2_FAMILIES[f], rg, ben_ref)
        M[j] = miss
        if repl is not None:
            Xin[j, tam] = repl[tam]; M[j] |= np.array([tam[D["grp"] == k].any() for k in range(9)]); T[j] = True
    return M, Xin, T

def batch_e2(X, grp, edges, masks, conds):
    G = len(X); nt = np.tile(np.arange(9), G); graph = np.repeat(np.arange(G), 9)
    x0 = [torch.tensor(X[:, grp == k], dtype=torch.float32) for k in range(9)]
    idx = [torch.tensor(np.where(nt == k)[0]) for k in range(9)]
    src = np.concatenate([edges[:, 0] + 9 * g for g in range(G)]); dst = np.concatenate([edges[:, 1] + 9 * g for g in range(G)])
    return {"ntype": torch.tensor(nt), "graph": torch.tensor(graph), "n_graphs": G, "x0": x0, "idx": idx,
            "masked": torch.tensor(masks.reshape(-1)), "src": torch.tensor(src).long(), "dst": torch.tensor(dst).long(),
            "rel": torch.tensor(np.tile(edges[:, 2], G)).long(), "cond": torch.tensor(conds)}

def e2_sets(D):
    """fixed evaluation sets: 4,000 test records stratified by class and year, 2,000 calibration records."""
    rng = np.random.default_rng(SEED)
    te = np.where(D["split"] == "test")[0]; key = D["mal"][te] * 10000 + D["year"][te]
    pick = []
    for k in np.unique(key):
        g = te[key == k]; pick += rng.choice(g, max(1, int(round(4000 * len(g) / len(te)))), replace=False).tolist()
    cal = rng.choice(np.where(D["split"] == "cal")[0], 2000, replace=False)
    return np.array(sorted(pick)), np.sort(cal)

def run_e2(seed):
    out = f"{OUT}/e23/e2_s{seed}.pt"
    if os.path.exists(out): return
    os.makedirs(f"{OUT}/e23", exist_ok=True)
    D = e2_data(); te, cal = e2_sets(D); torch.manual_seed(seed); rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    dims = [int((D["grp"] == k).sum()) for k in range(9)]
    model = AttrGEN(dims, len(D["edges"]), 1); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = np.where(D["split"] == "train")[0]; log = {"train_epoch_s": []}
    SM = os.environ.get("S5_SMOKE")
    if SM: tr, te, cal = tr[:300], te[:40], cal[:40]
    for ep in range(1 if SM else 10):
        t0 = time.time(); fams = rng.integers(len(E2_FAMILIES), size=len(tr))
        M, Xin, _ = e2_masks(D, tr, fams, f"train{ep}")
        Xtrue = D["Xs"][tr]
        for b in np.array_split(rng.permutation(len(tr)), max(1, len(tr) // 256)):
            bt = batch_e2(Xtrue[b], D["grp"], D["edges"], M[b], fams[b])
            # observed input: tampered values are not given to the model (masked groups are zeroed inside AttrGEN)
            l, a, f = model.loss(bt, 0.3, gen, torch.tensor(D["mal"][tr][b]))
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        log["train_epoch_s"].append(round(time.time() - t0, 1)); print("e2", seed, ep, log["train_epoch_s"][-1], float(l), flush=True)
    model.eval(); res = {"log": log}
    # membership-inference scores: denoising loss of training vs held-out records (same masks), averaged over 8 draws
    def mia_scores(idx, tag):
        fams = rng_for("E2mia", tag).integers(len(E2_FAMILIES), size=len(idx)); M, _, _ = e2_masks(D, idx, fams, "mia" + tag)
        sc = np.zeros(len(idx))
        with torch.no_grad():
            for rep in range(8):
                g2 = torch.Generator().manual_seed(rep)
                for b in np.array_split(np.arange(len(idx)), max(1, len(idx) // 1000)):
                    bt = batch_e2(D["Xs"][idx[b]], D["grp"], D["edges"], M[b], fams[b])
                    T_ = len(model.abar) - 1; t = torch.randint(1, T_ + 1, (bt["n_graphs"],), generator=g2); a = model.abar[t]
                    xt = []
                    for k in range(9):
                        gg = bt["graph"][bt["idx"][k]]; ak = a[gg][:, None]; xt.append(ak.sqrt() * bt["x0"][k] + (1 - ak).sqrt() * torch.randn(bt["x0"][k].shape, generator=g2))
                    pred, _ = model(bt, xt, t.float() / T_)
                    err = torch.zeros(bt["n_graphs"]); cnt = torch.zeros(bt["n_graphs"])
                    for k in range(9):
                        m = bt["masked"][bt["idx"][k]]; gg = bt["graph"][bt["idx"][k]]
                        e = ((pred[k] - bt["x0"][k]) ** 2).mean(1) * m.float(); err.index_add_(0, gg, e); cnt.index_add_(0, gg, m.float())
                    sc[b] += (err / cnt.clamp_min(1)).numpy() / 8
        return sc
    r2 = np.random.default_rng(SEED + 99)
    nm = 100 if SM else 2000
    mi_tr = r2.choice(tr, nm, replace=False); mi_te = r2.choice(np.where(D["split"] == "test")[0], nm, replace=False)
    res["mia"] = {"train_idx": mi_tr, "test_idx": mi_te, "train_loss": mia_scores(mi_tr, "tr"), "test_loss": mia_scores(mi_te, "te")}
    for name, idx, fam_list in (("cal", cal, [int(rng_for("E2cal", int(i)).integers(5)) for i in cal]), ("test", te, None)):
        recs = []
        fams_all = [(i, f) for i in idx for f in ([fam_list[list(idx).index(i)]] if fam_list is not None else range(5))] if fam_list is None else list(zip(idx, fam_list))
        ii = np.array([a for a, _ in fams_all]); ff = np.array([b for _, b in fams_all])
        M, Xin, T = e2_masks(D, ii, ff, "eval")
        t0 = time.time(); samples = np.zeros((10, len(ii), 55), np.float16); heads = np.zeros((10, len(ii)), np.float16)
        for b in np.array_split(np.arange(len(ii)), max(1, len(ii) // 2000)):
            bt = batch_e2(D["Xs"][ii[b]], D["grp"], D["edges"], M[b], ff[b])
            with torch.no_grad(): outs, hd = model.sample(bt, K=10, S=20, gen=gen)
            for k_ in range(10):
                full = np.zeros((len(b), 55), np.float32)
                for g_ in range(9): full[:, D["grp"] == g_] = outs[k_][g_].numpy()
                samples[k_, b] = full; heads[k_, b] = torch.sigmoid(hd[k_].squeeze(-1)).numpy()
        res[name] = {"idx": ii, "fam": ff, "masked_groups": M, "tampered": T, "samples": samples, "head": heads, "sec": round(time.time() - t0, 1)}
        print("e2", seed, name, len(ii), res[name]["sec"], flush=True)
    atomic_save(res, out)

# ---------------- E3 ----------------
def e3_data():
    z = np.load(f"{S4OUT}/e3_graphs.npz"); split = np.load(f"{S4OUT}/splits/e3_split.npy")
    feats = {t: z[f"feat_{t}"] for t in E3_NODE_TYPES}
    ntype, nrow, ngraph, E = z["node_type"].astype(np.int64), z["node_row"], z["node_graph"], z["edges"]
    trn = np.isin(ngraph, np.where(split == "train")[0]); stats = {}
    for k, t in enumerate(E3_NODE_TYPES):
        F_ = feats[t][nrow[(ntype == k) & trn]]; stats[t] = (F_.mean(0), F_.std(0) + 1e-6)
    # standardised with training statistics; clipped to +-10 because some header fields are (nearly) constant in the
    # training years and would otherwise reach |z| > 1e5 on later files
    Fs = {t: np.clip((feats[t] - stats[t][0]) / stats[t][1], -10, 10).astype(np.float32) for t in E3_NODE_TYPES}
    nodes_of = [[] for _ in range(len(split))]
    for i, g in enumerate(ngraph): nodes_of[g].append(i)
    edges_of = [[] for _ in range(len(split))]
    for r in E: edges_of[r[0]].append(r)
    return {"Fs": Fs, "ntype": ntype, "nrow": nrow, "ngraph": ngraph, "nodes_of": [np.array(x) for x in nodes_of],
            "edges_of": [np.array(x).reshape(-1, 4) for x in edges_of], "split": split, "fam": z["family"], "fam_label": z["family_label"],
            "appeared": z["appeared"], "open": np.load(f"{S4OUT}/splits/e3_open_set.npy")}

def e3_mask_graph(D, g, f, tag):
    nodes = D["nodes_of"][g]; nt = D["ntype"][nodes]
    fv = [D["Fs"][E3_NODE_TYPES[D["ntype"][n]]][D["nrow"][n]] for n in nodes]
    miss, tam, new = e3_mask(nt, fv, E3_FAMILIES[f], rng_for("E3", tag, int(g), f), list(E3_NODE_TYPES))
    return miss | tam, tam, new

def build_e3(D, gids, fams, tag):
    nodes = np.concatenate([D["nodes_of"][g] for g in gids]); loc = {int(n): i for i, n in enumerate(nodes)}
    nt = D["ntype"][nodes]; gl = np.concatenate([[j] * len(D["nodes_of"][g]) for j, g in enumerate(gids)])
    masked = np.zeros(len(nodes), bool); obs_new = {}
    off = 0
    for j, (g, f) in enumerate(zip(gids, fams)):
        m, tam, new = e3_mask_graph(D, g, f, tag); n = len(D["nodes_of"][g]); masked[off:off + n] = m; off += n
    x0, idx = [], []
    for k, t in enumerate(E3_NODE_TYPES):
        sel = np.where(nt == k)[0]; idx.append(torch.tensor(sel)); x0.append(torch.tensor(D["Fs"][t][D["nrow"][nodes[sel]]]))
    es = np.concatenate([D["edges_of"][g] for g in gids]) if len(gids) else np.zeros((0, 4), int)
    return {"ntype": torch.tensor(nt), "graph": torch.tensor(gl), "n_graphs": len(gids), "x0": x0, "idx": idx, "masked": torch.tensor(masked),
            "src": torch.tensor([loc[int(a)] for a in es[:, 1]]).long(), "dst": torch.tensor([loc[int(a)] for a in es[:, 2]]).long(),
            "rel": torch.tensor(es[:, 3].astype(np.int64)), "cond": torch.tensor(np.array(fams))}, nodes

def run_e3(seed):
    out = f"{OUT}/e23/e3_s{seed}.pt"
    if os.path.exists(out): return
    os.makedirs(f"{OUT}/e23", exist_ok=True)
    D = e3_data(); torch.manual_seed(seed); rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    tr = np.where(D["split"] == "train")[0]; fam_map = {f: i for i, f in enumerate(np.unique(D["fam_label"][tr]))}
    dims = [D["Fs"][t].shape[1] for t in E3_NODE_TYPES]
    model = AttrGEN(dims, 7, len(fam_map)); opt = torch.optim.AdamW(model.parameters(), lr=1e-3); log = {"train_epoch_s": []}
    SM = os.environ.get("S5_SMOKE"); tr_all = tr
    if SM: tr = tr[:64]
    for ep in range(1 if SM else 20):
        t0 = time.time()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 32)):
            fams = rng.integers(len(E3_FAMILIES), size=len(b)); bt, _ = build_e3(D, b, fams, f"train{ep}")
            y = torch.tensor([fam_map[f] for f in D["fam_label"][b]])
            l, a, f_ = model.loss(bt, 0.3, gen, y, task="multi"); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        log["train_epoch_s"].append(round(time.time() - t0, 1)); print("e3", seed, ep, log["train_epoch_s"][-1], float(l), flush=True)
    model.eval(); res = {"log": log, "fam_map": fam_map}
    # membership inference (denoising loss), training vs test files
    def mia(idx):
        sc = np.zeros(len(idx))
        with torch.no_grad():
            for rep in range(8):
                g2 = torch.Generator().manual_seed(rep)
                for b in np.array_split(np.arange(len(idx)), max(1, len(idx) // 64)):
                    fams = rng_for("E3mia", rep).integers(len(E3_FAMILIES), size=len(b)); bt, _ = build_e3(D, idx[b], fams, "mia")
                    T_ = len(model.abar) - 1; t = torch.randint(1, T_ + 1, (bt["n_graphs"],), generator=g2); a = model.abar[t]; xt = []
                    for k in range(len(E3_NODE_TYPES)):
                        gg = bt["graph"][bt["idx"][k]]; ak = a[gg][:, None]; xt.append(ak.sqrt() * bt["x0"][k] + (1 - ak).sqrt() * torch.randn(bt["x0"][k].shape, generator=g2))
                    pred, _ = model(bt, xt, t.float() / T_); err = torch.zeros(bt["n_graphs"]); cnt = torch.zeros(bt["n_graphs"])
                    for k in range(len(E3_NODE_TYPES)):
                        m = bt["masked"][bt["idx"][k]]; gg = bt["graph"][bt["idx"][k]]
                        if len(gg): e = ((pred[k] - bt["x0"][k]) ** 2).mean(1) * m.float(); err.index_add_(0, gg, e); cnt.index_add_(0, gg, m.float())
                    sc[b] += (err / cnt.clamp_min(1)).numpy() / 8
        return sc
    r2 = np.random.default_rng(SEED + 98); mte = np.where(D["split"] == "test")[0]
    nm = 40 if SM else 600
    mi_tr = r2.choice(tr_all, nm, replace=False); mi_te = r2.choice(mte, nm, replace=False)
    res["mia"] = {"train_idx": mi_tr, "test_idx": mi_te, "train_loss": mia(mi_tr), "test_loss": mia(mi_te)}
    for name in ("cal", "test"):
        gid = np.where(D["split"] == name)[0]
        if SM: gid = gid[:20]
        pairs = [(g, f) for g in gid for f in range(4)] if name == "test" else [(g, int(rng_for("E3cal", int(g)).integers(4))) for g in gid]
        t0 = time.time(); recs = []
        for b in range(0, len(pairs), 64):
            pb = pairs[b:b + 64]; gg = np.array([p[0] for p in pb]); ff = np.array([p[1] for p in pb])
            bt, nodes = build_e3(D, gg, ff, "eval")
            with torch.no_grad(): outs, hd = model.sample(bt, K=10, S=20, gen=gen)
            probs = torch.softmax(hd, -1).mean(0)
            for j, (g, f) in enumerate(pb):
                sel = (bt["graph"] == j).numpy(); m = bt["masked"].numpy() & sel
                rec = {"g": int(g), "fam": int(f), "nodes": nodes[sel], "masked": bt["masked"].numpy()[sel], "probs": probs[j].half(), "samples": {}}
                for k in range(len(E3_NODE_TYPES)):
                    ids = bt["idx"][k].numpy(); w = np.where(m[ids])[0]
                    if len(w): rec["samples"][k] = (nodes[ids[w]], np.stack([outs[s][k][w].numpy() for s in range(10)]).astype(np.float16))
                recs.append(rec)
        res[name] = recs; res[name + "_sec"] = round(time.time() - t0, 1); print("e3", seed, name, len(recs), res[name + "_sec"], flush=True)
    atomic_save(res, out)

def main():
    torch.set_num_threads(int(os.environ.get("S5_THREADS", "1")))
    which, seed = sys.argv[1], int(sys.argv[2])
    (run_e2 if which == "e2" else run_e3)(seed)

if __name__ == "__main__":
    main()
