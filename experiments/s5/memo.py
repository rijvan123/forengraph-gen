# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/memo.py - memorisation tests (Fig. 10b). Membership inference: a loss-threshold attacker scores each example by
the model's masked denoising loss (mean of 8 diffusion draws); members = training examples, non-members = examples
built the same way from calibration incidents (E1) or test records/files (E2, E3); AUC with DeLong CI and advantage
TPR - FPR at the best threshold. Models: ForenGraph-GEN and the unconditioned generator (E1), AttrGEN (E2, E3), and a
CSDI-style tabular diffusion imputer on E2 (generative baseline). Distance to closest training record (DCR): E1 subgraph
edge-type profiles of reconstructed test completions vs real test subgraphs; E2 records reconstructed vs real.
Usage: python3 -I scripts/run.py s5.memo"""
import collections, json, os, sys, time
import numpy as np
import torch
from forengraph_gen.schema import N_EDGE_STATES, SEED
from forengraph_gen.graphs import dedup
from forengraph_gen.masks import E1_FAMILIES, RATES
from forengraph_gen.stats import delong_auc
from forengraph_gen import baselines as B
from s5.common import OUT, CACHE, SEEDS, rng_for, make_mask, make_example_s5
from s5.e1_run import load_model, marginals, load_train
from s5 import e1_downstream as D

def mia_auc(member, nonmember):
    y = np.r_[np.ones(len(member)), np.zeros(len(nonmember))]; s = -np.r_[member, nonmember]      # lower loss -> member
    a = delong_auc(y, s); order = np.sort(np.unique(s)); best = 0.0
    for t in order[:: max(1, len(order) // 400)]:
        best = max(best, (s[y == 1] >= t).mean() - (s[y == 0] >= t).mean())
    return {"auc": a[0], "ci": [a[2], a[3]], "advantage": float(best), "n_member": len(member), "n_nonmember": len(nonmember)}

def e1_holdout(n=300):
    p = f"{CACHE}/mia_holdout.pt"
    if os.path.exists(p): return torch.load(p, weights_only=False)
    P = D.plan(); out = []
    ids = sorted(i for i, v in P["incidents"].items() if v["split"] == "cal")
    for iid in ids:
        nodes, ev = D.graph(iid); Ef = dedup(ev, np.ones(len(ev["t"]), bool)); info = P["incidents"][iid]
        for si, vs in enumerate(info["subs"]):
            for dr in range(4):
                rg = rng_for(iid, si, "mia", dr); fam = E1_FAMILIES[rg.integers(len(E1_FAMILIES))]; rate = float(RATES[rg.integers(len(RATES))])
                ex = make_example_s5(nodes, ev, make_mask(ev, fam, rate, rg), np.array(vs), P["vocab"], E1_FAMILIES.index(fam), info["y_det"],
                                     np.array(info["y"], np.float32), rng_for(iid, si, "miac", dr), True, Ef, keep_eval=False)
                if ex["n_targets"] and len(ex["cand"]): out.append(ex)
    torch.save(out, p); return out

def e1_loss(model, ex, me, mn, reps=8):
    w = torch.ones(N_EDGE_STATES); w[-1] = 0.3; ex = dict(ex); ex["w_slot"] = w; tot = 0.0
    with torch.no_grad():
        for r in range(reps):
            g = torch.Generator().manual_seed(1000 + r); l, _ = model.loss(ex, me, mn, 0.0, g); tot += float(l)
    return tot / reps

def main():
    torch.set_num_threads(1); t0 = time.time(); res = {"E1": {}, "E2": {}, "E3": {}}
    hold = e1_holdout(); pool = load_train(); me, mn = marginals()
    members = [x[0] for x in pool if x[0] is not None]; rng = np.random.default_rng(SEED)
    mem = [members[i] for i in rng.choice(len(members), min(300, len(members)), replace=False)]
    non = [hold[i] for i in rng.choice(len(hold), min(300, len(hold)), replace=False)]
    for v in ("main", "abl_no_cond"):
        for seed in SEEDS:
            try: model = load_model(v, seed).eval()
            except FileNotFoundError: continue
            a = np.array([e1_loss(model, e, me, mn) for e in mem]); b = np.array([e1_loss(model, e, me, mn) for e in non])
            res["E1"].setdefault(v, []).append({"seed": seed, **mia_auc(a, b)}); print("E1", v, seed, res["E1"][v][-1]["auc"], round(time.time() - t0), flush=True)
    # E2 / E3 AttrGEN from the saved losses
    for mod in ("e2", "e3"):
        for seed in SEEDS:
            p = f"{OUT}/e23/{mod}_s{seed}.pt"
            if not os.path.exists(p): continue
            r = torch.load(p, weights_only=False)["mia"]
            res[mod.upper()].setdefault("AttrGEN", []).append({"seed": seed, **mia_auc(r["train_loss"], r["test_loss"])})
    # E2 CSDI-style tabular diffusion (generative baseline): loss-based MIA
    from s5.e23_run import e2_data
    Dd = e2_data(); tr = np.where(Dd["split"] == "train")[0]; te = np.where(Dd["split"] == "test")[0]
    for seed in SEEDS:
        rg = np.random.default_rng(seed); fit = rg.choice(tr, 6000, replace=False)
        td = B.TabDiffusion(55).fit(Dd["Xs"][fit], epochs=300, seed=seed)
        def loss(X):
            g = torch.Generator().manual_seed(7); X = torch.as_tensor(X); out = np.zeros(len(X))
            with torch.no_grad():
                for r in range(8):
                    m = (torch.rand(X.shape, generator=g) > 0.3).float(); t = torch.randint(1, td.T + 1, (len(X),), generator=g); a = td.abar[t][:, None]
                    eps = torch.randn(X.shape, generator=g); xt = a.sqrt() * X + (1 - a).sqrt() * eps
                    out += ((((td(xt, X * m, m, t / td.T) - eps) ** 2) * (1 - m)).sum(1) / (1 - m).sum(1).clamp_min(1)).numpy() / 8
            return out
        mm = rg.choice(fit, 2000, replace=False); nn = rg.choice(te, 2000, replace=False)
        res["E2"].setdefault("CSDI-style", []).append({"seed": seed, **mia_auc(loss(Dd["Xs"][mm]), loss(Dd["Xs"][nn]))}); print("E2 csdi", seed, res["E2"]["CSDI-style"][-1]["auc"], flush=True)
    # DCR, E2: reconstructed test records (median of K samples on masked groups) vs real test records, to the training set
    from sklearn.neighbors import NearestNeighbors
    p = f"{OUT}/e23/e2_s{SEEDS[0]}.pt"
    if os.path.exists(p):
        r = torch.load(p, weights_only=False)["test"]; idx = r["idx"]; med = np.median(r["samples"].astype(np.float32), 0)
        nnm = NearestNeighbors(n_neighbors=1).fit(Dd["Xs"][tr]); sel = np.arange(0, len(idx), 5)
        d_rec = nnm.kneighbors(med[sel])[0][:, 0]; d_real = nnm.kneighbors(Dd["Xs"][idx[sel]])[0][:, 0]
        res["E2"]["DCR"] = {"reconstructed_median": float(np.median(d_rec)), "real_median": float(np.median(d_real)), "reconstructed": d_rec.tolist(), "real": d_real.tolist(),
                            "share_exact_copies_reconstructed": float((d_rec < 1e-6).mean()), "share_exact_copies_real": float((d_real < 1e-6).mean())}
    json.dump(res, open(f"{OUT}/results/memo.json", "w")); print("done", round(time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
