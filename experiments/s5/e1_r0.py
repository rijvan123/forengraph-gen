# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/e1_r0.py - R0 degradation study on E1 (prediction P1): graph-summary features of every test incident under all
26 mask settings (masks identical to the reconstruction pools), fixed detectors trained on complete training graphs
and native-missing detectors trained on complete + degraded training graphs, five seeds, LightGBM and XGBoost.
Outputs out/results/e1_r0_feats.npz and e1_r0_preds.npz (per seed/kind/model/setting/incident predictions).
Usage: python3 -I scripts/run.py s5.e1_r0 [workers]"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
from s5.common import CACHE, OUT, SETTINGS, SEEDS, rng_for, make_mask
from forengraph_gen.masks import E1_FAMILIES, RATES
from s5 import e1_downstream as D

def inc_feats(iid):
    sp = D.plan()["incidents"][iid]["split"]; out = {"full": D.feats_rec(iid, D.graph(iid)[1]["t"] >= -np.inf, None)}
    nodes, ev = D.graph(iid)
    if sp == "test":
        out["deg"] = np.stack([D.feats_rec(iid, D.degraded_keep(iid, s), None) for s in range(len(SETTINGS))])
    elif sp in ("train", "val", "cal"):
        dg = []
        for k in range(2):
            rg = rng_for(iid, "r0train", k); fam = E1_FAMILIES[rg.integers(len(E1_FAMILIES))]; rate = float(RATES[rg.integers(len(RATES))])
            dg.append(D.feats_rec(iid, ~make_mask(ev, fam, rate, rg).removed, None))
        out["deg"] = np.stack(dg)
    return iid, out

def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    os.makedirs(f"{OUT}/results", exist_ok=True); fp = f"{OUT}/results/e1_r0_feats.npz"
    P = D.plan(); ids = sorted(i for i, v in P["incidents"].items() if v["split"] in ("train", "val", "cal", "test", "d3"))
    if not os.path.exists(fp):
        t0 = time.time(); F = {}
        with mp.Pool(workers) as pool:
            for k, (iid, o) in enumerate(pool.imap_unordered(inc_feats, ids, chunksize=4)):
                F[iid] = o
                if k % 100 == 0: print(k, round(time.time() - t0), flush=True)
        np.savez_compressed(fp, ids=np.array(ids), full=np.stack([F[i]["full"] for i in ids]),
                            deg_test=np.stack([F[i]["deg"] for i in ids if P["incidents"][i]["split"] == "test"]),
                            test_ids=np.array([i for i in ids if P["incidents"][i]["split"] == "test"]),
                            deg_fit=np.stack([F[i]["deg"] for i in ids if P["incidents"][i]["split"] in ("train", "val", "cal")]),
                            fit_ids=np.array([i for i in ids if P["incidents"][i]["split"] in ("train", "val", "cal")]))
        print("features", round(time.time() - t0), flush=True)
    z = np.load(fp); ids = list(z["ids"]); full = dict(zip(ids, z["full"])); fit_ids = list(z["fit_ids"]); degfit = dict(zip(fit_ids, z["deg_fit"]))
    test_ids = list(z["test_ids"]); degtest = z["deg_test"]
    sp = lambda i: P["incidents"][i]["split"]
    tr = [i for i in ids if sp(i) == "train"]; vc = [i for i in ids if sp(i) in ("val", "cal")]
    lab = lambda L: (np.array([D.labels(i)[0] for i in L]), np.stack([D.labels(i)[1] for i in L]))
    ytr, Ytr = lab(tr); yvc, Yvc = lab(vc); yte, Yte = lab(test_ids)
    out = {"test_ids": test_ids, "y_det": yte, "Y_tac": Yte, "tactics": P["tactics"]}
    for kind in ("lightgbm", "xgboost"):
        for seed in SEEDS:
            t0 = time.time()
            Xtr = np.stack([full[i] for i in tr])
            fixed = D.fit_detectors(seed, Xtr, ytr, Ytr, kind)
            Xn = np.concatenate([Xtr] + [np.stack([degfit[i][k] for i in tr]) for k in range(2)])
            native = D.fit_detectors(seed, Xn, np.tile(ytr, 3), np.tile(Ytr, (3, 1)), kind)
            for name, M, Xvc in (("fixed", fixed, np.stack([full[i] for i in vc])), ("native", native, np.concatenate([np.stack([full[i] for i in vc]), np.stack([degfit[i][0] for i in vc])]))):
                yv = yvc if name == "fixed" else np.tile(yvc, 2); Yv = Yvc if name == "fixed" else np.tile(Yvc, (2, 1))
                pdv, ptv = D.predict(M, Xvc); th = D.tune_tac_thresholds(ptv, Yv)
                best, dth = -1, 0.5
                for t in np.linspace(0.02, 0.9, 45):
                    pr = pdv >= t; tp = (pr & (yv == 1)).sum(); f1 = 2 * tp / max(pr.sum() + yv.sum(), 1)
                    if f1 > best: best, dth = f1, t
                pdf, ptf = D.predict(M, np.stack([full[i] for i in test_ids]))
                pdd, ptd = zip(*[D.predict(M, degtest[:, s]) for s in range(len(SETTINGS))])
                key = f"{kind}_{seed}_{name}"
                out[key + "_th_tac"] = th; out[key + "_th_det"] = dth
                out[key + "_full_det"] = pdf; out[key + "_full_tac"] = ptf; out[key + "_deg_det"] = np.stack(pdd); out[key + "_deg_tac"] = np.stack(ptd)
                if kind == "lightgbm" and name == "fixed":
                    import pickle; os.makedirs(f"{OUT}/results/r0_models", exist_ok=True)
                    pickle.dump(M, open(f"{OUT}/results/r0_models/{kind}_{seed}_{name}.pkl", "wb"))
            print(kind, seed, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(f"{OUT}/results/e1_r0_preds.npz", **{k: np.asarray(v) for k, v in out.items()})
    print("done", flush=True)

if __name__ == "__main__":
    main()
