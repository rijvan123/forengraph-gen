# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/analyze_s6.py - S6 comparative analysis on the S5 data and protocol (every number 'measured').
E1: reproduced published baselines (official TGN, official MAGIC) scored with the S5 per-example metrics
(s5.analyze_e1.method_rows) next to the S5 rows of ForenGraph-GEN and the R1/R2 tiers; incident-cluster bootstrap
95% CIs; paired cluster bootstrap + Wilcoxon (seed x half-year) for ForenGraph-GEN against each reproduced baseline,
Holm-corrected; slot-level ROC-AUC and TPR at FPR = 1% (edge existence over candidate slots).
E2: official CSDI against the S5 E2 rows (nRMSE, CRPS, detector ROC-AUC and PR-AUC at a 1% base rate), with the
S5 kNN baseline recomputed as a protocol check. Gap detection: official MAGIC (graph-level kNN rule) against the S5
gap/tamper detector, per mask family. Writes out/results/s6_summary.json and s6_e1_rows.pkl.
Usage: python3 -I scripts/run.py s6.analyze_s6"""
import collections, glob, json, os, pickle, time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from s5.common import OUT, SEEDS, ABSENT
from s5.analyze_e1 import method_rows, summarize, recovery_ratio, NAMES
from s5.summarize import compare, f1_of
from s5.e1_scores import scores, ex_of, METHODS_R1
from forengraph_gen.stats import holm

E1_METHODS = ["main", "r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae", "r1_cn", "r1_aa", "r1_lastseen", "pub_tgn", "pub_magic"]
PUB = ["pub_tgn", "pub_magic"]
NAMES = dict(NAMES, pub_tgn="TGN (official code)", pub_magic="MAGIC (official code)", pub_csdi="CSDI (official code)")

def wrap_magic():
    """turn the MAGIC env's per-file slot scores into S5 one-shot records (type and time from the shared heuristic)."""
    from s5 import e1_scores as ES
    from forengraph_gen.schema import N_EDGE_STATES
    for p in sorted(glob.glob(f"{OUT}/s6_scores/pub_magic_s*_*.npz")):
        seed, which = os.path.basename(p)[len("pub_magic_s"):-4].split("_", 1)
        outp = f"{OUT}/samples/pub_magic_s{seed}_{which}_p0of1.pt"
        if os.path.exists(outp): continue
        z = np.load(p, allow_pickle=True); res = []
        for i, f in enumerate(z["files"]):
            pr = torch.as_tensor(z[f"p{i}"]).float(); C = len(pr); h = ES.heuristic(str(f), "cn")
            probs = torch.full((C, N_EDGE_STATES), 1e-4); probs[torch.arange(C), torch.as_tensor(h["ptype"])] = pr; probs[:, ABSENT] = 1 - pr
            ex = ex_of(str(f))
            res.append({"probs": probs.half(), "time": torch.as_tensor(h["t"]).half(), "node_probs": None, "det": None, "tech": None, "file": str(f), "S": 1,
                        "sec": float(z["sec"][i]), "n_nodes": int(len(ex["ntype"])), "n_slots": int(C)})
        torch.save(res, outp)

def slot_roc(m):
    """slot-level edge-existence ROC-AUC and TPR at FPR = 1% per seed, plus an incident-cluster bootstrap CI of the
    seed mean (200 resamples)."""
    per_seed = {}
    for seed in (SEEDS if m not in METHODS_R1 else SEEDS[:1]):
        sc = scores(m, seed, "test")
        if not sc: continue
        inc = collections.defaultdict(lambda: ([], []))
        for f, s in sc.items():
            ex = ex_of(f); y = (ex["y_slot"].numpy() != ABSENT); a = inc[ex["incident"]]; a[0].append(s["p_hat"]); a[1].append(y)
        per_seed[seed] = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in inc.items()}
    if not per_seed: return None
    def metr(keys_by_seed):
        aucs, tprs = [], []
        for seed, D in per_seed.items():
            p = np.concatenate([D[k][0] for k in keys_by_seed]); y = np.concatenate([D[k][1] for k in keys_by_seed])
            if y.all() or not y.any(): continue
            aucs.append(roc_auc_score(y, p)); fpr, tpr, _ = roc_curve(y, p); tprs.append(float(np.interp(0.01, fpr, tpr)))
        return float(np.mean(aucs)), float(np.mean(tprs))
    keys = sorted(next(iter(per_seed.values())))
    est = metr(keys); rng = np.random.default_rng(0); bs = []
    for _ in range(200): bs.append(metr([keys[i] for i in rng.integers(0, len(keys), len(keys))]))
    bs = np.array(bs)
    return {"auc": est[0], "auc_ci": np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), "tpr_fpr1": est[1], "tpr_fpr1_ci": np.percentile(bs[:, 1], [2.5, 97.5]).tolist(),
            "n_seeds": len(per_seed), "n_incidents": len(keys), "pos_rate": float(np.mean(np.concatenate([d[1] for d in next(iter(per_seed.values())).values()])))}

def e1(S):
    S5rows = pickle.load(open(f"{OUT}/results/e1_rows.pkl", "rb"))
    rows = {m: S5rows[m] for m in E1_METHODS if m in S5rows}
    for m in PUB:
        r, meta = method_rows(m); rows[m] = r; S.setdefault("meta", {})[m] = meta; print(m, len(r), flush=True)
    pickle.dump({m: rows[m] for m in PUB}, open(f"{OUT}/results/s6_e1_rows.pkl", "wb"))
    S["e1"] = {}
    for m in E1_METHODS:
        if not rows.get(m): continue
        S["e1"][m] = {"name": NAMES[m], "all": summarize(rows[m], lambda r: "all")["all"], "by_group": summarize(rows[m], lambda r: r["group"]),
                      "slot_roc": slot_roc(m), "n_seeds": len({r["seed"] for r in rows[m]})}
        print(m, round(S["e1"][m]["all"]["mean"]["edge_f1"], 4), S["e1"][m]["slot_roc"], flush=True)
    tests = {}
    for b in PUB:
        if not rows.get(b): continue
        tests[f"main_vs_{b}_edge_f1"] = compare(rows["main"], rows[b], f1_of, "edge_f1")
        tests[f"main_vs_{b}_R"] = compare(rows["main"], rows[b], recovery_ratio, "R")
    if rows.get("pub_tgn") and rows.get("r2_tgn"):
        tests["pub_tgn_vs_r2_tgn_edge_f1"] = compare(rows["pub_tgn"], rows["r2_tgn"], f1_of, "edge_f1")
    adj = holm([t["p_boot"] for t in tests.values()])
    for t, a in zip(tests.values(), adj): t["p_holm"] = float(a)
    S["e1_tests"] = tests

def e2(S):
    from s5.e23_run import e2_data, e2_sets, e2_masks
    from s5.analyze_e23 import _auc, pr_auc_at, crps
    from forengraph_gen.schema import SEED
    from sklearn.neighbors import NearestNeighbors
    import lightgbm as lgb
    parts = sorted(glob.glob(f"{OUT}/e23/pub_csdi_s*_p*of*.npz"))
    if not parts: return
    D = e2_data(); grp = D["grp"]; tr = np.where(D["split"] == "train")[0]; te, _ = e2_sets(D)
    ii = np.repeat(te, 5); ff = np.tile(np.arange(5), len(te)); M, Xin, T = e2_masks(D, ii, ff, "eval"); Mf = M[:, grp]
    S_ = np.zeros((10, len(ii), 55), np.float32); seen = np.zeros(len(ii), bool)
    for p in parts:
        z = np.load(p); S_[:, z["sel"]] = z["samples"].astype(np.float32); seen[z["sel"]] = True
    assert seen.all(), "CSDI parts incomplete"
    Xt = D["Xs"][ii]; y = D["mal"][ii]; med = np.median(S_, 0)
    det = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED, verbose=-1, n_jobs=1).fit(D["Xs"][tr], D["mal"][tr])
    rng = np.random.default_rng(SEED); fit_knn = rng.choice(tr, min(20000, len(tr)), replace=False)
    Bk = Xt.copy()
    for pat in np.unique(M, axis=0):          # S5 kNN baseline, recomputed as a protocol check
        rows = (M == pat).all(1); obs = ~pat[grp]
        if not obs.any(): Bk[rows] = 0; continue
        nn_ = NearestNeighbors(n_neighbors=5).fit(D["Xs"][fit_knn][:, obs]); _, ix = nn_.kneighbors(Xt[rows][:, obs])
        Bk[rows] = np.where(Mf[rows], D["Xs"][fit_knn][ix].mean(1), Xt[rows])
    out = {}
    for name, Xb, Sb in (("CSDI (official code)", np.where(Mf, med, Xt), S_), ("kNN (k = 5) recomputed", Bk, None)):
        e_ = np.nanmean(np.where(Mf, (Xb - Xt) ** 2, np.nan), 1); c_ = np.nanmean(np.where(Mf, crps(Sb, Xt) if Sb is not None else np.abs(Xb - Xt), np.nan), 1)
        ok = ~np.isnan(e_); sb = det.predict_proba(Xb)[:, 1]
        r_ = np.random.default_rng(0); idx = np.where(ok)[0]; bsn = [np.sqrt(e_[r_.choice(idx, len(idx))].mean()) for _ in range(1000)]
        out[name] = {"nrmse": float(np.sqrt(e_[ok].mean())), "nrmse_ci": np.percentile(bsn, [2.5, 97.5]).tolist(), "crps": float(c_[ok].mean()),
                     "auc": _auc(y, sb), "prauc1": pr_auc_at(y, sb),
                     "per_family_nrmse": {k: float(np.sqrt(np.nanmean(np.where(Mf, (Xb - Xt) ** 2, np.nan)[ff == k]))) for k in range(5)}}
        print(name, {k: v for k, v in out[name].items() if k != "per_family_nrmse"}, flush=True)
    S5 = json.load(open(f"{OUT}/results/e23.json"))["E2"]
    out["S5"] = {"recon": {k: v for k, v in S5["recon"].items() if k not in ("per_family", "vs_best")}, "detect": S5["detect"],
                 "ForenGraph-GEN_detect": {k: float(np.mean([s[k] for s in S5["seeds"].values()])) for k in ("auc_full", "auc_deg", "auc_rec", "prauc1_full", "prauc1_deg", "prauc1_rec")}}
    out["csdi_train_log"] = torch.load(sorted(glob.glob(f"{OUT}/models/pub_csdi_s*.pt"))[0], weights_only=False)["log"]
    S["e2"] = out

def gap(S):
    fs = sorted(glob.glob(f"{OUT}/s6_scores/pub_magic_gap_s*.json"))
    if not fs: return
    R = [json.load(open(f)) for f in fs]; G5 = json.load(open(f"{OUT}/results/gap_tamper.json"))["E1"]
    S["gap"] = {fam: {"magic_auc_mean": float(np.mean([r["per_family"][fam]["auc"] for r in R])), "magic_auc_sd": float(np.std([r["per_family"][fam]["auc"] for r in R])),
                      "n_seeds": len(R), "n_pos": R[0]["per_family"][fam]["n_pos"], "s5_auc_mean": G5.get(fam, {}).get("auc_mean"), "s5_auc_sd": G5.get(fam, {}).get("auc_sd")}
                for fam in R[0]["per_family"]}

def main():
    t0 = time.time(); S = {"label": "measured", "generated_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    wrap_magic()
    for part in (e1, e2, gap):
        part(S); print(part.__name__, "done", round(time.time() - t0), flush=True)
    json.dump(S, open(f"{OUT}/results/s6_summary.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
