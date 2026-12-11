# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/analyze_e23.py - E2 (memory-forensic records) and E3 (PE structure graphs) results; every number 'measured'.
E2: reconstruction of masked/tampered plugin groups (nRMSE in training-standard-deviation units, equation (16), and
    CRPS from the K = 10 samples) for ForenGraph-GEN (AttrGEN) against train-mean, kNN (k = 5), MICE and a CSDI-style
    tabular diffusion imputer; downstream malicious-record detection (LightGBM trained on complete training records)
    on complete, degraded (flagged groups withheld) and reconstructed records: ROC-AUC with DeLong tests and PR-AUC at
    a 1% base rate (precision re-weighted to pi = 0.01); recovery ratio R (equation (22)).
E3: reconstruction of masked/tampered PE nodes against train-mean and kNN (k = 5 nearest training files);
    closed-set family attribution (kNN on file vectors) on complete, degraded and reconstructed files and R;
    the model's own family head with LAC conformal sets (alpha = 0.1, calibrated on 2018 files) and open-set
    abstention (empty set = 'not attributable') on the 2019-21 test files, 943 of them from unseen families.
Writes out/results/e23.json. Usage: python3 -I scripts/run.py s5.analyze_e23"""
import json, os, time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from forengraph_gen import baselines as B
from forengraph_gen.masks import E2_FAMILIES, E3_FAMILIES
from s5.common import OUT, SEEDS, SEED
from s5.e23_run import e2_data, e2_masks, e3_data, E3_NODE_TYPES
from s5 import stats5 as ST

PI = 0.01

def _auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")

def rratio(full, deg, rec):
    """recovery ratio R (equation (22)); undefined when degradation costs nothing (full - deg <= 0.005)."""
    return float((rec - deg) / (full - deg)) if full - deg > 0.005 else float("nan")

def pr_auc_at(y, s, pi=PI):
    """area under the precision-recall curve with precision re-weighted to base rate pi."""
    o = np.argsort(-s); y = y[o]; P, N = max(y.sum(), 1), max((1 - y).sum(), 1)
    tpr = np.cumsum(y) / P; fpr = np.cumsum(1 - y) / N
    prec = pi * tpr / np.maximum(pi * tpr + (1 - pi) * fpr, 1e-12)
    return float(np.sum(np.diff(np.r_[0, tpr]) * prec))

def delong(y, a, b):
    """DeLong test for two correlated ROC-AUCs on the same records: (auc_a, auc_b, z, p)."""
    from scipy.stats import norm
    pos, neg = y == 1, y == 0
    def comps(s):
        X, Y = s[pos], s[neg]
        v10 = np.array([(x > Y).mean() + 0.5 * (x == Y).mean() for x in X]); v01 = np.array([(X > yv).mean() + 0.5 * (X == yv).mean() for yv in Y])
        return v10.mean(), v10, v01
    A, a10, a01 = comps(a); Bv, b10, b01 = comps(b)
    s10 = np.cov(np.c_[a10, b10].T); s01 = np.cov(np.c_[a01, b01].T)
    S = s10 / pos.sum() + s01 / neg.sum(); var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (A - Bv) / np.sqrt(max(var, 1e-12)); return float(A), float(Bv), float(z), float(2 * (1 - norm.cdf(abs(z))))

def crps(samples, y):
    a = np.abs(samples - y[None]).mean(0); b = np.abs(samples[:, None] - samples[None]).mean((0, 1)); return a - 0.5 * b

# ------------------------------------------------------------------ E2
def e2(res):
    D = e2_data(); grp = D["grp"]; tr = np.where(D["split"] == "train")[0]; t0 = time.time()
    rng = np.random.default_rng(SEED); fit_knn = rng.choice(tr, min(20000, len(tr)), replace=False); fit_mice = rng.choice(tr, 5000, replace=False)
    out = {"recon": {}, "detect": {}, "seeds": {}}
    # downstream detector, trained once on complete training records
    import lightgbm as lgb
    det = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED, verbose=-1, n_jobs=1).fit(D["Xs"][tr], D["mal"][tr])
    base_done = False; per_rec = {}
    for seed in SEEDS:
        p = f"{OUT}/e23/e2_s{seed}.pt"
        if not os.path.exists(p): continue
        r = torch.load(p, weights_only=False)["test"]; ii, ff, M = r["idx"], r["fam"], r["masked_groups"]
        Mf = M[:, grp]                                             # masked features
        Xt = D["Xs"][ii]; S = r["samples"].astype(np.float32); med = np.median(S, 0)
        err = np.where(Mf, (med - Xt) ** 2, np.nan); cr = np.where(Mf, crps(S, Xt), np.nan)
        per_rec.setdefault("ForenGraph-GEN", []).append((np.nanmean(err, 1), np.nanmean(cr, 1)))
        Xd = np.where(Mf, np.nan, Xt); Xr = np.where(Mf, med, Xt)
        sd_ = det.predict_proba(np.nan_to_num(Xd, nan=np.nan))[:, 1]; sr = det.predict_proba(Xr)[:, 1]; sf = det.predict_proba(Xt)[:, 1]
        y = D["mal"][ii]
        out["seeds"][str(seed)] = {"auc_full": _auc(y, sf), "auc_deg": _auc(y, sd_), "auc_rec": _auc(y, sr),
                                   "prauc1_full": pr_auc_at(y, sf), "prauc1_deg": pr_auc_at(y, sd_), "prauc1_rec": pr_auc_at(y, sr),
                                   "n": int(len(y)), "n_pos": int(y.sum())}
        s_ = out["seeds"][str(seed)]
        s_["R_auc"] = rratio(s_["auc_full"], s_["auc_deg"], s_["auc_rec"])
        s_["R_prauc1"] = rratio(s_["prauc1_full"], s_["prauc1_deg"], s_["prauc1_rec"])
        s_["delong_rec_vs_deg"] = delong(y, sr, sd_)
        s_["per_family"] = {}
        for k, fam in enumerate(E2_FAMILIES):
            m = ff == k
            s_["per_family"][fam] = {"nrmse": float(np.sqrt(np.nanmean(err[m]))), "crps": float(np.nanmean(cr[m])),
                                     "auc_deg": _auc(y[m], sd_[m]), "auc_rec": _auc(y[m], sr[m]), "auc_full": _auc(y[m], sf[m])}
        if not base_done:   # deterministic baselines (the same masks for every seed)
            base_done = True; key = (ii, ff, M)
            mu = np.zeros(55, np.float32)
            Bm = np.where(Mf, mu[None], Xt)
            nn = NearestNeighbors(n_neighbors=5).fit(D["Xs"][fit_knn]); Bk = Xt.copy()
            for pat in np.unique(M, axis=0):
                rows = (M == pat).all(1); obs = ~pat[grp]
                if not obs.any(): Bk[rows] = 0; continue
                nn_ = NearestNeighbors(n_neighbors=5).fit(D["Xs"][fit_knn][:, obs]); _, ix = nn_.kneighbors(Xt[rows][:, obs])
                Bk[rows] = np.where(Mf[rows], D["Xs"][fit_knn][ix].mean(1), Xt[rows])
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
            lo_ = D["Xs"][tr].min(0); hi_ = np.maximum(D["Xs"][tr].max(0), lo_ + 1e-3)   # bounded to the training range (unbounded MICE diverged)
            imp = IterativeImputer(max_iter=5, random_state=SEED, keep_empty_features=True, min_value=lo_, max_value=hi_).fit(D["Xs"][fit_mice])
            Bi = imp.transform(Xd).astype(np.float32)
            td = B.TabDiffusion(55).fit(D["Xs"][fit_mice], epochs=300, seed=SEED)
            Sc = np.concatenate([td.impute(Xd[b], S=20, K=10, seed=SEED) for b in np.array_split(np.arange(len(Xd)), 10)], 1).astype(np.float32)
            Bc = np.median(Sc, 0)
            for name, Xb, Sb in (("train mean", Bm, None), ("kNN (k = 5)", Bk, None), ("MICE", Bi, None), ("CSDI-style diffusion", Bc, Sc)):
                e_ = np.where(Mf, (Xb - Xt) ** 2, np.nan)
                c_ = np.where(Mf, crps(Sb, Xt) if Sb is not None else np.abs(Xb - Xt), np.nan)
                per_rec[name] = [(np.nanmean(e_, 1), np.nanmean(c_, 1))]
                sb = det.predict_proba(Xb)[:, 1]
                out["detect"][name] = {"auc": _auc(y, sb), "prauc1": pr_auc_at(y, sb)}
                out["recon"].setdefault("per_family", {})[name] = {fam: float(np.sqrt(np.nanmean(e_[ff == k]))) for k, fam in enumerate(E2_FAMILIES)}
            print("E2 baselines", round(time.time() - t0), flush=True)
    # pooled reconstruction table with record-level bootstrap CIs (seed-averaged for the model)
    for name, lst in per_rec.items():
        e_ = np.mean([a for a, _ in lst], 0); c_ = np.mean([b for _, b in lst], 0); ok = ~np.isnan(e_)
        rows = [{"e": e_[i], "c": c_[i]} for i in np.where(ok)[0]]
        out["recon"][name] = {"nrmse": float(np.sqrt(e_[ok].mean())), "crps": float(c_[ok].mean()),
                              "nrmse_ci": ST.boot_ci(e_[ok], lambda v: np.sqrt(v.mean())), "crps_ci": ST.boot_ci(c_[ok], np.mean),
                              "seed_nrmse": [float(np.sqrt(np.nanmean(a))) for a, _ in lst]}
    if "ForenGraph-GEN" in per_rec:
        g = np.mean([a for a, _ in per_rec["ForenGraph-GEN"]], 0)
        best = min((n for n in per_rec if n != "ForenGraph-GEN"), key=lambda n: out["recon"][n]["nrmse"])
        b = per_rec[best][0][0]; ok = ~np.isnan(g) & ~np.isnan(b)
        out["recon"]["vs_best"] = {"best_baseline": best, "paired_boot_diff_mse": ST.paired_diff_ci(g[ok], b[ok]),
                                   "wilcoxon_seeds": ST.wilcoxon(np.array(out["recon"]["ForenGraph-GEN"]["seed_nrmse"]) - out["recon"][best]["nrmse"]),
                                   "cliffs_delta_sq_err": ST.cliffs_delta(g[ok][::4], b[ok][::4])}
    res["E2"] = out

# ------------------------------------------------------------------ E3
def e3(res):
    D = e3_data(); T = list(E3_NODE_TYPES); t0 = time.time()
    dims = {t: D["Fs"][t].shape[1] for t in T}; off = np.cumsum([0] + [dims[t] for t in T])
    def file_vec(g, drop=None, repl=None):
        v = np.zeros(off[-1], np.float32)
        nodes = D["nodes_of"][g]
        for k, t in enumerate(T):
            sel = [n for n in nodes if D["ntype"][n] == k and (drop is None or n not in drop)]
            if not sel: continue
            F = np.stack([repl[n] if repl is not None and n in repl else D["Fs"][t][D["nrow"][n]] for n in sel])
            v[off[k]:off[k + 1]] = F.mean(0)
        return v
    split = D["split"]; tr = np.where(split == "train")[0]; te = np.where(split == "test")[0]
    Vtr = np.stack([file_vec(g) for g in tr]); lab_tr = D["fam_label"][tr]
    knn = NearestNeighbors(n_neighbors=5).fit(Vtr)
    def knn_pred(V):
        _, ix = knn.kneighbors(V); out = []
        for row in ix:
            vals, cnt = np.unique(lab_tr[row], return_counts=True); out.append(vals[np.argmax(cnt)])
        return np.array(out)
    # per-type kNN baseline for node reconstruction: mean of the same-type nodes of the 5 nearest training files
    tr_nodes = {k: {} for k in range(len(T))}
    for g in tr:
        for n in D["nodes_of"][g]: tr_nodes[int(D["ntype"][n])].setdefault(g, []).append(n)
    out = {"recon": {}, "attr": {}, "seeds": {}}; rec_err = {}
    for seed in SEEDS:
        p = f"{OUT}/e23/e3_s{seed}.pt"
        if not os.path.exists(p): continue
        R = torch.load(p, weights_only=False); fam_map = R["fam_map"]; inv = {i: f for f, i in fam_map.items()}
        recs = R["test"]; cal = R["cal"]
        e_m, e_b, e_k, c_m, fam_of = [], [], [], [], []
        Vf, Vd, Vr, yv, isopen, fam_e = [], [], [], [], [], []
        for rec in recs:
            g = rec["g"]; nodes = rec["nodes"]; masked = set(nodes[rec["masked"]].tolist()); repl = {}
            Vdg = file_vec(g, drop=masked); _, ixn = knn.kneighbors(Vdg[None]); nb = tr[ixn[0]]
            for k, (ids, S) in rec["samples"].items():
                t = T[k]; S = S.astype(np.float32); truth = D["Fs"][t][D["nrow"][ids]]; med = np.median(S, 0)
                for j, n in enumerate(ids): repl[int(n)] = med[j]
                pool = [D["Fs"][t][D["nrow"][m]] for gg in nb for m in tr_nodes[k].get(gg, [])]
                kb = np.mean(pool, 0) if pool else np.zeros(dims[t])
                e_m.append(((med - truth) ** 2).mean(1)); e_b.append((truth ** 2).mean(1)); e_k.append(((kb[None] - truth) ** 2).mean(1))
                c_m.append(crps(S, truth).mean(1)); fam_of.append(np.full(len(ids), rec["fam"]))
            if not D["open"][g]:
                Vf.append(file_vec(g)); Vd.append(Vdg); Vr.append(file_vec(g, repl=repl)); yv.append(D["fam_label"][g]); fam_e.append(rec["fam"])
        e_m, e_b, e_k, c_m, fam_of = map(np.concatenate, (e_m, e_b, e_k, c_m, fam_of))
        rec_err.setdefault("ForenGraph-GEN", []).append(e_m); rec_err["train mean"] = [e_b]; rec_err["kNN (k = 5 files)"] = [e_k]
        yv = np.array(yv); fam_e = np.array(fam_e)
        acc = {n: (knn_pred(np.stack(V)) == yv) for n, V in (("full", Vf), ("deg", Vd), ("rec", Vr))}
        s_ = {"nrmse": float(np.sqrt(e_m.mean())), "crps": float(c_m.mean()),
              "acc_full": float(acc["full"].mean()), "acc_deg": float(acc["deg"].mean()), "acc_rec": float(acc["rec"].mean()),
              "n_closed": int(len(yv)), "mcnemar_rec_vs_deg": ST.mcnemar(acc["rec"], acc["deg"]),
              "per_family": {f: {"nrmse": float(np.sqrt(e_m[fam_of == k].mean())), "acc_deg": float(acc["deg"][fam_e == k].mean()) if (fam_e == k).any() else None,
                                 "acc_rec": float(acc["rec"][fam_e == k].mean()) if (fam_e == k).any() else None} for k, f in enumerate(E3_FAMILIES)}}
        s_["R_acc"] = rratio(s_["acc_full"], s_["acc_deg"], s_["acc_rec"])
        # model head: LAC sets (alpha = 0.1) calibrated on calibration files of seen families; open-set abstention
        cs = [1 - float(r_["probs"].float()[fam_map[D["fam_label"][r_["g"]]]]) for r_ in cal if D["fam_label"][r_["g"]] in fam_map]
        n = len(cs); q = float(np.quantile(cs, min(1, np.ceil((n + 1) * 0.9) / n), method="higher")) if n else 1.0
        cov, size, abst_known, abst_open, top1, mp_known, mp_open = [], [], [], [], [], [], []
        for r_ in recs:
            pr = r_["probs"].float().numpy(); st = pr >= 1 - q; lab = D["fam_label"][r_["g"]]
            if D["open"][r_["g"]] or lab not in fam_map: abst_open.append(not st.any()); mp_open.append(pr.max())
            else:
                cov.append(bool(st[fam_map[lab]])); size.append(int(st.sum())); abst_known.append(not st.any()); top1.append(int(pr.argmax()) == fam_map[lab]); mp_known.append(pr.max())
        s_["conformal"] = {"q": q, "n_cal": n, "coverage_known": float(np.mean(cov)) if cov else None, "coverage_ci": ST.binom_ci(np.sum(cov), len(cov)) if cov else None,
                           "mean_set_size_known": float(np.mean(size)) if size else None,
                           "abstain_known": float(np.mean(abst_known)) if abst_known else None, "abstain_open": float(np.mean(abst_open)) if abst_open else None,
                           "head_top1_known": float(np.mean(top1)) if top1 else None,
                           "open_auroc_maxprob": float(roc_auc_score(np.r_[np.ones(len(mp_known)), np.zeros(len(mp_open))], np.r_[mp_known, mp_open])) if mp_known and mp_open else None,
                           "n_known_records": len(cov), "n_open_records": len(abst_open)}
        out["seeds"][str(seed)] = s_; print("E3", seed, round(time.time() - t0), flush=True)
    for name, lst in rec_err.items():
        e_ = np.mean(lst, 0) if name == "ForenGraph-GEN" else lst[0]
        out["recon"][name] = {"nrmse": float(np.sqrt(e_.mean())), "nrmse_ci": ST.boot_ci(e_, lambda v: np.sqrt(v.mean())),
                              "seed_nrmse": [float(np.sqrt(a.mean())) for a in lst]}
    res["E3"] = out

def main():
    torch.set_num_threads(1); res = {}
    e2(res); e3(res)
    json.dump(res, open(f"{OUT}/results/e23.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); print("saved", flush=True)

if __name__ == "__main__":
    main()
