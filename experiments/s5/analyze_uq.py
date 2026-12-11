# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/analyze_uq.py - E1 uncertainty results for ForenGraph-GEN (main model, five seeds): conformal coverage of LAC
sets for slot states (edge sets, equation (18)), of CQR intervals for edge times and of placeholder node-type sets,
calibrated on 2024 (temporal shift), on a random half of the test period (within period, exchangeable) and with
time-decay weights (equation (19), beta = 0.99 per day); coverage by mask group (MCAR, MAR, MNAR, anti-forensic,
benign loss); risk-coverage curve; false-insertion rate against the BH level phi and the number of samples K (P5);
S sweep and sampling cost. Writes out/results/e1_uq.json."""
import collections, json, os, sys, time
from datetime import datetime, timezone
import numpy as np
from forengraph_gen import conformal as C
from s5.common import OUT, SEEDS, ABSENT, group_of
from s5.e1_scores import scores, ex_of
from s5.e1_metrics import example_metrics, pooled, tune_threshold, null_scores
from s5 import e1_downstream as D, stats5 as ST

ALPHA = 0.10

def ts(d): return datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() if d else np.nan

def slot_table(sc_map):
    """rows of slot-level quantities for every example: state score, true-state flag, CQR inputs, node sets."""
    S = collections.defaultdict(list)
    for f, sc in sc_map.items():
        ex = ex_of(f); y = ex["y_slot"].numpy(); pr = sc["probs"]
        S["s_state"].append(1 - pr[np.arange(len(y)), y]); S["edge"].append(y != ABSENT)
        S["inc"].append(np.full(len(y), ex["incident"], dtype=object)); S["grp"].append(np.full(len(y), group_of(ex["family"]), dtype=object))
        S["first"].append(np.full(len(y), ts(D.plan()["incidents"][ex["incident"]].get("first", "")), float))
        yt = ex["y_time"].numpy(); S["cqr_e"].append(np.maximum(sc["q05"] - yt, yt - sc["q95"]))
        S["setsize_state"].append(None)
        S["probs"].append(pr)
    out = {k: (np.concatenate(v) if k not in ("setsize_state", "probs") else v) for k, v in S.items()}
    return out

def node_table(sc_map):
    s, inc, grp = [], [], []
    for f, sc in sc_map.items():
        ex = ex_of(f); yn = ex["y_node"].numpy()
        if sc.get("node_samples") is None or not sc["node_samples"].shape[1]: continue
        ns = sc["node_samples"]; K = ns.shape[0]; cnt = np.stack([(ns == j).sum(0) for j in range(8)], 1); pr = (cnt + 0.05) / (K + 0.4)
        s.append(1 - pr[np.arange(len(yn)), yn]); inc += [ex["incident"]] * len(yn); grp += [group_of(ex["family"])] * len(yn)
    return (np.concatenate(s) if s else np.zeros(0)), np.array(inc, dtype=object), np.array(grp, dtype=object)

def wquantile(s, w, q):
    o = np.argsort(s); cw = np.cumsum(w[o]) / (w.sum() + 1.0); i = min(np.searchsorted(cw, q), len(s) - 1); return float(s[o][i])

def coverage_block(cal, te, rng, sub_edge=False):
    """coverage of the state sets (all slots and true-edge slots) and CQR time intervals (true-edge slots)."""
    out = {}
    q = C.lac_threshold(1 - cal["s_state"], ALPHA)                   # LAC on 1 - p(true)
    cover = te["s_state"] <= q
    qe = C.cqr_correction(np.zeros(1), np.zeros(1), np.zeros(1), ALPHA)
    ce = cal["cqr_e"][cal["edge"]]; nce = len(ce)
    qt = float(np.quantile(ce, min(np.ceil((nce + 1) * (1 - ALPHA)) / nce, 1.0), method="higher")) if nce else np.nan
    tcov = te["cqr_e"][te["edge"]] <= qt
    # weighted (time-decay) variant: weights beta^(days before the test period start)
    start = ts("2025-01-01"); age = np.clip((start - cal["first"]) / 86400, 0, None); w = np.power(0.99, np.nan_to_num(age, nan=365))
    qw = wquantile(cal["s_state"], w, 1 - ALPHA); covw = te["s_state"] <= qw
    out = {"q_state": float(q), "q_state_weighted": qw, "q_time": qt, "n_eff_weighted": float(w.sum() ** 2 / (w ** 2).sum()),
           "state_all": _cov(cover, te), "state_edge": _cov(cover & te["edge"], te, te["edge"]), "time_edge": _cov(tcov, None, None, n=len(tcov)),
           "state_all_weighted": _cov(covw, te), "state_edge_weighted": _cov(covw & te["edge"], te, te["edge"])}
    sizes = []
    for pr in te["probs"]:
        sizes.append(((1 - pr) <= q).sum(1))
    sz = np.concatenate(sizes); out["mean_set_size"] = float(sz.mean()); out["empty_or_absent_only"] = float((sz <= 1).mean())
    return out, q

def _cov(c, te, sel=None, n=None):
    if te is None: k, n = int(c.sum()), int(len(c)); return {"coverage": k / max(n, 1), "n": n, "p_below_0.90": ST.binom_below(k, n, 0.9)}
    if sel is None: sel = np.ones(len(c), bool)
    k, n = int(c[sel].sum()), int(sel.sum()); r = {"coverage": k / max(n, 1), "n": n, "p_below_0.90": ST.binom_below(k, n, 0.9)}
    r["by_group"] = {g: float(c[sel & (te["grp"] == g)].mean()) if (sel & (te["grp"] == g)).any() else np.nan for g in ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")}
    r["n_by_group"] = {g: int((sel & (te["grp"] == g)).sum()) for g in ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")}
    return r

def subset(T, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in T.items()}

def main():
    t0 = time.time(); res = {"seeds": {}}
    for seed in SEEDS:
        cal_sc = scores("main", seed, "cal"); te_sc = scores("main", seed, "test")
        if not te_sc: continue
        rng = np.random.default_rng(seed)
        cal = slot_table(cal_sc); te = slot_table(te_sc); r = {}
        r["shift_cal2024"], q = coverage_block(cal, te, rng)
        # within period: calibrate on a random half of test incidents, evaluate on the other half (20 splits)
        incs = np.unique(te["inc"]); wp = []
        for rep in range(20):
            half = set(rng.choice(incs, len(incs) // 2, replace=False).tolist()); m = np.array([i in half for i in te["inc"]])
            blk, _ = coverage_block(subset(te, m), subset(te, ~m), rng); wp.append(blk)
        r["within_period"] = {k: {"coverage_mean": float(np.mean([b[k]["coverage"] for b in wp])), "coverage_min": float(np.min([b[k]["coverage"] for b in wp])),
                                  "n_mean": float(np.mean([b[k]["n"] for b in wp])), "p_below_0.90_median": float(np.median([b[k]["p_below_0.90"] for b in wp])),
                                  "by_group_mean": {g: float(np.nanmean([b[k]["by_group"][g] for b in wp])) for g in ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")} if "by_group" in wp[0][k] else None}
                             for k in ("state_all", "state_edge", "time_edge")}
        # node types
        cs, _, _ = node_table(cal_sc); tsn, _, tg = node_table(te_sc)
        if len(cs) and len(tsn):
            qn = float(np.quantile(cs, min(np.ceil((len(cs) + 1) * 0.9) / len(cs), 1.0), method="higher")); cv = tsn <= qn
            r["node_type_sets"] = {"coverage": float(cv.mean()), "n": int(len(cv)), "p_below_0.90": ST.binom_below(cv.sum(), len(cv), 0.9),
                                   "by_group": {g: float(cv[tg == g].mean()) if (tg == g).any() else np.nan for g in ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")}}
        # risk-coverage (slot state argmax error against coverage, confidence = max state probability)
        conf = np.concatenate([sc["probs"].max(1) for sc in te_sc.values()])
        err = np.concatenate([sc["probs"].argmax(1) != ex_of(f)["y_slot"].numpy() for f, sc in te_sc.items()])
        edge = te["edge"]; curve = []
        for c in np.linspace(0, 1, 21):
            thr = np.quantile(conf, c); keep = conf >= thr
            curve.append({"abstention": float(1 - keep.mean()), "risk_all": float(err[keep].mean()) if keep.any() else np.nan,
                          "risk_edge_slots": float(err[keep & edge].mean()) if (keep & edge).any() else np.nan})
        r["risk_coverage"] = curve
        # FIR against BH level phi and K (P5; Fig. 9d)
        fir = {}
        for K in (1, 2, 5, 10):
            calK = scores("main", seed, "cal", K=K); teK = scores("main", seed, "test", K=K); null = null_scores(calK); tau = tune_threshold(calK)
            for phi in (0.01, 0.02, 0.05, 0.1, 0.2):
                inc = collections.defaultdict(lambda: [0, 0]); abst = 0; nsl = 0; tp_all = 0; reach = 0
                for f, sc in teK.items():
                    ex = ex_of(f); y = ex["y_slot"].numpy() != ABSENT; pv = C.conformal_pvalues(sc["p_hat"], null); inf = ex["informed"]
                    acc = np.zeros(len(y), bool)
                    if inf.any(): acc[inf] = C.bh_accept(pv[inf], phi)
                    inc[ex["incident"]][0] += int((acc & y).sum()); inc[ex["incident"]][1] += int((acc & ~y).sum()); abst += int((~acc).sum()); nsl += len(y)
                    tp_all += int((acc & y).sum()); reach += int(y.sum())
                firs = [b / (a + b) for a, b in inc.values() if a + b > 0]
                fir[f"K{K}_phi{phi}"] = {"fir_mean_incidents_with_acceptance": float(np.mean(firs)) if firs else 0.0,
                                         "fir_mean_all_incidents": float(np.mean([b / max(a + b, 1) for a, b in inc.values()])),
                                         "incidents": len(inc), "incidents_with_acceptance": len(firs), "accepted": int(sum(a + b for a, b in inc.values())),
                                         "pooled_fir": float(sum(b for a, b in inc.values()) / max(sum(a + b for a, b in inc.values()), 1)),
                                         "abstention_share": abst / max(nsl, 1), "recall_accepted": tp_all / max(reach, 1),
                                         "per_incident": [b / max(a + b, 1) for a, b in inc.values()]}
        r["fir"] = fir
        res["seeds"][str(seed)] = r; print("seed", seed, round(time.time() - t0), flush=True)
    # P5: mean per-incident FIR at phi = 0.05, K = 10, pooled over seeds with an incident bootstrap upper bound
    per = [x for s in res["seeds"].values() for x in s["fir"]["K10_phi0.05"]["per_incident"]]
    if per:
        rng = np.random.default_rng(0); bs = [np.mean(rng.choice(per, len(per))) for _ in range(4000)]
        res["P5"] = {"mean_fir": float(np.mean(per)), "upper95": float(np.percentile(bs, 97.5)), "lower95": float(np.percentile(bs, 2.5)), "n_incident_seed": len(per),
                     "pass": bool(np.percentile(bs, 97.5) <= 0.05)}
    json.dump(res, open(f"{OUT}/results/e1_uq.json", "w"), default=float); print("done", round(time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
