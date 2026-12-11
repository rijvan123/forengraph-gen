# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/analyze_e1.py - E1 results from the saved samples (every number 'measured'): reconstruction metrics per method,
seed and mask group; finding recovery (rule-based ATT&CK v20.1 findings on complete, degraded and reconstructed
subgraphs) and recovery ratio R (equation (22)); conformal coverage, false-insertion rate, risk-coverage and
abstention; stability and dependence; K and S sweeps; ablations; replays; D3; P1-P5 decisions.
Writes out/results/e1_rows.pkl (per-example rows) and e1_summary.json. Usage: python3 -I scripts/run.py s5.analyze_e1"""
import collections, json, os, pickle, sys, time
import numpy as np
from forengraph_gen.schema import N_EDGE_STATES, ET
from forengraph_gen.graphs import dedup
from forengraph_gen.data import tamper_flags
from forengraph_gen import conformal as C
from s5.common import OUT, CACHE, SEEDS, SETTINGS, ABSENT, group_of
from s5.e1_scores import scores, ex_of, examples, METHODS_R1
from s5.e1_metrics import example_metrics, pooled, tune_threshold, null_scores, mmd, PHI
from s5 import e1_downstream as D, rules as RU, stats5 as ST

MAIN = ["main", "r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae"] + METHODS_R1
ABL = ["main_ep2", "abl_two_stage", "abl_lambda1", "abl_no_time", "abl_no_hetero", "abl_no_cond", "abl_no_crosschan"]
NAMES = {"main": "ForenGraph-GEN", "r2_hgt_oneshot": "R2 HGT one-shot", "r2_rgcn": "R2 R-GCN", "r2_tgn": "R2 TGN-style", "r2_graphmae": "R2 GraphMAE-style",
         "r1_cn": "R1 common neighbours", "r1_aa": "R1 Adamic-Adar", "r1_lastseen": "R1 last-seen parent", "main_ep2": "ForenGraph-GEN (2 epochs, K = 5)",
         "abl_two_stage": "Two-stage (lambda = 0)", "abl_lambda1": "lambda = 1.0", "abl_no_time": "No time encoding", "abl_no_hetero": "Single node/edge type",
         "abl_no_cond": "No mask-type conditioning (unconditioned generator)", "abl_no_crosschan": "No cross-channel context"}

# ---------------- rule findings per example ----------------
_NODES = {}
def nodes_lc(iid):
    if iid not in _NODES:
        n, _ = D.graph(iid); n = dict(n); n["token_lc"] = np.char.lower(n["token"].astype(str)); _NODES[iid] = n
    return _NODES[iid]

_FF = {}
def base_findings(f):
    """(findings on the complete subgraph, findings on the observed subgraph) - method independent."""
    if f in _FF: return _FF[f]
    ex = ex_of(f); iid = ex["incident"]; P = D.plan(); nodes, ev = D.graph(iid)
    if ex["sub"] >= len(P["incidents"][iid]["subs"]): _FF[f] = (set(), set()); return _FF[f]
    vs = np.array(P["incidents"][iid]["subs"][ex["sub"]]); ins = np.zeros(len(nodes["type"]), bool); ins[vs] = True
    Ef = dedup(ev, np.ones(len(ev["t"]), bool)); s = ins[Ef["src"]] & ins[Ef["dst"]]
    nl = nodes_lc(iid)
    full = RU.findings(zip(Ef["etype"][s].tolist(), Ef["src"][s].tolist(), Ef["dst"][s].tolist()), nl)
    obs = ex["obs_nodes"]; deg = RU.findings(zip(ex["otype"].tolist(), obs[ex["osrc"].numpy()].tolist(), obs[ex["odst"].numpy()].tolist()), nl)
    _FF[f] = (full, deg); return _FF[f]

def rec_findings(f, acc, sc):
    ex = ex_of(f); full, deg = base_findings(f)
    if not acc.any(): return full, deg, set(deg), set()
    nl = nodes_lc(ex["incident"]); n0 = len(nl["type"]); obs = ex["obs_nodes"]; nO = len(obs); cand = ex["cand"].numpy()
    extra = {}; edges = []
    phtype = None
    if sc.get("node_samples") is not None and sc["node_samples"].shape[1]:
        ns = sc["node_samples"]; cnt = np.stack([(ns == j).sum(0) for j in range(8)], 1); cnt[:, -1] = -1; phtype = cnt.argmax(1)
    for i in np.where(acc)[0]:
        ids = []
        for u in cand[i]:
            u = int(u)
            if u < nO: ids.append(int(obs[u]))
            else:
                g = n0 + u; extra[g] = (int(phtype[u - nO]) if phtype is not None and u - nO < len(phtype) else 0, ""); ids.append(g)
        edges.append((int(sc["ptype"][i]), ids[0], ids[1]))
    inf = RU.findings(edges, nl, extra)
    return full, deg, deg | inf, inf - deg

# ---------------- per-method rows ----------------
def method_rows(m, test_which="test", cal_which="cal", S=20, K=None, seeds=SEEDS, findings=True):
    rows = []; meta = {}
    for seed in (seeds if m not in METHODS_R1 else seeds[:1]):
        cal = scores(m, seed, cal_which, S=20, K=K); te = scores(m, seed, test_which, S=S, K=K)
        if not te: continue
        tau = tune_threshold(cal); null = null_scores(cal); meta[seed] = {"tau": tau, "n_null": int(len(null)), "n_test": len(te)}
        for f, sc in te.items():
            row, acc = example_metrics(f, sc, tau, null)
            row.update({"method": m, "seed": seed, "first": D.plan()["incidents"][row["incident"]].get("first", "")})
            if findings:
                full, deg, rec, dep = rec_findings(f, acc, sc)
                row.update({"F_full": len(full), "F_deg_tp": len(deg & full), "F_deg": len(deg), "F_rec_tp": len(rec & full), "F_rec": len(rec),
                            "F_dep": len(dep), "F_dep_ok": len(dep & full), "F_full_set": sorted(full), "F_deg_set": sorted(deg), "F_rec_set": sorted(rec)})
            if sc.get("tech") is not None and np.ndim(sc["tech"]) == 2:
                thr = sc["tech"] >= 0.5; Kk = thr.shape[0]
                agree = [np.mean([(thr[a] == thr[b]).all() for a in range(Kk) for b in range(a + 1, Kk)])] if Kk > 1 else [1.0]
                row["stability"] = float(agree[0])
            rows.append(row)
        if m in METHODS_R1:      # deterministic: the same rows stand for every seed
            for s2 in seeds[1:]: rows += [dict(r, seed=s2) for r in rows if r["seed"] == seed]
    return rows, meta

def finding_metric(rows, which="rec"):
    full = sum(r["F_full"] for r in rows)
    if which == "deg": tp, pred = sum(r["F_deg_tp"] for r in rows), sum(r["F_deg"] for r in rows)
    elif which == "full": return 1.0
    else: tp, pred = sum(r["F_rec_tp"] for r in rows), sum(r["F_rec"] for r in rows)
    return 2 * tp / max(full + pred, 1)

def recovery_ratio(rows):
    md, mr = finding_metric(rows, "deg"), finding_metric(rows, "rec")
    return (mr - md) / (1 - md) if md < 1 else np.nan

def period(first):
    if not first: return "na"
    y, m = first[:4], int(first[5:7]); return f"{y}H{1 if m <= 6 else 2}"

def summarize(rows, by):
    out = {}
    groups = collections.defaultdict(list)
    for r in rows: groups[by(r)].append(r)
    for g, rr in groups.items():
        per_seed = collections.defaultdict(list)
        for r in rr: per_seed[r["seed"]].append(r)
        ps = {s: pooled(v) for s, v in per_seed.items()}
        keys = list(next(iter(ps.values())).keys())
        mean = {k: float(np.nanmean([p[k] for p in ps.values()])) for k in keys}
        mean["finding_f1_deg"] = finding_metric(rr, "deg") if "F_full" in rr[0] else np.nan
        mean["finding_f1_rec"] = finding_metric(rr, "rec") if "F_full" in rr[0] else np.nan
        mean["R"] = recovery_ratio(rr) if "F_full" in rr[0] else np.nan
        mean["fir_incident_mean"] = float(np.mean([v["acc_fp"] / max(v["acc_tp"] + v["acc_fp"], 1) for v in _inc_pool(rr)]))
        ci = {}
        for k, fn in (("edge_f1", lambda x: pooled(x)["edge_f1"]), ("recall_all", lambda x: pooled(x)["recall_all"]), ("mrr", lambda x: pooled(x)["mrr"]),
                      ("R", recovery_ratio), ("fir_incident_mean", lambda x: float(np.mean([v["acc_fp"] / max(v["acc_tp"] + v["acc_fp"], 1) for v in _inc_pool(x)])))):
            if k == "R" and "F_full" not in rr[0]: continue
            ci[k] = ST.cluster_boot(rr, fn, n=400)[1:]
        out[str(g)] = {"mean": mean, "ci": ci, "seeds": {str(s): {k: ps[s][k] for k in ("edge_f1", "precision", "recall_cand", "mrr")} for s in ps}}
    return out

def _inc_pool(rows):
    d = collections.defaultdict(lambda: {"acc_tp": 0, "acc_fp": 0})
    for r in rows: k = (r["incident"], r["seed"]); d[k]["acc_tp"] += r["acc_tp"]; d[k]["acc_fp"] += r["acc_fp"]
    return list(d.values())

def main():
    t0 = time.time(); os.makedirs(f"{OUT}/results", exist_ok=True); res = {}
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    allrows = {}
    for m in MAIN:
        if only and m not in only: continue
        rows, meta = method_rows(m); allrows[m] = rows; res.setdefault("meta", {})[m] = meta; print(m, len(rows), round(time.time() - t0), flush=True)
    for m in ABL:
        if only and m not in only: continue
        rows, meta = method_rows(m, test_which="test_abl" if m != "abl_no_crosschan" else "test_abl"); allrows[m] = rows; res.setdefault("meta", {})[m] = meta
        print(m, len(rows), round(time.time() - t0), flush=True)
    if not only or "extra" in only:
        for w in ("replay", "d3", "val"):
            rows, meta = method_rows("main", test_which=w); allrows[f"main@{w}"] = rows; print("main", w, len(rows), flush=True)
        for S in (5, 10, 50):
            rows, meta = method_rows("main", test_which="ssweep", S=S, findings=False); allrows[f"main@S{S}"] = rows
        for K in (1, 2, 5):
            rows, meta = method_rows("main", K=K, findings=False); allrows[f"main@K{K}"] = rows
    if only and "extra_rev" in only:      # revision run: replay, D3 and the K sweep (no validation or S sweep)
        for w in ("replay", "d3"):
            rows, meta = method_rows("main", test_which=w); allrows[f"main@{w}"] = rows; print("main", w, len(rows), flush=True)
        for K in (1, 2, 5):
            rows, meta = method_rows("main", K=K, findings=False); allrows[f"main@K{K}"] = rows
    pickle.dump(allrows, open(f"{OUT}/results/e1_rows.pkl", "wb"))
    print("rows saved", round(time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
