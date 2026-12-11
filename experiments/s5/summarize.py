# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/summarize.py - aggregate S5 statistics and P1-P6 verdicts from the per-example rows (e1_rows.pkl) and the
other result files; every number 'measured'. Tests: incident-cluster bootstrap 95% CIs (2,000 resamples), paired
cluster bootstrap for differences, Wilcoxon signed-rank over seeds x half-year periods, Cliff's delta, Spearman,
Holm correction within each family of tests. Writes out/results/summary.json. Usage: python3 -I scripts/run.py s5.summarize"""
import collections, glob, json, os, pickle
import numpy as np
from scipy import stats
from s5.common import OUT, SEEDS, SETTINGS, group_of
from s5.e1_metrics import pooled, mmd
from s5.analyze_e1 import MAIN, ABL, NAMES, finding_metric, recovery_ratio, period, summarize
from s5 import stats5 as ST
from forengraph_gen.stats import holm

def J(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d

def f1_of(rows): return pooled(rows)["edge_f1"]
def path_thr(rows): s = lambda k: sum(r[k] for r in rows); return s("pathT_tp") / max(s("path_n"), 1)
def ex_f1(r): return 2 * r["tp"] / max(2 * r["tp"] + r["fp"] + (r["reach"] - r["tp"]), 1)

def seed_period_diff(ra, rb, fn):
    """differences fn(a) - fn(b) for every (seed, period) cell present in both."""
    ca, cb = collections.defaultdict(list), collections.defaultdict(list)
    for r in ra: ca[(r["seed"], period(r["first"]))].append(r)
    for r in rb: cb[(r["seed"], period(r["first"]))].append(r)
    return [fn(ca[k]) - fn(cb[k]) for k in sorted(set(ca) & set(cb))]

def compare(ra, rb, fn, name):
    keys = {(r["incident"], r["setting"]) for r in rb}
    ra = [r for r in ra if (r["incident"], r["setting"]) in keys]
    kb = {(r["incident"], r["setting"]) for r in ra}; rb = [r for r in rb if (r["incident"], r["setting"]) in kb]
    pb = ST.paired_boot(ra, rb, fn); w = ST.wilcoxon(seed_period_diff(ra, rb, fn))
    ea = collections.defaultdict(list); eb = collections.defaultdict(list)
    for r in ra: ea[(r["incident"], r["setting"])].append(ex_f1(r))
    for r in rb: eb[(r["incident"], r["setting"])].append(ex_f1(r))
    ks = sorted(set(ea) & set(eb))
    cd = ST.cliffs_delta([np.mean(ea[k]) for k in ks], [np.mean(eb[k]) for k in ks]) if name == "edge_f1" else None
    return {"metric": name, **pb, "wilcoxon_seed_period": w, "cliffs_delta_example_f1": cd}

def main():
    rows = pickle.load(open(f"{OUT}/results/e1_rows.pkl", "rb")); S = {"label": "measured"}
    # ---------------- method tables (all, by mask group, by setting)
    S["methods"] = {}
    for m, rr in rows.items():
        if not rr: continue
        has_f = "F_full" in rr[0]
        S["methods"][m] = {"name": NAMES.get(m.split("@")[0], m), "all": summarize(rr, lambda r: "all")["all"],
                           "by_group": summarize(rr, lambda r: r["group"]) if not m.startswith("main@S") and not m.startswith("main@K") else None}
        if m in ("main", "r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae", "r1_cn", "r1_aa", "r1_lastseen"):
            by_set = collections.defaultdict(list)
            for r in rr: by_set[f'{r["family"]}@{r["rate"]}'].append(r)
            S["methods"][m]["by_setting"] = {k: {**pooled(v), "R": recovery_ratio(v) if has_f else None, "finding_f1_deg": finding_metric(v, "deg") if has_f else None,
                                                 "finding_f1_rec": finding_metric(v, "rec") if has_f else None, "n": len(v),
                                                 "finding_recall_deg": sum(r["F_deg_tp"] for r in v) / max(sum(r["F_full"] for r in v), 1) if has_f else None,
                                                 "finding_recall_rec": sum(r["F_rec_tp"] for r in v) / max(sum(r["F_full"] for r in v), 1) if has_f else None} for k, v in by_set.items()}
        # graph-statistic distance (MMD^2 of edge-type histograms, reconstructed-at-threshold vs complete)
        sub = rr[::max(1, len(rr) // 600)]
        S["methods"][m]["mmd_pred_vs_full"] = mmd([r["hist_pred"] for r in sub], [r["hist_full"] for r in sub])
        S["methods"][m]["mmd_obs_vs_full"] = mmd([r["hist_obs"] for r in sub], [r["hist_full"] for r in sub])
        st = [r["stability"] for r in rr if "stability" in r]
        S["methods"][m]["finding_stability_mean"] = float(np.mean(st)) if st else None
    # ---------------- main vs baselines (P2 part 1), Holm within the family
    base = [m for m in ("r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae", "r1_cn", "r1_aa", "r1_lastseen") if rows.get(m)]
    tests = {}
    if rows.get("main"):
        for b in base:
            tests[f"main_vs_{b}_edge_f1"] = compare(rows["main"], rows[b], f1_of, "edge_f1")
            tests[f"main_vs_{b}_R"] = compare(rows["main"], rows[b], recovery_ratio, "R")
        adj = holm([t["p_boot"] for t in tests.values()])
        for t, a in zip(tests.values(), adj): t["p_holm"] = float(a)
        best_f1 = max(base, key=lambda b: S["methods"][b]["all"]["mean"]["edge_f1"]) if base else None
        best_R = max(base, key=lambda b: np.nan_to_num(S["methods"][b]["all"]["mean"]["R"], nan=-9)) if base else None
        af = [r for r in rows["main"] if r["group"] == "anti-forensic"]
        S["P2_part1"] = {"best_baseline_edge_f1": best_f1, "best_baseline_R": best_R}
        if best_f1:
            bf = [r for r in rows[best_f1] if r["group"] == "anti-forensic"]; bR = [r for r in rows[best_R] if r["group"] == "anti-forensic"]
            S["P2_part1"]["antiforensic_edge_f1"] = compare(af, bf, f1_of, "edge_f1"); S["P2_part1"]["antiforensic_R"] = compare(af, bR, recovery_ratio, "R")
            ok = [S["P2_part1"][k]["diff"] > 0 and S["P2_part1"][k]["p_boot"] < 0.05 for k in ("antiforensic_edge_f1", "antiforensic_R")]
            S["P2_part1"]["pass"] = bool(all(ok))
    S["tests_main_vs_baselines"] = tests
    # ---------------- P2 part 2: end-to-end (main, 2 epochs) vs two-stage (lambda = 0), path recall
    if rows.get("main_ep2") and rows.get("abl_two_stage"):
        c = compare(rows["main_ep2"], rows["abl_two_stage"], path_thr, "path_recall_threshold")
        c2 = compare(rows["main_ep2"], rows["abl_two_stage"], lambda x: pooled(x)["path_recall"], "path_recall_accepted")
        S["P2_part2"] = {"path_recall_threshold": c, "path_recall_accepted": c2, "pass": bool(c["diff"] > 0 and c["p_boot"] < 0.05)}
    # ---------------- P3: redundancy dependence and ablations
    if rows.get("main"):
        ex = collections.defaultdict(list)
        for r in rows["main"]: ex[(r["incident"], r["setting"])].append(r)
        rec = [np.mean([x["tp"] / max(x["reach"], 1) for x in v]) for v in ex.values() if v[0]["reach"]]
        ch = [v[0]["obs_channels"] for v in ex.values() if v[0]["reach"]]
        sv = [v[0]["n_obs_edges"] / max(v[0]["n_complete"], 1) for v in ex.values() if v[0]["reach"]]
        fr = [(np.mean([x["F_rec_tp"] for x in v]) - v[0]["F_deg_tp"]) / max(v[0]["F_full"] - v[0]["F_deg_tp"], 1) for v in ex.values() if v[0]["F_full"] > v[0]["F_deg_tp"]]
        frs = [v[0]["n_obs_edges"] / max(v[0]["n_complete"], 1) for v in ex.values() if v[0]["F_full"] > v[0]["F_deg_tp"]]
        sp1 = stats.spearmanr(rec, ch); sp2 = stats.spearmanr(rec, sv); sp3 = stats.spearmanr(fr, frs) if len(fr) > 3 else None
        drops = {}
        if rows.get("main_ep2"):
            ref = S["methods"]["main_ep2"]["all"]["mean"]
            for a in ("abl_no_time", "abl_no_hetero", "abl_no_cond", "abl_no_crosschan", "abl_two_stage", "abl_lambda1"):
                if rows.get(a):
                    am = S["methods"][a]["all"]["mean"]
                    drops[a] = {"edge_f1_drop": ref["edge_f1"] - am["edge_f1"], "mrr_drop": ref["mrr"] - am["mrr"],
                                "test_edge_f1": compare(rows["main_ep2"], rows[a], f1_of, "edge_f1")}
            adj = holm([d["test_edge_f1"]["p_boot"] for d in drops.values()])
            for d, a in zip(drops.values(), adj): d["p_holm"] = float(a)
        top2 = sorted(drops, key=lambda a: -drops[a]["edge_f1_drop"])[:2]
        S["P3"] = {"spearman_recall_vs_obs_channels": [float(sp1.statistic), float(sp1.pvalue), len(rec)],
                   "spearman_recall_vs_surviving_share": [float(sp2.statistic), float(sp2.pvalue), len(rec)],
                   "spearman_finding_recovery_vs_surviving_share": [float(sp3.statistic), float(sp3.pvalue), len(fr)] if sp3 else None,
                   "ablation_drops": drops, "two_largest_drops": top2,
                   "pass": bool(sp2.statistic > 0 and sp2.pvalue < 0.05 and any(a in top2 for a in ("abl_no_time", "abl_no_hetero")))}
    # ---------------- P1: finding loss, MNAR vs MCAR at matched rates (incident level, 5 mask seeds)
    P1 = J(f"{OUT}/results/p1_findings.json", {})
    if P1:
        idx = {s: i for i, s in enumerate(SETTINGS)}; out = {}; ps = []
        fam_curve = collections.defaultdict(dict)
        for fam, rate in SETTINGS:
            s = idx[(fam, rate)]; recs = []
            for iid, o in P1.items():
                full = set(o["full"])
                if not full: continue
                recs.append(np.mean([len(set(o["deg"][f"{s}_{k}"]) & full) / len(full) for k in range(5)]))
            fam_curve[fam][rate] = {"finding_recall": float(np.mean(recs)), "ci": ST.boot_ci(np.array(recs), np.mean), "n": len(recs)}
        for rate in (0.1, 0.3, 0.5, 0.7, 0.9):
            a, b = idx[("MCAR", rate)], idx[("MNAR", rate)]; d = []
            for iid, o in P1.items():
                full = set(o["full"])
                if not full: continue
                ra = np.mean([len(set(o["deg"][f"{a}_{k}"]) & full) / len(full) for k in range(5)])
                rb = np.mean([len(set(o["deg"][f"{b}_{k}"]) & full) / len(full) for k in range(5)])
                d.append(ra - rb)               # > 0: MNAR loses more findings than MCAR
            d = np.array(d); w = ST.wilcoxon(d); pb = ST.paired_diff_ci(d, np.zeros(len(d)))
            out[str(rate)] = {"mean_extra_loss_mnar": float(d.mean()), "ci": [pb["ci_lo"], pb["ci_hi"]], "p_boot": pb["p_boot"], "wilcoxon": w, "n_incidents": int(len(d)),
                              "cliffs_delta": ST.cliffs_delta(d, -d)}
            ps.append(w["p"])
        adj = holm(ps)
        for (k, v), a in zip(out.items(), adj): v["p_holm"] = float(a)
        npass = sum(v["mean_extra_loss_mnar"] > 0 and v["p_holm"] < 0.05 for v in out.values())
        S["P1"] = {"by_rate": out, "rates_passing": int(npass), "pass": bool(npass >= 3), "curves": fam_curve,
                   "note": "finding = rule-based ATT&CK v20.1 technique set; R0 incident detectors are at chance on the temporal test, so detection-level P1 is not testable"}
    # ---------------- P4, P5 (analyze_uq), P6 (p6.py; E2 from S4)
    U = J(f"{OUT}/results/e1_uq.json")
    if U:
        wp = [s["within_period"] for s in U["seeds"].values()]; sh = [s["shift_cal2024"] for s in U["seeds"].values()]
        S["P4"] = {"within_period_state_all": float(np.mean([w["state_all"]["coverage_mean"] for w in wp])),
                   "within_period_state_edge": float(np.mean([w["state_edge"]["coverage_mean"] for w in wp])),
                   "within_period_time_edge": float(np.mean([w["time_edge"]["coverage_mean"] for w in wp])),
                   "within_period_min_over_splits": float(min(w["state_all"]["coverage_min"] for w in wp)),
                   "shift_state_all": float(np.mean([s["state_all"]["coverage"] for s in sh])), "shift_state_edge": float(np.mean([s["state_edge"]["coverage"] for s in sh])),
                   "shift_time_edge": float(np.mean([s["time_edge"]["coverage"] for s in sh])),
                   "shift_state_edge_weighted": float(np.mean([s["state_edge_weighted"]["coverage"] for s in sh])),
                   "shift_by_group_edge": {g: float(np.nanmean([s["state_edge"]["by_group"][g] for s in sh])) for g in ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")},
                   "median_p_below_090_within": float(np.median([w["state_all"]["p_below_0.90_median"] for w in wp]))}
        S["P4"]["pass"] = bool(S["P4"]["median_p_below_090_within"] >= 0.05)
        S["P5"] = U.get("P5")
    P6 = J(f"{OUT}/results/p6.json"); S4L = J(os.environ.get("S5_ROOT", "/work/s5") + "/s4logs/leakage_check.json")
    S["P6"] = {"E1_cohort_permutation": P6, "E2_from_S4": (S4L or {}).get("e2")}
    # ---------------- time decay and AUT (Fig. 8a), cross-source and replays
    if rows.get("main"):
        per = collections.defaultdict(list)
        for r in rows["main"]: per[period(r["first"])].append(r)
        S["decay"] = {p: {"finding_f1_deg": finding_metric(v, "deg"), "finding_f1_rec": finding_metric(v, "rec"), "edge_f1": f1_of(v), "n": len(v), "incidents": len({r["incident"] for r in v})}
                      for p, v in sorted(per.items())}
        ps_ = [p for p in sorted(per) if p != "na"]
        for k in ("finding_f1_deg", "finding_f1_rec", "edge_f1"):
            S["decay"][f"AUT_{k}"] = float(np.mean([S["decay"][p][k] for p in ps_])) if ps_ else None   # AUT = mean over equal-width periods
    for w in ("d3", "replay", "val"):
        rr = rows.get(f"main@{w}")
        if rr: S[f"main_{w}"] = summarize(rr, lambda r: "all")["all"]
    rr = rows.get("main@replay")
    if rr:
        S["replay_cases"] = {}
        for r in rr:
            k = f'{r["incident"]}_{r["seed"]}'
            S["replay_cases"].setdefault(r["incident"], []).append({k2: r[k2] for k2 in ("seed", "tp", "fp", "reach", "n_targets", "acc_tp", "acc_fp", "path_tp", "path_n", "pathT_tp",
                                                                                         "F_full", "F_deg_tp", "F_rec_tp", "F_rec", "F_dep", "F_dep_ok", "F_full_set", "F_deg_set", "F_rec_set")})
    # ---------------- sweeps: metric and sampling time against S and K (Fig. 10d)
    import torch
    sweep = {}
    for S_ in (5, 10, 20, 50):
        key = f"main@S{S_}" if S_ != 20 else "main"
        if rows.get(key): sweep[f"S{S_}"] = {"edge_f1": f1_of(rows[key]), "mrr": pooled(rows[key])["mrr"]}
    for K_ in (1, 2, 5, 10):
        key = f"main@K{K_}" if K_ != 10 else "main"
        if rows.get(key): sweep[f"K{K_}"] = {"edge_f1": f1_of(rows[key]), "mrr": pooled(rows[key])["mrr"], "crps": pooled(rows[key])["crps"]}
    secs = collections.defaultdict(list)
    for p in glob.glob(f"{OUT}/samples/main_s*_ssweep_*.pt") + glob.glob(f"{OUT}/samples/main_s*_test_*.pt"):
        if p.endswith(".partial"): continue
        for r in torch.load(p, weights_only=False): secs[r["S"]].append((r["sec"], r["n_nodes"]))
    sweep["sec_per_subgraph"] = {str(k): {"median_s": float(np.median([a for a, _ in v])), "median_nodes": float(np.median([b for _, b in v])), "n": len(v)} for k, v in secs.items()}
    tl = [json.loads(l) for l in open(f"{OUT}/models/train_log.jsonl")]
    sweep["train_s_per_epoch"] = {v: float(np.median([t["s"] for t in tl if t["variant"] == v])) for v in {t["variant"] for t in tl}}
    S["cost"] = sweep
    json.dump(S, open(f"{OUT}/results/summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else str(o)))
    print("summary saved", flush=True)

if __name__ == "__main__":
    main()
