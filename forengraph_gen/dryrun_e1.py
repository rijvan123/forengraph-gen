# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""dryrun_e1.py - pipeline dry run on a 5% time-stratified subset of D1 (S4). It checks that every stage runs end to
end - subgraph cutting, masks, example building, ForenGraph-GEN training and K x S sampling, conformal calibration and
abstention, the R0-R2 baselines - and times them against the S0 CPU timing. The numbers it prints are SMOKE-TEST
values from a tiny subset and short training; they are not results and are never reported as such.
Usage: python3 -I scripts/run.py forengraph_gen.dryrun_e1 <s4_root> <out_dir>"""
import collections, csv, json, os, resource, sys, time
import numpy as np
import torch
from forengraph_gen.schema import SEED, N_EDGE_STATES, K_SAMPLES, S_STEPS, PHI, ALPHA
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
from forengraph_gen.masks import E1_FAMILIES, RATES, e1_mask, add_clear_event_variant
from forengraph_gen.data import make_example, ABSENT
from forengraph_gen.model import ForenGraphGEN, N_NODE_STATES, N_TOK
from forengraph_gen import baselines as B, conformal as C
torch.set_num_threads(4)

def peak_gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

def pick_subset(rows, frac, rng):
    strata = collections.defaultdict(list)
    for r in rows: strata[(r["split"], r["first_event_utc"][:4])].append(r)
    out = []
    for k in sorted(strata):
        g = strata[k]; n = max(1, int(round(frac * len(g)))); out += [g[i] for i in rng.choice(len(g), n, replace=False)]
    for sp, need in (("train", 2), ("test", 1)):   # keep a few evidence-destroying incidents in the subset (stated)
        have = sum(1 for r in out if r["split"] == sp and r["evidence_destroying"] == "True")
        extra = [r for r in rows if r["split"] == sp and r["evidence_destroying"] == "True" and r not in out]
        for r in extra[:max(0, need - have)]: out.append(r)
    return out

def edge_metrics(ex, slot_samples, acc_mask=None):
    """edge precision/recall/F1 of the posterior-majority completion against the masked ground truth; MRR of target
    slots among each target source's candidate slots by p_hat."""
    ph = C.p_hat(slot_samples, ABSENT); pred = ph >= 0.5 if acc_mask is None else acc_mask
    y = ex["y_slot"].numpy() != ABSENT; reach = ex["n_targets_reachable"]
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int(reach - tp)
    rr = []
    cand = ex["cand"].numpy()
    for i in np.where(y)[0]:
        same = cand[:, 0] == cand[i, 0]; rank = 1 + int((ph[same] > ph[i]).sum()); rr.append(1.0 / rank)
    return tp, fp, max(fn, 0), rr, ph

def main():
    root, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED); torch.manual_seed(SEED); gen = torch.Generator().manual_seed(SEED)
    rows = [r for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
    sub = pick_subset(rows, 0.05, rng)
    log = {"subset_incidents": collections.Counter(r["split"] for r in sub), "subset_evidence_destroying": sum(r["evidence_destroying"] == "True" for r in sub)}
    # vocabularies fitted on the training split only
    tech_c = collections.Counter(t for r in rows if r["split"] == "train" for t in r["attack_v20_1_ids"].split(";") if t)
    techs = [t for t, _ in tech_c.most_common(32)]
    tok_c = collections.Counter()
    for r in sub:
        if r["split"] != "train": continue
        nodes, _ = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz"); tok_c.update(x for x in nodes["token"].tolist() if x)
    vocab = {t: i + 1 for i, (t, _) in enumerate(tok_c.most_common(N_TOK - 1))}
    fam_id = {f: i for i, f in enumerate(E1_FAMILIES)}
    # ---- build examples -----------------------------------------------------------------------------------------
    t_build = time.time(); EX = collections.defaultdict(list); sizes = []
    for r in sub:
        nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz")
        Ef = dedup(ev, np.ones(len(ev["t"]), bool))
        subs, kinds = split_subgraphs(nodes, Ef)
        sel = rng.choice(len(subs), min(6, len(subs)), replace=False)       # dry run: at most 6 subgraphs per incident
        y_tech = np.array([t in r["attack_v20_1_ids"].split(";") for t in techs], np.float32)
        for si in sel:
            vs = subs[si]
            if len(vs) < 3: continue
            for _ in range(2 if r["split"] == "train" else 1):
                fam = E1_FAMILIES[rng.integers(len(E1_FAMILIES))]; rate = float(RATES[rng.integers(len(RATES))])
                m = add_clear_event_variant(ev, e1_mask(ev, fam, rate, rng))
                ex = make_example(nodes, ev, m, vs, vocab, fam_id[fam], r["evidence_destroying"] == "True", y_tech, rng, train=r["split"] == "train")
                if ex["n_targets"] == 0 or len(ex["cand"]) == 0: continue
                ex.update({"incident": r["incident_id"], "family": fam, "rate": rate, "kind": kinds[si], "n_sub_nodes": int(len(vs))})
                EX[r["split"]].append(ex); sizes.append(len(vs))
    log["examples"] = {k: len(v) for k, v in EX.items()}; log["build_s"] = round(time.time() - t_build, 1)
    log["subgraph_nodes"] = {"median": float(np.median(sizes)), "max": int(max(sizes))}
    # marginals of slot and node states (training examples only)
    ys = torch.cat([e["y_slot"] for e in EX["train"]]); m_edge = torch.bincount(ys, minlength=N_EDGE_STATES).float() + 1; m_edge /= m_edge.sum()
    yn = torch.cat([e["y_node"] for e in EX["train"]]); m_node = torch.bincount(yn, minlength=N_NODE_STATES).float() + 1; m_node /= m_node.sum()
    w = torch.ones(N_EDGE_STATES); w[ABSENT] = 0.3
    for e in EX["train"]: e["w_slot"] = w
    # ---- train ForenGraph-GEN (lambda = 0.3), 2 epochs ----------------------------------------------------------------
    model = ForenGraphGEN(); log["params"] = model.n_params()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4); ep_t = []; hist = []
    for ep in range(2):
        t0 = time.time(); order = rng.permutation(len(EX["train"]))
        for i in order:
            loss, parts = model.loss(EX["train"][i], m_edge, m_node, 0.3, gen)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); hist.append(parts)
        ep_t.append(time.time() - t0)
    log["train_epoch_s"] = [round(x, 1) for x in ep_t]; log["train_s_per_example"] = round(ep_t[-1] / len(EX["train"]), 3)
    log["loss_first_last"] = [hist[0], hist[-1]]
    torch.save(model.state_dict(), f"{out}/forengraph_gen_dryrun.pt")
    # ---- sampling (K = 10, S = 50) on calibration and test examples -----------------------------------------------------
    timing = []; res = {}
    model.eval()
    for split in ("cal", "test"):
        res[split] = []
        for ex in EX[split]:
            t0 = time.time(); s, tt, ns, det, tech = model.sample(ex, m_edge, m_node, K=K_SAMPLES, S=S_STEPS, gen=gen)
            dt = time.time() - t0; timing.append((ex["n_sub_nodes"], len(ex["ntype"]), len(ex["cand"]), dt))
            res[split].append((ex, s.numpy(), tt.numpy()))
    log["sampling"] = {"subgraphs": len(timing), "s_per_subgraph_median": round(float(np.median([t[3] for t in timing])), 2),
                       "s_per_subgraph_max": round(float(max(t[3] for t in timing)), 2),
                       "largest": max(timing, key=lambda t: t[1])}
    # linear fit of time vs (nodes + slots) -> projected time for a 2,000-node subgraph with 12,000 slots
    X = np.array([[1, t[1] + t[2]] for t in timing]); yv = np.array([t[3] for t in timing]); coef = np.linalg.lstsq(X, yv, rcond=None)[0]
    log["sampling"]["projected_s_2000_nodes_12000_slots"] = round(float(coef[0] + coef[1] * 14000), 1)
    log["peak_ram_gb_after_sampling"] = round(peak_gb(), 2)
    # ---- conformal edge acceptance: null scores from calibration slots without an edge --------------------------------
    null = np.concatenate([C.p_hat(s, ABSENT)[ex["y_slot"].numpy() == ABSENT] for ex, s, _ in res["cal"]]) if res["cal"] else np.zeros(1)
    tp = fp = fn = 0; rr = []; tpa = fpa = 0; t_err = []; abst = 0; nslots = 0
    for ex, s, tt in res["test"]:
        a, b, c, r_, ph = edge_metrics(ex, s); tp += a; fp += b; fn += c; rr += r_
        pv = C.conformal_pvalues(ph, null); acc = C.bh_accept(pv, PHI)
        ab = C.abstain(ex["informed"], np.zeros(len(ph)), 1); acc &= ~ab; abst += int(ab.sum()); nslots += len(ab)
        y = ex["y_slot"].numpy() != ABSENT; tpa += int((acc & y).sum()); fpa += int((acc & ~y).sum())
        has = y & (s != ABSENT).any(0)
        if has.any():
            pred_t = np.expm1(np.median(tt[:, has], 0) * np.log1p(ex["span"])); true_t = np.expm1(ex["y_time"].numpy()[has] * np.log1p(ex["span"]))
            t_err += list(np.abs(pred_t - true_t))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    log["smoke_test_metrics_not_results"] = {"edge_precision": tp / max(tp + fp, 1), "edge_recall": tp / max(tp + fn, 1), "edge_f1": f1,
        "mrr": float(np.mean(rr)) if rr else None, "time_median_abs_err_s": float(np.median(t_err)) if t_err else None,
        "conformal_accepted": tpa + fpa, "conformal_false_insertion_rate": fpa / max(tpa + fpa, 1), "abstained_slots_share": abst / max(nslots, 1),
        "test_candidate_recall": float(np.mean([ex["n_targets_reachable"] and sum(ex["y_slot"].numpy() != ABSENT) / ex["n_targets_reachable"] for ex in EX["test"]]))}
    # ---- baselines on the same examples (smoke) -----------------------------------------------------------------------
    bl = {}
    tmap = B.heuristic_types(EX["train"])
    for kind in ("cn", "aa", "lastseen"):
        t0 = time.time(); tp = fp = fn = 0
        for ex in EX["test"]:
            sc = B.heuristic_scores(ex, kind); y = ex["y_slot"].numpy() != ABSENT
            k = max(1, int(round(0.1 * len(sc)))); pred = np.zeros(len(sc), bool); pred[np.argsort(-sc)[:k]] = sc[np.argsort(-sc)[:k]] > 0
            tp += int((pred & y).sum()); fp += int((pred & ~y).sum()); fn += int(ex["n_targets_reachable"] - (pred & y).sum())
        bl[f"R1_{kind}"] = {"edge_f1": 2 * tp / max(2 * tp + fp + fn, 1), "s": round(time.time() - t0, 2)}
    for name, mdl in (("R2_rgcn", B.RGCNLink()), ("R2_tgn", B.TGNLink()), ("R2_graphmae", B.GraphMAELink())):
        t0 = time.time(); B.train_link(mdl, EX["train"], 1, 1e-3, SEED); tt_ = time.time() - t0
        tp = fp = fn = 0
        with torch.no_grad():
            for ex in EX["test"]:
                sl, _ = mdl(ex); pred = sl.argmax(-1).numpy() != ABSENT; y = ex["y_slot"].numpy() != ABSENT
                tp += int((pred & y).sum()); fp += int((pred & ~y).sum()); fn += int(ex["n_targets_reachable"] - (pred & y).sum())
        bl[name] = {"edge_f1": 2 * tp / max(2 * tp + fp + fn, 1), "train_s_1_epoch": round(tt_, 1), "params": sum(p.numel() for p in mdl.parameters())}
    for name, kw in (("R2_hgt_oneshot", {"diffusion": False}), ("R2_digress_unconditioned", {"cond": False}), ("ablation_no_time", {"use_time": False}), ("ablation_no_hetero", {"hetero": False})):
        mdl = ForenGraphGEN(**kw); o2 = torch.optim.AdamW(mdl.parameters(), lr=3e-4); t0 = time.time()
        for ex in EX["train"]:
            l, _ = mdl.loss(ex, m_edge, m_node, 0.3, gen); o2.zero_grad(); l.backward(); o2.step()
        bl[name] = {"train_s_1_epoch": round(time.time() - t0, 1), "params": mdl.n_params()}
    log["baselines_smoke"] = bl
    # ---- R0 and tabular baselines on the subset incidents -------------------------------------------------------------
    t0 = time.time(); Xo, Xd, yd, sp = [], [], [], []
    for r in sub:
        nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz"); present = set(ev["chan"].tolist())
        m = e1_mask(ev, E1_FAMILIES[rng.integers(len(E1_FAMILIES))], 0.5, rng)
        Xo.append(B.summary_features(nodes, ev, np.ones(len(ev["t"]), bool), present)); Xd.append(B.summary_features(nodes, ev, ~m.removed, present))
        yd.append(int(r["evidence_destroying"] == "True")); sp.append(r["split"])
    Xo, Xd, yd, sp = np.array(Xo), np.array(Xd), np.array(yd), np.array(sp); tr = sp != "test"
    r0 = {}
    for kind in ("lightgbm", "xgboost"):
        if len(set(yd[tr])) > 1:
            mo = B.fit_gbdt(Xo[tr], yd[tr], kind, SEED); md = B.fit_gbdt(Xd[tr], yd[tr], kind, SEED)
            mo.predict_proba(Xo[~tr]); mo.predict_proba(Xd[~tr]); md.predict_proba(Xd[~tr])   # oracle, floor, native-missing paths run
            r0[kind] = {"fit_and_predict_ok": True, "features": int(Xo.shape[1]), "train_incidents": int(tr.sum()), "train_positives": int(yd[tr].sum())}
    r0["s"] = round(time.time() - t0, 1); log["R0_smoke"] = r0
    # tabular view: MICE / LOCF / linear / CSDI-style on window counts of the subset's training incidents
    t0 = time.time(); errs = collections.defaultdict(list); tabs = []
    for r in sub[:20]:
        nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz")
        m = e1_mask(ev, "MCAR", 0.3, rng); full, obs = B.window_table(ev, ~m.removed)
        if np.isnan(obs).sum() == 0 or len(full) < 3: continue
        tabs.append((np.log1p(full), np.log1p(obs)))
    if tabs:
        allf = np.concatenate([f for f, _ in tabs]); mu, sdv = allf.mean(0), allf.std(0) + 1e-6
        csdi = B.TabDiffusion(tabs[0][0].shape[1]).fit((allf - mu) / sdv, epochs=300, seed=SEED)
        for full, obs in tabs:
            miss = np.isnan(obs); sd = full.std() + 1e-6
            for name, fn_ in (("locf", B.impute_locf), ("linear", B.impute_linear), ("mice", lambda X: B.impute_mice(X, SEED))):
                errs[name].append(float(np.sqrt(np.mean((fn_(obs)[miss] - full[miss]) ** 2)) / sd))
            imp = np.median(csdi.impute((obs - mu) / sdv, S=20, K=5, seed=SEED), 0) * sdv + mu; errs["csdi_style"].append(float(np.sqrt(np.mean((imp[miss] - full[miss]) ** 2)) / sd))
    log["tabular_smoke_nrmse"] = {k: float(np.mean(v)) for k, v in errs.items()}; log["tabular_s"] = round(time.time() - t0, 1)
    log["peak_ram_gb"] = round(peak_gb(), 2)
    json.dump(log, open(f"{out}/dryrun_e1.json", "w"), indent=1, default=str); print(json.dumps(log, indent=1, default=str))

if __name__ == "__main__":
    main()
