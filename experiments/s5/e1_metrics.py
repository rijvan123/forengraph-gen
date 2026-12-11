# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/e1_metrics.py - E1 reconstruction metrics per example (S3 equations (14)-(17), (20), (23)) for every method and
seed on the same candidate slots: edge precision/recall/F1 at a threshold tuned on the calibration split (recall is
reported against in-candidate targets and against all masked edges), typed F1, MRR and Hits@10, edge-time error
(seconds) and CRPS, node existence F1 and type accuracy for placeholders, conformal BH acceptance at phi = 0.05 with
abstention and the false-insertion rate, attack-path recall and precision, and edge-type histograms for MMD.
Attack path (operational definition, stated in the record): impact edges (LOG_CONTROL, FILE_DELETE, REG_WRITE,
NET_CONNECT, SERVICE_TASK, SCRIPT, PROC_ACCESS), the PROC_CREATE chain from the root to every process that performs an
impact edge, and the EXEC (image) edges of those processes."""
import collections
import numpy as np
from forengraph_gen.schema import ET, N_EDGE_STATES
from forengraph_gen.model import N_NODE_STATES
from forengraph_gen import conformal as C
from s5.common import ABSENT, group_of
from s5.e1_scores import ex_of

IMPACT = {ET[k] for k in ("LOG_CONTROL", "FILE_DELETE", "REG_WRITE", "NET_CONNECT", "SERVICE_TASK", "SCRIPT", "PROC_ACCESS")}
PATH_TYPES = IMPACT | {ET["PROC_CREATE"], ET["EXEC"]}
PHI = 0.05

def path_slots(ex):
    """bool per candidate slot: the slot holds a true attack-path edge (on the completed local graph)."""
    if "_path" in ex: return ex["_path"]
    edges = [(int(a), int(b), int(e)) for a, b, e in zip(ex["osrc"].tolist(), ex["odst"].tolist(), ex["otype"].tolist())]
    tl = ex["tgt_local"]; edges += [(int(a), int(b), int(e)) for a, b, e, _ in tl.tolist() if a >= 0 and b >= 0]
    parent = {}; actors = set(); execs = collections.defaultdict(list)
    for a, b, e in edges:
        if e == ET["PROC_CREATE"]: parent.setdefault(b, a)
        if e in IMPACT: actors.add(a)
        if e == ET["EXEC"]: execs[a].append(b)
    chain = set()
    for v in actors:
        seen = set(); u = v; chain.add(u)
        while u in parent and u not in seen: seen.add(u); u = parent[u]; chain.add(u)
    pset = set()
    for a, b, e in edges:
        if e in IMPACT or (e == ET["PROC_CREATE"] and b in chain and a in chain) or (e == ET["EXEC"] and a in chain): pset.add((a, b, e))
    y = ex["y_slot"].numpy(); cand = ex["cand"].numpy()
    ex["_path"] = np.array([(int(a), int(b), int(s)) in pset for (a, b), s in zip(cand, y)], bool)
    ex["_path_all"] = sum(1 for a, b, e, _ in tl.tolist() if a >= 0 and b >= 0 and (a, b, e) in pset)
    return ex["_path"]

def tune_threshold(cal_scores):
    """threshold on p_hat that maximises pooled edge F1 on the calibration examples."""
    P, Y = [], []
    for f, sc in cal_scores.items():
        P.append(sc["p_hat"]); Y.append(ex_of(f)["y_slot"].numpy() != ABSENT)
    if not P: return 0.5
    P, Y = np.concatenate(P), np.concatenate(Y)
    qs = np.unique(np.quantile(P, np.linspace(0.5, 0.999, 120)))
    best, bt = -1, 0.5
    for t in qs:
        pr = P >= t; tp = (pr & Y).sum(); f1 = 2 * tp / max(pr.sum() + Y.sum(), 1)
        if f1 > best and pr.sum() > 0: best, bt = f1, t
    return float(bt)

def null_scores(cal_scores):
    out = []
    for f, sc in cal_scores.items():
        ex = ex_of(f); y = ex["y_slot"].numpy(); inf = ex["informed"]
        out.append(sc["p_hat"][(y == ABSENT) & inf])
    return np.concatenate(out) if out else np.zeros(1)

def mrr_hits(ex, p):
    y = ex["y_slot"].numpy() != ABSENT; cand = ex["cand"].numpy(); rr, h10 = [], []
    for i in np.where(y)[0]:
        same = cand[:, 0] == cand[i, 0]   # mid-rank for ties, so constant heuristic scores are not rewarded
        rank = 1 + int((p[same] > p[i]).sum()) + 0.5 * (int((p[same] == p[i]).sum()) - 1); rr.append(1.0 / rank); h10.append(rank <= 10)
    return rr, h10

def crps_samples(xs, y):
    """CRPS from samples (rows = samples) per column: E|X - y| - 0.5 E|X - X'|."""
    a = np.abs(xs - y[None]).mean(0)
    b = np.abs(xs[:, None, :] - xs[None, :, :]).mean((0, 1)) if xs.shape[0] > 1 else 0.0
    return a - 0.5 * b

def example_metrics(f, sc, tau, null, accept_override=None):
    ex = ex_of(f); y = ex["y_slot"].numpy(); yb = y != ABSENT; p = sc["p_hat"]; n = len(y)
    pred = p >= tau
    tp = int((pred & yb).sum()); fp = int((pred & ~yb).sum()); reach = int(yb.sum())
    ttp = int((pred & yb & (sc["ptype"] == y)).sum())
    rr, h10 = mrr_hits(ex, p)
    span = ex["span"]; L = np.log1p(span)
    tsec = lambda u: np.expm1(np.clip(u, 0, 1) * L)
    yt = ex["y_time"].numpy()
    terr = np.abs(tsec(sc["t"][pred & yb]) - tsec(yt[pred & yb])).tolist()
    crps = crps_samples(sc["t_samples"][:, yb], yt[yb]) if yb.any() else np.zeros(0)
    # conformal acceptance (equation (20)) with abstention on slots no surviving element informs (equation (21))
    inf = ex["informed"]
    if accept_override is not None: acc = accept_override
    else:
        pv = C.conformal_pvalues(p, null); acc = np.zeros(n, bool)
        if inf.any(): acc[inf] = C.bh_accept(pv[inf], PHI)
    a_tp = int((acc & yb).sum()); a_fp = int((acc & ~yb).sum())
    ps = path_slots(ex)
    ptyped = np.isin(sc["ptype"], list(PATH_TYPES))
    row = {"file": f, "incident": ex["incident"], "setting": ex["setting"], "family": ex["family"], "rate": ex["rate"], "group": group_of(ex["family"]),
           "n_slots": n, "tp": tp, "fp": fp, "reach": reach, "n_targets": ex["n_targets"], "typed_tp": ttp,
           "rr_sum": float(np.sum(rr)), "h10_sum": int(np.sum(h10)), "n_rank": len(rr), "terr": terr, "crps_sum": float(crps.sum()), "crps_n": int(len(crps)),
           "acc_tp": a_tp, "acc_fp": a_fp, "abstain": int((~inf).sum()), "inf_slots": int(inf.sum()),
           "path_tp": int((acc & ps).sum()), "path_n": int(ps.sum()), "path_pred": int((acc & ptyped).sum()), "path_pred_tp": int((acc & ptyped & ps).sum()),
           "pathT_tp": int((pred & ps).sum()), "pathT_pred": int((pred & ptyped).sum()), "pathT_pred_tp": int((pred & ptyped & ps).sum()),
           "hist_pred": np.bincount(np.r_[ex["otype"].numpy(), sc["ptype"][pred]], minlength=N_EDGE_STATES - 1),
           "hist_acc": np.bincount(np.r_[ex["otype"].numpy(), sc["ptype"][acc]], minlength=N_EDGE_STATES - 1),
           "hist_obs": np.bincount(ex["otype"].numpy(), minlength=N_EDGE_STATES - 1), "hist_full": ex["complete_etype_hist"],
           "n_sub_nodes": ex["n_sub_nodes"], "n_obs_edges": ex["n_obs_edges"], "n_complete": ex["n_complete_edges"],
           "obs_channels": int(len(np.unique(ex["obs_chan"]))) if len(ex["obs_chan"]) else 0}
    # placeholder nodes: existence F1 and type accuracy (equation (15))
    yn = ex["y_node"].numpy()
    if sc.get("node_samples") is not None and sc["node_samples"].shape[1]:
        ns = sc["node_samples"]; cnt = np.stack([(ns == j).sum(0) for j in range(N_NODE_STATES)], 1); pn = cnt.argmax(1)
    elif sc.get("node_probs") is not None: pn = sc["node_probs"].argmax(1)
    else: pn = None
    if pn is not None and len(yn):
        A = N_NODE_STATES - 1; tpn = int(((pn != A) & (yn != A)).sum())
        row.update({"node_tp": tpn, "node_pred": int((pn != A).sum()), "node_true": int((yn != A).sum()), "node_type_ok": int(((pn == yn) & (yn != A)).sum())})
    return row, acc

def pooled(rows):
    """pooled metrics from example rows."""
    s = lambda k: sum(r[k] for r in rows)
    tp, fp, reach, nt = s("tp"), s("fp"), s("reach"), s("n_targets")
    prec = tp / max(tp + fp, 1); rec_c = tp / max(reach, 1); rec_all = tp / max(nt, 1)
    f1 = 2 * tp / max(2 * tp + fp + (reach - tp), 1); f1_all = 2 * tp / max(2 * tp + fp + (nt - tp), 1)
    terr = [x for r in rows for x in r["terr"]]
    a_tp, a_fp = s("acc_tp"), s("acc_fp")
    out = {"n_examples": len(rows), "n_incidents": len({r["incident"] for r in rows}), "precision": prec, "recall_cand": rec_c, "recall_all": rec_all,
           "edge_f1": f1, "edge_f1_all": f1_all, "typed_f1": 2 * s("typed_tp") / max(2 * tp + fp + (reach - tp), 1),
           "mrr": s("rr_sum") / max(s("n_rank"), 1), "hits10": s("h10_sum") / max(s("n_rank"), 1),
           "time_mae_s_median": float(np.median(terr)) if terr else np.nan, "crps": s("crps_sum") / max(s("crps_n"), 1),
           "accepted": a_tp + a_fp, "fir_pooled": a_fp / max(a_tp + a_fp, 1), "acc_recall": a_tp / max(reach, 1),
           "abstain_share": s("abstain") / max(s("n_slots"), 1), "cand_recall": reach / max(nt, 1),
           "path_recall": s("path_tp") / max(s("path_n"), 1), "path_precision": s("path_pred_tp") / max(s("path_pred"), 1),
           "path_recall_thr": s("pathT_tp") / max(s("path_n"), 1)}
    pp = s("pathT_pred_tp") / max(s("pathT_pred"), 1) if all("pathT_pred" in r for r in rows) else np.nan
    out["path_precision_thr"] = pp; out["path_f1_thr"] = 2 * pp * out["path_recall_thr"] / max(pp + out["path_recall_thr"], 1e-12) if not np.isnan(pp) else np.nan
    if all("node_tp" in r for r in rows) and rows:
        ntp, npred, ntrue = s("node_tp"), s("node_pred"), s("node_true")
        out.update({"node_f1": 2 * ntp / max(npred + ntrue, 1), "node_type_acc": s("node_type_ok") / max(ntrue, 1)})
    return out

def mmd(X, Y, gamma=None):
    """MMD^2 (unbiased) with a Gaussian kernel between two sets of normalised edge-type histograms (equation (17))."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    X = X / np.maximum(X.sum(1, keepdims=True), 1); Y = Y / np.maximum(Y.sum(1, keepdims=True), 1)
    Z = np.r_[X, Y]; D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    if gamma is None: med = np.median(D[D > 0]) if (D > 0).any() else 1.0; gamma = 1.0 / med
    Kz = np.exp(-gamma * D); n, m = len(X), len(Y)
    kxx = (Kz[:n, :n].sum() - np.trace(Kz[:n, :n])) / max(n * (n - 1), 1); kyy = (Kz[n:, n:].sum() - np.trace(Kz[n:, n:])) / max(m * (m - 1), 1)
    return float(kxx + kyy - 2 * Kz[:n, n:].mean())
