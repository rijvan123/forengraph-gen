# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/figs_s5.py - Figs. 7-10 and Supplementary Figs. S5-S6 from the S5 result files (every plotted number
'measured'). Liberation Sans (metrically identical to Arial), one type size, bold lower-case panel letters,
Okabe-Ito colours with marker/line-style secondary encoding, observed evidence grey and solid, inferred evidence
coloured (blue) and dashed where drawn as edges; vector PDF + EPS, 300 dpi PNG + TIFF.
Usage: python3 -I scripts/run.py s5.figs_s5 <out_dir>"""
import collections, glob, json, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
from s5.common import OUT, SEEDS, ABSENT
from s5.analyze_e1 import NAMES

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.8, "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white", "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
OI = {"blue": "#0072B2", "verm": "#D55E00", "green": "#009E73", "pink": "#CC79A7", "orange": "#E69F00", "sky": "#56B4E9", "grey": "#595959", "light": "#BDBDBD"}
METH = [("main", OI["blue"], "o"), ("r2_hgt_oneshot", OI["verm"], "s"), ("r2_rgcn", OI["green"], "^"), ("r2_tgn", OI["pink"], "D"),
        ("r2_graphmae", OI["orange"], "v"), ("r1_cn", OI["grey"], "x"), ("r1_aa", OI["sky"], "+"), ("r1_lastseen", "#000000", "*")]
MM = 1 / 25.4
R = lambda p: json.load(open(f"{OUT}/results/{p}")) if os.path.exists(f"{OUT}/results/{p}") else None

def letter(ax, s): ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=7, va="bottom")

def save(fig, d, name):
    for ext in ("pdf", "eps"): fig.savefig(f"{d}/{name}.{ext}", bbox_inches="tight")
    for ext in ("png", "tiff"): fig.savefig(f"{d}/{name}.{ext}", dpi=300, bbox_inches="tight", **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)

def ci_err(v, ci):
    return [[max(v - ci[0], 0)], [max(ci[1] - v, 0)]]

# ------------------------------------------------------------------ Fig. 7
def fig7(S, E23, d):
    fig, axs = plt.subplots(2, 3, figsize=(180 * MM, 125 * MM)); fig.subplots_adjust(wspace=0.5, hspace=1.15)
    # (a) E1 rule findings: complete (= 1), degraded and reconstructed against rate, per mechanism
    ax = axs[0, 0]; rates = [0.1, 0.3, 0.5, 0.7, 0.9]; bs = S["methods"]["main"].get("by_setting", {})
    for fam, c, mk in (("MCAR", OI["sky"], "o"), ("MAR", OI["green"], "^"), ("MNAR", OI["verm"], "s")):
        yd = [bs.get(f"{fam}@{r}", {}).get("finding_recall_deg", np.nan) for r in rates]
        yr = [bs.get(f"{fam}@{r}", {}).get("finding_recall_rec", np.nan) for r in rates]
        ax.plot(rates, yd, color=c, marker=mk, ms=3.5, label=f"{fam}, degraded")
        ax.plot(rates, yr, color=c, ls="--", marker=mk, mfc="white", ms=3.5, label=f"{fam}, reconstructed")
    ax.axhline(1.0, color="black", lw=1, ls=":"); ax.text(0.9, 1.0, "complete evidence", va="bottom", ha="right")
    ax.set_xlabel("Missing rate"); ax.set_ylabel("Finding recall (E1 subgraphs)"); ax.set_ylim(0, 1.12)
    h = [Line2D([], [], color=c, marker=mk, ms=3.5, label=fam) for fam, c, mk in (("MCAR", OI["sky"], "o"), ("MAR", OI["green"], "^"), ("MNAR", OI["verm"], "s"))] + \
        [Line2D([], [], color="black", marker="o", ms=3.5, label="degraded (observed only)"), Line2D([], [], color="black", ls="--", marker="o", mfc="white", ms=3.5, label="reconstructed (observed + inferred)")]
    ax.legend(handles=h, frameon=False, loc="upper left", bbox_to_anchor=(-0.25, -0.3))
    letter(ax, "a")
    # (a, right) E2: PR-AUC at a 1% base rate, complete / degraded / reconstructed per family
    ax = axs[0, 1]
    if E23 and E23["E2"]["seeds"]:
        fams = list(next(iter(E23["E2"]["seeds"].values()))["per_family"].keys()); x = np.arange(len(fams)); w = 0.26
        for j, (k, c, lab) in enumerate((("auc_full", OI["grey"], "complete"), ("auc_deg", OI["verm"], "degraded"), ("auc_rec", OI["blue"], "reconstructed"))):
            v = np.array([[s["per_family"][f][k] for f in fams] for s in E23["E2"]["seeds"].values()])
            ax.errorbar(x + (j - 1) * w, v.mean(0), yerr=v.std(0, ddof=1) if len(v) > 1 else None, color=c, label=lab, marker=("o", "s", "D")[j], ms=3.5,
                        ls="none", mfc="white" if j == 2 else c, elinewidth=0.8, capsize=1.5)
        ax.set_xticks(x, fams, rotation=30, ha="right"); ax.set_ylabel("Malicious-record ROC-AUC (E2)"); ax.set_ylim(top=1.0003)
        ax.legend(frameon=False, loc="lower left")
    letter(ax, "b")
    # (b) edge F1 against missing rate for every method (MNAR solid, MCAR dashed)
    ax = axs[0, 2]
    for m, c, mk in METH:
        bs = S["methods"].get(m, {}).get("by_setting")
        if not bs: continue
        for fam, ls in (("MNAR", "-"), ("MCAR", "--")):
            ax.plot(rates, [bs.get(f"{fam}@{r}", {}).get("edge_f1", np.nan) for r in rates], color=c, ls=ls, marker=mk, ms=3, lw=1.1)
    ax.set_xlabel("Missing rate"); ax.set_ylabel("Edge F1 (candidate slots)"); ax.set_ylim(bottom=0)
    h = [Line2D([], [], color=c, marker=mk, ms=3, lw=1.1, label=NAMES[m]) for m, c, mk in METH if S["methods"].get(m)] + \
        [Line2D([], [], color="black", ls="-", label="MNAR"), Line2D([], [], color="black", ls="--", label="MCAR")]
    ax.legend(handles=h, frameon=False, loc="upper left", bbox_to_anchor=(-0.25, -0.3), ncol=2)
    letter(ax, "c")
    # (c) comparison: edge F1 and recovery ratio with 95% CIs
    for k, (ax, key, lab) in enumerate(((axs[1, 0], "edge_f1", "Edge F1 (all masks)"), (axs[1, 1], "R", "Recovery ratio R (findings)"))):
        ms = [(m, c) for m, c, _ in METH if S["methods"].get(m)]
        for i, (m, c) in enumerate(ms):
            a = S["methods"][m]["all"]; v = a["mean"][key]; ci = a["ci"].get(key, [v, v])
            ax.barh(i, v, color=c, xerr=ci_err(v, ci), error_kw={"lw": 0.8, "capsize": 1.5})
        ax.set_yticks(range(len(ms)), [NAMES[m] for m, _ in ms] if k == 0 else [""] * len(ms)); ax.invert_yaxis(); ax.set_xlabel(lab)
        if key == "R": ax.axvline(0, color="black", lw=0.8)
        letter(ax, "d" if k == 0 else "e")
    # (d) per technique mask: recovery ratio and attack-path recall (threshold) for ForenGraph-GEN
    ax = axs[1, 2]; bs = S["methods"]["main"].get("by_setting", {})
    techs = [k for k in bs if k.startswith("T")]; techs.sort()
    x = np.arange(len(techs))
    ax.bar(x - 0.2, [bs[t]["path_recall_thr"] for t in techs], 0.4, color=OI["blue"], label="attack-path recall")
    ax.bar(x + 0.2, [np.nan_to_num(bs[t]["R"]) for t in techs], 0.4, color=OI["orange"], label="recovery ratio R")
    ax.set_xticks(x, [t.split("@")[0] for t in techs], rotation=40, ha="right"); ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Value (technique masks, rate 0.5)"); ax.set_ylim(min(0, ax.get_ylim()[0]), 0.25); ax.legend(frameon=False, loc="upper right")
    letter(ax, "f")
    save(fig, d, "Fig7_degradation_reconstruction_comparison")

# ------------------------------------------------------------------ Fig. 8
def fig8(S, U, d):
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 120 * MM)); fig.subplots_adjust(wspace=0.3, hspace=0.6); axs = axs.ravel()
    ax = axs[0]; dec = S["decay"]; ps = [p for p in dec if not p.startswith("AUT") and p != "na"]
    for k, c, mk, ls, lab in (("finding_f1_deg", OI["verm"], "s", "-", "findings deg."), ("finding_f1_rec", OI["blue"], "o", "--", "findings rec."),
                              ("edge_f1", OI["green"], "^", "-", "edge F1")):
        ax.plot(ps, [dec[p][k] for p in ps], color=c, marker=mk, ls=ls, ms=3.5, label=f"{lab}, AUT {dec['AUT_' + k]:.2f}")
    ax.set_ylim(0, 1); ax.set_ylabel("Score"); ax.set_xlabel("Test period (first event)"); ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(0, 1.0); ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.5)); letter(ax, "a")
    ax = axs[1]; ks = (("edge_f1", "edge\nF1"), ("mrr", "MRR"), ("finding_f1_rec", "finding\nF1")); x = np.arange(len(ks))
    for j, (src, c, lab) in enumerate((("methods", OI["blue"], "D1 test (2025-26)"), ("main_d3", OI["orange"], "D3 OTRF (cross-source)"))):
        a = S["methods"]["main"]["all"] if src == "methods" else S.get("main_d3")
        if not a: continue
        v = [a["mean"][k] for k, _ in ks]; e = [ci_err(a["mean"][k], a["ci"].get(k, [a["mean"][k]] * 2)) for k, _ in ks]
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=c, label=lab, yerr=np.array(e)[:, :, 0].T, error_kw={"lw": 0.8})
    ax.set_xticks(x, [l for _, l in ks]); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.legend(frameon=False, loc="upper left", ncol=2); letter(ax, "b")
    ax = axs[2]; groups = ("MCAR", "MAR", "MNAR", "anti-forensic", "benign-loss")
    sa = [s["shift_cal2024"]["state_all"]["by_group"] for s in U["seeds"].values()]
    se = [s["shift_cal2024"]["state_edge"]["by_group"] for s in U["seeds"].values()]
    x = np.arange(len(groups))
    ax.bar(x - 0.2, [np.nanmean([w[g] for w in sa]) for g in groups], 0.4, color=OI["blue"], label="all slots")
    ax.bar(x + 0.2, [np.nanmean([w[g] for w in se]) for g in groups], 0.4, color=OI["verm"], label="slots holding a true edge")
    ax.axhline(0.9, color="black", ls=":", lw=1)
    ax.set_xticks(x, groups, rotation=20, ha="right"); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_ylabel("Coverage of type sets (2024 cal.)"); ax.legend(frameon=False, loc="upper left", ncol=2)
    letter(ax, "c")
    ax = axs[3]
    for k, s in enumerate(U["seeds"].values()):
        rc = s["risk_coverage"]; ax.plot([r["abstention"] for r in rc], [r["risk_edge_slots"] for r in rc], color=OI["blue"], alpha=0.5 + 0.1 * k, lw=1)
        ax.plot([r["abstention"] for r in rc], [r["risk_all"] for r in rc], color=OI["grey"], ls="--", lw=1)
    ax.legend(handles=[Line2D([], [], color=OI["blue"], label="true-edge slots"), Line2D([], [], color=OI["grey"], ls="--", label="all slots")], frameon=False, loc="center right")
    ax.set_xlabel("Abstention rate"); ax.set_ylabel("Error rate (state argmax)"); ax.set_ylim(0, 1); letter(ax, "d")
    save(fig, d, "Fig8_robustness_reliability_uncertainty")

# ------------------------------------------------------------------ Fig. 9
def roc(pos, neg):
    s = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; o = np.argsort(-s); y = y[o]
    return np.r_[0, np.cumsum(1 - y) / max(len(neg), 1)], np.r_[0, np.cumsum(y) / max(len(pos), 1)]

def fig9(S, G, U, d):
    fig = plt.figure(figsize=(180 * MM, 135 * MM)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.25, 1], wspace=0.45, hspace=1.25)
    ax = fig.add_subplot(gs[0, 0])
    sel = [("E1", "T1685.005", "log clearing", OI["blue"], "-"), ("E1", "T1685", "Sysmon disabled", OI["verm"], "-"), ("E1", "T1070.006", "timestomping (sim.)", OI["green"], "-"),
           ("E1", "T1690", "script logging off", OI["grey"], ":"), ("E2", "T1055", "memory hiding (injection)", OI["pink"], "--"), ("E3", "T1027.002", "packing", OI["orange"], "--")]
    for mod, k, lab, c, ls in sel:
        g = (G or {}).get(mod, {}).get(k)
        if not g or "roc_scores_seed0" not in g: continue
        fx, ty = roc(g["roc_scores_seed0"]["pos"], g["roc_scores_seed0"]["neg"]); ax.plot(fx, ty, color=c, ls=ls, lw=1.2, label=f"{lab} ({mod}) {g['auc_mean']:.2f}")
    ax.plot([0, 1], [0, 1], color=OI["light"], lw=0.8); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.35, -0.22))
    letter(ax, "a")
    # (b) technique findings per incident: complete / degraded / reconstructed (ForenGraph-GEN, seed 1, technique masks)
    ax = fig.add_subplot(gs[0, 1:])
    rows = pickle.load(open(f"{OUT}/results/e1_rows.pkl", "rb"))["main"]
    rr = [r for r in rows if r["seed"] == SEEDS[0] and r["F_full"] > 0 and r["group"] == "anti-forensic"][:28]
    techs = sorted({t for r in rr for t in r["F_full_set"]})
    M = np.full((len(rr), len(techs)), np.nan)
    for i, r in enumerate(rr):
        for j, t in enumerate(techs):
            if t in r["F_full_set"]: M[i, j] = 2 if t in r["F_deg_set"] else (1 if t in r["F_rec_set"] else 0)
            elif t in r["F_rec_set"]: M[i, j] = 3
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([OI["verm"], OI["blue"], OI["light"], "#000000"])
    ax.imshow(M.T, aspect="auto", cmap=cm, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_yticks(range(len(techs)), techs); ax.set_xticks([]); ax.set_xlabel(f"Test subgraphs under technique masks (n = {len(rr)}, first {len(rr)} of seed {SEEDS[0]})")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (OI["light"], OI["blue"], OI["verm"], "#000000")],
              labels=["observed despite mask", "inferred after reconstruction", "lost (not reconstructed)", "inferred, not in complete evidence"],
              frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    letter(ax, "b")
    # (c) case study: replayed T1685.005 incident D1_0223 on a time axis
    ax = fig.add_subplot(gs[1, 0:2]); case(ax); letter(ax, "c")
    # (d) FIR against the BH level phi for K samples
    ax = fig.add_subplot(gs[1, 2])
    for K, c, mk in ((1, OI["grey"], "x"), (2, OI["green"], "^"), (5, OI["orange"], "s"), (10, OI["blue"], "o")):
        phis = [0.01, 0.02, 0.05, 0.1, 0.2]
        v = [[s["fir"][f"K{K}_phi{p}"]["fir_mean_all_incidents"] for p in phis] for s in U["seeds"].values()]
        ax.plot(phis, np.mean(v, 0), color=c, marker=mk, ms=3, label=f"K = {K}")
    ax.plot([0, 0.2], [0, 0.2], color=OI["light"], lw=0.8, ls="--"); ax.set_xlabel(r"BH level $\varphi$"); ax.set_ylabel("False-insertion rate (mean per incident)")
    ax.legend(frameon=False); letter(ax, "d")
    save(fig, d, "Fig9_antiforensic_case_study")

def case(ax, iid="D1_0223"):
    f = sorted(glob.glob(f"{os.environ.get('S5_ROOT', '/work/s5')}/cache/replay/{iid}_*_replay.pt"))
    if not f: ax.text(0.5, 0.5, "case not available", ha="center"); return
    ex = torch.load(f[0], weights_only=False)
    from s5.e1_scores import load_samples, from_record, scores
    from s5.e1_metrics import tune_threshold, null_scores
    from forengraph_gen import conformal as C
    seed = SEEDS[0]; rec = load_samples("main", seed, "replay").get((f[0], 20))
    if rec is None: ax.text(0.5, 0.5, "samples not available", ha="center"); return
    sc = from_record(rec); cal = scores("main", seed, "cal"); tau = tune_threshold(cal); null = null_scores(cal)
    pv = C.conformal_pvalues(sc["p_hat"], null); acc = np.zeros(len(pv), bool); inf = ex["informed"]
    if inf.any(): acc[inf] = C.bh_accept(pv[inf], 0.05)
    L = np.log1p(ex["span"]); tsec = lambda u: np.expm1(np.clip(np.asarray(u, float), 0, 1) * L)
    nt = ex["ntype"].numpy(); lanes = {0: "process", 1: "file", 2: "registry", 3: "network", 4: "user", 5: "host", 6: "channel", 7: "placeholder"}
    rng = np.random.default_rng(1); ypos = nt + rng.uniform(-0.35, 0.35, len(nt))
    ot = tsec(ex["otime"].numpy()); s, t = ex["osrc"].numpy(), ex["odst"].numpy()
    for a, b, tt in zip(s[::3], t[::3], ot[::3]): ax.plot([tt, tt], [ypos[a], ypos[b]], color=OI["light"], lw=0.5, zorder=1)
    cand = ex["cand"].numpy(); y = ex["y_slot"].numpy(); tp = tsec(sc["t"])
    miss = (y != ABSENT)
    for (a, b), tt in zip(cand[miss], tsec(ex["y_time"].numpy())[miss]): ax.plot([tt, tt], [ypos[a], ypos[b]], color=OI["verm"], lw=0.6, ls=":", zorder=2)
    hi = (sc["p_hat"] >= tau)
    for (a, b), tt, p in zip(cand[hi], tp[hi], sc["p_hat"][hi]): ax.plot([tt, tt], [ypos[a], ypos[b]], color=OI["blue"], lw=0.5 + 1.5 * p, ls="--", alpha=0.6, zorder=3)
    for (a, b), tt in zip(cand[acc], tp[acc]): ax.plot([tt, tt], [ypos[a], ypos[b]], color=OI["blue"], lw=2.2, zorder=4)
    obs = ~ex["is_ph"].numpy().astype(bool)
    ax.scatter(tsec(ex["ntime"].numpy())[obs], ypos[obs], s=4, color=OI["grey"], zorder=5, lw=0)
    ax.scatter(tsec(ex["ntime"].numpy())[~obs], ypos[~obs], s=7, facecolor="white", edgecolor=OI["blue"], lw=0.6, zorder=5)
    ax.set_yticks(range(8), [lanes[i] for i in range(8)]); ax.set_xlabel("Seconds from the first event of the subgraph"); ax.set_xscale("symlog", linthresh=1); ax.set_xlim(left=0)
    ax.legend(handles=[Line2D([], [], color=OI["light"], lw=1, label="observed edge (1 in 3 drawn)"), Line2D([], [], color=OI["verm"], ls=":", lw=1, label="removed by the replayed clearing (truth)"),
                       Line2D([], [], color=OI["blue"], ls="--", lw=1, label=f"inferred, p >= {tau:.1f} (width = p)"), Line2D([], [], color=OI["blue"], lw=2.2, label="inferred and accepted (BH, 0.05)"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=OI["blue"], ms=3, label="inferred node (placeholder)")],
              frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.32))

# ------------------------------------------------------------------ Fig. 10
def fig10(S, Lg, M, d):
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 125 * MM)); fig.subplots_adjust(wspace=0.45, hspace=0.75); axs = axs.ravel()
    ax = axs[0]; at = Lg["attacks"]; ks = list(at)
    ax.barh(range(len(ks)), [at[k]["rate"] for k in ks], color=OI["blue"]); ax.set_yticks(range(len(ks)), [k.replace("_", " ") for k in ks]); ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    sm = Lg["summary"]; ax.set_xlabel(f"Tamper-detection rate (500 trials)\nappend {sm['append_s_per_1000'][0] * 1000:.1f} ms, verify {sm['verify_s_per_1000'][0] * 1000:.1f} ms per 1,000 items;\n{sm['bytes_per_entry'][0]:.0f} B per item")
    letter(ax, "a")
    ax = axs[1]; items = []
    for mod in ("E1", "E2", "E3"):
        for k, v in (M or {}).get(mod, {}).items():
            if isinstance(v, list) and v and "auc" in v[0]: items.append((f"{mod} {k}", [x["auc"] for x in v]))
    for i, (lab, v) in enumerate(items):
        ax.bar(i, np.mean(v), color=OI["blue"] if "AttrGEN" in lab or "main" in lab else OI["orange"], yerr=np.std(v, ddof=1) if len(v) > 1 else None, error_kw={"lw": 0.8})
    ax.axhline(0.5, color="black", ls=":", lw=1); ax.set_xticks(range(len(items)), [l.replace("main", "ForenGraph-GEN").replace("abl_no_cond", "unconditioned").replace("AttrGEN", "ForenGraph-GEN") for l, _ in items], rotation=40, ha="right")
    ax.set_ylim(0.3, 0.8); ax.set_ylabel("Membership-inference ROC-AUC"); letter(ax, "b")
    dcr = (M or {}).get("E2", {}).get("DCR")
    if dcr: ax.text(0.98, 0.97, f"E2 DCR (median): reconstructed {dcr['reconstructed_median']:.2f},\nreal test {dcr['real_median']:.2f}; exact copies {100 * dcr['share_exact_copies_reconstructed']:.1f}%",
                    transform=ax.transAxes, ha="right", va="top")
    ax = axs[2]; rows = pickle.load(open(f"{OUT}/results/e1_rows.pkl", "rb"))["main"]
    dep, tot = collections.Counter(), collections.Counter()
    for r in rows:
        for t in r["F_rec_set"]: tot[t] += 1; dep[t] += t not in r["F_deg_set"]
    ts = [t for t, _ in tot.most_common(10)]
    ax.barh(range(len(ts)), [dep[t] / tot[t] for t in ts], color=OI["blue"]); ax.set_yticks(range(len(ts)), ts); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Share of findings resting on inferred edges"); letter(ax, "c")
    ax = axs[3]; c = S["cost"]["sec_per_subgraph"]
    Ss = sorted(int(k) for k in c); ax.plot(Ss, [c[str(k)]["median_s"] for k in Ss], color=OI["blue"], marker="o", ms=3, label="sampling, K = 10")
    tr = S["cost"]["train_s_per_epoch"]
    ax.set_xlabel(f"Reverse steps S\n(training {tr.get('main', float('nan')) / 60:.1f} min per epoch)"); ax.set_ylabel("Median seconds per subgraph"); ax.legend(frameon=False, loc="upper left")
    letter(ax, "d")
    save(fig, d, "Fig10_provenance_privacy_explanation_cost")

def figS5(S, d):
    c = S["cost"]; fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 52 * MM)); fig.subplots_adjust(wspace=0.45)
    Ks = [1, 2, 5, 10]; Ss = [5, 10, 20, 50]
    for ax, key, lab, L in ((axs[0], "edge_f1", "Edge F1", "a"), (axs[1], "mrr", "MRR", "b")):
        ax.plot(Ks, [c[f"K{k}"][key] for k in Ks], color=OI["blue"], marker="o", ms=3, label="against K (S = 20)")
        ax.plot(Ss, [c[f"S{k}"][key] for k in Ss], color=OI["verm"], marker="s", ms=3, ls="--", label="against S (K = 10)")
        ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]); ax.set_xlabel("K or S"); ax.set_ylabel(lab)
        ax.set_ylim(0, None); letter(ax, L)
    axs[0].legend(frameon=False, loc="lower right")
    ax = axs[2]; ax.plot(Ks, [c[f"K{k}"]["crps"] for k in Ks], color=OI["blue"], marker="o", ms=3)
    ax.set_xscale("log"); ax.set_xticks(Ks, [str(k) for k in Ks]); ax.set_xlabel("Samples K (S = 20)"); ax.set_ylabel("Edge-time CRPS"); ax.set_ylim(0, None); letter(ax, "c")
    save(fig, d, "FigS5_sampling_K_S")

def figS6(E23, d):
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 66 * MM)); fig.subplots_adjust(wspace=0.35)
    for ax, mod, L in ((axs[0], "E2", "a"), (axs[1], "E3", "b")):
        seeds = E23[mod]["seeds"]; fams = list(next(iter(seeds.values()))["per_family"].keys())
        rows = {"ForenGraph-GEN": [float(np.mean([seeds[s]["per_family"][f]["nrmse"] for s in seeds])) for f in fams]}
        sd = [float(np.std([seeds[s]["per_family"][f]["nrmse"] for s in seeds])) for f in fams]
        for b, v in E23[mod]["recon"].get("per_family", {}).items(): rows[b] = [v.get(f, np.nan) for f in fams]
        cols = [OI["blue"], OI["grey"], OI["green"], OI["orange"], OI["pink"]]; hat = ["", "//", "..", "xx", "\\\\"]
        w = 0.8 / len(rows); x = np.arange(len(fams))
        for i, (n, v) in enumerate(rows.items()):
            ax.bar(x + (i - (len(rows) - 1) / 2) * w, v, w * 0.9, color=cols[i % 5], hatch=hat[i % 5], edgecolor="white", linewidth=0.3, label=n,
                   yerr=sd if i == 0 else None, error_kw={"lw": 0.8, "capsize": 1.5})
        ax.set_xticks(x, fams, rotation=20, ha="right"); ax.set_ylabel(f"{mod} nRMSE (training-SD units)")
        if len(rows) > 1: ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.04))
        if mod == "E2": ax.set_yscale("log")
        letter(ax, L)
    save(fig, d, "FigS6_E2_E3_per_family")

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/figs"; os.makedirs(d, exist_ok=True)
    S = R("summary.json"); U = R("e1_uq.json"); E23 = R("e23.json"); G = R("gap_tamper.json"); Lg = R("ledger_bench.json"); M = R("memo.json")
    fig7(S, E23, d)
    if U: fig8(S, U, d); fig9(S, G, U, d)
    fig10(S, Lg, M, d); figS5(S, d); figS6(E23, d); print("figures saved", d, flush=True)

if __name__ == "__main__":
    main()
