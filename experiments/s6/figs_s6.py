# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/figs_s6.py - the S6 comparison panel of Fig. 7 (Fig. 7c: recovery ratio, edge F1 and TPR at FPR = 1% for
ForenGraph-GEN, the R1/R2 tiers and the reproduced published baselines on E1; PR-AUC at a 1% base rate for the E2
imputation baselines incl. official CSDI; 95% CIs) and Fig. 7 rebuilt with the reproduced baselines added to its
method panels (b, d, e). Same style as s5/figs_s5.py. Every plotted number 'measured'.
Usage: python3 -I scripts/run.py s6.figs_s6 <out_dir>"""
import collections, json, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from s5 import figs_s5 as F
from s5.common import OUT
from s5.e1_metrics import pooled
from s5.analyze_e1 import recovery_ratio, finding_metric
from s6.analyze_s6 import NAMES
OI = F.OI
EXTRA = [("pub_tgn", "#000000", "P"), ("pub_magic", "#7F7F7F", "h")]
ORDER = ["main", "r2_hgt_oneshot", "r2_rgcn", "r2_graphmae", "r2_tgn", "pub_tgn", "pub_magic", "r1_cn", "r1_aa", "r1_lastseen"]
COL = dict([(m, c) for m, c, _ in F.METH] + [(m, c) for m, c, _ in EXTRA])

def fig7c(S6, d):
    E1 = S6["e1"]; ms = [m for m in ORDER if m in E1]
    fig, axs = plt.subplots(1, 4, figsize=(180 * F.MM, 62 * F.MM), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]}); fig.subplots_adjust(wspace=0.35)
    lab = lambda m: NAMES[m] + (" *" if m.startswith("pub_") else "")
    for k, (key, xl) in enumerate((("edge_f1", "Edge F1 (E1, all masks)"), ("R", "Recovery ratio R (E1 findings)"), ("tpr", "TPR at FPR = 1% (E1 slots)"))):
        ax = axs[k]
        for i, m in enumerate(ms):
            if key == "tpr":
                sr = E1[m].get("slot_roc")
                if not sr: continue
                v, ci = sr["tpr_fpr1"], sr["tpr_fpr1_ci"]
            else:
                a = E1[m]["all"]; v = a["mean"][key]; ci = a["ci"].get(key, [v, v])
            ax.barh(i, np.nan_to_num(v), color={"pub_tgn": "#FFFFFF", "pub_magic": "#BFBFBF"}.get(m, COL[m]), xerr=F.ci_err(np.nan_to_num(v), np.nan_to_num(ci)), error_kw={"lw": 0.8, "capsize": 1.5},
                    hatch="////" if m.startswith("pub_") else None, edgecolor="white" if not m.startswith("pub_") else "black", lw=0.4)
        ax.set_yticks(range(len(ms)), [lab(m) for m in ms] if k == 0 else [""] * len(ms)); ax.invert_yaxis(); ax.set_xlabel(xl)
        if key == "R": ax.axvline(0, color="black", lw=0.8)
        F.letter(ax, ["c", "", "", ""][k] if k == 0 else "")
    ax = axs[3]; E2 = S6.get("e2")
    if E2:
        s5 = E2["S5"]; g = s5["ForenGraph-GEN_detect"]
        bars = [("complete evidence", g["prauc1_full"], OI["light"]), ("degraded (native NaN)", g["prauc1_deg"], OI["verm"]),
                ("train mean", s5["detect"]["train mean"]["prauc1"], OI["grey"]), ("kNN (k = 5)", s5["detect"]["kNN (k = 5)"]["prauc1"], OI["sky"]),
                ("MICE", s5["detect"]["MICE"]["prauc1"], OI["green"]), ("CSDI-style (S5)", s5["detect"]["CSDI-style diffusion"]["prauc1"], OI["orange"]),
                ("CSDI (official) *", E2["CSDI (official code)"]["prauc1"], "#FFFFFF"), ("ForenGraph-GEN", g["prauc1_rec"], OI["blue"])]
        for i, (n, v, c) in enumerate(bars):
            ax.barh(i, v, color=c, hatch="////" if "*" in n else None, edgecolor="black" if "*" in n else "white", lw=0.4)
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=6)
        ax.set_yticks(range(len(bars)), [b[0] for b in bars]); ax.yaxis.tick_right(); ax.invert_yaxis()
        lo = min(b[1] for b in bars); ax.set_xlim(max(0, lo - 0.08), 1.06); ax.set_xlabel("PR-AUC at 1% base rate (E2 memory)")
    fig.text(0.01, -0.13, "* hatched: reproduced from the official code on the same data and protocol", fontsize=6)
    F.save(fig, d, "Fig7c_comparison_panel")

def by_setting(rows):
    bs = collections.defaultdict(list)
    for r in rows: bs[f'{r["family"]}@{r["rate"]}'].append(r)
    return {k: {**pooled(v), "R": recovery_ratio(v), "finding_f1_rec": finding_metric(v, "rec"), "n": len(v)} for k, v in bs.items()}

def fig7_full(S6, d):
    S = F.R("summary.json"); E23 = F.R("e23.json"); rows = pickle.load(open(f"{OUT}/results/s6_e1_rows.pkl", "rb"))
    for m, _, _ in EXTRA:
        if m in S6["e1"]: S["methods"][m] = {"name": NAMES[m], "all": S6["e1"][m]["all"], "by_setting": by_setting(rows[m])}
    F.METH = F.METH + [x for x in EXTRA if x[0] in S6["e1"]]; F.NAMES = NAMES
    F.fig7(S, E23, d)
    os.replace(f"{d}/Fig7_degradation_reconstruction_comparison.pdf", f"{d}/Fig7_degradation_reconstruction_comparison_S6.pdf")
    for ext in ("eps", "png", "tiff"): os.replace(f"{d}/Fig7_degradation_reconstruction_comparison.{ext}", f"{d}/Fig7_degradation_reconstruction_comparison_S6.{ext}")

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/figs_s6"; os.makedirs(d, exist_ok=True)
    S6 = json.load(open(f"{OUT}/results/s6_summary.json"))
    fig7c(S6, d); fig7_full(S6, d); print("figures saved", d)

if __name__ == "__main__":
    main()
