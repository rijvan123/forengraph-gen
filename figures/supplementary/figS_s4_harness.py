# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""figS_s4_harness.py - S4 diagnostic figure (candidate Supplementary figure): a, D1 incidents per first-event year by
split; b, E1 subgraph sizes under the S2 rule; c, missingness-leakage check (ROC-AUC, DeLong 95% CI); d, measured
K = 10 x S = 50 sampling time per subgraph against the S0 estimate. Okabe-Ito colours with hatching and marker-shape
redundancy; Liberation Sans (Arial metrics). Usage: python3 -I figs/figS_s4_harness.py <s4_root> <out_prefix>"""
import csv, json, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
OI = {"blue": "#0072B2", "verm": "#D55E00", "green": "#009E73", "purple": "#CC79A7", "grey": "#595959"}
root, outp = sys.argv[1:3]
rows = [r for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
bud = json.load(open(f"{root}/logs/budget_s5.json")); leak = json.load(open(f"{root}/logs/leakage_check.json"))
fig, ax = plt.subplots(2, 2, figsize=(160 / 25.4, 110 / 25.4), constrained_layout=True)
# a
years = sorted({r["first_event_utc"][:4] for r in rows}); bottom = np.zeros(len(years))
for sp, col, hat in (("train", OI["blue"], ""), ("val", OI["purple"], "////"), ("cal", OI["green"], "\\\\\\\\"), ("test", OI["verm"], "xxxx")):
    c = collections.Counter(r["first_event_utc"][:4] for r in rows if r["split"] == sp); v = np.array([c.get(y, 0) for y in years])
    ax[0, 0].bar(years, v, bottom=bottom, color=col, edgecolor="white", linewidth=0.6, hatch=hat, label=f"{sp} ({v.sum()})"); bottom += v
ax[0, 0].set_ylabel("Incidents (D1)"); ax[0, 0].set_xlabel("Year of first event"); ax[0, 0].legend(frameon=False, fontsize=6.5)
# b
import importlib.util, os, sys as _s
_s.path.insert(0, root)
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
sizes = []
for r in rows:
    nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz")
    sizes += [len(v) for v in split_subgraphs(nodes, dedup(ev, np.ones(len(ev["t"]), bool)))[0]]
ax[0, 1].hist(sizes, bins=np.logspace(0, np.log10(2000), 30), color=OI["blue"], edgecolor="white", linewidth=0.5)
ax[0, 1].set_xscale("log"); ax[0, 1].axvline(2000, color=OI["grey"], ls="--", lw=1); ax[0, 1].text(1900, ax[0, 1].get_ylim()[1] * 0.9, "cap 2,000", ha="right", fontsize=6.5)
ax[0, 1].set_xlabel("Nodes per subgraph"); ax[0, 1].set_ylabel(f"Subgraphs (n = {len(sizes):,})")
# c
items = [("E1 per-channel/type footprint", leak["e1"]["matched_full_footprint"]), ("E1 composition only", leak["e1"]["composition_only"]),
         ("E1 composition-free mask", leak["e1"]["matched"]), ("E1 composition-matched cohort", leak["e1"]["matched_cohort"]),
         ("E1 positive control", leak["e1"]["positive_control"]), ("E2 matched masks", leak["e2"]["matched"]), ("E2 positive control", leak["e2"]["positive_control"])]
for i, (name, d) in enumerate(items):
    ctrl = "control" in name
    ax[1, 0].errorbar(d["auc"], i, xerr=[[d["auc"] - d["ci_lo"]], [d["ci_hi"] - d["auc"]]], fmt="s" if ctrl else "o", ms=4,
                      color=OI["verm"] if ctrl else OI["blue"], capsize=2, lw=1)
ax[1, 0].axvspan(0.45, 0.55, color="#E6E6E6", zorder=0); ax[1, 0].axvline(0.5, color=OI["grey"], lw=1, ls="--")
ax[1, 0].set_yticks(range(len(items))); ax[1, 0].set_yticklabels([n for n, _ in items]); ax[1, 0].invert_yaxis()
ax[1, 0].set_xlabel("Mask-only ROC-AUC (DeLong 95% CI)"); ax[1, 0].set_xlim(0.38, 1.02)
# d
T = bud["timing"]; x = [t["subgraph_nodes"] for t in T]; y = [t["sample_K10_S50_s_projected"] for t in T]
ax[1, 1].plot(x, y, "-o", color=OI["blue"], lw=1.5, ms=4, label="measured (S4)")
ax[1, 1].plot([2000], [27], "D", color=OI["verm"], ms=5, label="S0 estimate"); ax[1, 1].set_xlabel("Nodes per subgraph")
ax[1, 1].set_ylabel("Seconds per subgraph (K = 10, S = 50)"); ax[1, 1].legend(frameon=False, fontsize=6.5); ax[1, 1].set_ylim(0, None)
for a, l in zip(ax.flat, "abcd"): a.text(-0.16, 1.04, l, transform=a.transAxes, fontweight="bold", fontsize=9)
for ext in ("pdf", "eps", "png", "tiff"): fig.savefig(f"{outp}.{ext}", dpi=300)
print("ok", len(sizes))
