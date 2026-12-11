# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 1 - Conceptual diagram of ForenGraph-GEN (R3 diagram 1). Usage: python3 fig1_conceptual.py <out_dir>"""
import sys
from fgdraw import *

W, H = 160, 100
fig, ax = canvas(W, H)

legend_row(ax, 2.0, 97.2, [("obs_node", "observed node"), ("obs_edge", "observed edge"), ("inf_node", "inferred node"),
                           ("inf_edge", "inferred edge"), ("gap", "missing (gap)"), ("adv", "attack or collection failure")], gap=2.6)

bw, gx = 30.0, 12.0
xs = [2 + i * (bw + gx) for i in range(4)]
y1, h1 = 62.0, 31.0
y2, h2 = 20.0, 33.0

# ---- row 1 (left to right)
box(ax, xs[0], y1, bw, h1, "Malware incident",
    "Windows endpoint;\nattack steps from root\ncause to impact (e.g.,\nexecution, persistence,\nimpact)")
box(ax, xs[1], y1, bw, h1, "Artefacts in three\nmodalities",
    "E1 host telemetry:\nSysmon, Security,\nPowerShell, System logs\nE2 volatile memory:\nVolatility plugin groups\nE3 static file:\nPE structure")
box(ax, xs[2], y1, bw, h1, "Anti-forensic action\nor collection failure",
    "ATT&CK v20.1 Defense\nImpairment (TA0112) or\nStealth (TA0005), or\nbenign collection loss;\ndestroys, suppresses,\nhides or alters", ec=ADV, fc=pale(ADV, 0.85), lw=LW_THICK)
box(ax, xs[3], y1, bw, h1, "Evidence graph and\ngap/tamper mask", None, ec=OBS, title_top=True)
text(ax, xs[3] + bw / 2, y1 + h1 - 9.6, r"$G_{\mathrm{obs}}$ with mask $m$", size=FS)
gx0, gy0 = xs[3] + 2.0, y1 + 1.6
P = (gx0 + 3.2, gy0 + 9.5); Fn = (gx0 + 11.0, gy0 + 14.0); R = (gx0 + 11.0, gy0 + 4.6); Nn = (gx0 + 3.2, gy0 + 2.4)
G1 = (gx0 + 21.4, gy0 + 13.2); G2 = (gx0 + 21.4, gy0 + 4.6)
ax.add_patch(FancyBboxPatch((gx0 + 17.6, gy0 + 1.2), 7.6, 15.6, boxstyle="round,pad=0,rounding_size=1.0",
                            ec=GREY, fc="white", lw=LW, ls=(0, (1, 1)), zorder=5))
for a, b in [(P, Fn), (P, R), (P, Nn)]: edge(ax, a, b, "obs", r=1.8)
edge(ax, Fn, G1, "gap", r=1.8); edge(ax, R, G2, "gap", r=1.8)
for p_, t_ in [(P, "P"), (Fn, "F"), (R, "R"), (Nn, "N")]: node(ax, *p_, r=1.8, kind="obs", ntype=t_)
for p_ in (G1, G2): node(ax, *p_, r=1.8, kind="gap")

# ---- row 2 (right to left)
box(ax, xs[3], y2, bw, h2, "ForenGraph-GEN\nreconstruction",
    "graph diffusion\nconditioned on mask\nand technique; K = 10\ncompletions of nodes,\nedges, edge times\nand attributes", ec=INF, lw=LW_THICK)
for k, off in enumerate((2.0, 1.0, 0.0)):
    ax.add_patch(FancyBboxPatch((xs[3] + 18.0 + off, y2 + 1.4 + off), 8.5, 4.6, boxstyle="round,pad=0,rounding_size=0.8",
                                ec=INF, fc="white", lw=LW, ls=(0, (2, 1)), hatch="//////" if k == 2 else None, zorder=5 + k))
text(ax, xs[3] + 9.0, y2 + 3.9, "K samples", size=FS, color=INF)

box(ax, xs[2], y2, bw, h2, "Reconstructed\nevidence", None, ec=INF, ls=(0, (3, 1.5)), title_top=True)
text(ax, xs[2] + bw / 2, y2 + h2 - 8.6, "labelled inferred; with\nprobability, set, ledger", size=FS, va="top")
hx0, hy0 = xs[2] + 2.0, y2 + 1.2
P2 = (hx0 + 3.2, hy0 + 8.0); F2 = (hx0 + 11.0, hy0 + 12.0); R2 = (hx0 + 11.0, hy0 + 3.6)
I1 = (hx0 + 21.6, hy0 + 12.0); I2 = (hx0 + 21.6, hy0 + 3.6)
for a, b in [(P2, F2), (P2, R2)]: edge(ax, a, b, "obs", r=1.8)
edge(ax, F2, I1, "inf", r=1.8); edge(ax, R2, I2, "inf", r=1.8)
for p_, t_ in [(P2, "P"), (F2, "F"), (R2, "R")]: node(ax, *p_, r=1.8, kind="obs", ntype=t_)
node(ax, *I1, r=1.8, kind="inf"); node(ax, *I2, r=1.8, kind="inf")
text(ax, hx0 + 15.8, hy0 + 15.4, r"$\hat{p}$ = 0.91", size=FS, color=INF)
text(ax, hx0 + 15.8, hy0 + 7.0, r"$\hat{p}$ = 0.62", size=FS, color=INF)

box(ax, xs[1], y2, bw, h2, "Findings",
    "detection, ATT&CK v20.1\ntechnique, family,\nattack path, timeline;\neach with calibrated\nconfidence, stability\nor abstention")
box(ax, xs[0], y2, bw, h2, "Forensic report",
    "observed and inferred\nevidence kept apart;\nabstentions stated;\nledger reference and\nverification result", lw=LW_THICK)

def harrow(xa, xb, y, label):
    arrow(ax, (xa, y), (xb, y), label=label, lpos=0.5, loff=(0, 4.0), lsize=FS, lcolor=GREY)

ym1, ym2 = y1 + h1 / 2, y2 + h2 / 2
harrow(xs[0] + bw + 0.6, xs[1] - 0.6, ym1, "leaves")
harrow(xs[1] + bw + 0.6, xs[2] - 0.6, ym1, "degraded\nby")
harrow(xs[2] + bw + 0.6, xs[3] - 0.6, ym1, "yields")
arrow(ax, (xs[3] + bw / 2, y1 - 0.6), (xs[3] + bw / 2, y2 + h2 + 0.6), label="conditions", lpos=0.5, loff=(-1.5, 0),
      lha="right", lcolor=GREY)
harrow(xs[3] - 0.6, xs[2] + bw + 0.6, ym2, "draws")
harrow(xs[2] - 0.6, xs[1] + bw + 0.6, ym2, "feed")
harrow(xs[1] - 0.6, xs[0] + bw + 0.6, ym2, "reported\nin")

by, bhh = 1.5, 12.5
text(ax, 2.0, by + bhh + 2.3, "Cross-cutting concepts, applied at every step above", size=FS, weight="bold", ha="left")
cw = (156 - 3 * 2.0) / 4
items = [("Integrity", "SHA-256 digests; hash-chained\nledger; Merkle batch roots", CTRL),
         ("Provenance", "every acquire, build, mask,\nreconstruct and report logged", BLUE),
         ("Uncertainty", "probabilities, conformal sets\nand intervals; abstention", UNC),
         ("Privacy", "keyed pseudonymisation;\nminimisation; access log", PRIV)]
for i, (t_, b_, c_) in enumerate(items):
    box(ax, 2 + i * (cw + 2.0), by, cw, bhh, t_, b_, ec=c_, fc=pale(c_, 0.86))

save(fig, "Fig1_conceptual_model", sys.argv[1] if len(sys.argv) > 1 else "out")
