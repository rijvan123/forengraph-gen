# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 6 - Process flow (R3 diagram 6): incident trigger -> acquisition -> integrity check -> evidence-graph
construction -> gap/tamper detection -> mask construction -> graph reconstruction (K samples) -> uncertainty gate ->
downstream analysis -> finding stability and conformal gate -> report (observed vs inferred) -> retention or disposal;
drift monitor -> retraining loop. Each step carries the standard or legal clause it implements (verified 8 Dec 2026
against the contents pages of ISO/IEC 27037:2012, ISO/IEC 27042:2015 and NIST SP 800-86, the CSF 2.0 subcategories
quoted in NIST SP 800-61r3, GDPR Art. 25, DPDP Act 2023 s.8, BSA 2023 s.63 and FRE 702).
Usage: python3 fig6_process_flow.py <out_dir>"""
import sys
from fgdraw import *

W, H = 160, 132
fig, ax = canvas(W, H)
CHECK = []
SLOT = [16.0, 47.5, 79.0, 110.5, 142.0]          # x centres of the five columns
BW, BH = 27.0, 12.0                               # process box
DW, DH = 25.0, 15.0                               # decision diamond
YA, YB, YC, YD = 108.0, 74.0, 40.0, 11.5          # lane centres
TAG = "#3D3D3D"
INF_LS = (0, (2.6, 1.4))


def pbox(xc, yc, s, w=BW, h=BH, ledger=False, ec=BLACK, fc="white", ls="-", hatch=None, terminal=False, lw=LW):
    r = h / 2 if terminal else 1.0
    box(ax, xc - w / 2, yc - h / 2, w, h, None, None, ec=ec, fc=fc, ls=ls, hatch=hatch, r=r, lw=lw, z=3)
    t = text(ax, xc, yc, s, size=FS, z=6, ls=1.1)
    if hatch:   # keep text legible on hatched (inferred) boxes
        t.set_bbox(dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    CHECK.append((t, w - (4.0 if terminal else 1.2)))
    if ledger:
        bx, by = xc + w / 2 - 1.6, yc + h / 2 - 1.6
        ax.add_patch(Rectangle((bx - 1.7, by - 1.7), 3.4, 3.4, ec=GREEN, fc=GREEN, lw=1.0, zorder=7))
        text(ax, bx, by - 0.05, "L", size=FS, weight="bold", color="white", z=8)
    return (xc, yc, w, h)


def tag(xc, y, s, w=30.0):
    t = text(ax, xc, y, s, size=FS, style="italic", color=TAG, va="top", z=6, ls=1.05)
    CHECK.append((t, w))


def dia(xc, yc, s):
    diamond(ax, xc, yc, DW, DH, s, fc=pale(YELLOW, 0.55))
    return (xc, yc, DW, DH)


def A(p1, p2, **kw):
    kw.setdefault("lw", LW_THICK); kw.setdefault("head", 2.3)
    return arrow(ax, p1, p2, **kw)


def L(pts, color=BLACK, lw=LW_THICK, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=4, solid_joinstyle="miter", solid_capstyle="butt")


def lab(x, y, s, ha="center", color=BLACK):
    text(ax, x, y, s, size=FS, style="italic", ha=ha, color=color, z=7)


# ---------------- lane A: acquire and preserve (left to right) ----------------
a1 = pbox(SLOT[0], YA, "Incident\ntrigger", terminal=True, fc=pale(GREY, 0.85))
a2 = pbox(SLOT[1], YA, "Acquisition;\nSHA-256 at collection", ledger=True, ec=OBS, fc=pale(OBS, 0.9))
a3 = dia(SLOT[2], YA, "digest\nmatches?")
a4 = pbox(SLOT[3], YA, "Evidence-graph\nconstruction; identi-\nfiers pseudonymised", ledger=True, ec=OBS, fc=pale(OBS, 0.9), h=13.5)
a5 = dia(SLOT[4], YA, "gaps or\ntampering?")
tag(SLOT[0], YA - BH / 2 - 1.2, "CSF DE.AE-08")
tag(SLOT[1], YA - BH / 2 - 1.2, "27037 §5.4.3–5.4.4;\n800-86 §3.1.2")
tag(SLOT[2], YA - DH / 2 - 1.2, "27037 §5.4.5, §6.1")
tag(SLOT[3], YA - 13.5 / 2 - 1.2, "800-86 §3.2; 27042 §6;\nGDPR Art. 25(1)")
t = text(ax, SLOT[4] + 1.6, YA - DH / 2 - 1.0, "CSF\nRS.AN-07", size=FS, style="italic", color=TAG, va="top", ha="left", z=6, ls=1.05)
A((a1[0] + a1[2] / 2, YA), (a2[0] - BW / 2, YA))
A((a2[0] + BW / 2, YA), (a3[0] - DW / 2, YA))
A((a3[0] + DW / 2, YA), (a4[0] - BW / 2, YA)); lab((a3[0] + DW / 2 + a4[0] - BW / 2) / 2, YA + 2.2, "yes")
A((a4[0] + BW / 2, YA), (a5[0] - DW / 2, YA))
# integrity failure: quarantine and re-acquire (loop back to acquisition)
qy = YA + 15.5
pbox(SLOT[2], qy, "Quarantine;\nre-acquire", w=24.0, h=9.0, ec=VERMIL, fc=pale(VERMIL, 0.92))
A((SLOT[2], YA + DH / 2), (SLOT[2], qy - 4.5), lw=LW); lab(SLOT[2] + 2.6, YA + DH / 2 + 2.3, "no", ha="left")
L([(SLOT[2] - 12.0, qy), (SLOT[1], qy), (SLOT[1], YA + BH / 2 + 1.0)], lw=LW)
A((SLOT[1], YA + BH / 2 + 1.2), (SLOT[1], YA + BH / 2), lw=LW)

# ---------------- lane B: reconstruct (left to right, after a return from the end of lane A) ----------------
ycor = (YA - DH / 2 - 7.6 + YB + BH / 2) / 2 + 0.6      # corridor between lanes A and B
L([(SLOT[4], YA - DH / 2), (SLOT[4], ycor), (SLOT[0], ycor), (SLOT[0], YB + BH / 2 + 1.0)])
A((SLOT[0], YB + BH / 2 + 1.2), (SLOT[0], YB + BH / 2))
lab(SLOT[4] + 2.2, ycor + 2.6, "yes", ha="left")
b1 = pbox(SLOT[0], YB, "Mask construction;\ntechnique\nhypothesis $c$", ledger=True, ec=ORANGE, fc=pale(ORANGE, 0.9), h=13.5)
b2 = pbox(SLOT[1], YB, "Graph reconstruc-\ntion ($K$ samples)", ledger=True, ec=ORANGE, fc=pale(ORANGE, 0.9))
b3 = dia(SLOT[2], YB, "within\nthreshold?")
yb_u, yb_l = YB + 6.0, YB - 6.0
b4a = pbox(SLOT[3], yb_u, "use: labelled\ninferred", h=8.6, ec=INF, ls=INF_LS, hatch="//////", fc="white")
b4b = pbox(SLOT[3], yb_l, "abstain: 'not\nreconstructable'", h=8.6, ec=GREY, ls=(0, (1.5, 1.2)))
tag(SLOT[0], YB - 13.5 / 2 - 1.2, "27042 §8.3")
tag(SLOT[1] + 3.2, YB - BH / 2 - 1.2, "27042 §5.3, §6.3", w=24.0)
tag(SLOT[2], YB - DH / 2 - 1.2, "27042 §5.5;\nFRE 702(b)")
A((SLOT[0] + BW / 2, YB), (SLOT[1] - BW / 2, YB))
A((SLOT[1] + BW / 2, YB), (SLOT[2] - DW / 2, YB), color=INF, ls=INF_LS)
L([(SLOT[2] + DW / 2, YB), (SLOT[2] + DW / 2 + 1.6, YB), (SLOT[2] + DW / 2 + 1.6, yb_u), (SLOT[3] - BW / 2 - 1.0, yb_u)], color=INF, ls=INF_LS)
A((SLOT[3] - BW / 2 - 1.2, yb_u), (SLOT[3] - BW / 2, yb_u), color=INF)
L([(SLOT[2] + DW / 2 + 1.6, YB), (SLOT[2] + DW / 2 + 1.6, yb_l), (SLOT[3] - BW / 2 - 1.0, yb_l)], lw=LW)
A((SLOT[3] - BW / 2 - 1.2, yb_l), (SLOT[3] - BW / 2, yb_l), lw=LW)
lab(SLOT[2] + DW / 2 + 0.2, yb_u + 2.0, "yes", ha="right"); lab(SLOT[2] + DW / 2 + 0.2, yb_l - 2.1, "no", ha="right")
# both outcomes continue to downstream analysis (lane C, right end)
xm = SLOT[4]
L([(SLOT[3] + BW / 2, yb_u), (xm, yb_u)]); L([(SLOT[3] + BW / 2, yb_l), (xm, yb_l)], lw=LW)
L([(xm, yb_u), (xm, YC + BH / 2 + 4.6 + 1.0)])

# gap/tamper: none found -> analyse observed evidence only (right margin to lane C)
xr = W - 1.2
L([(SLOT[4] + DW / 2, YA), (xr, YA), (xr, YC + 1.0)], lw=LW)
A((xr, YC + 1.0), (SLOT[4] + BW / 2 + 0.6, YC + 1.0), lw=LW)
lab(SLOT[4] + DW / 2 + 0.8, YA + 2.2, "no", ha="left")
t = text(ax, (xm + xr) / 2 + 0.6, YB + 1.0, "none found:\nanalyse\nobserved\nevidence\nonly", size=FS, style="italic", z=6, ls=1.05)

# ---------------- lane C: analyse and report (right to left) ----------------
c1 = pbox(SLOT[4], YC, "Downstream analysis:\ndetection, ATT&CK,\npath, timeline", h=13.5, ec=BLACK, fc=pale(YELLOW, 0.7))
A((xm, YC + BH / 2 + 4.6 + 1.2), (xm, YC + 13.5 / 2))
c2 = dia(SLOT[3], YC, "stable and\ncovered?")
yc_u, yc_l = YC + 6.0, YC - 6.0
c3a = pbox(SLOT[2], yc_u, "automated\nfinding", h=8.6)
c3b = pbox(SLOT[2], yc_l, "analyst\nreview", h=8.6, ec=GREY)
c4 = pbox(SLOT[1], YC, "Report: observed\nand inferred apart", ledger=True, fc=pale(YELLOW, 0.7))
c5 = pbox(SLOT[0], YC, "Retention\nor disposal", terminal=True, fc=pale(SKY, 0.8), ec=SKY)
tag(SLOT[4], YC - 13.5 / 2 - 1.2, "800-86 §3.3;\nCSF RS.AN-03")
tag(SLOT[3], YC - DH / 2 - 1.2, "27042 §8.2;\nFRE 702(d)")
tag(SLOT[1], YC - BH / 2 - 1.2, "800-86 §3.4; 27042 §9;\nBSA s.63(4)")
tag(SLOT[0], YC - BH / 2 - 1.2, "GDPR Art. 25(2);\nDPDP Act s.8(7)")
A((SLOT[4] - BW / 2, YC), (SLOT[3] + DW / 2, YC))
L([(SLOT[3] - DW / 2, YC), (SLOT[3] - DW / 2 - 1.6, YC), (SLOT[3] - DW / 2 - 1.6, yc_u), (SLOT[2] + BW / 2 + 1.0, yc_u)])
A((SLOT[2] + BW / 2 + 1.2, yc_u), (SLOT[2] + BW / 2, yc_u))
L([(SLOT[3] - DW / 2 - 1.6, YC), (SLOT[3] - DW / 2 - 1.6, yc_l), (SLOT[2] + BW / 2 + 1.0, yc_l)], lw=LW)
A((SLOT[2] + BW / 2 + 1.2, yc_l), (SLOT[2] + BW / 2, yc_l), lw=LW)
lab(SLOT[3] - DW / 2 - 0.2, yc_u + 2.0, "yes", ha="left"); lab(SLOT[3] - DW / 2 - 0.2, yc_l - 2.1, "no", ha="left")
xj = SLOT[1] + BW / 2 + 2.2
L([(SLOT[2] - BW / 2, yc_u), (xj, yc_u), (xj, YC + 0.0)]); L([(SLOT[2] - BW / 2, yc_l), (xj, yc_l), (xj, YC)], lw=LW)
A((xj, YC), (SLOT[1] + BW / 2, YC))
A((SLOT[1] - BW / 2, YC), (SLOT[0] + BW / 2, YC))

# ---------------- lane D: drift monitor and retraining loop ----------------
d2 = pbox(SLOT[1], YD, "Drift monitor: cover-\nage, abstention rate,\nscore shift", h=12.6, ec=GREY, fc=pale(GREY, 0.9))
d1 = pbox(SLOT[0], YD, "Retrain and\nrecalibrate", ec=GREY, fc=pale(GREY, 0.9))
t = text(ax, SLOT[1] + BW / 2 + 1.8, YD, "CSF ID.IM-01,\nID.IM-03", size=FS, style="italic", color=TAG, ha="left", z=6, ls=1.05)
A((SLOT[1] + 7.0, YC - BH / 2 - 8.6), (SLOT[1] + 7.0, YD + 12.6 / 2), lw=LW, color=GREY)
A((SLOT[1] - BW / 2, YD), (SLOT[0] + BW / 2, YD), lw=LW, color=GREY)
xl = 0.9
ycor2 = (YB - BH / 2 - 7.6 + YC + 13.5 / 2) / 2      # corridor between lanes B and C
XLOOP = SLOT[1] - 11.0
L([(SLOT[0] - BW / 2, YD), (xl, YD), (xl, ycor2), (XLOOP, ycor2), (XLOOP, YB - BH / 2 - 1.0)], lw=LW, color=GREY)
A((XLOOP, YB - BH / 2 - 1.2), (XLOOP, YB - BH / 2), lw=LW, color=GREY)
lab((xl + XLOOP) / 2, ycor2 + 1.9, "retraining loop", color=GREY)

# ---------------- legend ----------------
lx, ly0 = 100.0, YD - 2.0
items = [("ledger", "ledger write (acquire, build graph, mask, reconstruct, report)")]
ax.add_patch(Rectangle((lx, ly0 + 3.4 - 1.7), 3.4, 3.4, ec=GREEN, fc=GREEN, lw=1.0, zorder=7))
text(ax, lx + 1.7, ly0 + 3.4 - 0.05, "L", size=FS, weight="bold", color="white", z=8)
text(ax, lx + 4.6, ly0 + 3.4, "ledger write", ha="left")
ax.plot([lx, lx + 6], [ly0 - 1.0, ly0 - 1.0], color=INF, lw=LW_THICK, ls=INF_LS)
text(ax, lx + 7.2, ly0 - 1.0, "inferred evidence path", ha="left")
text(ax, lx, ly0 - 5.2, "italic: clause implemented", ha="left", style="italic", color=TAG)

fig.canvas.draw()
rend = fig.canvas.get_renderer()
bad = []
for t, wmax in CHECK:
    wmm = t.get_window_extent(renderer=rend).width / fig.dpi / MM
    if wmm > wmax + 1e-6:
        bad.append((t.get_text().replace("\n", " | "), round(wmm, 1), round(wmax, 1)))
for b in bad:
    print("OVERFLOW", b)
save(fig, "Fig6_process_flow", sys.argv[1] if len(sys.argv) > 1 else "out")
print("done; overflows:", len(bad))
