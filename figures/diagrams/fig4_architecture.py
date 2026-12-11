# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 4 - Layered architecture (R3 diagram 4): L1 acquisition, graph construction and gap/tamper detection;
L2 preservation; L3 privacy; L4 reconstruction; L5 forensic analytics and reporting. Side planes: standards
(ISO/IEC 27037:2012, ISO/IEC 27042:2015, NIST SP 800-86, NIST SP 800-61r3) and admissibility (FRE 702 and Daubert;
Bharatiya Sakshya Adhiniyam 2023, s.63). Every interface is labelled with the artefact it passes.
Usage: python3 fig4_architecture.py <out_dir>"""
import sys
from fgdraw import *

W, H = 160, 140
fig, ax = canvas(W, H)
CHECK = []                                   # (text artist, available width in mm) - verified before saving


def mod(x, y, w, h, s, ec=BLACK, fc="white"):
    box(ax, x, y, w, h, None, None, ec=ec, fc=fc, lw=LW, r=0.8, z=4)
    t = text(ax, x + w / 2, y + h / 2, s, size=FS, z=6, ls=1.1)
    CHECK.append((t, w - 0.8))


def auto_row(x0, total, y, h, items, gap=1.4, **kw):
    """Lay out modules in one row: each gets its text width plus an equal share of the spare width."""
    need = [text_width_mm(ax, s, ls=1.1) + 1.6 for s in items]
    spare = total - gap * (len(items) - 1) - sum(need)
    assert spare >= 0, (items, round(spare, 1))
    x = x0
    for s, nw in zip(items, need):
        w = nw + spare / len(items)
        mod(x, y, w, h, s, **kw); x += w + gap


# ---------------- geometry ----------------
SX0, SX1 = 25.0, 131.0          # layer stack
MX0, MW = SX0 + 1.2, SX1 - SX0 - 2.4
BUS = 133.2                      # ledger bus
LP = (0.6, 23.6)                 # left plane (x0, w)
RP = (135.4, 23.6)               # right plane (x0, w)
RH = 7.0                         # two-line module height
TH = 4.4                         # layer title band
G = 7.6                          # gap between layers (interface labels)
spec = [  # name, number of module rows, edge colour, fill, title
    ("L1", 2, OBS, pale(OBS, 0.88), "L1 Acquisition, graph construction, gap and tamper detection"),
    ("L2", 2, CTRL, pale(CTRL, 0.86), "L2 Preservation"),
    ("L3", 1, SKY, pale(SKY, 0.80), "L3 Privacy"),
    ("L4", 2, ORANGE, pale(ORANGE, 0.82), "L4 Reconstruction"),
    ("L5", 2, BLACK, pale(YELLOW, 0.62), "L5 Forensic analytics and reporting"),
]
layers = {}
y = 6.0
for k, nrow, ec, fc, title in spec:
    h = TH + nrow * RH + (nrow - 1) * 1.2 + 1.3
    layers[k] = (y, h)
    box(ax, SX0, y, SX1 - SX0, h, None, None, ec=ec, fc=fc, lw=LW_THICK, r=1.2, z=2)
    text(ax, SX0 + 1.4, y + h - TH / 2 - 0.15, title, size=FS_T, weight="bold", ha="left", z=6)
    y += h + G
TOP = layers["L5"][0] + layers["L5"][1]


def rows(k):
    y0, h = layers[k]
    top = y0 + h - TH - RH
    return top, top - RH - 1.2      # y of upper and lower module rows


# ---------------- modules ----------------
u, l = rows("L1")
auto_row(MX0, MW, u, RH, ["Event-log parser\n(streaming XML)", "Evidence-graph builder\n(schema v1, 300-s windows)",
                          "Memory-feature\ningest (E2)", "PE-feature\ningest (E3)"])
auto_row(MX0, MW, l, RH, ["Clearing events\n1102 and 104", "Channel silence;\nlogging changes", "Timestamp\ninconsistencies",
                          "Memory cross-view\nmismatch", "Packing\nindicators"], ec=VERMIL, fc=pale(VERMIL, 0.92))
u, l = rows("L2")
auto_row(MX0, MW, u, RH, ["SHA-256\nhashing", "Hash-chained,\nappend-only ledger", "Merkle\nbatch root", "Signed timestamp\n(local key)"])
auto_row(MX0, MW, l, RH, ["Write-once store\n(acquired)", "Separate store\n(derived)", "Access\nlog", "Verification\nwalk"])
u, _ = rows("L3")
auto_row(MX0, MW, u, RH, ["Keyed HMAC-SHA-256\npseudonymisation", "Minimisation", "Retention\ntimer",
                          "GDPR Art. 25;\nDPDP Act 2023, Rules 2025"])
u, l = rows("L4")
auto_row(MX0, MW, u, RH, ["Mask builder\n(type, technique c)", "Subgraph sampler\n(≤ 2,000 nodes)",
                          "Heterogeneous temporal\ngraph denoiser $f_\\theta$", "Strided sampler\n(S ≤ 50, K = 10)"])
auto_row(MX0, MW, l, RH, ["Rule check\n(causality, time)", "Identifiability\ntest", "Conformal\ncalibrator", "Abstention\nrule"])
u, l = rows("L5")
auto_row(MX0, MW, u, RH, ["End-to-end\nfinding heads", "Attack-path\nreconstruction", "Finding\nstability", "Dependence\nexplanations"])
auto_row(MX0, MW, l, RH, ["ATT&CK v20.1\nmapping", "Timeline", "Report: observed\nvs inferred", "Analyst\nreferral"])

# ---------------- interfaces (artefact passed between layers) ----------------
AX = SX0 + 4.0


def iface(k_lo, k_hi, label, kind="obs"):
    ya = layers[k_lo][0] + layers[k_lo][1]
    yb = layers[k_hi][0]
    col, ls = (OBS, "-") if kind == "obs" else (INF, (0, (2.6, 1.4)))
    arrow(ax, (AX, ya), (AX, yb), color=col, lw=LW_THICK, ls=ls, head=2.4)
    t = text(ax, AX + 2.6, (ya + yb) / 2, label, size=FS, ha="left", z=6, ls=1.08)
    CHECK.append((t, SX1 - AX - 2.6))


iface("L1", "L2", "acquired items with SHA-256 digests; evidence graphs $G_{\\mathrm{obs}}$ (E1, E2, E3);\n"
                  "gap and tamper mask $m$ with the detector report")
iface("L2", "L3", "verified items and graphs, each with its ledger ID (derived copies only)")
iface("L3", "L4", "pseudonymised $G_{\\mathrm{obs}}$, mask $m$, technique hypothesis $c$")
iface("L4", "L5", "K completed graphs (inferred elements labelled), edge probabilities,\n"
                  "conformal sets and intervals, accept or abstain flags", kind="inf")
arrow(ax, (AX, TOP), (AX, TOP + 4.6), color=BLACK, lw=LW_THICK, head=2.4)
t = text(ax, AX + 2.6, TOP + 2.5, "forensic report: observed and inferred evidence kept apart; analyst referrals", size=FS, ha="left")
CHECK.append((t, SX1 - AX - 2.6))


def ly(k, frac):
    return layers[k][0] + layers[k][1] * frac


# ---------------- ledger bus (writes from L1, L4, L5 into the L2 ledger) ----------------
src = [ly("L1", 0.5), ly("L4", 0.5), ly("L5", 0.5)]
for yk in src:
    ax.plot([SX1, BUS], [yk, yk], color=GREEN, lw=LW_THICK, zorder=3, solid_capstyle="butt")
    ax.add_patch(Circle((SX1, yk), 0.75, ec=GREEN, fc=GREEN, zorder=6))
ax.plot([BUS, BUS], [min(src), max(src)], color=GREEN, lw=LW_THICK, zorder=3, solid_capstyle="butt")
arrow(ax, (BUS, ly("L2", 0.62)), (SX1, ly("L2", 0.62)), color=GREEN, lw=LW_THICK, head=2.4)


# ---------------- side planes ----------------
def plane(x0, w, title):
    yb = layers["L1"][0]
    ax.add_patch(Rectangle((x0, yb), w, TOP - yb, ec=GREY, fc="#F2F2F2", lw=LW, zorder=1))
    text(ax, x0 + w / 2, TOP + 2.4, title, size=FS_T, weight="bold")


def entry(x0, w, ya, yb, s, links=()):
    box(ax, x0 + 0.8, ya, w - 1.6, yb - ya, None, None, ec=GREY, fc="white", lw=LW, r=0.8, z=4)
    t = text(ax, x0 + w / 2, (ya + yb) / 2, s, size=FS, z=6, ls=1.08)
    CHECK.append((t, w - 2.4))
    for yk in links:   # grey connector to the layer that the entry governs
        if x0 < SX0:
            ax.plot([x0 + w - 0.8, SX0], [yk, yk], color=GREY, lw=LW, zorder=2)
        else:
            ax.plot([x0 + 0.8, SX1], [yk, yk], color=GREY, lw=LW, zorder=2)


plane(*LP, "Standards")
plane(*RP, "Admissibility")
x0, w = LP
entry(x0, w, ly("L1", 0.06), ly("L1", 0.94), "ISO/IEC 27037\n(2012): identify,\ncollect, acquire;\nNIST SP 800-86:\ncollection", links=(ly("L1", 0.5),))
entry(x0, w, ly("L2", 0.06), ly("L2", 0.94), "ISO/IEC 27037:\npreserve;\nNIST SP 800-61r3:\nRS.AN-06, -07", links=(ly("L2", 0.5),))
entry(x0, w, ly("L4", 0.06), ly("L4", 0.94), "ISO/IEC 27042\n(2015): analyse;\nNIST SP 800-86:\nexamination", links=(ly("L4", 0.5),))
entry(x0, w, ly("L5", 0.06), ly("L5", 0.94), "ISO/IEC 27042:\ninterpret;\nNIST SP 800-61r3:\nRS.AN-03", links=(ly("L5", 0.5),))
x0, w = RP
entry(x0, w, ly("L1", 0.06), ly("L1", 0.94), "BSA 2023\ns.63(2)(c): device\noperating properly\n(gap and tamper\nreport)", links=(ly("L1", 0.3),))
entry(x0, w, ly("L2", 0.06), ly("L2", 0.94), "BSA 2023 s.63(4):\ncertificate with\nhash value", links=(ly("L2", 0.3),))
entry(x0, w, ly("L4", 0.04), ly("L5", 0.96), "FRE 702 (2023)\nand Daubert:\nsufficient facts,\nreliable method,\nreliable application,\nknown error rate\n(conformal error\ncontrol, abstention,\nobserved and\ninferred apart)",
      links=(ly("L4", 0.3), ly("L5", 0.3)))

# ---------------- legend ----------------
lx, ly0 = 1.0, 2.2
items = [("line", OBS, "-", "observed evidence"), ("line", INF, (0, (2.6, 1.4)), "inferred evidence"),
         ("line", GREEN, "-", "ledger write"), ("box", VERMIL, None, "gap and tamper detector"), ("thin", GREY, "-", "governs")]
for kind, col, ls, lab in items:
    if kind == "box":
        ax.add_patch(Rectangle((lx, ly0 - 1.3), 6.0, 2.6, ec=col, fc=pale(col, 0.92), lw=LW, zorder=5))
    else:
        ax.plot([lx, lx + 6], [ly0, ly0], color=col, lw=LW_THICK if kind == "line" else LW, ls=ls)
    t = text(ax, lx + 7.0, ly0, lab, ha="left")
    lx += 7.0 + text_width_mm(ax, lab) + 5.0
assert lx < W, lx

# ---------------- fit check ----------------
fig.canvas.draw()
rend = fig.canvas.get_renderer()
bad = []
for t, wmax in CHECK:
    wmm = t.get_window_extent(renderer=rend).width / fig.dpi / MM
    if wmm > wmax + 1e-6:
        bad.append((t.get_text().replace("\n", " | "), round(wmm, 1), round(wmax, 1)))
for b in bad:
    print("OVERFLOW", b)
assert TOP + 5.0 < H, TOP
save(fig, "Fig4_architecture", sys.argv[1] if len(sys.argv) > 1 else "out")
print("done; top of L5 at", round(TOP, 1), "mm; overflows:", len(bad))
