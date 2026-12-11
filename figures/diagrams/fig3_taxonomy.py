# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 3 - Technique and modality taxonomy (R3 diagram 3).
(a) loss taxonomy: missingness mechanism -> ATT&CK v20.1 technique -> modality and artefact -> representation;
(b) reconstruction families against what they infer, whether they are loss-aware, the forensic use they serve and
their uncertainty, provenance and fabrication support; the ForenGraph-GEN path and row are highlighted.
Cells for published methods follow the near-neighbour reading of the literature stage and are re-checked at the
publisher before submission. Usage: python3 fig3_taxonomy.py <out_dir>"""
import sys
from fgdraw import *

W, H = 160, 120
A = 8.0                                    # vertical offset of panel a
fig, ax = canvas(W, H)
HL_FC, HL_EC = pale(YELLOW, 0.45), BLACK   # highlight: pale yellow fill + thick black outline (ForenGraph-GEN path)

# ================= panel a: loss taxonomy =================
panel(ax, 0.3, H - 0.3, "a")
cols_x = {"root": (3.0, 17.0), "mech": (24.0, 26.0), "tech": (54.5, 46.0), "mod": (105.0, 23.0), "rep": (132.5, 25.5)}
heads = [("root", "Loss"), ("mech", "Missingness mechanism"), ("tech", "ATT&CK v20.1 technique"),
         ("mod", "Modality and artefact"), ("rep", "Representation")]
for k, h in heads:
    x0, w = cols_x[k]
    text(ax, x0 + w / 2, H - 2.0, h, size=FS, weight="bold")


def cbox(k, yc, h, label, hl=False, ec=BLACK, fc="white", ls="-", size=FS):
    x0, w = cols_x[k]
    box(ax, x0, yc - h / 2, w, h, None, label, ec=HL_EC if hl else ec, fc=HL_FC if hl else fc,
        lw=LW_THICK if hl else LW, ls=ls, body_size=size)
    return (x0, yc, w, h)


root = cbox("root", 86.0 + A, 12.0, "Evidence\nloss in one\nincident")
m_mcar = cbox("mech", 101.0 + A, 5.0, "MCAR (random)")
m_mar = cbox("mech", 94.5 + A, 5.0, "MAR (observed load)")
m_mnar = cbox("mech", 88.0 + A, 5.0, "MNAR (collection)")
m_af = cbox("mech", 77.0 + A, 11.0, "Anti-forensic\n(adversarial MNAR,\ntechnique-specific)", hl=True)
t_di = cbox("tech", 91.0 + A, 15.0, "Defense Impairment (TA0112)\nT1685.005 Clear Windows Event Logs\nT1685.001, T1685, T1690\n(logging disabled or modified)", hl=True)
t_st = cbox("tech", 72.0 + A, 17.0, "Stealth (TA0005)\nT1070.004 File Deletion\nT1070.006 Timestomp (simulated)\nT1014, T1055, T1055.012, T1564.004\nT1027, T1027.002", hl=True)
d_e1 = cbox("mod", 99.0 + A, 10.0, "E1 host telemetry:\nchannels, event\ntypes, time spans", hl=True)
d_e2 = cbox("mod", 84.0 + A, 8.0, "E2 memory:\nplugin groups", hl=True)
d_e3 = cbox("mod", 71.0 + A, 8.0, "E3 static file:\nPE groups", hl=True)
d_net = cbox("mod", 62.4 + A, 6.4, "network traffic\n(out of scope)", ec=GREY, ls=(0, (1.5, 1.2)))
r_thg = cbox("rep", 99.0 + A, 11.0, "temporal\nheterogeneous\ngraph (E1)", hl=True)
r_shg = cbox("rep", 79.0 + A, 10.0, "static hetero-\ngeneous graph\n(E2, E3)", hl=True)
r_tab = cbox("rep", 67.0 + A, 8.6, "tabular and event-\nsequence views\n(baselines only)")
# container: benign (MCAR, MAR, MNAR) loss acts on every modality
c_x0, c_x1 = cols_x["mod"][0] - 1.2, cols_x["mod"][0] + cols_x["mod"][1] + 1.2
c_y0, c_y1 = d_e3[1] - d_e3[3] / 2 - 1.2, d_e1[1] + d_e1[3] / 2 + 1.2
ax.add_patch(FancyBboxPatch((c_x0, c_y0), c_x1 - c_x0, c_y1 - c_y0, boxstyle="round,pad=0,rounding_size=1.2",
                            ec=GREY, fc="none", lw=LW, zorder=2))


def link(a, b, hl=False, ya=None, yb=None, xm=None):
    xa = a[0] + a[2]; xb = b[0]
    ya = a[1] if ya is None else ya; yb = b[1] if yb is None else yb
    xm = (xa + xb) / 2 if xm is None else xm
    ax.plot([xa, xm, xm, xb - 1.0], [ya, ya, yb, yb], color=BLACK, lw=LW_THICK if hl else LW, zorder=2,
            solid_joinstyle="miter")
    arrow(ax, (xb - 1.6, yb), (xb, yb), color=BLACK, lw=LW_THICK if hl else LW, head=2.0)


for m in (m_mcar, m_mar, m_mnar):
    link(root, m)
link(root, m_af, hl=True)
link(m_af, t_di, hl=True, yb=t_di[1] - 5.0); link(m_af, t_st, hl=True)
# benign mechanisms (dashed grey): one collector -> all modalities
DASH = (0, (3, 2))
xr = cols_x["mech"][0] + cols_x["mech"][1]
xcol = xr + 1.4
ytop_bus = c_y1 + 2.6
for m in (m_mcar, m_mar, m_mnar):
    ax.plot([xr, xcol], [m[1], m[1]], color=GREY, lw=LW, ls=DASH, zorder=2)
ax.plot([xcol, xcol], [m_mnar[1], ytop_bus], color=GREY, lw=LW, ls=DASH, zorder=2)
xc_mod = (c_x0 + c_x1) / 2
ax.plot([xcol, xc_mod], [ytop_bus, ytop_bus], color=GREY, lw=LW, ls=DASH, zorder=2)
arrow(ax, (xc_mod, ytop_bus), (xc_mod, c_y1), color=GREY, ls=DASH, head=2.0)
text(ax, (xcol + cols_x["tech"][0] + cols_x["tech"][1]) / 2 + 4.0, ytop_bus - 1.7, "benign loss: all modalities, matched rates",
     size=FS, style="italic", color=GREY)
XB = cols_x["tech"][0] + cols_x["tech"][1] + 1.3          # technique -> modality bus, kept clear of the container
link(t_di, d_e1, hl=True, yb=d_e1[1] - 1.0, xm=XB)
link(t_st, d_e1, hl=True, yb=d_e1[1] - 3.4, xm=XB)
link(t_st, d_e2, hl=True, xm=XB); link(t_st, d_e3, hl=True, xm=XB)
link(d_e1, r_thg, hl=True)
link(d_e2, r_shg, hl=True, yb=r_shg[1] + 2.0); link(d_e3, r_shg, hl=True, yb=r_shg[1] - 2.0)
assert d_net[1] - d_net[3] / 2 > 66.0, d_net

# ================= panel b: reconstruction families =================
panel(ax, 0.3, 65.8, "b")
F, P, N = "full", "part", "none"
# family (examples) | input | infers N E T X | loss-aware | forensic use Det Attr Time Tamp | support Unc Prov Fabr
fams = [
    ("No reconstruction (KAIROS, THREATRACE)", "THG", [N, N, N, N], N, [F, N, P, N], [N, N, N]),
    ("Heuristic link completion (IMPROV, GapTracer)", "THG", [N, F, N, N], P, [N, N, P, N], [N, N, N]),
    ("Tabular imputation", "Tab", [N, N, P, F], N, [P, N, N, N], [P, N, N]),
    ("Graph neural link prediction (HGT, temporal GNNs)", "SG, THG", [N, F, N, N], N, [P, N, N, N], [N, N, N]),
    ("Masked graph autoencoders (MAGIC, Ren and Geng)", "SG", [N, P, N, P], N, [F, N, N, N], [N, N, N]),
    ("Graph generators for training data (ProvSyn)", "SG", [P, P, N, P], N, [P, N, N, N], [N, N, N]),
    ("Diffusion imputation, tabular or series (CSDI)", "Tab, Seq", [N, N, P, F], P, [N, N, N, N], [P, N, N]),
    ("Graph diffusion (DiGress; linker design)", "SG", [F, F, N, P], N, [N, N, N, N], [N, N, N]),
    ("Agentic trace reconstruction (HunterAgent)", "THG + LLM", [N, P, N, N], P, [N, N, P, N], [P, P, F]),
    ("ForenGraph-GEN (this work)", "THG, SG", [F, F, F, F], F, [F, F, F, F], [F, F, F]),
]
wf, wi, ws, wl, wu, wv = 61.6, 15.5, 4.4, 8.0, 7.5, 7.0
cols = ([("Reconstruction family (examples)", wf), ("Input", wi)] + [(c, ws) for c in "NETX"] + [("Loss-\naware", wl)]
        + [(c, wu) for c in ("Det", "Attr", "Time", "Tamp")] + [(c, wv) for c in ("Unc", "Prov", "Fabr")])
tx0, ytop, rh, hg, hs = 3.0, 62.5, 4.2, 3.8, 4.6     # x0, table top, row height, group-header and sub-header heights
hh = hg + hs
colx = []; xc = tx0
for _, w in cols:
    colx.append(xc); xc += w
TW = xc - tx0
assert tx0 + TW <= W - 2.0, TW
ax.add_patch(Rectangle((tx0, ytop - hh), TW, hh, ec="none", fc="#E3E3E3", zorder=1))
groups = [("Infers", 2, 5), ("Forensic use", 7, 10), ("Support", 11, 13)]
for g, i0, i1 in groups:
    x0g, x1g = colx[i0], colx[i1] + cols[i1][1]
    text(ax, (x0g + x1g) / 2, ytop - hg / 2, g, size=FS, weight="bold")
    ax.plot([x0g + 0.6, x1g - 0.6], [ytop - hg, ytop - hg], color=BLACK, lw=1.0, zorder=3)
for j, ((name, w), x0) in enumerate(zip(cols, colx)):
    if j in (0, 1):
        text(ax, x0 + 0.9, ytop - hh / 2, name, size=FS, weight="bold", ha="left")
    elif j == 6:
        text(ax, x0 + w / 2, ytop - hh / 2, name, size=FS, weight="bold", ls=1.0)
    else:
        text(ax, x0 + w / 2, ytop - hg - hs / 2, name, size=FS, weight="bold")


def sym(xc_, yc_, kind):
    r = 1.1
    if kind == F:
        ax.add_patch(Circle((xc_, yc_), r, ec=BLACK, fc=BLACK, lw=LW, zorder=6))
    elif kind == P:
        ax.add_patch(Circle((xc_, yc_), r, ec=BLACK, fc="white", lw=LW, zorder=6))
        ax.add_patch(matplotlib.patches.Wedge((xc_, yc_), r, 90, 270, ec="none", fc=BLACK, zorder=7))
    else:
        ax.add_patch(Circle((xc_, yc_), r, ec=BLACK, fc="white", lw=LW, zorder=6))


y = ytop - hh
for i, (fam, inp, infers, loss, use, sup) in enumerate(fams):
    hl = fam.startswith("ForenGraph-GEN")
    if hl:
        ax.add_patch(Rectangle((tx0, y - rh), TW, rh, ec=BLACK, fc=HL_FC, lw=LW_THICK, zorder=4))
    elif i % 2 == 1:
        ax.add_patch(Rectangle((tx0, y - rh), TW, rh, ec="none", fc="#F2F2F2", zorder=1))
    yc = y - rh / 2
    text(ax, colx[0] + 0.9, yc, fam, size=FS, ha="left", weight="bold" if hl else "normal")
    text(ax, colx[1] + 0.9, yc, inp, size=FS, ha="left")
    for j, k in enumerate(infers + [loss] + use + sup):
        sym(colx[2 + j] + cols[2 + j][1] / 2, yc, k)
    y -= rh
ax.add_patch(Rectangle((tx0, y), TW, ytop - y, ec=BLACK, fc="none", lw=LW, zorder=5))
ax.plot([tx0, tx0 + TW], [ytop - hh, ytop - hh], color=BLACK, lw=LW, zorder=5)
for j, x0 in enumerate(colx[1:], start=1):
    top = ytop if j in (1, 2, 6, 7, 11) else ytop - hg
    ax.plot([x0, x0], [y, top], color=GREY if j not in (2, 6, 7, 11) else BLACK, lw=1.0 if j not in (2, 6, 7, 11) else 1.2, zorder=5)
assert y > 11.5, y
# key (abbreviations are also defined in the caption)
ky = y - 2.4
kx = tx0
for kind, lab in ((F, "yes"), (P, "partly"), (N, "no")):
    sym(kx + 1.2, ky, kind); text(ax, kx + 3.0, ky, lab, size=FS, ha="left"); kx += 10.5 if lab != "partly" else 12.5
text(ax, kx, ky, "N nodes, E edges, T edge times, X attributes; Tab tabular, Seq event sequence, SG static graph,", size=FS, ha="left")
text(ax, tx0, ky - 3.2, "THG temporal heterogeneous graph, LLM large language model; Det detection, Attr ATT&CK attribution,",
     size=FS, ha="left")
text(ax, tx0, ky - 6.4, "Time timeline, Tamp tamper detection; Unc calibrated uncertainty or abstention, Prov provenance kept apart, "
     "Fabr fabrication measured", size=FS, ha="left")
assert ky - 6.4 - 1.3 > 0.0

save(fig, "Fig3_taxonomy", sys.argv[1] if len(sys.argv) > 1 else "out")
print("done")
