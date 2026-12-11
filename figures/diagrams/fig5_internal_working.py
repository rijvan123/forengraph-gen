# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 5 - Internal working (R3 diagram 5).
(a) graph diffusion engine: evidence graph and mask -> forward noising of the masked part -> heterogeneous temporal
graph-transformer denoiser -> joint training -> strided reverse sampling -> K completed graphs -> posterior summary and
conformal calibration -> accept or abstain -> end-to-end finding heads; tensor sizes annotated.
(b) integrity and provenance engine: ledger entry fields, hash chain h(i) = H(e(i) || h(i-1)), Merkle root per batch,
verification walk and tamper examples (including relabelling inferred edges as observed).
Equation numbers are added at S3, when the equations are fixed; the symbols here are the ones S3 uses.
Usage: python3 fig5_internal_working.py <out_dir>"""
import sys
from fgdraw import *

W, H = 160, 146
fig, ax = canvas(W, H)
CHECK = []
NOTE = "#3D3D3D"


def tbox(x, y, w, h, title, lines, note=None, ec=BLACK, fc="white", lw=LW, x_text=None, title_center=False):
    """Box with bold title, left-aligned body lines and an optional italic tensor-size note at the bottom."""
    box(ax, x, y, w, h, None, None, ec=ec, fc=fc, lw=lw, r=1.0, z=3)
    xt = x + 1.3 if x_text is None else x_text
    t = text(ax, (x + w / 2) if title_center else xt, y + h - 1.3, title, size=FS_T, weight="bold",
             ha="center" if title_center else "left", va="top", z=6)
    CHECK.append((t, w - 2.0))
    yy = y + h - 1.3 - 3.6
    for s in lines:
        t = text(ax, xt, yy, s, size=FS, ha="left", va="top", z=6)
        CHECK.append((t, x + w - xt - 0.8)); yy -= 3.05
    if note:
        t = text(ax, x + 1.3, y + 1.2, note, size=FS, style="italic", color=NOTE, ha="left", va="bottom", z=6)
        CHECK.append((t, w - 2.0))
    return (x, y, w, h)


def mini_graph(x0, y0, s=1.0, kind4="gap"):
    """Small evidence-graph glyph without arrow heads: observed nodes and edges solid blue; the fourth node and its two
    edges are drawn masked (dotted grey) or inferred (dashed, hatched vermilion)."""
    P = {1: (0.0, 2.0), 2: (6.0, 4.2), 3: (6.0, -1.4), 4: (11.6, 1.4), 5: (0.8, -4.2)}
    P = {k: (x0 + v[0] * s, y0 + v[1] * s) for k, v in P.items()}
    r = 1.2
    for a, b in ((1, 2), (1, 3), (1, 5)):
        edge(ax, P[a], P[b], "obs", r=r, head=False)
    for a in (2, 3):
        edge(ax, P[a], P[4], kind4, r=r, head=False)
    for k in (1, 2, 3, 5):
        node(ax, *P[k], r=r, kind="obs")
    node(ax, *P[4], r=r, kind=kind4)
    return P


# ======================= panel a: graph diffusion engine =======================
panel(ax, 0.3, H - 0.3, "a")
GAP = 4.6
R1Y, R1H = 105.0, 37.0
R2Y, R2H = 64.5, 32.0
w1 = [40.6, 34.6, 35.0, 30.0]
assert 1.0 + sum(w1) + 3 * GAP <= W - 0.5, sum(w1) + 3 * GAP
x = 1.0
b1 = tbox(x, R1Y, w1[0], R1H, "Evidence graph and mask",
          ["$G=(V,E,\\psi_V,\\psi_E,\\tau,X)$", "E1 incident subgraph, at", "most 2,000 nodes; 7 node,",
           "20 edge types; E2 artefact", "and E3 PE-structure graphs;", "mask $m$ and its type;", "technique $c$"],
          note="$X$: $|V_s|\\times d_x$; $A$: $|C|\\times21$; $|C|\\leq 6|V_s|$", ec=OBS, fc=pale(OBS, 0.93))
Pg = mini_graph(x + 24.6, R1Y + 9.6, s=1.0, kind4="gap")
text(ax, Pg[4][0] - 0.6, Pg[4][1] + 3.1, "masked", size=FS, color=GREY, style="italic")
x += w1[0] + GAP
b2 = tbox(x, R1Y, w1[1], R1H, "Forward noising",
          ["masked part only", "discrete: node and edge", "types, edge existence", "(absent = extra class)",
           "$q(A_t\\mid A_0)=\\mathrm{Cat}(A_0\\bar{Q}_t)$", "Gaussian: edge times and", "attributes",
           "$x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\epsilon$"],
          note="$t\\in\\{1,\\ldots,T\\}$, $T=500$")
x += w1[1] + GAP
b3 = tbox(x, R1Y, w1[2], R1H, "Denoiser",
          ["$f_\\theta(G_t,t,G_{\\mathrm{obs}},m,c)$", "heterogeneous temporal", "graph transformer: 4 layers,",
           "width 128, 8 heads; relative", "time encoding; FiLM on $t$,", "mask type and $c$; candidate-", "pair edge scoring"],
          note="logits $|C|\\times21$, $|V_m|\\times7$", ec=ORANGE, fc=pale(ORANGE, 0.9))
x += w1[2] + GAP
b4 = tbox(x, R1Y, w1[3], R1H, "Joint training",
          ["$L=L_{\\mathrm{CE}}+L_{\\mathrm{MSE}}$", "$\\;\\;+\\,\\lambda L_{\\mathrm{find}}$", "masked elements only;",
           "$\\lambda\\in\\{0.1,0.3,1.0\\}$;", "two-stage control:", "$\\lambda=0$ (no finding loss)"],
          note="end to end (DR3a)")
for bl, br in ((b1, b2), (b2, b3), (b3, b4)):
    arrow(ax, (bl[0] + bl[2], R1Y + R1H / 2), (br[0], R1Y + R1H / 2), lw=LW_THICK, head=2.4)

# row 2, right to left
w2 = [34.6, 22.0, 38.0, 20.0, 25.4]          # finding heads, gate, conformal, K graphs, reverse sampling
GAPS2 = [6.0, 3.8, 3.6, 3.6]                  # gaps after each row-2 item (room for the "yes" label)
xs = [1.0]
for w, g_ in zip(w2[:-1], GAPS2):
    xs.append(xs[-1] + w + g_)
assert xs[-1] + w2[-1] <= W - 0.5, xs[-1] + w2[-1]
b9 = tbox(xs[0], R2Y, w2[0], R2H, "End-to-end finding heads",
          ["inputs: observed and", "accepted inferred elements", "detection, ATT&CK v20.1", "technique, family, attack",
           "path, timeline; stability", "across K samples; depen-", "dence on inferred elements"], ec=BLACK, fc=pale(YELLOW, 0.7))
gx, gy = xs[1] + w2[1] / 2, R2Y + R2H / 2
DH = 17.0
diamond(ax, gx, gy + 3.0, w2[1], DH, "identifiable\nand within\nthreshold?", fc=pale(YELLOW, 0.55))
gy = gy + 3.0
b7 = tbox(xs[2], R2Y, w2[2], R2H, "Posterior and conformal",
          ["$\\hat p_{uv}=(1/K)\\,\\Sigma_k\\,\\mathbf{1}[(u,v)\\in E^{(k)}]$", "edges: accepted at FDR ≤ 0.05",
           "types: prediction sets, $\\alpha=0.1$", "times, attributes: CQR intervals"],
          note="calibration split by event time", ec=ORANGE, fc=pale(ORANGE, 0.9))
b6 = tbox(xs[3], R2Y, w2[3], R2H, "K samples", ["completed", "graphs, $K=10$", "(sweep $K=5$)"], ec=INF, fc="white")
for k, dx in enumerate((1.6, 0.8, 0.0)):
    ax.add_patch(Rectangle((xs[3] + 1.4 + dx, R2Y + 1.4 + dx), 15.8, 12.2, ec=GREY, fc="white", lw=1.0, zorder=4 + k))
mini_graph(xs[3] + 3.0, R2Y + 7.6, s=0.95, kind4="inf")
b5 = tbox(xs[4], R2Y, w2[4], R2H, "Reverse sampling",
          ["strided ancestral", "sampling, $S\\leq 50$", "(sweep $S=20$);", "observed part", "clamped each step;",
           "rule check: causal", "and time order"], note="$O(K\\,S\\,(|C|+|E_s|)\\,h)$")
# snake connection b4 -> b5 (down), then right-to-left arrows
xd = (max(b4[0], b5[0]) + min(b4[0] + b4[2], b5[0] + b5[2])) / 2
arrow(ax, (xd, R1Y), (xd, R2Y + R2H), lw=LW_THICK, head=2.4)
arrow(ax, (b5[0], R2Y + R2H / 2), (b6[0] + b6[2], R2Y + R2H / 2), lw=LW_THICK, head=2.4, color=INF, ls=(0, (2.6, 1.4)))
arrow(ax, (b6[0], R2Y + R2H / 2), (b7[0] + b7[2], R2Y + R2H / 2), lw=LW_THICK, head=2.4, color=INF, ls=(0, (2.6, 1.4)))
arrow(ax, (b7[0], gy), (gx + w2[1] / 2, gy), lw=LW_THICK, head=2.4)
arrow(ax, (gx - w2[1] / 2, gy), (b9[0] + b9[2], gy), lw=LW_THICK, head=2.4)
text(ax, gx - w2[1] / 2 - GAPS2[0] / 2, gy + 2.2, "yes", size=FS, style="italic")
# abstain branch (down, under the diamond)
ab_h = 7.0
box(ax, xs[1], R2Y, w2[1], ab_h, None, "abstain: 'not\nreconstructable'", ec=GREY, fc="white", r=0.8,
    ls=(0, (1.5, 1.2)))
arrow(ax, (gx, gy - DH / 2), (gx, R2Y + ab_h), lw=LW, head=2.0, color=GREY)
text(ax, gx + 1.2, gy - DH / 2 - 1.6, "no", size=FS, style="italic", ha="left", color=GREY)

# ======================= panel b: integrity and provenance engine =======================
panel(ax, 0.3, 61.0, "b")
# ledger entry card
cx0, cy1 = 1.0, 58.0
fw, cw, rh = 15.6, 44.0, 4.15
fields = [("evidence ID", "pseudonymised incident and item ID"),
          ("digest", "SHA-256 of acquired item, evidence\ngraph or reconstruction set"),
          ("action", "acquire, build graph, mask,\nreconstruct or report"),
          ("model hash", "SHA-256 of the model weights"),
          ("seed", "sampler seed"),
          ("mask hash", "SHA-256 of mask $m$"),
          ("actor", "keyed HMAC pseudonym"),
          ("timestamp", "token signed with a local Ed25519 key"),
          ("$h(i-1)$", "previous chain hash")]
hh = 5.0
ax.add_patch(Rectangle((cx0, cy1 - hh), fw + cw, hh, ec=GREEN, fc=pale(GREEN, 0.8), lw=LW, zorder=3))
t = text(ax, cx0 + 1.2, cy1 - hh / 2, "Ledger entry $e(i)$", size=FS_T, weight="bold", ha="left", z=6)
y = cy1 - hh
for i, (f, v) in enumerate(fields):
    rhi = rh + (2.9 if "\n" in v else 0.0)
    ax.add_patch(Rectangle((cx0, y - rhi), fw + cw, rhi, ec="none", fc="#F4F4F4" if i % 2 else "white", zorder=2))
    t1 = text(ax, cx0 + 1.0, y - rhi / 2, f, size=FS, weight="bold", ha="left", z=6)
    t2 = text(ax, cx0 + fw + 0.8, y - rhi / 2, v, size=FS, ha="left", z=6, ls=1.05)
    CHECK += [(t1, fw - 1.4), (t2, cw - 1.2)]
    y -= rhi
ax.add_patch(Rectangle((cx0, y), fw + cw, cy1 - y, ec=GREEN, fc="none", lw=LW_THICK, zorder=5))
ax.plot([cx0 + fw, cx0 + fw], [y, cy1 - hh], color=GREY, lw=1.0, zorder=5)
card_bottom = y

# hash chain and Merkle tree
mx0 = cx0 + fw + cw + 4.0       # ~64.6
ey, ew, eh = 50.0, 9.6, 6.4
ew = 9.0
ex = [mx0 + 0.3, mx0 + 0.3 + ew + 7.6, mx0 + 0.3 + 2 * (ew + 7.6)]
for xx, lab in zip(ex, ("$e(i-1)$", "$e(i)$", "$e(i+1)$")):
    box(ax, xx, ey - eh / 2, ew, eh, None, lab, ec=GREEN, fc=pale(GREEN, 0.86), r=0.8)
for a_, b_, lab in ((ex[0], ex[1], "$h(i-1)$"), (ex[1], ex[2], "$h(i)$")):
    arrow(ax, (a_ + ew, ey), (b_, ey), color=GREEN, lw=LW_THICK, head=2.0, label=lab, loff=(0, 2.7), lsize=FS,
          lstyle="normal", lcolor=BLACK)
arrow(ax, (ex[2] + ew, ey), (ex[2] + ew + 4.0, ey), color=GREEN, lw=LW_THICK, head=2.0)
text(ax, mx0 + 22.0, ey - 6.6, "$h(i)=H(e(i)\\,\\Vert\\,h(i-1))$, $H$ = SHA-256", size=FS)
# Merkle tree over one batch
ly_leaf, ly_mid, ly_root = 17.0, 25.0, 33.0
leaves = [mx0 + 3.0 + k * 11.0 for k in range(4)]
mids = [(leaves[0] + leaves[1]) / 2, (leaves[2] + leaves[3]) / 2]
root = (mids[0] + mids[1]) / 2
for k, lx in enumerate(leaves):
    box(ax, lx - 4.4, ly_leaf - 2.4, 8.8, 4.8, None, f"$h({k + 1})$", ec=GREEN, fc="white", r=0.6)
for k, mxk in enumerate(mids):
    box(ax, mxk - 4.4, ly_mid - 2.4, 8.8, 4.8, None, f"$H_{{{k + 1}}}$", ec=GREEN, fc="white", r=0.6)
    for lx in leaves[2 * k:2 * k + 2]:
        ax.plot([lx, mxk], [ly_leaf + 2.4, ly_mid - 2.4], color=GREEN, lw=LW, zorder=2)
box(ax, root - 8.4, ly_root - 2.6, 16.8, 5.2, None, "$R_b$ (signed)", ec=GREEN, fc=pale(GREEN, 0.8), r=0.6, lw=LW_THICK)
for mxk in mids:
    ax.plot([mxk, root], [ly_mid + 2.4, ly_root - 2.6], color=GREEN, lw=LW, zorder=2)
text(ax, root, ly_leaf - 9.0, "Merkle root per batch, signed\nwith a local key (no external\nRFC 3161 service)", size=FS)
text(ax, root, ly_root + 5.6, "batch $b$ of chain entries", size=FS, style="italic", color=NOTE)

# verification walk and tamper examples
vx0 = mx0 + 47.0                # ~111.6
vw = W - 1.0 - vx0
tbox(vx0, 35.6, vw, 22.4, "Verification walk",
     ["1  recompute digests from both stores", "2  recompute $h(1),\\ldots,h(n)$ and compare",
      "3  recompute $R_b$ and check its signature", "4  each element labelled observed must", "    be in the hashed $G_{\\mathrm{obs}}$"],
     ec=GREEN, fc="white")
tam = [("edited acquired item", "digest mismatch (step 1)"),
       ("deleted or reordered entry", "chain breaks at $i$ (step 2)"),
       ("inferred edge relabelled observed", "absent from hashed $G_{\\mathrm{obs}}$ (step 4)"),
       ("swapped model weights", "model hash differs (step 1)")]
ty1 = 33.6
box(ax, vx0, 1.0, vw, ty1 - 1.0, None, None, ec=VERMIL, fc=pale(VERMIL, 0.94), r=1.0, z=3)
t = text(ax, vx0 + 1.3, ty1 - 1.3, "Tamper examples and where caught", size=FS_T, weight="bold", ha="left", va="top", z=6)
CHECK.append((t, vw - 2.0))
yy = ty1 - 7.0
for a_, b_ in tam:
    # vermilion cross marker
    cxm, cym = vx0 + 2.4, yy
    ax.plot([cxm - 0.9, cxm + 0.9], [cym - 0.9, cym + 0.9], color=VERMIL, lw=1.4, zorder=6)
    ax.plot([cxm - 0.9, cxm + 0.9], [cym + 0.9, cym - 0.9], color=VERMIL, lw=1.4, zorder=6)
    t1 = text(ax, vx0 + 4.4, yy, a_, size=FS, ha="left", z=6)
    t2 = text(ax, vx0 + 6.4, yy - 2.9, "→ " + b_, size=FS, ha="left", z=6, color=BLACK)
    CHECK += [(t1, vw - 5.2), (t2, vw - 7.2)]
    yy -= 6.4
# ledger write from panel a (finding heads and reconstruction) into the chain
arrow(ax, (b9[0] + 8.0, R2Y), (b9[0] + 8.0, cy1 + 0.2), color=GREEN, lw=LW_THICK, head=2.4,
      label="ledger writes: mask, reconstruct, report", lpos=0.45, loff=(1.6, 0), lha="left", lstyle="italic", lcolor=BLACK)
assert card_bottom > 1.0, card_bottom

# ---------------- legend ----------------
# (observed/inferred conventions are shared with Figs 1-4; the key is in the caption)

fig.canvas.draw()
rend = fig.canvas.get_renderer()
bad = []
for t, wmax in CHECK:
    wmm = t.get_window_extent(renderer=rend).width / fig.dpi / MM
    if wmm > wmax + 1e-6:
        bad.append((t.get_text().replace("\n", " | "), round(wmm, 1), round(wmax, 1)))
for b in bad:
    print("OVERFLOW", b)
save(fig, "Fig5_internal_working", sys.argv[1] if len(sys.argv) > 1 else "out")
print("done; overflows:", len(bad))
