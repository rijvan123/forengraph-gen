# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""fgdraw - shared drawing helpers for the six framework diagrams (Figs. 1-6).

Rules implemented here (master prompt R3 and Section 6):
  * one sans-serif typeface (Arial; the metrically identical Liberation Sans is used where Arial is not installed),
    no text smaller than 7 pt at final size, lines >= 1 pt, white background, no 3-D or decorative effects;
  * Okabe-Ito colour-blind-safe palette with redundant line styles and hatching, so meaning survives grey-scale;
  * observed evidence = solid outline and solid line; inferred evidence = dashed outline, hatched fill, dashed line,
    in every figure;
  * coordinates are millimetres on a full-text-width canvas (160 mm), so sizes are final print sizes.
"""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle, Ellipse, FancyArrowPatch, PathPatch
from matplotlib.path import Path

MM = 1 / 25.4
# Okabe-Ito palette
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMIL, PURPLE = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")
GREY = "#595959"
OBS, INF, ADV, CTRL, UNC, PRIV, DEC = BLUE, VERMIL, PURPLE, GREEN, ORANGE, SKY, YELLOW

FS_MIN, FS, FS_T, FS_P = 7.0, 7.0, 7.5, 10.0   # min text, body, box titles, panel letters (pt)
LW, LW_THICK = 1.0, 1.8                          # line widths (pt)


def pale(hex_colour, f=0.82):
    """Mix a colour with white (f = share of white); keeps fills light so text stays legible."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (round(c + (255 - c) * f) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


def setup():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": FS, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans:italic", "mathtext.sf": "Liberation Sans", "mathtext.tt": "Liberation Mono",
        "mathtext.fallback": "stixsans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "hatch.linewidth": 0.8, "lines.linewidth": LW, "axes.linewidth": LW,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def canvas(w_mm, h_mm):
    setup()
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm); ax.set_ylim(0, h_mm); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=FS, weight="normal", style="normal", ha="center", va="center", color=BLACK, rot=0, ls=1.15, z=6):
    assert size >= FS_MIN - 1e-9, f"text below {FS_MIN} pt: {s!r}"
    return ax.text(x, y, s, fontsize=size, fontweight=weight, fontstyle=style, ha=ha, va=va, color=color,
                   rotation=rot, linespacing=ls, zorder=z)


def box(ax, x, y, w, h, title=None, body=None, ec=BLACK, fc="white", lw=LW, ls="-", hatch=None, r=1.2,
        title_size=FS_T, body_size=FS, align="center", pad=1.2, z=3, title_color=BLACK, body_color=BLACK, body_ls=1.15,
        title_top=False):
    """Rounded box with an optional bold title and body text (explicit line breaks)."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw, ls=ls,
                       hatch=hatch, zorder=z)
    ax.add_patch(p)
    tx = x + w / 2 if align == "center" else x + pad
    ha = "center" if align == "center" else "left"
    if title and body:
        n_t = title.count("\n") + 1
        lh = title_size * 1.18 / 72 * 25.4
        text(ax, tx, y + h - pad, title, size=title_size, weight="bold", ha=ha, va="top", color=title_color, z=z + 1, ls=1.1)
        text(ax, tx, y + h - pad - n_t * lh - 0.7, body, size=body_size, ha=ha, va="top", color=body_color, z=z + 1, ls=body_ls)
    elif title and title_top:
        text(ax, tx, y + h - pad, title, size=title_size, weight="bold", ha=ha, va="top", color=title_color, z=z + 1, ls=1.1)
    elif title:
        text(ax, tx, y + h / 2, title, size=title_size, weight="bold", ha=ha, va="center", color=title_color, z=z + 1)
    elif body:
        text(ax, tx, y + h / 2, body, size=body_size, ha=ha, va="center", color=body_color, z=z + 1, ls=body_ls)
    return p


def diamond(ax, cx, cy, w, h, s, ec=BLACK, fc=pale(DEC, 0.55), lw=LW, size=FS, z=3):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, ec=ec, fc=fc, lw=lw, zorder=z))
    text(ax, cx, cy, s, size=size, z=z + 1)


def cylinder(ax, x, y, w, h, s=None, ec=BLACK, fc="white", lw=LW, size=FS, hatch=None, ls="-", z=3, eh=2.4):
    """Store symbol (cylinder) with label; eh = ellipse height in mm."""
    ax.add_patch(Rectangle((x, y + eh / 2), w, h - eh, ec="none", fc=fc, hatch=hatch, zorder=z))
    ax.plot([x, x], [y + eh / 2, y + h - eh / 2], color=ec, lw=lw, ls=ls, zorder=z + 1)
    ax.plot([x + w, x + w], [y + eh / 2, y + h - eh / 2], color=ec, lw=lw, ls=ls, zorder=z + 1)
    ax.add_patch(Ellipse((x + w / 2, y + eh / 2), w, eh, ec=ec, fc=fc, lw=lw, ls=ls, hatch=hatch, zorder=z))
    ax.add_patch(Ellipse((x + w / 2, y + h - eh / 2), w, eh, ec=ec, fc=fc, lw=lw, ls=ls, zorder=z + 2))
    if s:
        text(ax, x + w / 2, y + (h - eh) / 2 + eh / 4, s, size=size, z=z + 3)


def arrow(ax, p1, p2, color=BLACK, lw=LW, ls="-", head=2.2, label=None, lpos=0.5, loff=(0, 1.6), lsize=FS,
          lstyle="italic", lcolor=None, connection="arc3,rad=0", z=4, both=False, lha="center", lva="center", lrot=0,
          shrink=0.0):
    style = f"<|-|>,head_length={head * 0.55},head_width={head * 0.32}" if both else f"-|>,head_length={head * 0.55},head_width={head * 0.32}"
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=4.5, color=color, lw=lw, ls=ls,
                        connectionstyle=connection, zorder=z, shrinkA=shrink, shrinkB=shrink)
    ax.add_patch(a)
    if label:
        lx = p1[0] + (p2[0] - p1[0]) * lpos + loff[0]
        ly = p1[1] + (p2[1] - p1[1]) * lpos + loff[1]
        text(ax, lx, ly, label, size=lsize, style=lstyle, color=lcolor or color, ha=lha, va=lva, rot=lrot, z=z + 1)
    return a


def poly_arrow(ax, pts, color=BLACK, lw=LW, ls="-", head=2.2, z=4):
    """Orthogonal multi-segment arrow through the given points; arrow head at the last point."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, head=head, z=z)


def node(ax, x, y, r=1.6, kind="obs", ntype=None, z=7):
    """Evidence-graph node glyph: observed = solid outline + pale blue fill; inferred = dashed outline + hatching."""
    if kind == "obs":
        c = Circle((x, y), r, ec=OBS, fc=pale(OBS, 0.7), lw=LW, zorder=z)
    elif kind == "inf":
        c = Circle((x, y), r, ec=INF, fc="white", lw=LW, ls=(0, (2.2, 1.2)), hatch="//////", zorder=z)
    elif kind == "gap":
        c = Circle((x, y), r, ec=GREY, fc="white", lw=LW, ls=(0, (1, 1)), zorder=z)
    else:
        c = Circle((x, y), r, ec=BLACK, fc="white", lw=LW, zorder=z)
    ax.add_patch(c)
    if kind == "inf":
        c.set_edgecolor(INF)
    if ntype:
        text(ax, x, y, ntype, size=FS_MIN, weight="bold", z=z + 1)
    return c


def edge(ax, p1, p2, kind="obs", r=1.6, z=6, curve=0.0, head=True):
    x1, y1 = p1; x2, y2 = p2
    d = math.hypot(x2 - x1, y2 - y1) or 1.0
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    a = (x1 + ux * r, y1 + uy * r); b = (x2 - ux * r, y2 - uy * r)
    if kind == "obs":
        col, ls = OBS, "-"
    elif kind == "inf":
        col, ls = INF, (0, (2.6, 1.4))
    else:
        col, ls = GREY, (0, (1, 1))
    st = "-|>,head_length=1.1,head_width=0.65" if head else "-"
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=st, mutation_scale=4.0, color=col, lw=LW, ls=ls,
                                 connectionstyle=f"arc3,rad={curve}", zorder=z))


def text_width_mm(ax, s, size=FS, weight="normal", style="normal", ls=1.15):
    """Width (mm) that the given text would take at final size."""
    fig = ax.figure
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight, fontstyle=style, linespacing=ls)
    w = t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi / MM
    t.remove()
    return w


def panel(ax, x, y, letter):
    text(ax, x, y, letter, size=FS_P, weight="bold", ha="left", va="top", z=20)


def legend_row(ax, x, y, items, gap=4.0, size=FS):
    """items: list of (kind, label) with kind in {'obs_node','inf_node','obs_edge','inf_edge','gap','adv','ctrl','unc','priv','dec','std'}."""
    cx = x
    for kind, label in items:
        if kind == "obs_node": node(ax, cx + 1.6, y, r=1.4, kind="obs"); w = 4.0
        elif kind == "inf_node": node(ax, cx + 1.6, y, r=1.4, kind="inf"); w = 4.0
        elif kind == "obs_edge": edge(ax, (cx, y), (cx + 7, y), kind="obs", r=0.0); w = 8.5
        elif kind == "inf_edge": edge(ax, (cx, y), (cx + 7, y), kind="inf", r=0.0); w = 8.5
        elif kind == "gap": node(ax, cx + 1.6, y, r=1.4, kind="gap"); w = 4.0
        else:
            colours = {"adv": ADV, "ctrl": CTRL, "unc": UNC, "priv": PRIV, "dec": DEC, "std": GREY, "obs": OBS, "inf": INF}
            hatch = "//////" if kind == "inf" else None
            ax.add_patch(Rectangle((cx, y - 1.4), 4.0, 2.8, ec=colours[kind], fc=pale(colours[kind], 0.75) if kind != "inf" else "white",
                                   lw=LW, hatch=hatch, ls="-" if kind != "inf" else (0, (2, 1)), zorder=6))
            w = 5.0
        t = text(ax, cx + w + 0.6, y, label, size=size, ha="left", va="center")
        fig = ax.figure
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        tw = bb.width / fig.dpi / MM
        cx += w + 0.6 + tw + gap
    return cx


def save(fig, stem, out_dir):
    import os
    os.makedirs(out_dir, exist_ok=True)
    meta_pdf = {"Title": stem, "Author": "Rijvan Beg", "Subject": "ForenGraph-GEN framework diagram", "Creator": "matplotlib"}
    fig.savefig(os.path.join(out_dir, stem + ".pdf"), metadata=meta_pdf)
    fig.savefig(os.path.join(out_dir, stem + ".eps"))
    fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=300)
    fig.savefig(os.path.join(out_dir, stem + ".tiff"), dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
