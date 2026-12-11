# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 2 - Threat model and trust boundaries (R3 diagram 2). Technique names, tactics and legacy IDs in panel b are read
from the S0 ATT&CK v20.1 crosswalk (attack_v20_1_active.csv, attack_v20_1_crosswalk.csv); a name that is not active in
v20.1 stops the script. Usage: python3 fig2_threat_model.py <s0_logs_dir> <out_dir>"""
import csv, os, sys
from fgdraw import *

logs, out = sys.argv[1], sys.argv[2]
active = {r["technique_id"]: r for r in csv.DictReader(open(os.path.join(logs, "attack_v20_1_active.csv"), encoding="utf-8"))}
legacy = {}
for r in csv.DictReader(open(os.path.join(logs, "attack_v20_1_crosswalk.csv"), encoding="utf-8")):
    legacy.setdefault(r["replacement_id"], []).append(r["legacy_id"])

W, H = 160, 129
fig, ax = canvas(W, H)

# ================= panel a =================
panel(ax, 0.3, H - 0.3, "a")
zones = [("Endpoint", 31.0), ("Collector", 23.0), ("Evidence store", 36.0),
         ("Analysis", 37.0), ("Report", 22.0)]
zx, zy, zh, zgap = 3.0, 65.5, 41.5, 1.6
xs = []; x = zx
for name, w in zones:
    xs.append((x, w))
    ax.add_patch(FancyBboxPatch((x, zy), w, zh, boxstyle="round,pad=0,rounding_size=1.2", ec=GREY, fc="#F2F2F2", lw=LW, zorder=1))
    text(ax, x + w / 2, zy + zh - 1.0, name, size=FS_T, weight="bold", va="top", ls=1.05)
    x += w + zgap
for i in range(1, len(xs)):
    bx = xs[i][0] - zgap / 2
    ax.plot([bx, bx], [zy - 0.4, zy + zh + 2.4], color=BLACK, lw=LW, ls=(0, (3, 2)), zorder=2)
    text(ax, bx + 0.6, zy + 5.4, f"TB{i}", size=FS, weight="bold", ha="left", z=8)

def asset(i, row, label, ec=BLACK, fc="white", ls="-", h=4.6):
    x0, wz = xs[i]
    yb = zy + zh - 5.4 - row * (h + 1.1) - h
    box(ax, x0 + 1.4, yb, wz - 2.8, h, None, label, ec=ec, fc=fc, ls=ls, z=4)
    return (x0 + wz / 2, yb, yb + h)

def controls(i, s, y_top=None):
    x0, wz = xs[i]
    text(ax, x0 + 1.6, zy + 19.2, s, size=FS, ha="left", va="top", color="#005A44", ls=1.08)

t_end = asset(0, 0, "Host telemetry (E1)")
asset(0, 1, "Memory (E2)")
asset(0, 2, "PE files (E3)")
t_fwd = asset(1, 0, "Log forwarding")
asset(2, 0, "Acquired (write-once)", ec=OBS, fc=pale(OBS, 0.85))
asset(2, 1, "Derived (separate)", ec=INF, ls=(0, (3, 1.5)))
asset(2, 2, "Ledger and key vault", ec=CTRL, fc=pale(CTRL, 0.86))
t_mod = asset(3, 0, "Reconstruction models", ec=INF)
t_trn = asset(3, 1, "Training corpora")
asset(3, 2, "Pseudonymised data", ec=PRIV, fc=pale(PRIV, 0.85))
t_rep = asset(4, 0, "Forensic report")

text(ax, xs[0][0] + 1.6, zy + 19.2, "attacker-controlled;\nno control assumed", size=FS, ha="left", va="top", style="italic", color=GREY, ls=1.08)
controls(1, "M1 SHA-256\nat collection")
controls(2, "M1 signed, hash-chained\nledger; Merkle roots\nM2 gap and tamper detector\nM4 HMAC pseudonymisation")
controls(3, "M3 conformal sets, false-\ninsertion control, abstain\nM5 memorisation and\nmembership tests")
controls(4, "M6 inferred\nlabels; depen-\ndence scores")

# evidence flow
fy = zy + 2.2
for i in range(len(xs) - 1):
    arrow(ax, (xs[i][0] + xs[i][1] - 3.0, fy), (xs[i + 1][0] + 3.0, fy), color=BLACK)

# adversaries and the zone each acts on (arrows land beside the centred zone titles)
LAND = {"A1": [(0, "L")], "A2": [(0, "R"), (1, "L")], "A3": [(3, "L")], "A4": [(3, "R")], "H1": [(4, "L")]}
ay, ah = 112.6, 15.4
advs = [("A1 Malware operator", "runs on the endpoint;\nevasion, living off\nthe land", 3.0, 29.0, [(t_end, 0)]),
        ("A2 Anti-forensic\nattacker", "administrator rights\nbefore forwarding (b)", 33.6, 29.0, [(t_end, 0), (t_fwd, 0)]),
        ("A3 Data poisoner", "crafted incidents in\ntraining corpora", 66.0, 29.0, [(t_trn, 1)]),
        ("A4 Curious analyst\nor third party", "membership inference;\nrecord extraction", 98.4, 29.0, [(t_mod, 0)]),
        ("H1 Fabricated\nevidence", "inferred artefacts\nthat never existed", 131.0, 27.4, [(t_rep, 0)])]
for t_, b_, x0, w_, targets in advs:
    box(ax, x0, ay, w_, ah, t_, b_, ec=ADV, fc=pale(ADV, 0.85), lw=LW_THICK if t_.startswith("A2") else LW)
    for (zi, side) in LAND[t_[:2]]:
        zx0, zw = xs[zi]
        ex = zx0 + (3.0 if side == "L" else zw - 3.0)
        sx = min(max(ex, x0 + 3.0), x0 + w_ - 3.0)
        arrow(ax, (sx, ay - 0.4), (ex, zy + zh + 0.4), color=ADV, lw=LW)

# ================= panel b: technique x modality effects =================
panel(ax, 0.3, 63.4, "b")
text(ax, 6.0, 61.6, "Effect on evidence: D destroys, S suppresses later records, H hides, A alters, - not affected. "
     "Legacy IDs: ATT&CK v19 and earlier.", size=FS, ha="left", va="center", style="italic")
groups = [("Defense Impairment (TA0112)", [
              ("T1685.005", "D records before the clear", "-", "-"),
              ("T1685.001", "S channel after switch-off", "-", "-"),
              ("T1685", "S Sysmon or agent stopped", "-", "-"),
              ("T1690", "S command-history records", "-", "-")]),
          ("Stealth (TA0005)", [
              ("T1070.004", "D dropped-file artefacts", "-", "D file record"),
              ("T1070.006", "A file times (simulated only)", "-", "-"),
              ("T1014", "H process, driver activity", "H process lists", "-"),
              ("T1055", "H actions in a host process", "A injection cues", "-"),
              ("T1055.012", "H hollowed host process", "A malfind cues", "-"),
              ("T1564.004", "H data in alternate streams", "-", "H outside PE"),
              ("T1027.002", "-", "-", "A import groups"),
              ("T1027", "A obfuscated script text", "-", "A string group")]),
          ("No ATT&CK technique", [
              ("LOSS", "D or S, matched benign rates", "D plugin group", "D missing group")])]
cols = [("ATT&CK v20.1 technique", 57.0), ("Legacy ID", 21.0), ("E1 host telemetry", 37.0), ("E2 memory", 20.0), ("E3 static file", 21.0)]
tx0, ytop, rh, hh, gh = 2.0, 59.2, 3.45, 4.0, 3.2
colx = []; xc = tx0
for _, w in cols:
    colx.append(xc); xc += w
TW = xc - tx0
y = ytop
ax.add_patch(Rectangle((tx0, y - hh), TW, hh, ec="none", fc="#E3E3E3", zorder=1))
for (name, _), x0 in zip(cols, colx):
    text(ax, x0 + 0.9, y - hh / 2, name, size=FS, weight="bold", ha="left")
y -= hh
for gname, rows in groups:
    ax.add_patch(Rectangle((tx0, y - gh), TW, gh, ec="none", fc="#F2F2F2", zorder=1))
    text(ax, tx0 + 0.9, y - gh / 2, gname, size=FS, weight="bold", style="italic", ha="left")
    y -= gh
    for tid, e1, e2, e3 in rows:
        if tid == "LOSS":
            name, leg = "Benign collection loss (rotation, outage)", "-"
        else:
            assert tid in active, f"{tid} is not an active ATT&CK v20.1 technique"
            name = f"{tid} {active[tid]['name']}"
            legs = sorted(l for l in legacy.get(tid, []) if l.startswith(("T1562", "T1070")))
            if len(legs) > 2:
                legs = [legs[0]] + ["." + l.split(".")[1] for l in legs[1:] if "." in l]
            leg = ", ".join(legs) if legs else "unchanged"
        for x0, c in zip(colx, (name, leg, e1, e2, e3)):
            if c[:2] in ("D ", "S ", "H ", "A ") and x0 != colx[0]:
                text(ax, x0 + 0.9, y - rh / 2, c[0], size=FS, weight="bold", ha="left")
                text(ax, x0 + 3.2, y - rh / 2, c[2:], size=FS, ha="left")
            else:
                text(ax, x0 + 0.9, y - rh / 2, c, size=FS, ha="left")
        y -= rh
        ax.plot([tx0, tx0 + TW], [y, y], color="#BDBDBD", lw=1.0, zorder=2)
ax.add_patch(Rectangle((tx0, y), TW, ytop - y, ec=BLACK, fc="none", lw=LW, zorder=3))
ax.plot([tx0, tx0 + TW], [ytop - hh, ytop - hh], color=BLACK, lw=LW, zorder=3)
for x0 in colx[1:]:
    ax.plot([x0, x0], [y, ytop], color=GREY, lw=1.0, zorder=3)
assert y > 0.2, f"table runs off the canvas (y={y:.1f})"

save(fig, "Fig2_threat_model", out)
