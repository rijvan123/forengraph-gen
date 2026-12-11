# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""masks.py - mask and tamper generators (Section 2.5, equation (7) operator A_c), applied at matched rates to
graphs of both classes. Every generator works on the raw, time-ordered E1 event list of one incident (so partial
loss of a repeated relation is handled) and returns an EventMask:
  removed[i]  event i is missing from the degraded evidence (deleted, never logged or lost)
  shifted[i]  event i is present but its time was altered (timestomping); t_obs holds the altered times
The ground truth of a mask is the complete event list itself; reconstruction is scored only on these masks and on
the replays (never on evidence that is truly incomplete).
Families (ATT&CK v20.1): MCAR / MAR / MNAR at 10-90%; T1685.005 log clearing (keep or drop the clearing event);
T1685.001 / T1685 / T1690 logging disabled (channel, provider or event type, from a switch-off time); T1070.004
file deletion; T1070.006 timestomp (simulated only); benign loss (rotation, size limit, service restart, collector
outage). E2: plugin-group loss and T1014 / T1055 / T1055.012 / T1564 hiding. E3: T1027.002 packing, T1027
obfuscation, header tampering, group loss. All randomness comes from a numpy Generator seeded per (graph, mask)."""
import dataclasses
import numpy as np
from forengraph_gen.schema import ET, CH, E2_GROUPS

RATES = (0.1, 0.3, 0.5, 0.7, 0.9)
E1_FAMILIES = ["MCAR", "MAR", "MNAR", "T1685.005", "T1685.005-keep", "T1685.001", "T1685", "T1690", "T1070.004",
               "T1070.006", "benign-rotation", "benign-size", "benign-restart", "benign-outage"]
# MNAR weights: the probability that an event is lost depends on the (hidden) event type itself - the events an
# operator most wants gone (process, file, registry, network and script activity) are lost more often.
MNAR_W = np.ones(len(ET)); 
for k, w in {"PROC_CREATE": 4, "EXEC": 4, "FILE_WRITE": 3, "FILE_DELETE": 3, "REG_WRITE": 3, "NET_CONNECT": 3,
             "SCRIPT": 4, "SERVICE_TASK": 3, "LOG_CONTROL": 4, "PROC_ACCESS": 0.5, "IMAGE_LOAD": 0.5}.items():
    MNAR_W[ET[k]] = w

@dataclasses.dataclass
class EventMask:
    family: str
    rate: float
    removed: np.ndarray
    shifted: np.ndarray
    t_obs: np.ndarray
    params: dict

def _calibrate(p_raw, rate):
    """Scale per-event loss weights so the expected loss equals `rate` (clipped to [0, 1])."""
    p = np.asarray(p_raw, float); s = p.mean()
    if s <= 0: return np.full_like(p, rate)
    lo, hi = 0.0, 1.0 / max(p.min(), 1e-9) if p.min() > 0 else 1e6
    for _ in range(60):  # bisection on the scale factor
        mid = (lo + hi) / 2
        if np.clip(p * mid, 0, 1).mean() < rate: lo = mid
        else: hi = mid
    return np.clip(p * hi, 0, 1)

def _cut_time(t, rng, lo=0.2, hi=0.8):
    """A switch time between the lo and hi event quantiles."""
    return float(np.quantile(t, rng.uniform(lo, hi))) if len(t) else 0.0

def e1_mask(ev, family, rate, rng, window_s=300):
    """ev: dict with arrays t, etype, chan, eid, src, dst (time-ordered raw events of one incident)."""
    t, et, ch, eid = ev["t"], ev["etype"], ev["chan"], ev["eid"]
    n = len(t); removed = np.zeros(n, bool); shifted = np.zeros(n, bool); t_obs = t.copy(); params = {}
    present = sorted(set(ch.tolist())) or [0]
    if family == "MCAR":
        removed = rng.random(n) < rate
    elif family == "MAR":   # buffer loss: depends on the observed event volume of each 60-s bucket
        b = ((t - t.min()) // 60).astype(np.int64) if n else np.zeros(0, np.int64)
        vol = np.bincount(b)[b] if n else np.zeros(0)
        removed = rng.random(n) < _calibrate(np.log1p(vol), rate)
    elif family == "MNAR":  # depends on the hidden events' own types
        removed = rng.random(n) < _calibrate(MNAR_W[et], rate)
    elif family.startswith("T1685.005"):   # clear one channel: every event of it before the clearing time
        c = int(rng.choice(present)); tc = _cut_time(t, rng, 0.2, 0.2 + 0.7 * rate)
        removed = (ch == c) & (t < tc); params = {"channel": int(c), "t_clear": tc, "keep_clear_event": family.endswith("keep")}
    elif family in ("T1685.001", "T1685", "T1690"):
        ts = _cut_time(t, rng, 1 - rate * 0.8 - 0.1, 0.95)
        if family == "T1690":   # command-history / script-block logging off
            sel = et == ET["SCRIPT"]; params = {"target": "SCRIPT"}
            if not sel.any(): sel = ch == CH["PowerShell"]
        elif family == "T1685":  # security tool (Sysmon provider) disabled or modified
            sel = ch == CH["Sysmon"]; params = {"target": "Sysmon"}
            if not sel.any(): c = int(rng.choice(present)); sel = ch == c; params = {"target": int(c)}
        else:                    # one Windows event channel disabled
            c = int(rng.choice(present)); sel = ch == c; params = {"target": int(c)}
        removed = sel & (t >= ts); params["t_switch_off"] = ts
    elif family == "T1070.004":  # file deletion: creation artefacts of dropped files disappear
        fw = np.isin(et, [ET["FILE_WRITE"], ET["FILE_TIME"]])
        files = np.unique(ev["dst"][fw])
        if len(files):
            gone = rng.choice(files, size=max(1, int(round(rate * len(files)))), replace=False)
            removed = fw & np.isin(ev["dst"], gone); params = {"files_deleted": int(len(gone))}
    elif family == "T1070.006":  # timestomp (simulated): shift times of file events by a random offset
        fe = np.isin(et, [ET["FILE_WRITE"], ET["FILE_TIME"], ET["EXEC"], ET["IMAGE_LOAD"]])
        sel = fe & (rng.random(n) < rate)
        off = rng.choice([-1, 1], size=n) * rng.uniform(3600, 3 * 365 * 86400, size=n)
        t_obs = np.where(sel, t + off, t); shifted = sel; params = {"max_offset_days": 1095}
    elif family == "benign-rotation":   # oldest part of one channel overwritten (no clearing event)
        c = int(rng.choice(present)); tc = _cut_time(t, rng, 0.1, 0.1 + 0.8 * rate)
        removed = (ch == c) & (t < tc); params = {"channel": int(c)}
    elif family == "benign-size":       # size limit: newest part of one channel not written
        c = int(rng.choice(present)); tc = _cut_time(t, rng, 0.9 - 0.8 * rate, 0.9)
        removed = (ch == c) & (t >= tc); params = {"channel": int(c)}
    elif family == "benign-restart":    # service restart: all channels silent for a span
        a = _cut_time(t, rng, 0.05, 0.9 - 0.8 * rate if rate < 0.9 else 0.1)
        b = float(np.quantile(t, min(0.99, np.searchsorted(np.sort(t), a) / max(n, 1) + rate))) if n else a
        removed = (t >= a) & (t < b); params = {"gap": [a, b]}
    elif family == "benign-outage":     # collector outage of one channel for a span
        c = int(rng.choice(present)); a = _cut_time(t, rng, 0.05, 0.5)
        b = float(np.quantile(t, min(0.99, np.searchsorted(np.sort(t), a) / max(n, 1) + rate))) if n else a
        removed = (ch == c) & (t >= a) & (t < b); params = {"channel": int(c), "gap": [a, b]}
    else:
        raise ValueError(family)
    if family.startswith("T1685.005") and not params.get("keep_clear_event"):
        pass  # the clearing event (1102 / 104) is written after the cut, so dropping it is a separate variant below
    return EventMask(family, rate, removed, shifted, t_obs, params)

def add_clear_event_variant(ev, m):
    """Variant 'drop the clearing event': also remove clearing events (Security 1102 / System 104) at or after t_clear."""
    if not m.family.startswith("T1685.005") or m.params.get("keep_clear_event"): return m
    clr = ((ev["chan"] == CH["Security"]) & (ev["eid"] == 1102)) | ((ev["chan"] == CH["System"]) & (ev["eid"] == 104))
    m.removed = m.removed | clr
    return m

# ---- E2 memory (one record = 9 plugin groups x 55 features) -------------------------------------------------------
E2_FAMILIES = ["group-loss", "T1014", "T1055", "T1055.012", "T1564"]
E2_TARGET = {"T1014": ["psxview", "modules", "callbacks"], "T1055": ["malfind", "ldrmodules"],
             "T1055.012": ["malfind", "ldrmodules", "dlllist"], "T1564": ["handles", "svcscan"]}

def e2_mask(group_of_feature, family, rng, benign_ref):
    """Returns (missing_groups[9] bool, tampered_feature_mask[55] bool, replacement[55] or None).
    group-loss: failed or partial acquisition drops 1-3 plugin groups (missing). Technique masks either drop the
    targeted groups (missing) or push them towards benign reference values (tampering), at random."""
    miss = np.zeros(len(E2_GROUPS), bool); tamper = np.zeros(len(group_of_feature), bool); repl = None
    if family == "group-loss":
        miss[rng.choice(len(E2_GROUPS), size=rng.integers(1, 4), replace=False)] = True
    else:
        gi = [E2_GROUPS.index(g) for g in E2_TARGET[family]]
        if rng.random() < 0.5: miss[gi] = True
        else:
            tamper = np.isin(group_of_feature, gi)
            repl = benign_ref[rng.integers(len(benign_ref))]   # a benign record's values (fitted on training data)
    return miss, tamper, repl

# ---- E3 PE structure -----------------------------------------------------------------------------------------------
E3_FAMILIES = ["group-loss", "T1027.002", "T1027", "header-tamper"]

def e3_mask(node_type, feats, family, rng, type_names):
    """node_type: types of one graph's nodes; feats: list of their feature vectors.
    Returns (missing[n] bool, tampered[n] bool, new_feats list). Packing (T1027.002) keeps one import library with a
    packer-like stub (few functions) and drops the others, and gives every section a high entropy; obfuscation
    (T1027) replaces the strings group with a low-count, high-entropy profile; header tampering perturbs header
    fields; group loss drops one node group (benign: incomplete feature extraction)."""
    T = {t: i for i, t in enumerate(type_names)}
    n = len(node_type); miss = np.zeros(n, bool); tam = np.zeros(n, bool); new = [f.copy() for f in feats]
    if family == "group-loss":
        g = rng.choice(["SECTION", "IMPORT_DLL", "STRINGS", "BYTES", "HEADER"])
        miss = node_type == T[g]
    elif family == "T1027.002":
        imp = np.where(node_type == T["IMPORT_DLL"])[0]
        if len(imp):
            tam[imp[0]] = True; v = np.zeros_like(new[imp[0]]); v[0] = np.log1p(rng.integers(2, 6)); v[1 + rng.integers(16)] = 1
            v[17 + rng.integers(32, size=3)] += 1; new[imp[0]] = v
            miss[imp[1:]] = True
        for s in np.where(node_type == T["SECTION"])[0]:
            tam[s] = True; new[s][2] = rng.uniform(7.2, 8.0)          # entropy of packed data
    elif family == "T1027":
        s = np.where(node_type == T["STRINGS"])[0]
        for i in s:
            tam[i] = True; v = new[i]; v[0] = np.log1p(rng.integers(5, 50)); v[4:] = v[4:] * rng.uniform(0.0, 0.3)
    elif family == "header-tamper":
        h = np.where(node_type == T["HEADER"])[0]
        for i in h:
            tam[i] = True; j = rng.choice(len(new[i]), size=8, replace=False); new[i][j] = rng.permutation(new[i][j])
    else:
        raise ValueError(family)
    return miss, tam, new
