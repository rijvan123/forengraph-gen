#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""d1_coverage.py - S0 anti-forensic coverage count for D1 (Splunk attack_data).

Reads the YAML descriptors and the Git LFS pointer stubs of a sparse, blob-less clone made with
GIT_LFS_SKIP_SMUDGE=1 (no log content is downloaded or executed) and writes:
  d1_descriptors.csv            one row per descriptor (date, labels, v20.1 IDs, channels, sizes, flags)
  d1_antiforensic_coverage.json summary counts used in the S0 readiness record
Usage: python3 -I d1_coverage.py <repo_dir> <attack_v20_1_crosswalk.csv> <attack_v20_1_active.csv> <out_dir> <commit>
Both descriptor schemas are handled: the current one (datasets: [{name, path, sourcetype, source}])
and the legacy one (dataset: [URL, ...] + sourcetypes: [...]).
"""
import csv, collections, glob, json, os, re, sys
import yaml

repo, cross_csv, active_csv, out_dir, commit = sys.argv[1:6]
os.makedirs(out_dir, exist_ok=True)

# ---- ATT&CK v20.1 lookup tables (from build_attack_crosswalk.py) ---------------------------
ACTIVE = {r["technique_id"]: r for r in csv.DictReader(open(active_csv, encoding="utf-8"))}
CROSS = {r["legacy_id"]: r for r in csv.DictReader(open(cross_csv, encoding="utf-8"))}

def to_v20(tid):
    """Map a dataset label to its Enterprise ATT&CK v20.1 ID via revoked-by relationships."""
    t = str(tid).strip().upper()
    if t in ACTIVE:
        return t, "active"
    if t in CROSS:
        r = CROSS[t]
        return (r["replacement_id"], "revoked") if r["status"] == "revoked" and r["replacement_id"] else ("", r["status"])
    return "", "unknown"

# ---- Windows channel classification ---------------------------------------------------------
CORE = ("Sysmon", "Security", "PowerShell", "System")

def channel_from_source(src):
    s = str(src or "").strip().lower()
    if "wineventlog" not in s:
        return None
    if "microsoft-windows-sysmon/operational" in s:
        return "Sysmon"
    if s.endswith(":security"):
        return "Security"
    if "microsoft-windows-powershell/operational" in s or s.endswith(":windows powershell"):
        return "PowerShell"
    if s.endswith(":system"):
        return "System"
    return "OtherWindows"

def channel_from_filename(fn):
    f = os.path.basename(fn).lower()
    if "sysmon" in f: return "Sysmon"
    if "powershell" in f or "pwsh" in f or "4104" in f: return "PowerShell"
    if "security" in f or "4688" in f or "4624" in f: return "Security"
    if "system" in f: return "System"
    return None

PREFIXES = ("https://media.githubusercontent.com/media/splunk/attack_data/master/",
            "https://raw.githubusercontent.com/splunk/attack_data/master/",
            "https://github.com/splunk/attack_data/raw/master/")

def local_path(p):
    p = str(p).strip()
    for pre in PREFIXES:
        if p.startswith(pre):
            p = p[len(pre):]
    return os.path.join(repo, p.lstrip("/"))

def pointer(path):
    """Return (lfs_oid, size_bytes, kind) from an LFS pointer stub; kind = lfs | git | missing."""
    if not os.path.isfile(path):
        return "", 0, "missing"
    with open(path, "rb") as fh:
        head = fh.read(300)
    if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        txt = head.decode("ascii", "replace")
        oid = re.search(r"oid sha256:([0-9a-f]{64})", txt)
        size = re.search(r"\nsize (\d+)", txt)
        return (oid.group(1) if oid else ""), (int(size.group(1)) if size else 0), "lfs"
    return "", os.path.getsize(path), "git"

# ---- Technique groups (stated definitions, v20.1 IDs) ---------------------------------------
EVIDENCE_DESTROYING = {"T1685", "T1685.001", "T1685.002", "T1685.004", "T1685.005", "T1685.006", "T1690"}  # Defense Impairment: tools, logs, history
INDICATOR_REMOVAL_PREFIX = "T1070"                                                                     # Stealth: Indicator Removal and subs
HIDING_PREFIXES = ("T1014", "T1027", "T1036", "T1055", "T1564")                                          # Stealth: rootkit, obfuscation, masquerading, injection, hide artefacts

def is_evidence_destroying(v):
    return v in EVIDENCE_DESTROYING or v == INDICATOR_REMOVAL_PREFIX or v.startswith(INDICATOR_REMOVAL_PREFIX + ".")

def is_hiding(v):
    return any(v == p or v.startswith(p + ".") for p in HIDING_PREFIXES)

# ---- Parse descriptors ----------------------------------------------------------------------
rows, file_refs, file_rows = [], collections.defaultdict(list), []
files = sorted(f for f in glob.glob(os.path.join(repo, "datasets", "**", "*.yml"), recursive=True)
               if os.path.basename(f) != "TEMPLATE.yml")
for f in files:
    rel = os.path.relpath(f, repo)
    d = yaml.safe_load(open(f, encoding="utf-8")) or {}
    parts = rel.split(os.sep)
    category = parts[1] if len(parts) > 2 else ""
    family = parts[2] if category == "malware" and len(parts) > 3 else ""
    date = str(d.get("date", "") or "")
    year = int(date[:4]) if re.match(r"^\d{4}", date) else None
    author = str(d.get("author", "") or "")
    labels = [str(t).strip() for t in (d.get("mitre_technique") or []) if str(t).strip()]
    mapped = [to_v20(t) for t in labels]
    v20 = sorted({m[0] for m in mapped if m[0]})
    # datasets in either schema -> list of (path, source)
    items = []
    if isinstance(d.get("datasets"), list):
        for ds in d["datasets"]:
            if isinstance(ds, dict) and ds.get("path"):
                items.append((ds["path"], ds.get("source") or ds.get("sourcetype")))
    if isinstance(d.get("dataset"), list):
        sts = [str(s) for s in (d.get("sourcetypes") or [])]
        for url in d["dataset"]:
            if len(sts) == 1:
                items.append((url, sts[0]))
            else:  # several source types: infer the channel from the file name when the source list is Windows
                win = [s for s in sts if "wineventlog" in s.lower()]
                ch = channel_from_filename(url) if win else None
                src = next((s for s in win if channel_from_source(s) == ch), None) if ch else None
                items.append((url, src or (sts[0] if sts else "")))
    ch_sizes = collections.Counter()
    total_size, n_missing, kinds = 0, 0, collections.Counter()
    win_files = []
    for p, src in items:
        lp = local_path(p)
        oid, size, kind = pointer(lp)
        kinds[kind] += 1
        n_missing += kind == "missing"
        total_size += size
        ch = channel_from_source(src)
        file_rows.append({"descriptor": rel, "file": os.path.relpath(lp, repo), "source": src, "channel": ch or "",
                          "storage": kind, "lfs_oid": oid, "bytes": size})
        if ch in CORE:
            ch_sizes[ch] += size
            win_files.append(os.path.relpath(lp, repo))
            file_refs[os.path.relpath(lp, repo)].append(rel)
    chans = sorted(c for c in CORE if c in ch_sizes or any(channel_from_source(s) == c for _, s in items))
    other_win = any(channel_from_source(s) == "OtherWindows" for _, s in items)
    rows.append({
        "descriptor": rel, "category": category, "malware_family": family, "date": date, "year": year,
        "author_is_dataset_analyzer": "dataset_analyzer" in author,
        "labels_as_published": ";".join(labels), "attack_v20_1_ids": ";".join(v20),
        "labels_revoked": ";".join(f"{t}->{m[0]}" for t, m in zip(labels, mapped) if m[1] == "revoked"),
        "labels_unknown": ";".join(t for t, m in zip(labels, mapped) if m[1] in ("unknown", "deprecated")),
        "n_files": len(items), "files_missing_in_checkout": n_missing, "lfs_files": kinds["lfs"],
        "windows_core_channels": ";".join(chans), "n_windows_core_channels": len(chans),
        "other_windows_channels": other_win,
        "bytes_windows_core": sum(ch_sizes.values()), "bytes_all_files": total_size,
        "evidence_destroying": any(is_evidence_destroying(v) for v in v20),
        "hiding_obfuscation": any(is_hiding(v) for v in v20),
        "timestomp_T1070_006": "T1070.006" in v20,
        "indicator_blocking_T1562_006": any(t.upper() == "T1562.006" for t in labels),
        "_win_files": win_files,
    })

# ---- Duplicate references (the same log file listed by more than one descriptor) -------------
dup_files = {k: v for k, v in file_refs.items() if len(v) > 1}
for r in rows:
    r["windows_files_shared_with_other_descriptor"] = sum(1 for x in r["_win_files"] if x in dup_files)

# ---- Write per-file CSV (every log file referenced by a descriptor, with its channel and LFS pointer)
with open(os.path.join(out_dir, "d1_files.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(file_rows[0].keys()))
    w.writeheader(); w.writerows(file_rows)

# ---- Write per-descriptor CSV -----------------------------------------------------------------
cols = [k for k in rows[0].keys() if not k.startswith("_")]
with open(os.path.join(out_dir, "d1_descriptors.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)

# ---- Summary ----------------------------------------------------------------------------------
def yr_hist(rs):
    c = collections.Counter(r["year"] for r in rs)
    return {str(k): c[k] for k in sorted(k for k in c if k is not None)} | ({"undated": c[None]} if c[None] else {})

def split(rs):
    return {"train_2020_2024": sum(1 for r in rs if r["year"] and 2020 <= r["year"] <= 2024),
            "test_2025_2026": sum(1 for r in rs if r["year"] and 2025 <= r["year"] <= 2026),
            "outside_or_undated": sum(1 for r in rs if not r["year"] or r["year"] < 2020 or r["year"] > 2026)}

win = [r for r in rows if r["n_windows_core_channels"] > 0]
multi = [r for r in win if r["n_windows_core_channels"] >= 2]
only = collections.Counter(r["windows_core_channels"] for r in win if r["n_windows_core_channels"] == 1)
ed_win = [r for r in win if r["evidence_destroying"]]
hid = [r for r in rows if r["hiding_obfuscation"]]
hid_win = [r for r in hid if r["n_windows_core_channels"] > 0]
labels_all = sorted({t.strip().upper() for r in rows for t in r["labels_as_published"].split(";") if t})
v20_all = sorted({t for r in rows for t in r["attack_v20_1_ids"].split(";") if t})
uniq_win_bytes = 0
seen = set()
for r in win:
    for x in r["_win_files"]:
        if x not in seen:
            seen.add(x)
            uniq_win_bytes += pointer(os.path.join(repo, x))[1]

def label_breakdown(rs):
    c = collections.Counter()
    for r in rs:
        for t in r["labels_as_published"].split(";"):
            if not t:
                continue
            v, _ = to_v20(t)
            if v and is_evidence_destroying(v):
                name = (CROSS.get(t.upper()) or ACTIVE.get(t.upper()) or {}).get("legacy_name") or (ACTIVE.get(t.upper()) or {}).get("name", "")
                c[f"{t.upper()} {name} -> {v}"] += 1
    return dict(c.most_common())

def v20_breakdown(rs, pred):
    c = collections.Counter(v for r in rs for v in r["attack_v20_1_ids"].split(";") if v and pred(v))
    return {f"{k} {ACTIVE.get(k, {}).get('name', '')}": n for k, n in c.most_common()}

summary = {
    "dataset": "D1 Splunk attack_data", "commit": commit, "descriptors_parsed": len(rows),
    "descriptor_years": yr_hist(rows),
    "descriptors_auto_generated_by_dataset_analyzer": sum(r["author_is_dataset_analyzer"] for r in rows),
    "descriptors_with_technique_labels": sum(1 for r in rows if r["labels_as_published"]),
    "distinct_technique_labels_as_published": len(labels_all),
    "distinct_attack_v20_1_ids_after_crosswalk": len(v20_all),
    "labels_revoked_in_v20_1": sorted({x for r in rows for x in r["labels_revoked"].split(";") if x}),
    "labels_unknown_or_deprecated": sorted({x for r in rows for x in r["labels_unknown"].split(";") if x}),
    "malware_family_directories": len({r["malware_family"] for r in rows if r["malware_family"]}),
    "windows_core_channel_definition": "Sysmon, Security, PowerShell or System event log in XML or classic WinEventLog form",
    "descriptors_with_windows_core_logs": len(win),
    "windows_core_log_files_unique": len(seen),
    "windows_core_log_gb_by_lfs_pointer_unique_files": round(uniq_win_bytes / 1e9, 2),
    "windows_core_log_files_referenced_by_more_than_one_descriptor": sum(1 for k in dup_files if k in seen),
    "windows_descriptors_years": yr_hist(win), "windows_descriptors_split": split(win),
    "windows_descriptors_with_2plus_core_channels": len(multi),
    "windows_descriptors_single_channel": dict(only),
    "windows_descriptors_with_other_windows_channels_too": sum(1 for r in win if r["other_windows_channels"]),
    "windows_descriptors_auto_generated_by_dataset_analyzer": sum(r["author_is_dataset_analyzer"] for r in win),
    "evidence_destroying_definition": "v20.1 T1685 (+.001 .002 .004 .005 .006), T1690, and Indicator Removal T1070 (+ all subs)",
    "evidence_destroying_with_windows_core_logs": len(ed_win),
    "evidence_destroying_split": split(ed_win),
    "evidence_destroying_with_2plus_channels": sum(1 for r in ed_win if r["n_windows_core_channels"] >= 2),
    "evidence_destroying_auto_generated_by_dataset_analyzer": sum(r["author_is_dataset_analyzer"] for r in ed_win),
    "evidence_destroying_by_published_label": label_breakdown(ed_win),
    "evidence_destroying_descriptors": [r["descriptor"] for r in ed_win],
    "hiding_obfuscation_definition": "v20.1 T1014, T1027*, T1036*, T1055*, T1564*",
    "hiding_obfuscation_descriptors_any_logs": len(hid),
    "hiding_obfuscation_with_windows_core_logs": len(hid_win),
    "hiding_obfuscation_by_v20_1_id_windows": v20_breakdown(hid_win, is_hiding),
    "timestomp_T1070_006_descriptors": sum(r["timestomp_T1070_006"] for r in rows),
    "indicator_blocking_T1562_006_descriptors": sum(r["indicator_blocking_T1562_006"] for r in rows),
    "defense_impairment_TA0112_with_windows_core_logs": v20_breakdown(win, lambda v: "TA0112" in ACTIVE.get(v, {}).get("tactics", "")),
}
json.dump(summary, open(os.path.join(out_dir, "d1_antiforensic_coverage.json"), "w", encoding="utf-8"), indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "evidence_destroying_descriptors"}, indent=2))
