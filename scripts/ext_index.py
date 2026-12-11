# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""ext_index.py - file lists and incident tables for the external E1 sets.
D3 OTRF Security-Datasets: one incident per Windows host dataset (.zip of JSON events), ATT&CK labels from the
  _metadata YAML files (mapped to v20.1 with the S0 crosswalk); never mixed into D1 training.
D5 PROVCON (adopted at S4 by the latest-data check): one incident per Windows host; the Sysmon, Security,
  PowerShell and System XML exports are copied out of each host's .zip with zipfile (nothing is executed); the
  step-level attack annotations are kept for attack-path ground truth. Analysed in place, never redistributed.
Usage: python3 -I scripts/ext_index.py <d3_repo> <d5_repo> <d5_extract_dir> <crosswalk.csv> <active.csv> <out_dir>"""
import csv, glob, os, re, sys, zipfile
import yaml
d3, d5, d5x, cross_csv, active_csv, out = sys.argv[1:7]
ACTIVE = {r["technique_id"] for r in csv.DictReader(open(active_csv))}
CROSS = {r["legacy_id"]: r for r in csv.DictReader(open(cross_csv))}
def v20(t):
    t = t.upper()
    if t in ACTIVE: return t
    r = CROSS.get(t); return r["replacement_id"] if r and r["status"] == "revoked" else ""
# ---- D3 ----
meta = {}
for y in glob.glob(os.path.join(d3, "datasets/atomic/_metadata/*.yaml")):
    m = yaml.safe_load(open(y, encoding="utf-8")) or {}
    ids = []
    for am in m.get("attack_mappings") or []:
        t = str(am.get("technique") or ""); s = am.get("sub-technique")
        if t: ids.append(f"{t}.{int(s):03d}" if s not in (None, "") and str(s).isdigit() else t)
    for f in m.get("files") or []:
        meta[os.path.basename(str(f.get("link", "")))] = (m.get("id", ""), str(m.get("creation_date", "")), ids, m.get("title", ""))
inc, files = [], []
for k, z in enumerate(sorted(glob.glob(os.path.join(d3, "datasets/atomic/windows/**/host/*.zip"), recursive=True))):
    iid = f"D3_{k + 1:04d}"; rel = os.path.relpath(z, d3)
    mid, date, ids, title = meta.get(os.path.basename(z), ("", "", [], ""))
    inc.append({"incident_id": iid, "file": rel, "metadata_id": mid, "creation_date": date,
                "labels_as_published": ";".join(ids), "attack_v20_1_ids": ";".join(sorted({v20(i) for i in ids} - {""})),
                "tactic_dir": rel.split("/")[3]})
    files.append({"incident_id": iid, "descriptor": rel, "file": rel, "channel": ""})
for name, rows in (("d3_incidents.csv", inc), ("d3_file_list.csv", files)):
    with open(os.path.join(out, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---- D5 ----
CORE = {"microsoft-windows-sysmon_operational.xml": "Sysmon", "security.xml": "Security",
        "microsoft-windows-powershell_operational.xml": "PowerShell", "system.xml": "System"}
inc, files = [], []
for k, z in enumerate(sorted(glob.glob(os.path.join(d5, "*/logs/*_events_logs.zip")))):
    apt = z.split(os.sep)[-3]; host = os.path.basename(z).replace("_events_logs.zip", "")
    iid = f"D5_{k + 1:02d}"; dest = os.path.join(d5x, apt, host); os.makedirs(dest, exist_ok=True)
    chans = []
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            base = n.replace("\\", "/").rsplit("/", 1)[-1]
            if base.lower() in CORE:
                with zf.open(n) as src, open(os.path.join(dest, base), "wb") as dst:
                    dst.write(src.read())
                files.append({"incident_id": iid, "descriptor": f"{apt}/{host}", "file": os.path.relpath(os.path.join(dest, base), d5x), "channel": CORE[base.lower()]})
                chans.append(CORE[base.lower()])
    inc.append({"incident_id": iid, "apt": apt, "host": host, "zip": os.path.relpath(z, d5), "channels": ";".join(sorted(chans)),
                "annotation": os.path.join(apt, "annotation-attack.csv")})
for name, rows in (("d5_incidents.csv", inc), ("d5_file_list.csv", files)):
    with open(os.path.join(out, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("D3 incidents", len([r for r in open(os.path.join(out, 'd3_incidents.csv'))]) - 1, "D5 hosts", len(inc), "D5 files", len(files))
