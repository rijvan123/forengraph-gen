# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""d1_index.py - assign incident IDs (D1_0001...) to D1 descriptors with hash-verified Windows core-channel logs and
write the file list for e1_build plus the incident table (labels mapped to ATT&CK v20.1 by the S0 crosswalk).
Usage: python3 -I d1_index.py <d1_descriptors.csv> <d1_files.csv> <d1_provenance.csv> <out_files.csv> <out_incidents.csv>"""
import csv, sys
desc_csv, files_csv, prov_csv, out_files, out_inc = sys.argv[1:6]
ok = {r["path"] for r in csv.DictReader(open(prov_csv)) if r["status"] == "ok"}
bad = {r["path"] for r in csv.DictReader(open(prov_csv)) if r["status"] != "ok"}
files = {}
for r in csv.DictReader(open(files_csv)):
    if r["channel"] in ("Sysmon", "Security", "PowerShell", "System") and r["storage"] == "lfs":
        files.setdefault(r["descriptor"], []).append(r)
D = {r["descriptor"]: r for r in csv.DictReader(open(desc_csv))}
rows, frows = [], []
for k, d in enumerate(sorted(files)):
    iid = f"D1_{k + 1:04d}"
    fs = [f for f in files[d] if f["file"] in ok]
    r = D[d]
    rows.append({"incident_id": iid, "descriptor": d, "category": r["category"], "malware_family": r["malware_family"],
                 "descriptor_date": r["date"], "descriptor_year": r["year"], "attack_v20_1_ids": r["attack_v20_1_ids"],
                 "labels_as_published": r["labels_as_published"], "evidence_destroying": r["evidence_destroying"],
                 "hiding_obfuscation": r["hiding_obfuscation"], "auto_generated": r["author_is_dataset_analyzer"],
                 "n_files_ok": len(fs), "n_files_excluded": sum(f["file"] in bad for f in files[d]),
                 "channels": ";".join(sorted({f["channel"] for f in fs}))})
    for f in fs:
        frows.append({"incident_id": iid, "descriptor": d, "file": f["file"], "channel": f["channel"]})
for path, rr in ((out_files, frows), (out_inc, rows)):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
print("incidents", len(rows), "files", len(frows), "with excluded file", sum(r["n_files_excluded"] > 0 for r in rows))
