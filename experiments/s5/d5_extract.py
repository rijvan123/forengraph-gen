# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/d5_extract.py - D5 PROVCON (analysed in place, never redistributed): copies the Sysmon, Security, PowerShell
and System XML exports out of each Windows host's .zip (nothing is executed) and writes the file list that
forengraph_gen.e1_build reads. Mirrors the D5 part of the S4 ext_index.py. Usage: python3 -I s5/d5_extract.py <repo> <dest>"""
import csv, glob, os, sys, zipfile
d5, d5x = sys.argv[1:3]
CORE = {"microsoft-windows-sysmon_operational.xml": "Sysmon", "security.xml": "Security",
        "microsoft-windows-powershell_operational.xml": "PowerShell", "system.xml": "System"}
files = []
for k, z in enumerate(sorted(glob.glob(os.path.join(d5, "*/logs/*_events_logs.zip")))):
    apt = z.split(os.sep)[-3]; host = os.path.basename(z).replace("_events_logs.zip", "")
    iid = f"D5_{k + 1:02d}"; dest = os.path.join(d5x, apt, host); os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            base = n.replace("\\", "/").rsplit("/", 1)[-1]
            if base.lower() in CORE:
                with zf.open(n) as src, open(os.path.join(dest, base), "wb") as dst: dst.write(src.read())
                files.append({"incident_id": iid, "descriptor": f"{apt}/{host}", "file": os.path.relpath(os.path.join(dest, base), d5x), "channel": CORE[base.lower()]})
with open(os.path.join(d5x, "d5_file_list.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(files[0])); w.writeheader(); w.writerows(files)
print("files", len(files))
