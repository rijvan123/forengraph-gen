#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""d1_git_dates.py - date each D1 descriptor by when its log data first entered the repository.

Descriptor `date:` fields can reflect re-cataloguing (66 descriptors at S0 were rewritten by
dataset_analyzer.py in 2025-2026). For a temporal split we also need the date the evidence itself
first appeared. Each LFS pointer stub encodes the SHA-256 of its log, so the pointer's Git blob ID is
stable across moves and renames; its earliest 'added' commit date is an upper bound on when the
log was produced.
Inputs : d1_git_added_raw.txt  (git log --raw --no-abbrev --no-renames --diff-filter=AM --format='@@%H %cI' -- datasets/)
         d1_ls_tree_head.txt   (git ls-tree -r HEAD datasets/)
         d1_descriptors.csv    (from d1_coverage.py) and the repo dir (to re-read descriptor file lists)
Outputs: d1_git_dates.csv and a 'git_dating' block merged into d1_antiforensic_coverage.json
Usage  : python3 -I d1_git_dates.py <repo_dir> <logs_dir>
"""
import csv, json, os, re, sys, collections
import yaml

repo, logs = sys.argv[1], sys.argv[2]

first_seen = {}  # blob id -> earliest ISO date
cur_date = None
for line in open(os.path.join(logs, "d1_git_added_raw.txt"), encoding="utf-8"):
    line = line.rstrip("\n")
    if line.startswith("@@"):
        cur_date = line.split()[1]
        continue
    m = re.match(r"^:\d+ \d+ [0-9a-f]+ ([0-9a-f]{40}) [AM]\t(.+)$", line)
    if m and cur_date:
        blob = m.group(1)
        # ISO strings with offsets: compare as UTC-normalised via datetime
        if blob not in first_seen or cur_date < first_seen[blob]:
            first_seen[blob] = cur_date

from datetime import datetime, timezone
def utc(s):
    return datetime.fromisoformat(s).astimezone(timezone.utc)

# re-normalise to true UTC minima (string compare above is only a pre-filter within the same offset)
first_seen_utc = {}
cur_date = None
for line in open(os.path.join(logs, "d1_git_added_raw.txt"), encoding="utf-8"):
    line = line.rstrip("\n")
    if line.startswith("@@"):
        cur_date = utc(line.split()[1]); continue
    m = re.match(r"^:\d+ \d+ [0-9a-f]+ ([0-9a-f]{40}) [AM]\t(.+)$", line)
    if m and cur_date:
        b = m.group(1)
        if b not in first_seen_utc or cur_date < first_seen_utc[b]:
            first_seen_utc[b] = cur_date

head_blob = {}
for line in open(os.path.join(logs, "d1_ls_tree_head.txt"), encoding="utf-8"):
    m = re.match(r"^\d+ blob ([0-9a-f]{40})\t(.+)$", line.rstrip("\n"))
    if m:
        head_blob[m.group(2)] = m.group(1)

rows = list(csv.DictReader(open(os.path.join(logs, "d1_descriptors.csv"), encoding="utf-8")))
PREFIXES = ("https://media.githubusercontent.com/media/splunk/attack_data/master/",
            "https://raw.githubusercontent.com/splunk/attack_data/master/")

def files_of(desc_rel):
    d = yaml.safe_load(open(os.path.join(repo, desc_rel), encoding="utf-8")) or {}
    out = []
    for ds in (d.get("datasets") or []):
        if isinstance(ds, dict) and ds.get("path"):
            out.append(str(ds["path"]))
    for u in (d.get("dataset") or []):
        out.append(str(u))
    norm = []
    for p in out:
        for pre in PREFIXES:
            if p.startswith(pre):
                p = p[len(pre):]
        norm.append(p.lstrip("/"))
    return norm

out = []
for r in rows:
    fl = files_of(r["descriptor"])
    dates = [first_seen_utc[head_blob[p]] for p in fl if p in head_blob and head_blob[p] in first_seen_utc]
    yml_blob = head_blob.get(r["descriptor"])
    first_data = min(dates) if dates else None
    out.append({
        "descriptor": r["descriptor"], "descriptor_date": r["date"],
        "author_is_dataset_analyzer": r["author_is_dataset_analyzer"],
        "data_first_added_utc": first_data.date().isoformat() if first_data else "",
        "data_year_by_git": first_data.year if first_data else "",
        "descriptor_file_first_added_utc": first_seen_utc[yml_blob].date().isoformat() if yml_blob in first_seen_utc else "",
        "n_windows_core_channels": r["n_windows_core_channels"],
        "evidence_destroying": r["evidence_destroying"],
    })
with open(os.path.join(logs, "d1_git_dates.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)

def split_of(y):
    try: y = int(y)
    except Exception: return "undated"
    return "train" if 2020 <= y <= 2024 else ("test" if 2025 <= y <= 2026 else "outside")

def shift(rs):
    c = collections.Counter((split_of(str(r["descriptor_date"])[:4]), split_of(r["data_year_by_git"])) for r in rs)
    return {f"{a}->{b}": n for (a, b), n in sorted(c.items())}

win = [r for r in out if int(r["n_windows_core_channels"]) > 0]
ed = [r for r in win if r["evidence_destroying"] == "True"]
block = {
    "method": "earliest commit date at which each log's LFS pointer blob entered the repository (moves keep the blob ID)",
    "history_commits": None,
    "windows_descriptors_split_by_descriptor_date_vs_git_date": shift(win),
    "evidence_destroying_split_by_descriptor_date_vs_git_date": shift(ed),
    "windows_descriptors_git_years": dict(sorted(collections.Counter(str(r["data_year_by_git"]) for r in win).items())),
    "evidence_destroying_git_years": dict(sorted(collections.Counter(str(r["data_year_by_git"]) for r in ed).items())),
    "analyzer_dated_windows_descriptors_git_years": dict(sorted(collections.Counter(str(r["data_year_by_git"]) for r in win if r["author_is_dataset_analyzer"] == "True").items())),
}
js_path = os.path.join(logs, "d1_antiforensic_coverage.json")
js = json.load(open(js_path, encoding="utf-8"))
js["git_dating"] = block
json.dump(js, open(js_path, "w", encoding="utf-8"), indent=2)
print(json.dumps(block, indent=2))
