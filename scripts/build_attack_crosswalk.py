#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""build_attack_crosswalk.py - S0 ATT&CK legacy-to-current crosswalk for ForenGraph-GEN.

Reads an Enterprise ATT&CK STIX 2.1 bundle (here v20.1) and writes:
  * attack_v20_1_revocations.txt  - human-readable report: version, tactic counts, every revoked
                                    technique with its revoked-by replacement (chains followed),
                                    deprecated techniques, and the techniques the study relies on;
  * attack_v20_1_crosswalk.csv    - one row per revoked or deprecated technique ID;
  * attack_v20_1_active.csv       - every active technique / sub-technique with its tactics.
Usage: python3 -I build_attack_crosswalk.py <bundle.json> <out_dir>
Only the local JSON file is read; nothing is executed from it.
"""
import csv, json, sys, os
from collections import defaultdict, Counter

bundle_path, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
objs = json.load(open(bundle_path, encoding="utf-8"))["objects"]

def ext_id(o):  # ATT&CK external ID (e.g. T1070.001, TA0005)
    for r in o.get("external_references", []):
        if r.get("source_name") == "mitre-attack":
            return r.get("external_id")
    return None

coll = next(o for o in objs if o["type"] == "x-mitre-collection")
version, modified = coll.get("x_mitre_version"), coll.get("modified")

tactics = {o["x_mitre_shortname"]: (ext_id(o), o["name"]) for o in objs
           if o["type"] == "x-mitre-tactic" and not o.get("revoked") and not o.get("x_mitre_deprecated")}
aps = {o["id"]: o for o in objs if o["type"] == "attack-pattern"}
by_ext = defaultdict(list)
for o in aps.values():
    by_ext[ext_id(o)].append(o)

revoked_by = {}  # stix id -> stix id of replacement
for r in objs:
    if r["type"] == "relationship" and r.get("relationship_type") == "revoked-by" and r["source_ref"] in aps:
        revoked_by[r["source_ref"]] = r["target_ref"]

def status(o):
    if o.get("revoked"): return "revoked"
    if o.get("x_mitre_deprecated"): return "deprecated"
    return "active"

def tactic_list(o):
    out = []
    for k in o.get("kill_chain_phases", []):
        if k.get("kill_chain_name") == "mitre-attack" and k["phase_name"] in tactics:
            out.append(tactics[k["phase_name"]][0])
    return out

def resolve(sid, depth=0):  # follow revoked-by chains to the final object
    o = aps[sid]
    if o.get("revoked") and sid in revoked_by and depth < 10:
        return resolve(revoked_by[sid], depth + 1)
    return o

active = [o for o in aps.values() if status(o) == "active"]
n_sub = sum(1 for o in active if o.get("x_mitre_is_subtechnique"))
tac_count = Counter(t for o in active for t in tactic_list(o))

# active list
with open(os.path.join(out_dir, "attack_v20_1_active.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["technique_id", "name", "is_subtechnique", "tactics", "platforms", "stix_id", "modified"])
    for o in sorted(active, key=lambda o: ext_id(o)):
        w.writerow([ext_id(o), o["name"], bool(o.get("x_mitre_is_subtechnique")), ";".join(tactic_list(o)),
                    ";".join(o.get("x_mitre_platforms", [])), o["id"], o.get("modified")])

# crosswalk of revoked / deprecated
rows = []
for o in aps.values():
    st = status(o)
    if st == "active":
        continue
    tgt = resolve(o["id"]) if st == "revoked" else None
    rows.append({
        "legacy_id": ext_id(o), "legacy_name": o["name"], "status": st,
        "replacement_id": ext_id(tgt) if tgt is not None and tgt is not o else "",
        "replacement_name": tgt["name"] if tgt is not None and tgt is not o else "",
        "replacement_status": status(tgt) if tgt is not None and tgt is not o else "",
        "replacement_tactics": ";".join(tactic_list(tgt)) if tgt is not None and tgt is not o else "",
        "legacy_modified": o.get("modified"),
    })
rows.sort(key=lambda r: (r["legacy_id"] or ""))
with open(os.path.join(out_dir, "attack_v20_1_crosswalk.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

# techniques the study relies on (Section 2.5 / Fig. 2 of the prompt) and the legacy families
focus_prefixes = ("T1070", "T1562", "T1685", "T1690", "T1014", "T1027", "T1036", "T1055", "T1564", "T1218")
L = []
L.append(f"Enterprise ATT&CK STIX bundle: version {version}, modified {modified}")
L.append(f"Source file: {os.path.basename(bundle_path)}")
L.append(f"Active techniques + sub-techniques: {len(active)} ({len(active) - n_sub} techniques, {n_sub} sub-techniques)")
L.append(f"Revoked attack-patterns: {sum(1 for o in aps.values() if o.get('revoked'))}; deprecated: {sum(1 for o in aps.values() if status(o) == 'deprecated')}")
L.append("")
L.append("Tactics (active techniques + sub-techniques per tactic):")
for sn, (tid, name) in sorted(tactics.items(), key=lambda kv: kv[1][0]):
    L.append(f"  {tid}  {name:24s} {tac_count.get(tid, 0)}")
L.append("")
L.append("Revoked -> replacement (revoked-by chains followed), focus families " + ", ".join(focus_prefixes) + ":")
for r in rows:
    if r["status"] == "revoked" and (r["legacy_id"] or "").startswith(focus_prefixes):
        L.append(f"  {r['legacy_id']:10s} {r['legacy_name'][:44]:44s} -> {r['replacement_id']:10s} {r['replacement_name']} [{r['replacement_tactics']}]")
L.append("")
L.append("Deprecated (no replacement), focus families:")
for r in rows:
    if r["status"] == "deprecated" and (r["legacy_id"] or "").startswith(focus_prefixes):
        L.append(f"  {r['legacy_id']:10s} {r['legacy_name']}")
L.append("")
L.append("Active techniques in the focus families (current IDs to use everywhere):")
for o in sorted(active, key=lambda o: ext_id(o)):
    if ext_id(o).startswith(focus_prefixes):
        L.append(f"  {ext_id(o):10s} {o['name'][:60]:60s} [{';'.join(tactic_list(o))}]")
L.append("")
L.append("All revoked techniques (any family):")
for r in rows:
    if r["status"] == "revoked":
        L.append(f"  {r['legacy_id']:10s} {r['legacy_name'][:44]:44s} -> {r['replacement_id']:10s} {r['replacement_name']}")
open(os.path.join(out_dir, "attack_v20_1_revocations.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:12 + len(tactics)]))
print(f"... {len(rows)} revoked/deprecated rows written")
