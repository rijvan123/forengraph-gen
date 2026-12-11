# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""replay_sizes.py - apply the replay operator to each D1 evidence-destroying incident and count the ground truth it
creates (events and deduplicated edges removed, nodes left without edges). Usage: python3 -I scripts/replay_sizes.py <s4_root>"""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from forengraph_gen.graphs import load_e1, dedup, edge_keys
from forengraph_gen.replay import replay_mask
root = sys.argv[1]
mk = json.load(open(f"{root}/out/replay_markers.json")); sp = {r["incident_id"]: r["split"] for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv"))}
rows = []
for iid, m in sorted(mk.items()):
    p = f"{root}/out/e1_graphs/{iid}.npz"
    if not os.path.exists(p): continue
    nodes, ev = load_e1(p); rem = replay_mask(ev, m["markers"]) if m["markers"] else np.zeros(len(ev["t"]), bool)
    Ef, Eo = dedup(ev, np.ones(len(rem), bool)), dedup(ev, ~rem)
    lost_edges = len(edge_keys(Ef) - edge_keys(Eo))
    alln = set(np.r_[Ef["src"], Ef["dst"]].tolist()); obsn = set(np.r_[Eo["src"], Eo["dst"]].tolist())
    rows.append({"incident_id": iid, "split": sp.get(iid, ""), "grade": m["grade"], "events": len(rem), "events_removed": int(rem.sum()),
                 "edges": len(edge_keys(Ef)), "edges_removed": lost_edges, "nodes_lost": len(alln - obsn),
                 "usable_ground_truth": m["grade"] in ("A", "B") and lost_edges >= 10})
with open(f"{root}/logs/replay_ground_truth.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
u = [r for r in rows if r["usable_ground_truth"]]
print("replays", len(rows), "usable", len(u), "edges removed in usable", sum(r["edges_removed"] for r in u), [ (r["incident_id"], r["split"], r["edges_removed"]) for r in u])
