# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""splits.py - leakage-safe splits (Section 1 Rigour; S2/S3 settings).
E1 (D1): by event time, not descriptor date (66 descriptors were re-dated by an analyser tool): an incident's time is
  its first event. train <= 2023-06-30 < val <= 2023-12-31 < cal <= 2024-12-31 < test (2025-2026). Group-aware:
  incidents that share any log file (same SHA-256) form one group and go to the split of the group's earliest
  incident, so no subgraph of a test incident is in training. D3 is a cross-source test only; D5 an external
  attack-path test only; neither is ever used for fitting.
E2 (D2): malware by year (train <= 2018 with its latest 20% by month as calibration, test 2019-2021); benign records carry no year, so they are split
  at random in the same proportions with a fixed seed (stated limitation). Exact duplicates were removed before.
E3 (D4): by first-seen month (train <= 2017-12, cal 2018, test 2019-2021); test families unseen in training are the
  open-set ('unknown family') cases.
Base-rate streams: test-set streams with 1%, 5% and 10% positives (E2 malicious; E1 evidence-destroying incidents),
  20 resamples each, fixed seed.
Usage: python3 -I scripts/run.py forengraph_gen.splits <s4_root>"""
import collections, csv, json, os, sys
from datetime import datetime, timezone
import numpy as np
from forengraph_gen.schema import SEED

def ts(s): return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()
E1_CUTS = [("train", ts("2023-07-01")), ("val", ts("2024-01-01")), ("cal", ts("2025-01-01")), ("test", float("inf"))]

def e1_split(root):
    inc = {r["incident_id"]: r for r in csv.DictReader(open(f"{root}/out/d1_incidents.csv"))}
    summ = {r["incident_id"]: r for r in csv.DictReader(open(f"{root}/out/e1_summary.csv"))}
    sha = {r["path"]: r["sha256"] for r in csv.DictReader(open(f"{root}/logs/d1_provenance.csv")) if r["status"] == "ok"}
    files = collections.defaultdict(set)
    for r in csv.DictReader(open(f"{root}/out/d1_file_list.csv")): files[r["incident_id"]].add(sha.get(r["file"], r["file"]))
    # union-find over shared file hashes
    parent = {i: i for i in inc}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    by_hash = collections.defaultdict(list)
    for i, hs in files.items():
        for h in hs: by_hash[h].append(i)
    for lst in by_hash.values():
        for j in lst[1:]: parent[find(j)] = find(lst[0])
    rows = []
    usable = [i for i in inc if i in summ and int(summ[i]["edges_raw"]) > 0]
    group_t = {}
    for i in usable:
        g = find(i); t = float(summ[i]["t_first"]); group_t[g] = min(group_t.get(g, t), t)
    for i in sorted(inc):
        s = summ.get(i); reason = ""
        if s is None: split, reason = "excluded", "only log file failed the LFS pointer check"
        elif int(s["edges_raw"]) == 0: split, reason = "excluded", "no Windows event records (non-event export in a Windows-labelled file)"
        else:
            gt = group_t[find(i)]; split = next(n for n, c in E1_CUTS if gt < c)
        t_first = float(s["t_first"]) if s and s["t_first"] else None
        rows.append({"incident_id": i, "group": find(i), "split": split, "exclusion_reason": reason,
                     "first_event_utc": datetime.fromtimestamp(t_first, timezone.utc).strftime("%Y-%m-%d") if t_first else "",
                     "descriptor_year": inc[i]["descriptor_year"], "evidence_destroying": inc[i]["evidence_destroying"],
                     "hiding_obfuscation": inc[i]["hiding_obfuscation"], "malware_family": inc[i]["malware_family"],
                     "attack_v20_1_ids": inc[i]["attack_v20_1_ids"], "nodes": s["nodes"] if s else 0, "edges_dedup": s["edges_dedup"] if s else 0,
                     "channels": inc[i]["channels"]})
    return rows

def e2_split(root, rng):
    z = np.load(f"{root}/out/e2_graphs.npz")
    mal, yr, mo = z["is_malicious"], z["year"], z["month"]
    split = np.empty(len(mal), dtype="U5")
    # prompt rule: train <= 2018, test 2019-2021; the calibration split is the latest 20% of the training period
    tkey = yr.astype(np.int64) * 12 + mo
    tr = np.where((mal == 1) & (yr <= 2018))[0]
    cut = np.quantile(tkey[tr], 0.8)
    split[tr] = np.where(tkey[tr] > cut, "cal", "train"); split[(mal == 1) & (yr >= 2019)] = "test"
    m = mal == 1; frac = {k: float((split[m] == k).mean()) for k in ("train", "cal", "test")}
    b = np.where(mal == 0)[0]; rng.shuffle(b)
    n1 = int(round(frac["train"] * len(b))); n2 = n1 + int(round(frac["cal"] * len(b)))
    split[b[:n1]] = "train"; split[b[n1:n2]] = "cal"; split[b[n2:]] = "test"
    return split, frac

def e3_split(root):
    z = np.load(f"{root}/out/e3_graphs.npz")
    ap = z["appeared"]; yrs = np.array([int(a[:4]) if a[:4].isdigit() else 0 for a in ap])
    split = np.where(yrs <= 2017, "train", np.where(yrs == 2018, "cal", "test"))
    fam = z["family_label"]; seen = set(fam[split == "train"].tolist())
    open_set = np.array([s != "train" and f not in seen for s, f in zip(split, fam)])
    return split, open_set, fam

def streams(pos_idx, neg_idx, rates, n_rep, rng):
    out = {}
    for r in rates:
        reps = []
        for _ in range(n_rep):
            n_pos = max(1, int(round(r * len(neg_idx) / (1 - r))))
            p = rng.choice(pos_idx, size=n_pos, replace=n_pos > len(pos_idx))
            reps.append(np.r_[p, neg_idx].tolist())
        out[str(r)] = {"n_pos": int(n_pos), "n_neg": int(len(neg_idx)), "replace": bool(n_pos > len(pos_idx)), "resamples": reps}
    return out

def main():
    root = sys.argv[1]; rng = np.random.default_rng(SEED)
    os.makedirs(f"{root}/out/splits", exist_ok=True)
    e1 = e1_split(root)
    with open(f"{root}/out/splits/e1_d1_splits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(e1[0])); w.writeheader(); w.writerows(e1)
    s2, frac = e2_split(root, rng); np.save(f"{root}/out/splits/e2_split.npy", s2)
    s3, open_set, fam = e3_split(root); np.save(f"{root}/out/splits/e3_split.npy", s3); np.save(f"{root}/out/splits/e3_open_set.npy", open_set)
    z2 = np.load(f"{root}/out/e2_graphs.npz"); mal = z2["is_malicious"]
    te = np.where(s2 == "test")[0]
    st_e2 = streams(te[mal[te] == 1], te[mal[te] == 0], (0.01, 0.05, 0.10), 20, rng)
    e1t = [r for r in e1 if r["split"] == "test"]
    pos = np.array([k for k, r in enumerate(e1t) if r["evidence_destroying"] == "True"]); neg = np.array([k for k, r in enumerate(e1t) if r["evidence_destroying"] != "True"])
    st_e1 = streams(pos, neg, (0.01, 0.05, 0.10), 20, rng) if len(pos) else {}
    json.dump({"e2": st_e2, "e1_test_order": [r["incident_id"] for r in e1t], "e1": st_e1}, open(f"{root}/out/splits/base_rate_streams.json", "w"))
    c = collections.Counter((r["split"], r["evidence_destroying"]) for r in e1)
    groups = collections.Counter(r["group"] for r in e1 if r["split"] != "excluded")
    summary = {"e1_d1": {k: {"incidents": sum(v for (s, e), v in c.items() if s == k), "evidence_destroying": c.get((k, "True"), 0)} for k in ("train", "val", "cal", "test", "excluded")},
               "e1_groups_with_more_than_one_incident": sum(1 for v in groups.values() if v > 1),
               "e1_first_event_years": dict(sorted(collections.Counter(r["first_event_utc"][:4] for r in e1 if r["first_event_utc"]).items())),
               "e1_descriptor_vs_event_year_disagree": sum(1 for r in e1 if r["first_event_utc"] and r["descriptor_year"] and r["first_event_utc"][:4] != r["descriptor_year"]),
               "e2": {k: {"benign": int(((s2 == k) & (mal == 0)).sum()), "malicious": int(((s2 == k) & (mal == 1)).sum())} for k in ("train", "cal", "test")},
               "e2_malicious_fraction_by_split": frac,
               "e3": {k: int((s3 == k).sum()) for k in ("train", "cal", "test")}, "e3_open_set_samples": int(open_set.sum()),
               "e3_open_set_test": int((open_set & (s3 == "test")).sum()), "e3_families_train": int(len(set(fam[s3 == "train"].tolist()))),
               "base_rate_e2": {k: {kk: vv for kk, vv in v.items() if kk != "resamples"} for k, v in st_e2.items()},
               "base_rate_e1": {k: {kk: vv for kk, vv in v.items() if kk != "resamples"} for k, v in st_e1.items()}}
    json.dump(summary, open(f"{root}/logs/splits_summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
