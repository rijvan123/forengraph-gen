# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""e2_build.py - E2 memory-artefact graphs from D2 (MemMal-D2024): clean, de-duplicate before splitting, and write
one 9-node plugin-group graph per record (55 Volatility features, 5 relation types, 7 edges; no time).
Cleaning: 'Year ' column name; month typos ('Arpil', 'Msy', ...); category and family parsed from the record name;
exact-duplicate feature rows dropped across both files (the S0 count was 568: 67 benign, 501 malicious).
Usage: python3 -I scripts/run.py forengraph_gen.e2_build <malware_csv> <benign_csv> <out_npz> <log_json>"""
import csv, json, sys
import numpy as np
from forengraph_gen.schema import E2_GROUPS, E2_RELATIONS

MONTHS = {m.lower(): i + 1 for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"])}
TYPOS = {"arpil": "april", "msy": "may", "febuary": "february", "agust": "august", "septmber": "september",
         "decmber": "december", "jully": "july", "jun": "june", "jan": "january", "feb": "february", "mar": "march",
         "apr": "april", "aug": "august", "sep": "september", "sept": "september", "oct": "october", "nov": "november",
         "dec": "december", "marh": "march", "nomver": "november", "dember": "december", "novembber": "november", "devember": "december", "dececmber": "december", "novembe": "november"}

def month_num(s):
    s = (s or "").strip().lower(); s = TYPOS.get(s, s)
    return MONTHS.get(s, 0)

def main():
    mal, ben, out, logf = sys.argv[1:5]
    rows = []
    for path in (mal, ben):
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh); hdr = [h.strip() for h in next(rd)]
            for r in rd:
                if r: rows.append(dict(zip(hdr, r)))
    feats = [h for h in rows[0] if "." in h]
    assert len(feats) == 55, len(feats)
    group = np.array([E2_GROUPS.index(f.split(".")[0]) for f in feats], np.int8)
    X = np.array([[float(r[f]) for f in feats] for r in rows], np.float32)
    cls = np.array([r["Class"].strip() for r in rows])
    mal_flag = (cls != "Benign").astype(np.int8)
    cat, fam, yr, mo, bad_month = [], [], [], [], 0
    for r in rows:
        name = r["Category"].strip()
        if name == "Benign": cat.append("Benign"); fam.append("Benign")
        else:
            p = name.split("-"); cat.append(p[0]); fam.append(p[1] if len(p) > 1 else "?")
        y = r.get("Year", "").strip(); yr.append(int(y) if y.isdigit() else 0)
        m = month_num(r.get("Month")); mo.append(m); bad_month += bool(r.get("Month", "").strip()) and m == 0
    # exact-duplicate feature rows: keep the first occurrence (before any split)
    _, first = np.unique(X, axis=0, return_index=True)
    keep = np.zeros(len(X), bool); keep[first] = True
    dup_b = int(((~keep) & (mal_flag == 0)).sum()); dup_m = int(((~keep) & (mal_flag == 1)).sum())
    # duplicate rows with conflicting labels
    _, inv = np.unique(X, axis=0, return_inverse=True)
    conflict = sum(len(set(mal_flag[inv == g])) > 1 for g in np.unique(inv[~keep]))
    k = keep
    edges = [(E2_GROUPS.index(a), E2_GROUPS.index(b), ri) for ri, (rel, pairs) in enumerate(E2_RELATIONS.items()) for a, b in pairs]
    np.savez_compressed(out, X=X[k], feature_names=np.array(feats), group=group, is_malicious=mal_flag[k],
                        category=np.array(cat)[k], family=np.array(fam)[k], year=np.array(yr, np.int16)[k],
                        month=np.array(mo, np.int8)[k], edges=np.array(edges, np.int8),
                        relations=np.array(list(E2_RELATIONS)), groups=np.array(E2_GROUPS))
    log = {"records_read": len(X), "benign": int((mal_flag == 0).sum()), "malicious": int(mal_flag.sum()),
           "exact_duplicate_rows_dropped": int((~keep).sum()), "dropped_benign": dup_b, "dropped_malicious": dup_m,
           "duplicate_groups_with_conflicting_labels": int(conflict), "records_kept": int(k.sum()),
           "unparsed_month_strings": int(bad_month), "malware_years": {int(a): int(b) for a, b in zip(*np.unique(np.array(yr)[k & (mal_flag == 1)], return_counts=True))},
           "categories_kept": {a: int(b) for a, b in zip(*np.unique(np.array(cat)[k], return_counts=True))},
           "families_kept": int(len(set(np.array(fam)[k & (mal_flag == 1)]))), "edges_per_graph": len(edges)}
    json.dump(log, open(logf, "w"), indent=1); print(json.dumps(log))

if __name__ == "__main__":
    main()
