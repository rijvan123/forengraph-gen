# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""e3_build.py - E3 PE-structure graphs from D4 (MOTIF; EMBER feature version 2 raw records and vectors).
One graph per sample: FILE, HEADER, STRINGS and BYTES (one each), one SECTION node per section (file order, entry
flag), one IMPORT_DLL node per imported library (function names feature-hashed), one EXPORT node if any exports.
Fixed-size groups come from the 2,381-dimension vectors (X_train.dat), per-section and per-library nodes from the
raw JSON records; row order of both files is checked against the family labels. No binary is read or executed
(MOTIF.7z is never downloaded). The 'appeared' month gives the temporal split.
Usage: python3 -I scripts/run.py forengraph_gen.e3_build <motif_dataset_dir> <out_npz> <log_json>"""
import hashlib, json, os, sys
import numpy as np
from forengraph_gen.schema import EMBER_V2_BLOCKS, E3_NODE_TYPES, E3_EDGE_TYPES

def block_slices():
    s, o = {}, 0
    for name, n in EMBER_V2_BLOCKS: s[name] = slice(o, o + n); o += n
    assert o == 2381
    return s

def hbucket(text, n):
    return int(hashlib.md5(text.encode("utf-8", "replace")).hexdigest()[:8], 16) % n

def hashed(items, n):
    v = np.zeros(n, np.float32)
    for it in items: v[hbucket(str(it), n)] += 1
    return v

def main():
    ddir, out, logf = sys.argv[1:4]
    X = np.memmap(os.path.join(ddir, "X_train.dat"), dtype=np.float32, mode="r").reshape(-1, 2381)
    y = np.memmap(os.path.join(ddir, "y_train.dat"), dtype=np.float32, mode="r")
    recs = [json.loads(l) for l in open(os.path.join(ddir, "motif_dataset.jsonl"), encoding="utf-8")]
    assert len(recs) == len(X) and all(int(r["label"]) == int(v) for r, v in zip(recs, y)), "row order mismatch"
    sl = block_slices()
    T = {t: i for i, t in enumerate(E3_NODE_TYPES)}; R = {e: i for i, e in enumerate(E3_EDGE_TYPES)}
    feats = {t: [] for t in E3_NODE_TYPES}
    node_graph, node_type, node_row, E = [], [], [], []   # E: (graph, src_node, dst_node, edge_type)
    for gi, (r, x) in enumerate(zip(recs, X)):
        def add(t, f):
            node_graph.append(gi); node_type.append(T[t]); node_row.append(len(feats[t])); feats[t].append(np.asarray(f, np.float32))
            return len(node_type) - 1
        fv = x[sl["general"]].copy(); fv[[0, 1, 9]] = np.log1p(np.maximum(fv[[0, 1, 9]], 0)); fv[3:5] = np.log1p(np.maximum(fv[3:5], 0))
        f = add("FILE", fv)
        hv = np.concatenate([x[sl["header"]], np.log1p(np.maximum(x[sl["datadirs"]], 0))])
        h = add("HEADER", hv); E.append((gi, f, h, R["HAS_HEADER"]))
        prev = None
        entry = (r.get("section") or {}).get("entry", "")
        for s in (r.get("section") or {}).get("sections", [])[:32]:
            sv = np.concatenate([[np.log1p(max(s.get("size", 0), 0)), np.log1p(max(s.get("vsize", 0), 0)), s.get("entropy", 0.0),
                                  float(s.get("name", "") == entry), len(s.get("props", []))], hashed(s.get("props", []), 8),
                                 hashed([s.get("name", "")], 8)])
            n = add("SECTION", sv); E.append((gi, h, n, R["HAS_SECTION"]))
            if prev is not None: E.append((gi, prev, n, R["NEXT_SECTION"]))
            prev = n
        for dll, funcs in list((r.get("imports") or {}).items())[:64]:
            iv = np.concatenate([[np.log1p(len(funcs))], hashed([dll.lower()], 16), hashed([fn for fn in funcs], 32)])
            n = add("IMPORT_DLL", iv); E.append((gi, f, n, R["IMPORTS"]))
        ex = r.get("exports") or []
        if ex:
            n = add("EXPORT", np.concatenate([[np.log1p(len(ex))], hashed(ex, 16)])); E.append((gi, f, n, R["EXPORTS"]))
        n = add("STRINGS", np.concatenate([np.log1p(np.maximum(x[sl["strings"]][:4], 0)), x[sl["strings"]][4:]])); E.append((gi, f, n, R["HAS_STRINGS"]))
        n = add("BYTES", np.concatenate([x[sl["byte_hist"]], x[sl["byte_entropy"]]])); E.append((gi, f, n, R["HAS_BYTES"]))
    arrs = {f"feat_{t}": np.stack(v) for t, v in feats.items() if v}
    fam = np.array([r["reported_family"] for r in recs])
    np.savez_compressed(out, node_graph=np.array(node_graph, np.int32), node_type=np.array(node_type, np.int8),
                        node_row=np.array(node_row, np.int32), edges=np.array(E, np.int32), family_label=y.astype(np.int32),
                        family=fam, appeared=np.array([r.get("appeared", "") for r in recs]),
                        sample_sha256=np.array([r["sha256"] for r in recs]), node_types=np.array(E3_NODE_TYPES),
                        edge_types=np.array(E3_EDGE_TYPES), **arrs)
    nper = np.bincount(np.array(node_graph))
    fc = np.unique(fam, return_counts=True)[1]
    log = {"samples": len(recs), "families": int(len(set(fam))), "families_with_1_sample": int((fc == 1).sum()),
           "families_with_ge_10": int((fc >= 10).sum()), "nodes_per_graph_median": float(np.median(nper)),
           "nodes_per_graph_max": int(nper.max()), "edges_total": len(E),
           "feature_dims": {t: int(v.shape[1]) for t, v in ((k[5:], a) for k, a in arrs.items())},
           "nodes_by_type": {t: len(v) for t, v in feats.items()},
           "appeared_years": {k: int(v) for k, v in zip(*np.unique([a[:4] for a in (r.get('appeared', '') for r in recs)], return_counts=True))}}
    json.dump(log, open(logf, "w"), indent=1); print(json.dumps(log))

if __name__ == "__main__":
    main()
