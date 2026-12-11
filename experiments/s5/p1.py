# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/p1.py - degradation of forensic findings under the 26 E1 mask settings (prediction P1), incident level, every
test incident, five mask seeds per setting. Finding = rule-based ATT&CK v20.1 technique set (s5/rules.py) on the
observed evidence (timestomp-flagged edges treated as missing), scored against the same rules on complete evidence.
Writes out/results/p1_findings.json (per seed, setting and incident: recall and precision counts).
Usage: python3 -I scripts/run.py s5.p1 [workers]"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
from forengraph_gen.graphs import dedup
from forengraph_gen.data import tamper_flags
from s5.common import OUT, SETTINGS, SEEDS, rng_for, make_mask
from s5 import e1_downstream as D, rules as RU

def tok_lc(nodes):
    nodes = dict(nodes); nodes["token_lc"] = np.char.lower(nodes["token"].astype(str)); return nodes

def finding_set(nodes, ev, keep, t_obs=None):
    E = dedup(ev, keep, t_obs)
    if len(E["src"]):
        fl = tamper_flags(nodes["type"], E); E = {k: v[~fl] for k, v in E.items()}
    return RU.findings(zip(E["etype"].tolist(), E["src"].tolist(), E["dst"].tolist()), nodes)

def one(iid):
    nodes, ev = D.graph(iid); nodes = tok_lc(nodes)
    full = finding_set(nodes, ev, np.ones(len(ev["t"]), bool)); out = {"full": sorted(full), "deg": {}}
    for s in range(len(SETTINGS)):
        fam, rate = SETTINGS[s]
        for k, seed in enumerate(SEEDS):
            m = make_mask(ev, fam, rate, rng_for(iid, "eval", s) if k == 0 else rng_for(iid, "p1", s, seed))
            out["deg"][f"{s}_{k}"] = sorted(finding_set(nodes, ev, ~m.removed, m.t_obs))
    return iid, out

def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    P = D.plan(); ids = sorted(i for i, v in P["incidents"].items() if v["split"] == "test")
    res = {}; t0 = time.time()
    with mp.Pool(workers) as pool:
        for k, (iid, o) in enumerate(pool.imap_unordered(one, ids)):
            res[iid] = o
            if k % 20 == 0: print(k, round(time.time() - t0), flush=True)
    json.dump(res, open(f"{OUT}/results/p1_findings.json", "w")); print("done", round(time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
