# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/ledger_bench.py - provenance-ledger overhead and tamper detection (Fig. 10a; equations (1)-(3)).
Overhead: wall-clock time and storage per 1,000 appended entries (derived-evidence entries for inferred edges with
model, seed, mask and sample hashes), five repetitions, batch size B = 256 with Ed25519-signed Merkle roots.
Tamper tests on a 4,096-entry ledger, 500 trials per attack: field change (digest bit flip), entry deletion, swap of
two entries, relabelling an inferred edge as observed without and with recomputing the hash chain (an attacker without
the signing key), truncation of the tail, and forged batch root. Detection = verify() reports an error."""
import hashlib, json, os, random, shutil, sys, tempfile, time
import numpy as np
from forengraph_gen.ledger import Ledger, verify
from s5.common import OUT

def entry(i, rng):
    return ("inferred_edge", f"E1/test/D1_{i % 900:04d}/slot{i}", hashlib.sha256(str(i).encode()).hexdigest(),
            {"label": "inferred", "model_sha256": "m" * 8, "seed": 20261208, "mask": "T1685.005", "p_hat": round(rng.random(), 3), "sample_sha256": "s" * 8})

def build(path, key, n, rng):
    L = Ledger(path, "derived", key)
    for i in range(n): L.append(*entry(i, rng))
    L.close(); return L.public_key_pem()

def rechain(lines):
    """an attacker without the key recomputes the hash chain after editing entries (roots and signatures unchanged)."""
    prev = "0" * 64; out = []
    for ln in lines:
        e = json.loads(ln)
        if e["rec"] == "entry":
            body = {k: v for k, v in e.items() if k not in ("h", "h_prev")}
            h = hashlib.sha256(bytes.fromhex(prev) + json.dumps(body, sort_keys=True).encode()).hexdigest()
            e["h_prev"], e["h"] = prev, h; prev = h
        out.append(json.dumps(e, sort_keys=True) + "\n")
    return out

def main():
    rng = random.Random(20261208); d = tempfile.mkdtemp(); key = f"{d}/k.pem"; res = {"overhead": [], "attacks": {}}
    for rep in range(5):
        p = f"{d}/o{rep}.jsonl"; t0 = time.perf_counter(); pub = build(p, key, 10000, rng); dt = time.perf_counter() - t0
        t1 = time.perf_counter(); n, nb, err = verify(p, pub); vt = time.perf_counter() - t1
        res["overhead"].append({"entries": 10000, "append_s_per_1000": dt / 10, "verify_s_per_1000": vt / 10, "bytes_per_entry": os.path.getsize(p) / 10000,
                                "batches": nb, "errors": len(err)})
    base = f"{d}/base.jsonl"; pub = build(base, key, 4096, rng); lines = open(base).readlines()
    ent = [i for i, l in enumerate(lines) if '"rec": "entry"' in l]
    def attack(kind, r):
        L = list(lines)
        if kind == "field_change":
            i = r.choice(ent); e = json.loads(L[i]); s = list(e["sha256"]); s[0] = "0" if s[0] != "0" else "1"; e["sha256"] = "".join(s); L[i] = json.dumps(e, sort_keys=True) + "\n"
        elif kind == "delete_entry": del L[r.choice(ent)]
        elif kind == "swap_entries":
            i = r.choice(ent[:-1]); j = ent[ent.index(i) + 1]; L[i], L[j] = L[j], L[i]
        elif kind == "relabel_inferred_as_observed":
            i = r.choice(ent); e = json.loads(L[i]); e["meta"]["label"] = "observed"; e["kind"] = "observed_edge"; L[i] = json.dumps(e, sort_keys=True) + "\n"
        elif kind == "relabel_and_rechain":
            i = r.choice(ent); e = json.loads(L[i]); e["meta"]["label"] = "observed"; e["kind"] = "observed_edge"; L[i] = json.dumps(e, sort_keys=True) + "\n"; L = rechain(L)
        elif kind == "truncate_tail":
            k = r.randint(1, 200); L = L[:-k]
        elif kind == "forged_root":
            bi = [i for i, l in enumerate(L) if '"rec": "batch"' in l]; i = r.choice(bi); e = json.loads(L[i]); e["merkle_root"] = hashlib.sha256(b"x").hexdigest(); L[i] = json.dumps(e) + "\n"
        p = f"{d}/a.jsonl"; open(p, "w").writelines(L); n, nb, err = verify(p, pub)
        expected_entries = 4096
        return bool(err) or n != expected_entries
    for kind in ("field_change", "delete_entry", "swap_entries", "relabel_inferred_as_observed", "relabel_and_rechain", "truncate_tail", "forged_root"):
        r = random.Random(hash(kind) & 0xffff); hits = [attack(kind, r) for _ in range(500)]
        res["attacks"][kind] = {"trials": 500, "detected": int(sum(hits)), "rate": float(np.mean(hits))}
        print(kind, res["attacks"][kind], flush=True)
    o = res["overhead"]; res["summary"] = {k: [float(np.mean([x[k] for x in o])), float(np.std([x[k] for x in o]))] for k in ("append_s_per_1000", "verify_s_per_1000", "bytes_per_entry")}
    res["note"] = "truncation of whole sealed batches is detected only against an externally recorded entry count or last root (the count check here)"
    os.makedirs(f"{OUT}/results", exist_ok=True); json.dump(res, open(f"{OUT}/results/ledger_bench.json", "w"), indent=1); shutil.rmtree(d)
    print(json.dumps(res["summary"]), flush=True)

if __name__ == "__main__":
    main()
