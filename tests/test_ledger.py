# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""ledger: chain, Merkle roots and signatures verify; relabelling inferred evidence as observed is detected."""
import json, os
from forengraph_gen import ledger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _make(tmp_path, n=300):
    p = tmp_path / "derived.jsonl"; L = ledger.Ledger(str(p), "derived", str(tmp_path / "k.pem"))
    for i in range(n):
        L.append("inferred_edge" if i % 3 else "observed_edge", f"edge/{i}", f"{i:064x}", {"label": "inferred" if i % 3 else "observed"})
    pub = L.public_key_pem(); L.close(); return p, pub

def test_verify_clean(tmp_path):
    p, pub = _make(tmp_path)
    n_e, n_b, errors = ledger.verify(str(p), pub)
    assert n_e == 300 and n_b == 2 and not errors

def test_relabel_detected(tmp_path):
    p, pub = _make(tmp_path)
    lines = open(p).read().splitlines(); e = json.loads(lines[1]); assert e["meta"]["label"] == "inferred"
    e["meta"]["label"] = "observed"; e["kind"] = "observed_edge"; lines[1] = json.dumps(e, sort_keys=True)
    open(p, "w").write("\n".join(lines) + "\n")
    assert ledger.verify(str(p), pub)[2]

def test_released_acquired_ledger():
    pub = open(os.path.join(ROOT, "data/derived/ledger_acquired_pubkey.pem")).read()
    n_e, n_b, errors = ledger.verify(os.path.join(ROOT, "data/derived/ledger_acquired.jsonl"), pub)
    assert n_e > 2000 and not errors
