# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""derived data match MANIFEST.sha256; derived E1 graphs load; no D5 material is present."""
import glob, hashlib, os
from forengraph_gen.graphs import load_e1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_manifest_data_and_results():
    rows = [l.split("  ", 1) for l in open(os.path.join(ROOT, "MANIFEST.sha256")).read().splitlines() if l.strip()]
    data = [(h, p) for h, p in rows if p.startswith(("data/", "results/"))]
    assert len(data) > 900
    for h, p in data:
        assert hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest() == h, p

def test_load_e1():
    fs = sorted(glob.glob(os.path.join(ROOT, "data/derived/e1_graphs/*.npz")))
    assert len(fs) >= 837
    nodes, ev = load_e1(fs[0])
    assert len(ev["t"]) == len(ev["src"]) and nodes["type"].max() < 7

def test_no_d5_files():
    hits = [p for p in glob.glob(os.path.join(ROOT, "data/**/*"), recursive=True) if "d5" in os.path.basename(p).lower()]
    assert not hits, hits
