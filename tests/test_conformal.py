# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""conformal p-values, Benjamini-Hochberg acceptance and LAC sets behave as specified."""
import numpy as np
from forengraph_gen import conformal

def test_pvalues_valid():
    rng = np.random.default_rng(20261208); null = rng.normal(size=2000); test = rng.normal(size=5000)
    p = conformal.conformal_pvalues(test, null)
    assert p.min() > 0 and p.max() <= 1 and abs((p <= 0.1).mean() - 0.1) < 0.02

def test_bh_controls_false_insertion():
    rng = np.random.default_rng(1); null = rng.normal(size=3000)
    true = rng.normal(3, 1, 200); false = rng.normal(size=800)
    p = conformal.conformal_pvalues(np.r_[true, false], null); acc = conformal.bh_accept(p, 0.05)
    fir = acc[200:].sum() / max(acc.sum(), 1)
    assert acc[:200].mean() > 0.5 and fir <= 0.1

def test_lac_coverage():
    rng = np.random.default_rng(2); n, k = 4000, 5
    logits = rng.normal(size=(n, k)); probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=q) for q in probs])
    q = conformal.lac_threshold(probs[:2000][np.arange(2000), y[:2000]], 0.10)
    sets = conformal.lac_sets(probs[2000:], q)
    assert sets[np.arange(2000), y[2000:]].mean() >= 0.87

def test_abstain():
    a = conformal.abstain([True, False, True], [1, 1, 9], 3)
    assert a.tolist() == [False, True, True]
