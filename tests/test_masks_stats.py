# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""mask generators hit their target rates and are seeded; statistics helpers are correct."""
import numpy as np
from forengraph_gen import masks, stats
from forengraph_gen.schema import CH

def _events(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return {"t": np.sort(rng.uniform(0, 3600, n)), "etype": rng.integers(0, 20, n), "chan": rng.integers(0, 4, n),
            "eid": rng.choice([1, 3, 7, 11, 4104, 4624, 4688], n), "src": rng.integers(0, 300, n), "dst": rng.integers(0, 300, n)}

def test_mcar_rate_and_seed():
    ev = _events()
    for r in masks.RATES:
        m1 = masks.e1_mask(ev, "MCAR", r, np.random.default_rng(5)); m2 = masks.e1_mask(ev, "MCAR", r, np.random.default_rng(5))
        assert abs(m1.removed.mean() - r) < 0.03 and (m1.removed == m2.removed).all()

def test_all_e1_families_run():
    ev = _events()
    for fam in masks.E1_FAMILIES:
        m = masks.e1_mask(ev, fam, 0.5, np.random.default_rng(3))
        assert m.removed.shape == ev["t"].shape and m.t_obs.shape == ev["t"].shape

def test_holm_and_bootstrap():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(sorted(adj), sorted([0.03, 0.06, 0.06]))
    lo, hi = stats.bootstrap_ci(np.ones(50))[-2:] if len(stats.bootstrap_ci(np.ones(50))) == 3 else stats.bootstrap_ci(np.ones(50))
    assert lo == hi == 1.0

def test_delong_perfect():
    y = np.r_[np.zeros(50), np.ones(50)]; s = np.r_[np.zeros(50), np.ones(50)]
    out = stats.delong_auc(y, s); auc = out[0] if isinstance(out, (tuple, list)) else out
    assert abs(auc - 1.0) < 1e-9
