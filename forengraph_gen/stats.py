# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""stats.py - statistics used across the harness: DeLong ROC-AUC variance (fast midrank algorithm), percentile
bootstrap CIs, Holm correction. Two-tailed tests, alpha = 0.05."""
import numpy as np
from scipy import stats

def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]: k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out

def delong_auc(y, s):
    """ROC-AUC with DeLong standard error and 95% CI; returns (auc, se, lo, hi, p_vs_0.5)."""
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    pos, neg = s[y], s[~y]; m, n = len(pos), len(neg)
    tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.r_[pos, neg])
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n; v10 = 1 - (tz[m:] - ty) / m
    se = np.sqrt(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    z = (auc - 0.5) / se if se > 0 else 0.0
    return float(auc), float(se), float(auc - 1.959964 * se), float(auc + 1.959964 * se), float(2 * stats.norm.sf(abs(z)))

def bootstrap_ci(values, fn=np.mean, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(values)
    bs = [fn(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(fn(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
