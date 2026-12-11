# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/stats5.py - S5 statistics (Scientific Reports rules: named tests, n, two-tailed alpha = 0.05, exact P values,
Holm correction, bootstrap 95% CIs, effect sizes): incident-cluster bootstrap of pooled metrics and of paired
differences, Wilcoxon signed-rank over seeds x periods, Cliff's delta, McNemar (exact binomial), DeLong (S4 stats),
one-sided binomial test for coverage."""
import numpy as np
from scipy import stats
from forengraph_gen.stats import delong_auc, holm  # noqa: F401  (re-exported)

B = 2000

def cluster_boot(rows, metric_fn, key="incident", n=B, seed=0):
    """percentile CI of metric_fn(rows) under resampling of incidents (clusters) with replacement."""
    rng = np.random.default_rng(seed); groups = {}
    for r in rows: groups.setdefault(r[key], []).append(r)
    ks = list(groups); est = metric_fn(rows); bs = []
    for _ in range(n):
        pick = rng.integers(0, len(ks), len(ks)); rr = [r for i in pick for r in groups[ks[i]]]
        bs.append(metric_fn(rr))
    bs = np.array(bs, float); bs = bs[~np.isnan(bs)]
    return float(est), (float(np.percentile(bs, 2.5)) if len(bs) else np.nan), (float(np.percentile(bs, 97.5)) if len(bs) else np.nan)

def paired_boot(rows_a, rows_b, metric_fn, key="incident", n=B, seed=0):
    """difference metric(a) - metric(b) on the same incidents; percentile CI and two-sided bootstrap P value."""
    rng = np.random.default_rng(seed); ga, gb = {}, {}
    for r in rows_a: ga.setdefault(r[key], []).append(r)
    for r in rows_b: gb.setdefault(r[key], []).append(r)
    ks = sorted(set(ga) & set(gb)); d0 = metric_fn([r for k in ks for r in ga[k]]) - metric_fn([r for k in ks for r in gb[k]]); bs = []
    for _ in range(n):
        pick = [ks[i] for i in rng.integers(0, len(ks), len(ks))]
        bs.append(metric_fn([r for k in pick for r in ga[k]]) - metric_fn([r for k in pick for r in gb[k]]))
    bs = np.array(bs, float); bs = bs[~np.isnan(bs)]
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if len(bs) else np.nan
    p = max(p, 1.0 / (len(bs) + 1)) if len(bs) else p
    return {"diff": float(d0), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)), "p_boot": p, "n_incidents": len(ks)}

def wilcoxon(d):
    d = np.asarray([x for x in d if not np.isnan(x)], float)
    if len(d) < 2 or np.all(d == 0): return {"n": int(len(d)), "W": np.nan, "p": 1.0}
    r = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
    return {"n": int(len(d)), "W": float(r.statistic), "p": float(r.pvalue)}

def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if not len(a) or not len(b): return np.nan
    gt = (a[:, None] > b[None]).sum(); lt = (a[:, None] < b[None]).sum(); return float((gt - lt) / (len(a) * len(b)))

def mcnemar(a_correct, b_correct):
    a = np.asarray(a_correct, bool); b = np.asarray(b_correct, bool); n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    p = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return {"a_only": n01, "b_only": n10, "p_exact": p}

def binom_below(k, n, p0):
    """one-sided exact binomial test that coverage is below p0."""
    return float(stats.binomtest(int(k), int(n), p0, alternative="less").pvalue) if n else np.nan

def fmt_p(p):
    if p is None or np.isnan(p): return "n/a"
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"

def boot_ci(v, fn, n=B, seed=0):
    """percentile 95% CI of fn(v) under resampling of the elements of v (records or files)."""
    rng = np.random.default_rng(seed); v = np.asarray(v); bs = [fn(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

def paired_diff_ci(a, b, n=B, seed=0):
    """mean(a - b) for paired elements with a percentile CI and a two-sided bootstrap P value."""
    d = np.asarray(a, float) - np.asarray(b, float); rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = max(float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), 1.0 / (n + 1))
    return {"diff": float(d.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)), "p_boot": p, "n": int(len(d))}

def binom_ci(k, n):
    """Clopper-Pearson 95% interval for a proportion."""
    r = stats.binomtest(int(k), int(n)).proportion_ci(0.95, method="exact"); return [float(r.low), float(r.high)]
