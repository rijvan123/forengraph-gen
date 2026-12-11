# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""conformal.py - calibrated uncertainty and abstention (S3 equations (14), (18)-(21)).
* p_hat(u, v): share of the K samples that place an edge in slot (u, v)               (14)
* conformal p-values of candidate edges against calibration slots that hold no edge, and Benjamini-Hochberg
  acceptance at level phi (conformal false-discovery control, Marandon et al.)         (20)
* LAC prediction sets for edge and node types at miscoverage alpha                     (18)
* CQR intervals for edge times from the sample quantiles                               (18)
* time-decay weighted calibration (beta^age weights) for drift                         (19)
* abstention: 'not reconstructable' when no surviving element informs the slot or the set is too wide (21)."""
import numpy as np

def p_hat(samples, absent):
    return (np.asarray(samples) != absent).mean(0)

def conformal_pvalues(test_scores, null_scores, weights=None):
    """p_j = (1 + sum_i w_i 1[s_i >= s_j]) / (1 + sum_i w_i) with null (no-edge) calibration scores s_i."""
    null = np.asarray(null_scores, float); w = np.ones_like(null) if weights is None else np.asarray(weights, float)
    o = np.argsort(null); ns, ws = null[o], w[o]; cw = np.r_[np.cumsum(ws[::-1])[::-1], 0.0]
    idx = np.searchsorted(ns, np.asarray(test_scores, float), side="left")
    return (1.0 + cw[idx]) / (1.0 + w.sum())

def bh_accept(pvals, phi):
    p = np.asarray(pvals); m = len(p)
    if m == 0: return np.zeros(0, bool)
    o = np.argsort(p); ok = p[o] <= phi * (np.arange(1, m + 1) / m)
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    acc = np.zeros(m, bool); acc[o[:k]] = True; return acc

def lac_threshold(probs_true, alpha, weights=None):
    s = 1.0 - np.asarray(probs_true); n = len(s)
    if weights is None:
        q = np.ceil((n + 1) * (1 - alpha)) / n
        return float(np.quantile(s, min(q, 1.0), method="higher"))
    w = np.asarray(weights, float); o = np.argsort(s); cw = np.cumsum(w[o]) / (w.sum() + 1.0)
    return float(s[o][min(np.searchsorted(cw, 1 - alpha), n - 1)])

def lac_sets(probs, qhat):
    return (1.0 - np.asarray(probs)) <= qhat

def cqr_correction(lo, hi, y, alpha):
    e = np.maximum(np.asarray(lo) - y, np.asarray(y) - hi); n = len(e)
    return float(np.quantile(e, min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0), method="higher"))

def decay_weights(age_days, beta=0.99):
    return np.power(beta, np.asarray(age_days, float))

def abstain(informed, set_size, w_max):
    """abstain when no observed element is adjacent to the slot (identifiability) or the type set is wider than w_max."""
    return (~np.asarray(informed, bool)) | (np.asarray(set_size) > w_max)
