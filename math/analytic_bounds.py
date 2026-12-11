#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""analytic_bounds.py - stage S3: worked values of the analytical bounds (integrity, coverage, identifiability,
base-rate precision, ledger and sampling cost) used in the S3 record and the predictions P1-P6.

Inputs : the S2 design-sample profiles (incident_profile.csv, window_detail.csv; D1 commit 6bb3c1b8aaf0).
Measured: SHA-256 and HMAC-SHA-256 throughput on this workspace CPU (labelled 'measured').
Everything else is computed from the equations (labelled 'derived').
Usage: python3 -I analytic_bounds.py <inputs_dir> <out_json>
"""
import csv, hashlib, hmac, json, math, os, platform, statistics, sys, time
from collections import Counter
from scipy import stats, optimize

INP, OUT = sys.argv[1], sys.argv[2]
R = {"_labels": "every value is 'derived' from equations unless its key ends in _measured"}

# ------------------------------------------------------------------------------------------------------------ #
# 1. Integrity: hash throughput (measured), ledger and audit cost (derived)
# ------------------------------------------------------------------------------------------------------------ #
buf = os.urandom(64 * 2 ** 20)                                   # 64 MiB random buffer
best = 0.0
for _ in range(5):                                               # best of 5 runs, single core
    t0 = time.perf_counter(); hashlib.sha256(buf).digest(); dt = time.perf_counter() - t0
    best = max(best, len(buf) / dt / 1e6)
R["sha256_MBps_measured"] = round(best, 1)
key = os.urandom(32); ids = [os.urandom(24) for _ in range(200_000)]
t0 = time.perf_counter()
for x in ids:
    hmac.new(key, x, hashlib.sha256).digest()
R["hmac_per_s_measured"] = round(len(ids) / (time.perf_counter() - t0))
R["cpu"] = platform.processor() or platform.machine()
R["cpu_count"] = os.cpu_count()

D1_GB, SAMPLE_GB = 8.34, 3.33                                      # D1 total (prompt) and S2 design sample
R["ledger_hash_s_D1"] = round(D1_GB * 1e3 / best, 1)
R["ledger_hash_s_sample"] = round(SAMPLE_GB * 1e3 / best, 1)
# HMAC calls: one per identifier occurrence; S2 sample had 2,008,256 events, ~4 identifiers per event (upper)
R["hmac_s_sample_4ids_per_event"] = round(2_008_256 * 4 / R["hmac_per_s_measured"], 1)
R["merkle_proof_bytes"] = {str(n): 32 * math.ceil(math.log2(n)) for n in (10 ** 3, 10 ** 6, 10 ** 9)}
R["collision_bound_log2_q2^64"] = round(math.log2(2 ** 64 * (2 ** 64 - 1)) - 257, 2)
audit = {}
for frac in (0.001, 0.01, 0.05):
    for beta in (0.95, 0.99):
        audit[f"t/n={frac},beta={beta}"] = math.ceil(math.log(1 - beta) / math.log(1 - frac))
R["spot_audit_r"] = audit

# ------------------------------------------------------------------------------------------------------------ #
# 2. Coverage: finite-sample slack, calibration-conditional coverage (Beta law), drift n_eff
# ------------------------------------------------------------------------------------------------------------ #
alpha = 0.10
cov = {}
for n in (100, 250, 500, 1000, 2000, 5000):
    k = math.ceil((n + 1) * (1 - alpha))
    l = n + 1 - k                                                 # coverage | calibration ~ Beta(k, l)
    cov[str(n)] = dict(k=k, marginal=round(k / (n + 1), 4), upper=round(1 - alpha + 1 / (n + 1), 4),
                       q05_conditional=round(stats.beta.ppf(0.05, k, l), 4))
R["coverage_alpha0.1"] = cov
neff = {}
for rho in (0.995, 0.99, 0.98):
    n = 1000
    s1 = rho * (1 - rho ** n) / (1 - rho); s2 = rho ** 2 * (1 - rho ** (2 * n)) / (1 - rho ** 2)
    neff[str(rho)] = round(s1 * s1 / s2, 1)
R["neff_time_decay_n1000"] = neff
# test-set size to detect a 2-point coverage shortfall (one-sided z test, power 0.8, level 0.05)
z_a, z_b = stats.norm.ppf(0.95), stats.norm.ppf(0.80)
p0, p1 = 0.90, 0.88
R["n_test_detect_2pt_shortfall"] = math.ceil(((z_a * math.sqrt(p0 * (1 - p0)) + z_b * math.sqrt(p1 * (1 - p1)))
                                               / (p0 - p1)) ** 2)

# ------------------------------------------------------------------------------------------------------------ #
# 3. Identifiability: Fano floor for a masked candidate slot with no surviving information (I = 0)
# ------------------------------------------------------------------------------------------------------------ #
def rd(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))

inc = [r for r in rd(os.path.join(INP, "incident_profile.csv")) if r["edges_raw"] != ""]
etypes = Counter()
for r in inc:
    for kv in (r["edge_types"] or "").split(";"):
        if kv:
            k, v = kv.split(":"); etypes[k] += int(v)
R["edge_types_seen"] = len(etypes)


def H(ps):
    return -sum(p * math.log2(p) for p in ps if p > 0)


def fano_floor(h, M):
    """Smallest P_e with h_b(P_e) + P_e log2(M-1) >= h on [0, 1-1/M] (strong Fano, eq. 21)."""
    g = lambda P: (0 if P in (0, 1) else -P * math.log2(P) - (1 - P) * math.log2(1 - P)) + P * math.log2(M - 1) - h
    if h <= 0:
        return 0.0
    return optimize.brentq(g, 1e-12, 1 - 1 / M)


# per subgraph: candidate slots |C| = 6|V| (S2 cap); edge share p = min(1, |E|/|C|)
def slot_stats(V, E):
    C = 6 * V; p = min(1.0, E / C)
    return p


ps_inc = [slot_stats(int(r["nodes"]), int(r["edges_dedup"])) for r in inc if int(r["nodes"]) <= 2000]
win = [r for r in rd(os.path.join(INP, "window_detail.csv")) if r["W_s"] == "300" and int(r["nodes"]) > 0]
ps_win = [slot_stats(int(r["nodes"]), int(r["edges_dedup"])) for r in win]
# slot-weighted (pooled) share of candidate slots holding an edge: sum min(|E|, |C|) / sum |C|
pairs = [(int(r["nodes"]), int(r["edges_dedup"])) for r in inc if int(r["nodes"]) <= 2000] + \
        [(int(r["nodes"]), int(r["edges_dedup"])) for r in win]
pe = sum(min(E, 6 * V) for V, E in pairs) / sum(6 * V for V, _ in pairs)
pe_median = statistics.median(ps_inc + ps_win)
tot = sum(etypes.values())
type_p = [v / tot for v in etypes.values()]
H_type = H(type_p)
state_p = [1 - pe] + [pe * q for q in type_p]                      # 'absent' + 20 typed states (21 states)
H_state = H(state_p)
M_state = 21
R["identifiability"] = dict(
    subgraphs=len(pairs), edge_share_pooled=round(pe, 4), edge_share_median=round(pe_median, 4),
    H_edge_type_bits=round(H_type, 3), H_edge_state_bits=round(H_state, 3),
    fano_floor_state_I0=round(fano_floor(H_state, M_state), 4),
    fano_floor_type_given_edge_I0=round(fano_floor(H_type, 20), 4),
    weak_fano_state_I0=round(max(0.0, (H_state - 1) / math.log2(M_state)), 4),
    majority_rule_error_state=round(1 - max(state_p), 4),
    majority_rule_error_type=round(1 - max(type_p), 4))
# information needed to bring the typed-edge error floor below eps (given an edge exists): H(Z|O) <= g(eps)
need = {}
for eps in (0.1, 0.2, 0.3):
    g = -eps * math.log2(eps) - (1 - eps) * math.log2(1 - eps) + eps * math.log2(19)
    need[str(eps)] = dict(max_conditional_entropy_bits=round(g, 3), min_information_bits=round(max(0, H_type - g), 3),
                          min_iota=round(max(0, H_type - g) / H_type, 3))
R["identifiability_threshold_type"] = need

# ------------------------------------------------------------------------------------------------------------ #
# 4. Base-rate-adjusted precision (eq. 24)
# ------------------------------------------------------------------------------------------------------------ #
ppv = {}
for tpr in (0.90, 0.95, 0.99):
    for fpr in (0.001, 0.01, 0.05):
        for pi in (0.5, 0.1, 0.01, 0.001):
            ppv[f"TPR={tpr},FPR={fpr},pi={pi}"] = round(tpr * pi / (tpr * pi + fpr * (1 - pi)), 4)
R["ppv"] = ppv
R["pi_star_TPR0.95"] = {str(f): round(f / (0.95 + f), 5) for f in (0.001, 0.01, 0.05)}

# ------------------------------------------------------------------------------------------------------------ #
# 5. Sampling cost (Algorithm 2) and P6 tolerance
# ------------------------------------------------------------------------------------------------------------ #
V = 2000; C = 6 * V
E_p99 = round(statistics.quantiles([int(r["edges_dedup"]) for r in win], n=100)[98])
E_med = round(statistics.median([int(r["edges_dedup"]) for r in win]))
S0_cand_s, S0_dense_s = 27.0, 55 * 60.0                            # S0 CPU timing (K=10, S=50; measured at S0)
R["sampling"] = dict(
    V=V, C=C, E_window_median=E_med, E_window_p99=E_p99,
    pair_ratio_dense_vs_candidate_p99=round((V * (V - 1) + E_p99) / (C + E_p99), 1),
    measured_ratio_S0=round(S0_dense_s / S0_cand_s, 1),
    s_per_subgraph_K10_S50_measured_S0=S0_cand_s,
    s_per_subgraph_K5_S20=round(S0_cand_s * 5 * 20 / (10 * 50), 1),
    s_per_subgraph_K10_S20=round(S0_cand_s * 10 * 20 / (10 * 50), 1),
    h_per_1000_subgraphs_K10_S50=round(1000 * S0_cand_s / 3600, 1),
    h_per_1000_subgraphs_K10_S50_4proc=round(1000 * S0_cand_s / 3600 / 4, 1))
se = {}
for n in (200, 500, 1000, 2000):
    n1 = n0 = n // 2
    se[str(n)] = round(math.sqrt((n1 + n0 + 1) / (12 * n1 * n0)), 4)       # Hanley-McNeil SE of AUC at 0.5
R["auc_null_se_balanced"] = se

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1)
print(json.dumps(R, indent=1))
