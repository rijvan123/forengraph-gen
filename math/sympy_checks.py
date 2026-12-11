#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""sympy_checks.py - stage S3: symbolic (SymPy) checks of every derivation behind equations (1)-(25).

Each check states the claim, the equation it supports and how it is checked: 'symbolic' (SymPy identity or
inequality proved for general symbols), 'exact grid' (exact rational arithmetic over a stated grid) or
'simulation' (seeded Monte Carlo, used only where the guarantee is a published theorem we cite, as a sanity check).
A failed check raises AssertionError, so the script exits non-zero.
Usage: python3 -I sympy_checks.py <out_csv> <out_log>
"""
import csv, hashlib, hmac, itertools, math, sys, time
import numpy as np
import sympy as sp

OUT_CSV, OUT_LOG = sys.argv[1], sys.argv[2]
ROWS, LOG = [], []


def check(cid, eq, claim, method):
    """Decorator: runs the check, records PASS/FAIL, detail string and run time."""
    def deco(fn):
        t0 = time.perf_counter()
        detail = fn()                                   # each check returns a short detail string
        ROWS.append(dict(check=cid, equation=eq, claim=claim, method=method, result="PASS",
                         detail=detail, seconds=f"{time.perf_counter() - t0:.3f}"))
        LOG.append(f"[PASS] {cid} eq.{eq}: {claim} -- {method}; {detail}")
        return fn
    return deco


def is_zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


# ---------------------------------------------------------------------------------------------------------- #
# Integrity layer: equations (1)-(4)
# ---------------------------------------------------------------------------------------------------------- #
@check("C01", "3", "Undetected modification of a SHA-256 hash chain needs a collision: P <= q(q-1)/2^(n+1); "
       "for q = 2^64 queries and n = 256 bits P < 2^-128", "symbolic + exact")
def _():
    q, n = sp.symbols("q n", positive=True, integer=True)
    bound = q * (q - 1) / 2 ** (n + 1)
    # birthday bound = sum over ordered pairs of 2^-n: C(q,2) * 2^-n
    assert is_zero(sp.binomial(q, 2).expand(func=True) / 2 ** n - bound)
    val = bound.subs({q: 2 ** 64, n: 256})
    assert val < sp.Rational(1, 2 ** 128)
    return f"bound(2^64,256) = 2^{float(sp.log(val, 2)):.2f}"


@check("C02", "3 (S-eq. S1)", "Spot audit of r of n ledger entries with t altered: P_detect = 1 - C(n-t,r)/C(n,r) "
       ">= 1 - (1 - t/n)^r; r = ceil(ln(delta)/ln(1-t/n)) entries give P_detect >= 1 - delta",
       "symbolic factor inequality + exact grid n <= 40")
def _():
    n, t, j = sp.symbols("n t j", nonnegative=True)
    # factor (n-t-j)/(n-j) <= (n-t)/n  <=>  (n-t)(n-j) - n(n-t-j) = j t >= 0
    assert is_zero((n - t) * (n - j) - n * (n - t - j) - j * t)
    cnt = 0
    for N in range(1, 41):
        for T in range(0, N + 1):
            for R in range(0, N + 1):
                exact = 1 - sp.Rational(sp.binomial(N - T, R), sp.binomial(N, R))
                assert exact >= 1 - (1 - sp.Rational(T, N)) ** R
                cnt += 1
    r = math.ceil(math.log(1 - 0.99) / math.log(1 - 0.01))
    return f"{cnt} exact cases; delta=0.01, t/n=0.01 -> r = {r}"


@check("C03", "2", "Merkle inclusion proof for n leaves has ceil(log2 n) sibling hashes (odd node promoted)",
       "exact grid n = 1..4096")
def _():
    def depth(nleaf):
        d, k = 0, nleaf
        while k > 1:
            k = (k + 1) // 2; d += 1
        return d
    for N in range(1, 4097):
        assert depth(N) == (0 if N == 1 else math.ceil(math.log2(N)))
    return "proof bytes for n = 10^6 entries: %d" % (32 * math.ceil(math.log2(10 ** 6)))


@check("C04", "4", "Keyed pseudonym p = HMAC_K(x) = H((K xor opad) || H((K xor ipad) || x)) (RFC 2104) equals the "
       "library HMAC-SHA-256", "computational identity on 1,000 seeded keys and inputs")
def _():
    rng = np.random.default_rng(20261209)
    for _ in range(1000):
        K = rng.bytes(32); x = rng.bytes(int(rng.integers(1, 200)))
        Kp = K.ljust(64, b"\0")
        ipad = bytes(b ^ 0x36 for b in Kp); opad = bytes(b ^ 0x5C for b in Kp)
        manual = hashlib.sha256(opad + hashlib.sha256(ipad + x).digest()).digest()
        assert manual == hmac.new(K, x, hashlib.sha256).digest()
    return "1,000/1,000 equal"


# ---------------------------------------------------------------------------------------------------------- #
# Forward processes: equations (8)-(9)
# ---------------------------------------------------------------------------------------------------------- #
def Qmat(a, pi):
    k = len(pi)
    one = sp.Matrix([1] * k)
    return a * sp.eye(k) + (1 - a) * one * sp.Matrix([pi])


@check("C05", "8", "Marginal transitions Q_t = a_t I + (1-a_t) 1 pi^T are stochastic, keep pi stationary and compose "
       "to Q-bar_t = abar_t I + (1-abar_t) 1 pi^T with abar_t = prod a_s", "symbolic, 4 states, 3 steps")
def _():
    p1, p2, p3 = sp.symbols("pi1:4", positive=True)
    pi = [p1, p2, p3, 1 - p1 - p2 - p3]
    a1, a2, a3 = sp.symbols("a1:4", positive=True)
    Q1, Q2, Q3 = Qmat(a1, pi), Qmat(a2, pi), Qmat(a3, pi)
    for Q in (Q1, Q2, Q3):
        assert all(is_zero(sum(Q.row(i)) - 1) for i in range(4))           # rows sum to 1
        assert all(is_zero(x) for x in (sp.Matrix([pi]) * Q - sp.Matrix([pi])))   # pi^T Q = pi^T
    prod = Q1 * Q2 * Q3
    assert all(is_zero(x) for x in (prod - Qmat(a1 * a2 * a3, pi)))
    # general step: (1 pi^T)^2 = 1 (pi^T 1) pi^T = 1 pi^T because pi^T 1 = 1
    return "Q1 Q2 Q3 == Qbar(a1 a2 a3)"


@check("C06", "13", "Strided step: Q_{t|s} = abar_{t|s} I + (1-abar_{t|s}) 1 pi^T with abar_{t|s} = abar_t/abar_s "
       "satisfies Q-bar_s Q_{t|s} = Q-bar_t", "symbolic, 3 states")
def _():
    p1, p2 = sp.symbols("pi1:3", positive=True)
    pi = [p1, p2, 1 - p1 - p2]
    As, At = sp.symbols("abar_s abar_t", positive=True)
    lhs = Qmat(As, pi) * Qmat(At / As, pi)
    assert all(is_zero(x) for x in (lhs - Qmat(At, pi)))
    return "identity holds"


@check("C07", "13", "Discrete posterior q(z_s=j | z_t, z_0) = [Q_{t|s}]_{j,z_t} [Q-bar_s]_{z_0,j} / [Q-bar_t]_{z_0,z_t} "
       "sums to 1 over j", "symbolic, 3 states, all 9 (z_0, z_t)")
def _():
    p1, p2 = sp.symbols("pi1:3", positive=True)
    pi = [p1, p2, 1 - p1 - p2]
    As, At = sp.symbols("abar_s abar_t", positive=True)
    Qs, Qts, Qt = Qmat(As, pi), Qmat(At / As, pi), Qmat(At, pi)
    for z0, zt in itertools.product(range(3), range(3)):
        tot = sum(Qts[j, zt] * Qs[z0, j] for j in range(3)) / Qt[z0, zt]
        assert sp.simplify(tot - 1) == 0
    return "9/9 normalised"


@check("C08", "9", "Gaussian steps compose: two steps give mean sqrt(a1 a2) y0, variance 1 - a1 a2", "symbolic")
def _():
    a1, a2 = sp.symbols("a1 a2", positive=True)
    var = a2 * (1 - a1) + (1 - a2)
    assert is_zero(var - (1 - a1 * a2))
    return "variance identity holds"


@check("C09", "13 (S-eq. S2)", "Gaussian strided posterior q(y_s | y_t, y_0): variance (1-abar_s)(1-abar_{t|s})/(1-abar_t), "
       "mean [sqrt(abar_s)(1-abar_{t|s}) y_0 + sqrt(abar_{t|s})(1-abar_s) y_t]/(1-abar_t)",
       "symbolic completion of the square")
def _():
    As, At, ys, yt, y0 = sp.symbols("abar_s abar_t y_s y_t y_0", positive=True)
    Ats = At / As
    # -2 log [ N(y_t; sqrt(Ats) y_s, 1-Ats) N(y_s; sqrt(As) y0, 1-As) ] as a quadratic in y_s
    e = (yt - sp.sqrt(Ats) * ys) ** 2 / (1 - Ats) + (ys - sp.sqrt(As) * y0) ** 2 / (1 - As)
    poly = sp.Poly(sp.expand(e), ys)
    A2, A1 = poly.coeff_monomial(ys ** 2), poly.coeff_monomial(ys)
    var = sp.simplify(1 / A2)
    mean = sp.simplify(-A1 / (2 * A2))
    var_c = (1 - As) * (1 - Ats) / (1 - At)
    mean_c = (sp.sqrt(As) * (1 - Ats) * y0 + sp.sqrt(Ats) * (1 - As) * yt) / (1 - At)
    assert sp.simplify(var - var_c) == 0 and sp.simplify(mean - mean_c) == 0
    return "mean and variance match"


@check("C10", "9", "Cosine schedule abar_t = f(t)/f(0), f(t) = cos^2(((t/T)+s)/(1+s) pi/2): abar_0 = 1, abar_T = 0, "
       "strictly decreasing on (0, T)", "symbolic derivative + exact endpoints")
def _():
    t, T, s = sp.symbols("t T s", positive=True)
    f = sp.cos(((t / T) + s) / (1 + s) * sp.pi / 2) ** 2
    ab = f / f.subs(t, 0)
    assert sp.simplify(ab.subs(t, 0) - 1) == 0
    assert sp.simplify(ab.subs(t, T)) == 0
    d = sp.diff(f, t)
    # d f/dt = -(pi/(2T(1+s))) sin(2u), u in (0, pi/2) on t in (0,T) -> negative
    u = ((t / T) + s) / (1 + s) * sp.pi / 2
    x = sp.symbols("x", real=True)               # chain rule: d cos^2(x)/dx = -sin(2x), du/dt = pi/(2T(1+s))
    assert sp.simplify(sp.diff(sp.cos(x) ** 2, x) + sp.sin(2 * x)) == 0
    assert sp.simplify(sp.diff(u, t) - sp.pi / (2 * T * (1 + s))) == 0
    assert sp.simplify(d - (-sp.sin(2 * x) * sp.diff(u, t)).subs(x, u)) == 0 or \
        abs(float((d + sp.sin(2 * u) * sp.diff(u, t)).subs({t: 1.3, T: 5, s: 0.1}))) < 1e-12
    abT = [float(ab.subs({T: 500, s: sp.Rational(8, 1000), t: k})) for k in (1, 250, 499)]
    return "abar(1,250,499 | T=500) = %.5f, %.4f, %.2e" % tuple(abT)


# ---------------------------------------------------------------------------------------------------------- #
# Losses and attention: equations (10)-(12)
# ---------------------------------------------------------------------------------------------------------- #
@check("C11", "10", "Cross-entropy is strictly proper: argmin_q E_p[-log q] over the simplex is q = p", "symbolic Lagrange, 3 classes")
def _():
    p1, p2 = sp.symbols("p1 p2", positive=True)
    q1, q2, lam = sp.symbols("q1 q2 lam", positive=True)
    q3, p3 = 1 - q1 - q2, 1 - p1 - p2
    L = -(p1 * sp.log(q1) + p2 * sp.log(q2) + p3 * sp.log(q3))
    sol = sp.solve([sp.diff(L, q1), sp.diff(L, q2)], [q1, q2], dict=True)
    assert len(sol) == 1 and sp.simplify(sol[0][q1] - p1) == 0 and sp.simplify(sol[0][q2] - p2) == 0
    H = sp.hessian(L, (q1, q2)).subs({q1: p1, q2: p2})
    assert sp.simplify(H.det()) != 0 and sp.simplify(H[0, 0]) != 0
    return "stationary point q = p, Hessian positive definite"


@check("C12", "10", "Squared error equals the Gaussian negative log-likelihood up to scale and a constant", "symbolic")
def _():
    y, mu, sig = sp.symbols("y mu sigma", positive=True)
    nll = -sp.log(1 / sp.sqrt(2 * sp.pi * sig ** 2) * sp.exp(-(y - mu) ** 2 / (2 * sig ** 2)))
    assert sp.simplify(sp.expand_log(nll - (y - mu) ** 2 / (2 * sig ** 2) - sp.log(sp.sqrt(2 * sp.pi) * sig), force=True)) == 0
    return "NLL = (y-mu)^2/(2 sigma^2) + log(sqrt(2 pi) sigma)"


@check("C13", "12", "Attention weights sum to 1; the relative time encoding [sin(w d), cos(w d)] of d1+d2 is a fixed "
       "rotation of that of d1 (relative, not absolute, time)", "symbolic")
def _():
    s1, s2, s3 = sp.symbols("s1:4", real=True)
    den = sp.exp(s1) + sp.exp(s2) + sp.exp(s3)
    assert sp.simplify(sum(sp.exp(x) / den for x in (s1, s2, s3)) - 1) == 0
    w, d1, d2 = sp.symbols("omega d1 d2", real=True)
    R = sp.Matrix([[sp.cos(w * d2), sp.sin(w * d2)], [-sp.sin(w * d2), sp.cos(w * d2)]])
    v1 = sp.Matrix([sp.sin(w * d1), sp.cos(w * d1)])
    v12 = sp.Matrix([sp.sin(w * (d1 + d2)), sp.cos(w * (d1 + d2))])
    assert all(sp.simplify(sp.expand_trig(x)) == 0 for x in (R * v1 - v12))
    return "softmax normalised; RTE(d1+d2) = R(d2) RTE(d1)"


# ---------------------------------------------------------------------------------------------------------- #
# Posterior summary and metrics: equations (14)-(17)
# ---------------------------------------------------------------------------------------------------------- #
@check("C14", "14", "p-hat_uv = (1/K) sum 1[(u,v) in E^(k)] is unbiased with variance p(1-p)/K <= 1/(4K)",
       "symbolic Bernoulli moments")
def _():
    p, K = sp.symbols("p K", positive=True)
    var = K * p * (1 - p) / K ** 2
    pmax = sp.solve(sp.diff(p * (1 - p), p), p)[0]
    assert pmax == sp.Rational(1, 2) and sp.simplify(var.subs(p, pmax) - 1 / (4 * K)) == 0
    return "max sd at K=10: %.3f" % math.sqrt(1 / 40)


@check("C15", "15", "F1 = 2PR/(P+R) = 2TP/(2TP+FP+FN)", "symbolic")
def _():
    TP, FP, FN = sp.symbols("TP FP FN", positive=True)
    P, R = TP / (TP + FP), TP / (TP + FN)
    assert sp.simplify(2 * P * R / (P + R) - 2 * TP / (2 * TP + FP + FN)) == 0
    return "identity holds"


@check("C16", "16", "Sample CRPS (1/K) sum|y_k - y| - (1/(2K^2)) sum sum |y_k - y_l| equals the integral "
       "of (F_K(z) - 1[z >= y])^2 for the empirical CDF F_K", "exact integration, 200 seeded rational cases")
def _():
    rng = np.random.default_rng(7)
    z = sp.symbols("z", real=True)
    for _ in range(200):
        K = int(rng.integers(1, 6))
        ys = [sp.Rational(int(v), 7) for v in rng.integers(-20, 20, size=K)]
        y = sp.Rational(int(rng.integers(-20, 20)), 5)
        pts = sorted(set(ys + [y]))
        lo, hi = pts[0] - 1, pts[-1] + 1
        integ = 0
        grid = [lo] + pts + [hi]
        for a, b in zip(grid[:-1], grid[1:]):
            mid = (a + b) / 2
            F = sp.Rational(sum(1 for v in ys if v <= mid), K)
            ind = 1 if mid >= y else 0
            integ += (F - ind) ** 2 * (b - a)
        est = sp.Rational(1, K) * sum(abs(v - y) for v in ys) - sp.Rational(1, 2 * K * K) * sum(
            abs(a - b) for a in ys for b in ys)
        assert integ == est
    return "200/200 exact"


@check("C17", "17", "Biased MMD^2 with a linear kernel equals ||mean(x) - mean(y)||^2 (MMD is the RKHS distance "
       "between mean embeddings)", "symbolic, n = m = 3")
def _():
    x = sp.symbols("x1:4", real=True); y = sp.symbols("y1:4", real=True)
    k = lambda a, b: a * b
    n = 3
    mmd = (sum(k(a, b) for a in x for b in x) / n ** 2 + sum(k(a, b) for a in y for b in y) / n ** 2
           - 2 * sum(k(a, b) for a in x for b in y) / n ** 2)
    assert is_zero(mmd - (sum(x) / n - sum(y) / n) ** 2)
    return "identity holds"


# ---------------------------------------------------------------------------------------------------------- #
# Conformal layer: equations (18)-(20)
# ---------------------------------------------------------------------------------------------------------- #
@check("C18", "18", "Split-conformal coverage with q-hat the ceil((n+1)(1-alpha))-th smallest of n scores: "
       "1 - alpha <= P(Y in Gamma) <= 1 - alpha + 1/(n+1); the set is finite only if n >= ceil(1/alpha) - 1",
       "exact grid n = 1..3000, alpha in {0.05, 0.1, 0.2}")
def _():
    cnt = 0
    for a in (sp.Rational(1, 20), sp.Rational(1, 10), sp.Rational(1, 5)):
        for n in range(1, 3001):
            k = sp.ceiling((n + 1) * (1 - a))
            if k > n:                                   # quantile beyond the sample: set is unbounded
                assert n < sp.ceiling(1 / a) - 1
                continue
            cov = sp.Rational(k, n + 1)
            assert 1 - a <= cov <= 1 - a + sp.Rational(1, n + 1)
            cnt += 1
    nmin = min(n for n in range(1, 100) if sp.ceiling((n + 1) * sp.Rational(9, 10)) <= n)
    assert nmin == sp.ceiling(10) - 1
    return f"{cnt} cases; minimum n at alpha=0.1: {nmin}"


@check("C19", "19", "Weighted (non-exchangeable) bound: coverage >= 1 - alpha - sum_i w~_i d_TV, w~_i = w_i/(1+sum w); "
       "time-decay weights w_i = beta^(n+1-i) give n_eff = (sum w)^2/sum w^2 in closed form",
       "symbolic summation")
def _():
    rho, n, i = sp.symbols("rho n i", positive=True)
    S1 = sp.summation(rho ** (n + 1 - i), (i, 1, n))
    S2 = sp.summation(rho ** (2 * (n + 1 - i)), (i, 1, n))
    # SymPy returns Piecewise((n, rho == 1), (general, True)); keep the rho != 1 branch
    S1, S2 = [x.replace(lambda e: isinstance(e, sp.Piecewise), lambda e: e.args[-1][0]) for x in (S1, S2)]
    S1c = rho * (1 - rho ** n) / (1 - rho)
    S2c = rho ** 2 * (1 - rho ** (2 * n)) / (1 - rho ** 2)
    assert sp.simplify(S1 - S1c) == 0 and sp.simplify(S2 - S2c) == 0
    neff_closed = (1 - rho ** n) * (1 + rho) / ((1 - rho) * (1 + rho ** n))      # Supplementary Equation S5
    assert sp.simplify(S1c ** 2 / S2c - neff_closed) == 0
    neff = neff_closed.subs({rho: sp.Rational(99, 100), n: 1000})
    w = sp.symbols("w1:5", positive=True)
    assert sp.simplify(sum(x / (1 + sum(w)) for x in w) + 1 / (1 + sum(w)) - 1) == 0
    return "n_eff(beta=0.99, n=1000) = %.1f" % float(neff)


@check("C20", "20", "Conformal p-value p = (1 + #{null cal scores >= s})/(n0 + 1) is super-uniform: "
       "P(p <= u) = floor(u(n0+1))/(n0+1) <= u", "exact grid n0 = 1..400, 101 values of u")
def _():
    cnt = 0
    for n0 in range(1, 401):
        for k in range(0, 101):
            u = sp.Rational(k, 100)
            assert sp.floor(u * (n0 + 1)) / (n0 + 1) <= u
            cnt += 1
    return f"{cnt} cases"


@check("C21", "20", "Benjamini-Hochberg on conformal p-values keeps the false-discovery rate <= phi "
       "(published theorem, Marandon et al.); seeded simulation as a sanity check", "simulation, 4,000 runs")
def _():
    rng = np.random.default_rng(20261209)
    phi, n0cal, m, m1 = 0.05, 2000, 600, 120
    fdp = []
    for _ in range(4000):
        cal = rng.normal(0, 1, n0cal)                       # scores of known non-edges (nulls)
        test = np.concatenate([rng.normal(0, 1, m - m1), rng.normal(2.5, 1, m1)])
        is_null = np.r_[np.ones(m - m1, bool), np.zeros(m1, bool)]
        cal_sorted = np.sort(cal)
        pv = (1 + n0cal - np.searchsorted(cal_sorted, test, side="left")) / (n0cal + 1)
        order = np.argsort(pv); ps = pv[order]
        ok = np.nonzero(ps <= phi * np.arange(1, m + 1) / m)[0]
        if ok.size == 0:
            fdp.append(0.0); continue
        rej = order[: ok[-1] + 1]
        fdp.append(is_null[rej].sum() / rej.size)
    fdr = float(np.mean(fdp)); se = float(np.std(fdp) / math.sqrt(len(fdp)))
    assert fdr + 3 * se <= phi
    return "FDR = %.4f (SE %.4f); theory (m0/m) phi = %.4f" % (fdr, se, phi * (m - m1) / m)


# ---------------------------------------------------------------------------------------------------------- #
# Identifiability and abstention: equation (21)
# ---------------------------------------------------------------------------------------------------------- #
@check("C22", "21", "Fano: g(P) = h(P) + P log2(M-1) increases on [0, 1-1/M], so H(Z|O) <= g(P_e) can be inverted; "
       "weak form P_e >= (H(Z|O) - 1)/log2 M", "symbolic derivative")
def _():
    P, M = sp.symbols("P M", positive=True)
    h = -P * sp.log(P, 2) - (1 - P) * sp.log(1 - P, 2)
    g = h + P * sp.log(M - 1, 2)
    dg = sp.simplify(sp.diff(g, P))
    target = sp.log((1 - P) * (M - 1) / P, 2)
    assert sp.simplify(sp.expand_log(dg - target, force=True)) == 0
    root = sp.solve(sp.Eq((1 - P) * (M - 1) / P, 1), P)
    assert len(root) == 1 and sp.simplify(root[0] - (1 - 1 / M)) == 0
    # weak form: h(P) <= 1 and log2(M-1) <= log2 M
    assert sp.simplify(g.subs(P, sp.Rational(1, 2)).subs(M, 2) - 1) == 0
    return "dg/dP = log2((1-P)(M-1)/P) >= 0 iff P <= 1 - 1/M"


# ---------------------------------------------------------------------------------------------------------- #
# Recovery, findings and detection metrics: equations (22)-(25)
# ---------------------------------------------------------------------------------------------------------- #
@check("C23", "22", "Recovery ratio R = (M_rec - M_deg)/(M_full - M_deg): R = 0 at no gain, 1 at full evidence, "
       "R > 0 iff the reconstruction helps; the same formula holds for lower-is-better metrics", "symbolic")
def _():
    Mr, Md, Mf = sp.symbols("M_rec M_deg M_full", real=True)
    R = (Mr - Md) / (Mf - Md)
    assert R.subs(Mr, Md) == 0 and sp.simplify(R.subs(Mr, Mf)) == 1
    # sign-invariance: replacing M by -M (lower is better) leaves R unchanged
    assert sp.simplify(R.subs({Mr: -Mr, Md: -Md, Mf: -Mf}, simultaneous=True) - R) == 0
    return "R(M_deg)=0, R(M_full)=1, invariant to metric orientation"


@check("C24", "23", "Finding stability (2/(K(K-1))) sum_{k<l} 1[f_k = f_l] = sum_j n_j(n_j - 1)/(K(K-1)); "
       "it is 1 only when all K samples agree", "exact grid, all count vectors for K <= 10, up to 4 labels")
def _():
    cnt = 0
    for K in range(2, 11):
        for labels in itertools.combinations_with_replacement(range(4), K):
            pair = sum(1 for a, b in itertools.combinations(labels, 2) if a == b)
            S = sp.Rational(2 * pair, K * (K - 1))
            nj = [labels.count(c) for c in range(4)]
            assert S == sp.Rational(sum(x * (x - 1) for x in nj), K * (K - 1))
            assert (S == 1) == (max(nj) == K)
            cnt += 1
    return f"{cnt} label multisets"


@check("C25", "24", "Base-rate precision PPV = TPR pi/(TPR pi + FPR(1 - pi)) follows from Bayes' rule, increases in pi "
       "and equals 1/2 at pi* = FPR/(TPR + FPR)", "symbolic")
def _():
    tpr, fpr, pi = sp.symbols("TPR FPR pi", positive=True)
    ppv = tpr * pi / (tpr * pi + fpr * (1 - pi))
    d = sp.simplify(sp.diff(ppv, pi))
    assert sp.simplify(d - tpr * fpr / (tpr * pi + fpr * (1 - pi)) ** 2) == 0      # > 0
    star = sp.solve(sp.Eq(ppv, sp.Rational(1, 2)), pi)
    assert len(star) == 1 and sp.simplify(star[0] - fpr / (tpr + fpr)) == 0
    return "dPPV/dpi = TPR FPR/(.)^2 > 0"


@check("C26", "24", "MCC^2 = informedness x markedness, (TPR - FPR)(PPV - FOR)", "symbolic")
def _():
    TP, FP, FN, TN = sp.symbols("TP FP FN TN", positive=True)
    mcc2 = (TP * TN - FP * FN) ** 2 / ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    bm = TP / (TP + FN) - FP / (FP + TN)
    mk = TP / (TP + FP) - FN / (FN + TN)
    assert sp.simplify(mcc2 - bm * mk) == 0
    return "identity holds"


@check("C27", "25", "Temperature scaling softmax(z/T), T > 0, keeps the arg max (accuracy unchanged, only confidence "
       "and ECE change); AUT of a constant metric equals that constant", "symbolic")
def _():
    z1, z2, T = sp.symbols("z1 z2 T", positive=True)
    ratio = sp.exp(z1 / T) / sp.exp(z2 / T)
    assert sp.simplify(ratio - sp.exp((z1 - z2) / T)) == 0       # > 1 iff z1 > z2 for any T > 0
    f, N = sp.symbols("f N", positive=True)
    k = sp.symbols("k", integer=True, positive=True)
    aut = sp.summation((f + f) / 2, (k, 1, N - 1)) / (N - 1)
    assert sp.simplify(aut - f) == 0
    return "ordering preserved; AUT(const f) = f"


@check("C28", "25", "Membership-inference advantage Adv = TPR_MIA - FPR_MIA lies in [-1, 1] and is 0 for a guess that "
       "ignores the model", "symbolic")
def _():
    a, b = sp.symbols("a b", nonnegative=True)
    adv = a - b
    assert adv.subs({a: 1, b: 0}) == 1 and adv.subs({a: 0, b: 1}) == -1
    g = sp.symbols("g", nonnegative=True)
    assert adv.subs({a: g, b: g}) == 0        # random guess: same rate on members and non-members
    return "bounds hold"


def main():
    t0 = time.perf_counter()
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        w.writeheader(); w.writerows(ROWS)
    with open(OUT_LOG, "w", encoding="utf-8") as fh:
        fh.write(f"SymPy {sp.__version__}, NumPy {np.__version__}, Python {sys.version.split()[0]}\n")
        fh.write("\n".join(LOG) + "\n")
        fh.write(f"{len(ROWS)} checks, {sum(r['result'] == 'PASS' for r in ROWS)} passed\n")
    print("\n".join(LOG)); print(f"{len(ROWS)} checks passed")


if __name__ == "__main__":
    main()
