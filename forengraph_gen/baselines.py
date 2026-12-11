# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""baselines.py - model ladder R0-R2 (Section 2.5). Every baseline reads the same examples (data.make_example) or
the same tabular view, so all tiers are compared on one protocol.
R0 no graph reconstruction: graph-summary features of the complete (oracle) and degraded (floor) evidence, with
   native missing values (NaN) plus missing-indicator columns, for LightGBM and XGBoost detectors; a heterogeneous
   GNN finding head on the degraded graph (ForenGraphGEN trunk, finding loss only).
R1 classical and tabular: common neighbours, Adamic-Adar and last-seen parent-child link completion; MICE
   (sklearn IterativeImputer), last observation carried forward and linear interpolation on window counts.
R2 learned: R-GCN and HGT one-shot link predictors; TGN-style memory link predictor; GraphMAE-style masked
   autoencoder; unconditioned DiGress-style generator (ForenGraphGEN with cond=False); CSDI-style tabular
   diffusion imputer. Published-code reproductions (MAGIC, a TGN link predictor, DiGress or CSDI) follow at S6."""
import collections, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from forengraph_gen.schema import E1_EDGE_TYPES, E1_CHANNELS, N_EDGE_STATES
from forengraph_gen.graphs import dedup
ABSENT = N_EDGE_STATES - 1

# ---------------- R0 ----------------
def summary_features(nodes, ev, keep, channels_present):
    """graph-summary features; a channel or edge type with no surviving events where the complete incident has
    some is NaN (missing), and an indicator column records it."""
    E = dedup(ev, keep); f = []
    n_et = np.bincount(E["etype"], minlength=len(E1_EDGE_TYPES)) if len(E["etype"]) else np.zeros(len(E1_EDGE_TYPES))
    n_ch = np.bincount(ev["chan"][keep], minlength=len(E1_CHANNELS)) if keep.any() else np.zeros(len(E1_CHANNELS))
    miss_ch = [(c in channels_present) and n_ch[c] == 0 for c in range(len(E1_CHANNELS))]
    f += [np.log1p(x) if not m else np.nan for x, m in zip(n_ch, miss_ch)]
    f += list(np.log1p(n_et))
    nodes_used = np.unique(np.r_[E["src"], E["dst"]]) if len(E["src"]) else np.zeros(0, int)
    f += list(np.log1p(np.bincount(nodes["type"][nodes_used], minlength=7)))
    t = ev["t"][keep]; span = float(t.max() - t.min()) if len(t) else np.nan
    f += [np.log1p(span) if len(t) else np.nan, np.log1p(keep.sum()), np.log1p(len(E["src"]))]
    f += [float(m) for m in miss_ch]
    return np.array(f, np.float32)

def fit_gbdt(X, y, kind, seed):
    if kind == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=5, random_state=seed, verbose=-1)
    else:
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=seed,
                              tree_method="hist", n_jobs=4, eval_metric="logloss")
    return m.fit(X, y)

# ---------------- R1 ----------------
def heuristic_scores(ex, kind):
    """CN / AA / last-seen parent-child scores for every candidate slot of one example (undirected observed graph)."""
    n = len(ex["ntype"]); adj = [set() for _ in range(n)]
    for a, b in zip(ex["osrc"].tolist(), ex["odst"].tolist()): adj[a].add(b); adj[b].add(a)
    deg = np.array([len(s) for s in adj])
    out = np.zeros(len(ex["cand"]))
    for i, (a, b) in enumerate(ex["cand"].tolist()):
        cn = adj[a] & adj[b]
        if kind == "cn": out[i] = len(cn)
        elif kind == "aa": out[i] = sum(1.0 / math.log(max(deg[z], 2)) for z in cn)
        elif kind == "lastseen":  # most recent observed process before the target node's time is its parent
            ta, tb = float(ex["ntime"][a]), float(ex["ntime"][b])
            out[i] = (int(ex["ntype"][a]) == 0) * (1.0 / (1.0 + max(tb - ta, 0))) * (ta <= tb + 1)
    return out

def heuristic_types(train_examples):
    """most frequent edge type per (src type, dst type) in training targets."""
    c = collections.defaultdict(collections.Counter)
    for ex in train_examples:
        y = ex["y_slot"].numpy(); cand = ex["cand"].numpy(); nt = ex["ntype"].numpy()
        for (a, b), s in zip(cand, y):
            if s != ABSENT: c[(nt[a], nt[b])][int(s)] += 1
    return {k: v.most_common(1)[0][0] for k, v in c.items()}

def window_table(ev, keep, window_s=300):
    """tabular view: event counts per 300-s window x edge type; masked windows/cells are NaN."""
    t0 = ev["t"].min(); w = ((ev["t"] - t0) // window_s).astype(int); nw = w.max() + 1
    full = np.zeros((nw, len(E1_EDGE_TYPES))); obs = np.zeros_like(full)
    np.add.at(full, (w, ev["etype"]), 1); np.add.at(obs, (w[keep], ev["etype"][keep]), 1)
    lost = np.zeros_like(full); np.add.at(lost, (w[~keep], ev["etype"][~keep]), 1)
    obs[lost > 0] = np.nan
    keep_rows = full.sum(1) > 0                     # the tabular view keeps non-empty windows only
    return full[keep_rows], obs[keep_rows]

def impute_locf(X):
    Y = X.copy()
    for j in range(Y.shape[1]):
        last = 0.0
        for i in range(Y.shape[0]):
            if np.isnan(Y[i, j]): Y[i, j] = last
            else: last = Y[i, j]
    return Y

def impute_linear(X):
    Y = X.copy(); idx = np.arange(len(Y))
    for j in range(Y.shape[1]):
        m = np.isnan(Y[:, j])
        if m.all(): Y[:, j] = 0
        elif m.any(): Y[m, j] = np.interp(idx[m], idx[~m], Y[~m, j])
    return Y

def impute_mice(X, seed, max_iter=10):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    if np.isnan(X).all(): return np.zeros_like(X)
    return IterativeImputer(max_iter=max_iter, random_state=seed, keep_empty_features=True).fit_transform(X)

# ---------------- R2 ----------------
class RGCNLink(nn.Module):
    """R-GCN (relation-specific mean aggregation, basis decomposition) + MLP slot decoder; one-shot prediction."""
    def __init__(self, h=128, layers=2, n_rel=2 * len(E1_EDGE_TYPES), B=6):
        super().__init__()
        from forengraph_gen.model import N_NODE_STATES, N_A1, N_A2, N_TOK
        self.emb = nn.ModuleList([nn.Embedding(N_NODE_STATES, h), nn.Embedding(N_A1, h), nn.Embedding(N_A2, h), nn.Embedding(N_TOK, h)])
        self.num = nn.Linear(4, h); self.n_rel = n_rel
        self.bases = nn.ParameterList([nn.Parameter(torch.randn(B, h, h) / math.sqrt(h)) for _ in range(layers)])
        self.coef = nn.ParameterList([nn.Parameter(torch.randn(n_rel, B) / math.sqrt(B)) for _ in range(layers)])
        self.self_w = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])
        self.dec = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, N_EDGE_STATES))
        self.tdec = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, 1))
    def embed(self, ex):
        x = sum(e(ex[k]) for e, k in zip(self.emb, ("ntype", "a1", "a2", "tok"))) + self.num(ex["num"])
        src = torch.cat([ex["osrc"], ex["odst"]]); dst = torch.cat([ex["odst"], ex["osrc"]])
        rel = torch.cat([ex["otype"], ex["otype"] + len(E1_EDGE_TYPES)])
        n = x.shape[0]; cnt = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst))).clamp_min(1)
        for Bm, C, S in zip(self.bases, self.coef, self.self_w):
            m = torch.einsum("ebk,eb->ek", torch.einsum("eh,bhk->ebk", x[src], Bm), C[rel])
            x = F.relu(S(x) + torch.zeros_like(x).index_add_(0, dst, m) / cnt[:, None])
        return x
    def forward(self, ex):
        x = self.embed(ex); u, v = ex["cand"][:, 0], ex["cand"][:, 1]
        z = torch.cat([x[u], x[v], x[u] * x[v]], 1)
        return self.dec(z), torch.sigmoid(self.tdec(z)).squeeze(-1)

class TGNLink(nn.Module):
    """TGN-style: a GRU memory per node updated by observed events in time order, then an MLP slot decoder."""
    def __init__(self, h=64):
        super().__init__()
        from forengraph_gen.model import N_NODE_STATES
        self.h = h; self.nt = nn.Embedding(N_NODE_STATES, h); self.et = nn.Embedding(len(E1_EDGE_TYPES), h)
        self.gru = nn.GRUCell(2 * h + 16, h)
        self.dec = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, N_EDGE_STATES))
        self.tdec = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, ex, batch=256):
        from forengraph_gen.model import time_enc
        mem = self.nt(ex["ntype"]).clone()
        o = torch.argsort(ex["otime"]); s, d, e, t = ex["osrc"][o], ex["odst"][o], ex["otype"][o], ex["otime"][o]
        # S5 fix: event times are rescaled to [0, 1] within the subgraph; raw values above ~1e3 made the GRU inputs
        # blow up and every seed's training loss became NaN
        if len(t): t = (t - t.min()) / (t.max() - t.min()).clamp_min(1e-6)
        for i in range(0, len(s), batch):  # batched memory updates in time order
            ss, dd, ee, tt = s[i:i + batch], d[i:i + batch], e[i:i + batch], t[i:i + batch]
            # S5 fix: one update per destination node within a batch (the latest event), so index_copy never
            # receives duplicate indices (duplicates gave non-finite gradients on large subgraphs)
            rev = torch.flip(torch.arange(len(dd)), [0]); _, first = np.unique(dd[rev].numpy(), return_index=True); keep = torch.as_tensor(np.sort(rev[first].numpy()))
            ss, dd, ee, tt = ss[keep], dd[keep], ee[keep], tt[keep]
            msg = torch.cat([mem[ss], self.et(ee), time_enc(tt, 16)], 1)
            upd = self.gru(msg, mem[dd]); mem = mem.index_copy(0, dd, upd)
        u, v = ex["cand"][:, 0], ex["cand"][:, 1]; z = torch.cat([mem[u], mem[v], mem[u] * mem[v]], 1)
        return self.dec(z), torch.sigmoid(self.tdec(z)).squeeze(-1)

class GraphMAELink(RGCNLink):
    """GraphMAE-style: node attributes of a random 50% of nodes are replaced by a [MASK] vector and reconstructed
    (scaled cosine error) as an auxiliary loss while the slot decoder is trained."""
    def __init__(self, h=128):
        super().__init__(h=h); self.mask_tok = nn.Parameter(torch.zeros(h)); self.rec = nn.Linear(h, 4)
    def forward(self, ex, train=False):
        if not train: return super().forward(ex)
        x0 = self.num(ex["num"]); sel = torch.rand(len(x0)) < 0.5
        ex2 = dict(ex); ex2["num"] = torch.where(sel[:, None], torch.zeros_like(ex["num"]), ex["num"])
        x = self.embed(ex2); x = torch.where(sel[:, None], x + self.mask_tok, x)
        rec = self.rec(x[sel]); aux = (1 - F.cosine_similarity(rec, ex["num"][sel], dim=-1)).pow(2).mean() if sel.any() else torch.zeros(())
        u, v = ex["cand"][:, 0], ex["cand"][:, 1]; z = torch.cat([x[u], x[v], x[u] * x[v]], 1)
        return self.dec(z), torch.sigmoid(self.tdec(z)).squeeze(-1), aux

def train_link(model, train_ex, epochs, lr, seed, w_absent=0.3):
    torch.manual_seed(seed); opt = torch.optim.AdamW(model.parameters(), lr=lr)
    w = torch.ones(N_EDGE_STATES); w[ABSENT] = w_absent
    for _ in range(epochs):
        for ex in train_ex:
            if len(ex["cand"]) == 0: continue
            out = model(ex, train=True) if isinstance(model, GraphMAELink) else model(ex)
            sl, th = out[0], out[1]
            loss = F.cross_entropy(sl, ex["y_slot"], weight=w)
            has = ex["y_slot"] != ABSENT
            if has.any(): loss = loss + F.mse_loss(th[has], ex["y_time"][has])
            if isinstance(model, GraphMAELink): loss = loss + out[2]
            opt.zero_grad(); loss.backward(); opt.step()
    return model

class TabDiffusion(nn.Module):
    """CSDI-style tabular diffusion imputer for window-count rows: an MLP denoiser conditioned on the observed cells
    and the observation mask; Gaussian diffusion with the cosine schedule, strided sampling."""
    def __init__(self, d, h=256, T=500):
        super().__init__()
        from forengraph_gen.model import cosine_abar
        self.abar = cosine_abar(T); self.T = T
        self.net = nn.Sequential(nn.Linear(3 * d + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
    def forward(self, xt, cond, m, t):
        from forengraph_gen.model import time_enc
        return self.net(torch.cat([xt, cond, m, time_enc(t.float() * 10, 16)], 1))
    def fit(self, X, epochs=200, lr=1e-3, seed=0):
        g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(self.parameters(), lr=lr)
        X = torch.as_tensor(X, dtype=torch.float32)
        for _ in range(epochs):
            m = (torch.rand(X.shape, generator=g) > 0.3).float()             # random training masks
            t = torch.randint(1, self.T + 1, (len(X),), generator=g); a = self.abar[t][:, None]
            eps = torch.randn(X.shape, generator=g); xt = a.sqrt() * X + (1 - a).sqrt() * eps
            pred = self(xt, X * m, m, t / self.T)
            loss = (((pred - eps) ** 2) * (1 - m)).sum() / (1 - m).sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
        return self
    @torch.no_grad()
    def impute(self, X, S=50, K=10, seed=0):
        g = torch.Generator().manual_seed(seed); X = torch.as_tensor(X, dtype=torch.float32)
        m = (~torch.isnan(X)).float(); Xc = torch.nan_to_num(X)
        steps = torch.linspace(self.T, 0, S + 1).round().long(); outs = []
        for _ in range(K):
            x = torch.randn(X.shape, generator=g)
            for i in range(S):
                t, s = int(steps[i]), int(steps[i + 1]); a_t, a_s = self.abar[t], self.abar[s]
                eps = self(x, Xc * m, m, torch.full((len(X),), t / self.T))
                x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-6, 6)   # standardised units
                x = a_s.sqrt() * x0 + (1 - a_s).sqrt() * eps if s > 0 else x0
            outs.append(torch.where(m.bool(), Xc, x))
        return torch.stack(outs).numpy()
