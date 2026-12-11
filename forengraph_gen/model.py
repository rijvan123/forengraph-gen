# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""model.py - ForenGraph-GEN reconstructor (S2 fixed design; S3 equations (8)-(14)).
Mask-conditioned graph diffusion over one evidence subgraph:
  * discrete DiGress-style forward process with marginal transitions Q_t = a_t I + (1 - a_t) 1 m^T on the states of
    candidate node-pair slots (20 edge types + 'absent' = 21) and of placeholder nodes (7 types + 'absent' = 8);
  * Gaussian forward process on the edge time of each slot (log relative time inside the subgraph, scaled to [0, 1]);
  * cosine schedule, T = 500 training steps; strided ancestral sampling with S <= 50 steps; K samples per subgraph;
  * denoiser f_theta: heterogeneous temporal graph transformer, 4 layers, width 128, 8 heads, relation-specific key and
    value projections (basis decomposition, 6 bases), relative time encoding, FiLM on the diffusion step, the mask type and the technique
    hypothesis c; the observed part is clamped at every step;
  * finding heads (detection, ATT&CK v20.1 techniques) on the pooled completed graph, trained jointly:
    L = L_CE + L_MSE + lambda * L_find (lambda = 0 is the two-stage control).
Switches give the ablations and the unconditioned R2 generator: use_time, hetero, cond (mask type and c), diffusion.
All tensors are float32 on CPU."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from forengraph_gen.schema import N_EDGE_STATES, T_DIFF

N_NODE_TYPES = 7
N_NODE_STATES = N_NODE_TYPES + 1      # + 'absent' placeholder
N_A1, N_A2, N_TOK = 32, 8, 2048        # attribute-code and token vocabularies (token ids fitted on training data)

def cosine_abar(T=T_DIFF, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0).float()            # abar_0 = 1 ... abar_T ~ 0

def seg_softmax(score, index, n):
    """softmax of score (E, H) over edges grouped by destination index."""
    mx = torch.full((n, score.shape[1]), -1e30).scatter_reduce(0, index[:, None].expand_as(score), score, "amax", include_self=True)
    ex = torch.exp(score - mx[index])
    den = torch.zeros(n, score.shape[1]).index_add_(0, index, ex)
    return ex / (den[index] + 1e-16)

def time_enc(dt, dim):
    """sinusoidal relative time encoding of signed time differences (seconds, log-compressed)."""
    x = torch.sign(dt) * torch.log1p(dt.abs())
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(100.0) / dim))
    a = x[:, None] * freq[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)

def relation_project(xs, r, kc, kb, vc, vb):
    """per-relation projections of edge inputs xs (E, h) with basis-decomposed K and V matrices."""
    if xs.shape[0] < 4000:   # small inputs: one batched product is faster than a loop over relations
        return (torch.einsum("ebk,eb->ek", torch.einsum("eh,bhk->ebk", xs, kb), kc[r]),
                torch.einsum("ebk,eb->ek", torch.einsum("eh,bhk->ebk", xs, vb), vc[r]))
    Wk = torch.einsum("rb,bhk->rhk", kc, kb); Wv = torch.einsum("rb,bhk->rhk", vc, vb)
    if Wk.shape[0] == 1: return xs @ Wk[0], xs @ Wv[0]
    order = torch.argsort(r); rs = r[order]; uniq, counts = torch.unique_consecutive(rs, return_counts=True)
    xo = xs[order]; ks, vs = [], []; start = 0
    for u, c in zip(uniq.tolist(), counts.tolist()):
        seg = xo[start:start + c]; ks.append(seg @ Wk[u]); vs.append(seg @ Wv[u]); start += c
    inv = torch.empty_like(order); inv[order] = torch.arange(len(order))
    return torch.cat(ks)[inv], torch.cat(vs)[inv]

class HetTemporalLayer(nn.Module):
    """one heterogeneous attention layer: messages along observed typed edges and along candidate slots (whose
    current noisy state selects the relation); relation-specific K/V; relative time encoding added to keys."""
    def __init__(self, h, heads, n_rel, use_time=True, hetero=True):
        super().__init__()
        self.h, self.H, self.d = h, heads, h // heads
        self.n_rel = n_rel if hetero else 1; self.use_time, self.hetero = use_time, hetero
        self.q = nn.Linear(h, h)
        # relation-specific K/V by basis decomposition (B shared bases, per-relation coefficients) to stay <= 5 M
        B = 6 if hetero else 1
        self.kb = nn.Parameter(torch.randn(B, h, h) / math.sqrt(h)); self.vb = nn.Parameter(torch.randn(B, h, h) / math.sqrt(h))
        self.kc = nn.Parameter(torch.randn(self.n_rel, B) / math.sqrt(B)); self.vc = nn.Parameter(torch.randn(self.n_rel, B) / math.sqrt(B))
        self.rte = nn.Linear(16, h) if use_time else None
        self.o = nn.Linear(h, h); self.n1 = nn.LayerNorm(h); self.n2 = nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Linear(4 * h, h))
        self.film = nn.Linear(h, 2 * h)
    def forward(self, x, src, dst, rel, dt, cond):
        n = x.shape[0]; r = rel if self.hetero else torch.zeros_like(rel)
        xs = x[src]
        if self.use_time: xs = xs + self.rte(time_enc(dt, 16))
        # S5 efficiency refactor (mathematically identical to S4): sum_b c_rb (x W_b) = x (sum_b c_rb W_b), so each
        # relation's matrix is formed once and applied to that relation's edges (E h^2 instead of E B h^2 work).
        k, v = relation_project(xs, r, self.kc, self.kb, self.vc, self.vb)
        q = self.q(x)[dst]
        att = (q.view(-1, self.H, self.d) * k.view(-1, self.H, self.d)).sum(-1) / math.sqrt(self.d)
        a = seg_softmax(att, dst, n)
        msg = (a[:, :, None] * v.view(-1, self.H, self.d)).reshape(-1, self.h)
        agg = torch.zeros(n, self.h).index_add_(0, dst, msg)
        x = self.n1(x + self.o(agg))
        g, b = self.film(cond).chunk(2, -1)                  # FiLM on (diffusion step, mask type, c)
        return self.n2(x + self.ff(x * (1 + g) + b))

class ForenGraphGEN(nn.Module):
    def __init__(self, n_rel=N_EDGE_STATES, h=128, heads=8, layers=4, n_cond=32, n_tech=32,
                 use_time=True, hetero=True, cond=True, diffusion=True):
        super().__init__()
        self.h, self.use_time, self.hetero, self.cond_on, self.diffusion = h, use_time, hetero, cond, diffusion
        self.abar = cosine_abar()
        self.e_type = nn.Embedding(N_NODE_STATES, h); self.e_a1 = nn.Embedding(N_A1, h); self.e_a2 = nn.Embedding(N_A2, h)
        self.e_tok = nn.Embedding(N_TOK, h); self.e_num = nn.Linear(4, h); self.e_ph = nn.Embedding(2, h)
        self.e_cond = nn.Embedding(n_cond, h); self.e_step = nn.Linear(16, h)
        # relations: 20 observed edge types (0..19), slot states 0..20 shifted by 21 -> 42 relations (x2 for reverse)
        self.n_rel = 2 * (N_EDGE_STATES + N_EDGE_STATES)
        self.layers = nn.ModuleList([HetTemporalLayer(h, heads, self.n_rel, use_time, hetero) for _ in range(layers)])
        self.slot_head = nn.Sequential(nn.Linear(3 * h + 16, h), nn.GELU(), nn.Linear(h, N_EDGE_STATES))
        self.time_head = nn.Sequential(nn.Linear(3 * h + 16, h), nn.GELU(), nn.Linear(h, 1))
        self.node_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, N_NODE_STATES))
        self.det_head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, 1))
        self.tech_head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, n_tech))
        self.e_state = nn.Embedding(N_EDGE_STATES, 16)

    def n_params(self): return sum(p.numel() for p in self.parameters())

    def encode(self, g, slot_state, node_state, slot_time, step, cond_id):
        """g: dict of tensors for one subgraph (see dryrun.make_example). Returns node and slot representations."""
        n = g["ntype"].shape[0]
        x = (self.e_type(node_state) + self.e_a1(g["a1"]) + self.e_a2(g["a2"]) + self.e_tok(g["tok"]) +
             self.e_num(g["num"]) + self.e_ph(g["is_ph"]))
        se = time_enc(step.float().expand(1) * 10.0, 16)
        c = self.e_step(se) + (self.e_cond(cond_id) if self.cond_on else 0)
        c = c.expand(n, -1)
        # message graph: observed edges (rel = type) and slots whose current state is not 'absent' (rel = 21 + state)
        live = slot_state != N_EDGE_STATES - 1
        src = torch.cat([g["osrc"], g["cand"][live, 0]]); dst = torch.cat([g["odst"], g["cand"][live, 1]])
        rel = torch.cat([g["otype"], N_EDGE_STATES + slot_state[live]])
        tt = torch.cat([g["otime"], slot_time[live] * g["span"]])
        dt = tt - g["ntime"][dst]
        # reverse direction
        src, dst, rel, dt = torch.cat([src, dst]), torch.cat([dst, src]), torch.cat([rel, rel + 2 * N_EDGE_STATES]), torch.cat([dt, -dt])
        rel = rel % self.n_rel
        for L in self.layers:
            x = L(x, src, dst, rel, dt, c)
        return x, c[0]

    def forward(self, g, slot_state, node_state, slot_time, step, cond_id):
        x, c = self.encode(g, slot_state, node_state, slot_time, step, cond_id)
        u, v = g["cand"][:, 0], g["cand"][:, 1]
        z = torch.cat([x[u], x[v], x[u] * x[v], self.e_state(slot_state)], 1)
        slot_logits = self.slot_head(z); t_hat = torch.sigmoid(self.time_head(z)).squeeze(-1)
        node_logits = self.node_head(x[g["ph_idx"]]) if len(g["ph_idx"]) else torch.zeros(0, N_NODE_STATES)
        if "graph" in g:   # K copies batched as one disjoint graph: pool per copy
            G, gi = g["n_graphs"], g["graph"]; h = x.shape[1]
            mean = torch.zeros(G, h).index_add_(0, gi, x) / torch.bincount(gi, minlength=G).clamp_min(1)[:, None]
            mx = torch.full((G, h), -1e30).scatter_reduce(0, gi[:, None].expand(-1, h), x, "amax", include_self=True)
            pooled = torch.cat([mean, mx], 1)
            return slot_logits, t_hat, node_logits, self.det_head(pooled).squeeze(-1), self.tech_head(pooled)
        pooled = torch.cat([x.mean(0), x.max(0).values])
        return slot_logits, t_hat, node_logits, self.det_head(pooled).squeeze(-1), self.tech_head(pooled)

    # ---- diffusion ---------------------------------------------------------------------------------------------
    def q_sample(self, x0, m, t, gen):
        """discrete forward sample: with prob abar_t keep x0, else draw from the marginal m."""
        keep = torch.rand(x0.shape, generator=gen) < self.abar[t]
        draw = torch.multinomial(m, x0.numel(), replacement=True, generator=gen).view_as(x0)
        return torch.where(keep, x0, draw)

    def loss(self, g, m_edge, m_node, lam, gen):
        """masked denoising loss (equation (10)) plus lambda * finding loss (equation (11))."""
        T = len(self.abar) - 1
        t = int(torch.randint(1, T + 1, (1,), generator=gen)) if self.diffusion else T
        xs = self.q_sample(g["y_slot"], m_edge, t, gen) if self.diffusion else torch.full_like(g["y_slot"], N_EDGE_STATES - 1)
        ns = self.q_sample(g["y_node"], m_node, t, gen) if (self.diffusion and len(g["y_node"])) else g["y_node"].clone()
        node_state = g["ntype"].clone()
        if len(g["ph_idx"]): node_state[g["ph_idx"]] = ns if self.diffusion else N_NODE_STATES - 1
        a = self.abar[t]
        tt = a.sqrt() * g["y_time"] + (1 - a).sqrt() * torch.randn(g["y_time"].shape, generator=gen) if self.diffusion else torch.full_like(g["y_time"], 0.5)
        sl, th, nl, det, tech = self(g, xs, node_state, tt, torch.tensor(t / T), g["cond"])
        l_ce = F.cross_entropy(sl, g["y_slot"], weight=g.get("w_slot"))
        if len(g["ph_idx"]): l_ce = l_ce + F.cross_entropy(nl, g["y_node"])
        has = g["y_slot"] != N_EDGE_STATES - 1
        l_mse = F.mse_loss(th[has], g["y_time"][has]) if has.any() else torch.zeros(())
        l_find = F.binary_cross_entropy_with_logits(det, g["y_det"]) + F.binary_cross_entropy_with_logits(tech, g["y_tech"])
        return l_ce + l_mse + lam * l_find, {"ce": float(l_ce), "mse": float(l_mse), "find": float(l_find)}

    @torch.no_grad()
    def sample(self, g, m_edge, m_node, K=10, S=50, gen=None):
        """K strided ancestral samples with S steps (equation (13)); returns slot states (K, |C|), times, node states,
        detection and technique probabilities per sample. Observed elements are clamped (they are inputs)."""
        T = len(self.abar) - 1; steps = torch.linspace(T, 0, S + 1).round().long()
        out_s, out_t, out_n, out_d, out_k = [], [], [], [], []
        nC, nP = g["cand"].shape[0], len(g["ph_idx"])
        for _ in range(K):
            xs = torch.multinomial(m_edge, nC, replacement=True, generator=gen) if self.diffusion else torch.full((nC,), N_EDGE_STATES - 1)
            ns = torch.multinomial(m_node, nP, replacement=True, generator=gen) if (nP and self.diffusion) else torch.full((nP,), N_NODE_STATES - 1)
            tt = torch.randn(nC, generator=gen)
            for i in range(S if self.diffusion else 1):
                t, s = int(steps[i]), int(steps[i + 1])
                node_state = g["ntype"].clone()
                if nP: node_state[g["ph_idx"]] = ns
                sl, th, nl, det, tech = self(g, xs, node_state, tt, torch.tensor(t / T), g["cond"])
                if not self.diffusion:
                    xs = torch.multinomial(F.softmax(sl, -1), 1, generator=gen).squeeze(-1); tt = th
                    if nP: ns = torch.multinomial(F.softmax(nl, -1), 1, generator=gen).squeeze(-1)
                    break
                xs = self._post_step(sl, xs, m_edge, t, s, gen)
                if nP: ns = self._post_step(nl, ns, m_node, t, s, gen)
                a_s = self.abar[s]                                # DDIM-style update for the times (x0 prediction)
                eps = (tt - self.abar[t].sqrt() * th) / (1 - self.abar[t]).sqrt().clamp_min(1e-4)
                tt = a_s.sqrt() * th + (1 - a_s).sqrt() * eps if s > 0 else th
            out_s.append(xs); out_t.append(tt.clamp(0, 1)); out_n.append(ns)
            out_d.append(torch.sigmoid(det)); out_k.append(torch.sigmoid(tech))
        return torch.stack(out_s), torch.stack(out_t), torch.stack(out_n) if nP else torch.zeros(K, 0, dtype=torch.long), torch.stack(out_d), torch.stack(out_k)

    def _post_step(self, logits, xt, m, t, s, gen):
        """posterior p(x_s | x_t) = sum_x0 p(x0 | x_t) q(x_s | x_t, x0) for marginal transitions."""
        p0 = F.softmax(logits, -1)                         # (n, k)
        if s == 0: return torch.multinomial(p0, 1, generator=gen).squeeze(-1)
        a_t, a_s = self.abar[t], self.abar[s]; a_ts = a_t / a_s
        k = p0.shape[1]; oh = F.one_hot(xt, k).float()
        lik = a_ts * oh + (1 - a_ts) * m[xt][:, None]      # q(x_t | x_s = j) for every j, shape (n, k)
        prior = a_s * p0 + (1 - a_s) * m[None]             # sum_x0 p(x0) q(x_s = j | x0)
        post = (lik * prior).clamp_min(1e-12); post = post / post.sum(-1, keepdim=True)
        return torch.multinomial(post, 1, generator=gen).squeeze(-1)


def replicate(g, K):
    """K copies of one example as a disjoint graph (node, slot and placeholder indices offset per copy)."""
    n, nC = g["ntype"].shape[0], g["cand"].shape[0]
    off = (torch.arange(K) * n)
    rep = lambda x: x.repeat(K) if x.dim() == 1 else x.repeat(K, 1)
    out = {k: rep(g[k]) for k in ("ntype", "a1", "a2", "tok", "num", "is_ph", "otype", "otime", "ntime")}
    for k in ("ph_idx", "osrc", "odst"):
        out[k] = (g[k][None, :] + off[:, None]).reshape(-1)
    out["cand"] = (g["cand"][None, :, :] + off[:, None, None]).reshape(-1, 2)
    out.update({"span": g["span"], "cond": g["cond"], "graph": torch.arange(K).repeat_interleave(n), "n_graphs": K})
    return out

@torch.no_grad()
def sample_batched(model, g, m_edge, m_node, K=10, S=50, gen=None):
    """Same ancestral sampler as ForenGraphGEN.sample (equation (13)), with the K samples drawn in parallel as one
    disjoint graph; returns tensors shaped like ForenGraphGEN.sample."""
    T = len(model.abar) - 1; steps = torch.linspace(T, 0, S + 1).round().long()
    gb = replicate(g, K); nC, nP = g["cand"].shape[0], len(g["ph_idx"])
    D = N_EDGE_STATES - 1
    xs = torch.multinomial(m_edge, nC * K, replacement=True, generator=gen) if model.diffusion else torch.full((nC * K,), D)
    ns = torch.multinomial(m_node, nP * K, replacement=True, generator=gen) if (nP and model.diffusion) else torch.full((nP * K,), N_NODE_STATES - 1)
    tt = torch.randn(nC * K, generator=gen)
    for i in range(S if model.diffusion else 1):
        t, s = int(steps[i]), int(steps[i + 1])
        node_state = gb["ntype"].clone()
        if nP: node_state[gb["ph_idx"]] = ns
        sl, th, nl, det, tech = model(gb, xs, node_state, tt, torch.tensor(t / T), gb["cond"])
        if not model.diffusion:
            xs = torch.multinomial(F.softmax(sl, -1), 1, generator=gen).squeeze(-1); tt = th
            if nP: ns = torch.multinomial(F.softmax(nl, -1), 1, generator=gen).squeeze(-1)
            break
        xs = model._post_step(sl, xs, m_edge, t, s, gen)
        if nP: ns = model._post_step(nl, ns, m_node, t, s, gen)
        a_s = model.abar[s]
        eps = (tt - model.abar[t].sqrt() * th) / (1 - model.abar[t]).sqrt().clamp_min(1e-4)
        tt = a_s.sqrt() * th + (1 - a_s).sqrt() * eps if s > 0 else th
    return (xs.view(K, nC), tt.clamp(0, 1).view(K, nC), ns.view(K, nP) if nP else torch.zeros(K, 0, dtype=torch.long),
            torch.sigmoid(det), torch.sigmoid(tech))
