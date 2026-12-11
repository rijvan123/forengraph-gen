#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""bench_diffusion_cpu.py - S0 CPU timing of diffusion training and sampling (synthetic tensors, timing only).

Part A repeats the S0 (28 Nov 2026) tabular benchmark: a masked conditional MLP denoiser with 1,000 noise
levels in training, 50 accelerated (DDIM-style) sampling steps and K = 10 samples, at three evidence-like
shapes (E2 58,168 x 55; E1 window view 40,000 x 256; E3 3,095 x 2,381).
Part B is new for v7: a heterogeneous temporal graph-transformer denoiser (typed Q/K/V projections per
node type, per-relation attention and message matrices, relative time encoding, diffusion-step embedding)
on synthetic E1-like evidence subgraphs of 500, 1,000 and 2,000 nodes with 7 node types and 9 edge types.
It times one training step (masked node types, edge existence and type on candidate pairs, edge times)
and reverse sampling with S = 50 steps and K = 10 samples, scoring edge existence either on a candidate
set (masked edges + negatives) or densely over all node pairs (the |V|^2 term).
No real data is used; every number is a timing on random tensors.
Usage: python3 -I bench_diffusion_cpu.py <out_json> [threads ...]
"""
import json, math, os, resource, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

out_json = sys.argv[1]
thread_list = [int(t) for t in sys.argv[2:]] or [torch.get_num_threads()]
torch.manual_seed(0)
RESULTS = {"torch": torch.__version__, "cpu_count": os.cpu_count(), "runs": []}

def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB -> GB on Linux

def save():
    RESULTS["peak_rss_gb"] = round(peak_rss_gb(), 2)
    json.dump(RESULTS, open(out_json, "w"), indent=2)

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

T_TRAIN = 1000
betas = torch.linspace(1e-4, 0.02, T_TRAIN)
alphas_bar = torch.cumprod(1.0 - betas, dim=0)

# ------------------------------- Part A: tabular masked conditional denoiser -------------------------
class MLPDenoiser(nn.Module):
    def __init__(self, d, h, temb=64):
        super().__init__()
        self.temb = temb
        self.net = nn.Sequential(nn.Linear(3 * d + temb, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
    def forward(self, x_t, obs, mask, t):
        return self.net(torch.cat([x_t, obs * mask, mask, timestep_embedding(t, self.temb)], dim=-1))

def bench_tabular(name, n, d, h, n_sample, threads, batch=512, K=10, S=50):
    torch.set_num_threads(threads)
    x = torch.randn(n, d)
    m = (torch.rand(n, d) > 0.3).float()                # 1 = observed, 0 = missing
    model = MLPDenoiser(d, h)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    def epoch():
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            x0, mk = x[idx], m[idx]
            t = torch.randint(0, T_TRAIN, (len(idx),))
            eps = torch.randn_like(x0)
            ab = alphas_bar[t][:, None]
            x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            loss = (((model(x_t, x0, mk, t) - eps) ** 2) * (1 - mk)).sum() / (1 - mk).sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    epoch()                                              # warm-up
    t0 = time.perf_counter(); epoch(); ep = time.perf_counter() - t0
    # accelerated DDIM sampling of the missing cells, K samples per record
    obs = x[:n_sample].repeat_interleave(K, 0); mk = m[:n_sample].repeat_interleave(K, 0)
    steps = torch.linspace(T_TRAIN - 1, 0, S).long()
    t0 = time.perf_counter()
    with torch.no_grad():
        z = torch.randn_like(obs)
        for j, tt in enumerate(steps):
            tb = torch.full((len(z),), int(tt))
            eps = model(z, obs, mk, tb)
            ab = alphas_bar[tt]; ab_prev = alphas_bar[steps[j + 1]] if j + 1 < S else torch.tensor(1.0)
            x0_hat = (z - (1 - ab).sqrt() * eps) / ab.sqrt()
            z = ab_prev.sqrt() * x0_hat + (1 - ab_prev).sqrt() * eps
            z = mk * obs + (1 - mk) * z                  # keep observed cells clamped
    smp = time.perf_counter() - t0
    r = {"part": "A_tabular", "name": name, "threads": threads, "records": n, "features": d, "params_M": round(params / 1e6, 2),
         "batch": batch, "train_noise_levels": T_TRAIN, "sec_per_epoch": round(ep, 2),
         "sample_records": n_sample, "K": K, "S": S, "sec_to_sample": round(smp, 2), "peak_rss_gb": round(peak_rss_gb(), 2)}
    RESULTS["runs"].append(r); save(); print(r, flush=True)

# ------------------------------- Part B: heterogeneous temporal graph denoiser -----------------------
N_NTYPES, N_ETYPES = 7, 9   # process, file, registry, endpoint, user, host, channel / create, terminate, image load, file create,
                            # file delete, registry set, network connect, logon, script block

class HeteroTemporalLayer(nn.Module):
    """HGT-style layer: per-node-type Q/K/V/O, per-relation attention and message matrices, relative time encoding."""
    def __init__(self, h, heads):
        super().__init__()
        self.h, self.heads, self.dk = h, heads, h // heads
        self.q = nn.Parameter(torch.randn(N_NTYPES, h, h) / math.sqrt(h))
        self.k = nn.Parameter(torch.randn(N_NTYPES, h, h) / math.sqrt(h))
        self.v = nn.Parameter(torch.randn(N_NTYPES, h, h) / math.sqrt(h))
        self.o = nn.Parameter(torch.randn(N_NTYPES, h, h) / math.sqrt(h))
        self.w_att = nn.Parameter(torch.randn(N_ETYPES, heads, self.dk, self.dk) / math.sqrt(self.dk))
        self.w_msg = nn.Parameter(torch.randn(N_ETYPES, heads, self.dk, self.dk) / math.sqrt(self.dk))
        self.rel_prior = nn.Parameter(torch.ones(N_ETYPES, heads))
        self.time_lin = nn.Linear(h, h)
        self.ffn = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Linear(4 * h, h))
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)

    @staticmethod
    def typed(x, W, groups):
        """Type-specific projection, grouped by node type (one dense matmul per type)."""
        out = torch.empty(x.size(0), W.size(-1))
        for t, idx in groups:
            out[idx] = x[idx] @ W[t]
        return out

    def rel(self, z, W, egroups):
        """Relation-specific per-head transform, grouped by edge type."""
        out = torch.empty_like(z)
        for r, idx in egroups:
            out[idx] = torch.einsum("ehd,hdf->ehf", z[idx], W[r])
        return out

    def forward(self, x, groups, src, dst, etype, egroups, dt_enc):
        H, dk = self.heads, self.dk
        q = self.typed(x, self.q, groups).view(-1, H, dk)
        te = self.time_lin(dt_enc)                                  # relative time encoding per edge
        k = (self.typed(x, self.k, groups)[src] + te).view(-1, H, dk)
        v = (self.typed(x, self.v, groups)[src] + te).view(-1, H, dk)
        k = self.rel(k, self.w_att, egroups)
        v = self.rel(v, self.w_msg, egroups)
        score = (q[dst] * k).sum(-1) * self.rel_prior[etype] / math.sqrt(dk)        # [E, H]
        score = score - score.max()                                                   # stable segment softmax
        w = score.exp()
        denom = torch.zeros(x.size(0), H).index_add_(0, dst, w)[dst].clamp(min=1e-12)
        msg = (w / denom).unsqueeze(-1) * v
        agg = torch.zeros(x.size(0), H, dk).index_add_(0, dst, msg).view(-1, self.h)
        x = self.n1(x + self.typed(F.gelu(agg), self.o, groups))
        return self.n2(x + self.ffn(x))

class GraphDenoiser(nn.Module):
    def __init__(self, h=128, heads=4, layers=3, attr=32):
        super().__init__()
        self.h = h
        self.ntype_emb = nn.Embedding(N_NTYPES + 1, h)            # +1 = [MASK] (absorbing state of the discrete diffusion)
        self.attr_in = nn.Linear(attr, h)
        self.mask_type_emb = nn.Embedding(9, h)                    # mask mechanism / ATT&CK technique conditioning
        self.layers = nn.ModuleList([HeteroTemporalLayer(h, heads) for _ in range(layers)])
        self.node_type_head = nn.Linear(h, N_NTYPES)
        self.attr_head = nn.Linear(h, attr)
        self.pair = nn.Sequential(nn.Linear(3 * h, h), nn.GELU())
        self.edge_exist = nn.Linear(h, 1)
        self.edge_type = nn.Linear(h, N_ETYPES)
        self.edge_time = nn.Linear(h, 1)

    def encode(self, ntype_noisy, attr_noisy, src, dst, etype, t_edge, t_step, mask_type):
        x = self.ntype_emb(ntype_noisy) + self.attr_in(attr_noisy)
        x = x + timestep_embedding(t_step, self.h) + self.mask_type_emb(mask_type)
        dt = t_edge - t_edge.median()                                  # relative to the subgraph window
        dt_enc = timestep_embedding(torch.sign(dt) * torch.log1p(dt.abs()) * 100, self.h)
        nt = ntype_noisy.clamp(max=N_NTYPES - 1)
        groups = [(t, (nt == t).nonzero(as_tuple=True)[0]) for t in range(N_NTYPES)]
        egroups = [(r, (etype == r).nonzero(as_tuple=True)[0]) for r in range(N_ETYPES)]
        for layer in self.layers:
            x = layer(x, groups, src, dst, etype, egroups, dt_enc)
        return x

    def score_pairs(self, x, pu, pv):
        z = self.pair(torch.cat([x[pu], x[pv], x[pu] * x[pv]], -1))
        return self.edge_exist(z).squeeze(-1), self.edge_type(z), self.edge_time(z).squeeze(-1)

def synth_graph(n, avg_deg=3.0, attr=32, offset=0):
    e = int(n * avg_deg)
    src = torch.randint(0, n, (e,)) + offset
    dst = torch.randint(0, n, (e,)) + offset
    return (torch.randint(0, N_NTYPES, (n,)), torch.randn(n, attr), src, dst,
            torch.randint(0, N_ETYPES, (e,)), torch.rand(e) * 3600.0)

def batch_graphs(n, K, attr=32):
    parts = [synth_graph(n, attr=attr, offset=k * n) for k in range(K)]
    return [torch.cat([p[i] for p in parts]) for i in range(6)]

def bench_graph(n, threads, K=10, S=50, mask_rate=0.3, neg_ratio=5, dense_steps=2, measured_steps=None):
    torch.set_num_threads(threads)
    model = GraphDenoiser()
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ntype, attr, src, dst, etype, tedge = synth_graph(n)
    E = src.numel()
    masked = torch.rand(E) < mask_rate                              # edges removed by the anti-forensic mask
    keep = ~masked
    def train_step():
        t = torch.randint(0, T_TRAIN, (1,))
        node_mask = torch.rand(n) < 0.1
        nt_noisy = torch.where(node_mask, torch.full_like(ntype, N_NTYPES), ntype)
        eps = torch.randn_like(attr); ab = alphas_bar[t]
        attr_noisy = ab.sqrt() * attr + (1 - ab).sqrt() * eps
        x = model.encode(nt_noisy, attr_noisy, src[keep], dst[keep], etype[keep], tedge[keep], t.expand(n), torch.zeros(n, dtype=torch.long))
        neg_u = torch.randint(0, n, (int(masked.sum()) * neg_ratio,)); neg_v = torch.randint(0, n, (int(masked.sum()) * neg_ratio,))
        pu = torch.cat([src[masked], neg_u]); pv = torch.cat([dst[masked], neg_v])
        y = torch.cat([torch.ones(int(masked.sum())), torch.zeros(neg_u.numel())])
        ex, ty, tm = model.score_pairs(x, pu, pv)
        npos = int(masked.sum())
        loss = (F.binary_cross_entropy_with_logits(ex, y) + F.cross_entropy(ty[:npos], etype[masked])
                + F.mse_loss(tm[:npos], tedge[masked] / 3600.0) + F.cross_entropy(model.node_type_head(x)[node_mask], ntype[node_mask])
                + F.mse_loss(model.attr_head(x), eps))
        opt.zero_grad(); loss.backward(); opt.step()
    train_step()
    t0 = time.perf_counter()
    for _ in range(3):
        train_step()
    step_s = (time.perf_counter() - t0) / 3
    # sampling: K completions in one block-diagonal batch, S reverse steps, candidate-pair scoring
    nt_b, at_b, s_b, d_b, e_b, te_b = batch_graphs(n, K)
    keep_b = torch.rand(s_b.numel()) > mask_rate
    n_cand = int(E * mask_rate) * (neg_ratio + 1)
    pu = torch.randint(0, n * K, (n_cand * K,)); pv = torch.randint(0, n * K, (n_cand * K,))
    steps = torch.linspace(T_TRAIN - 1, 0, S).long()
    m_steps = measured_steps or S
    t0 = time.perf_counter()
    with torch.no_grad():
        z = torch.randn_like(at_b)
        for tt in steps[:m_steps]:
            x = model.encode(nt_b, z, s_b[keep_b], d_b[keep_b], e_b[keep_b], te_b[keep_b], torch.full((n * K,), int(tt)),
                             torch.zeros(n * K, dtype=torch.long))
            ex, ty, tm = model.score_pairs(x, pu, pv)
            z = 0.98 * z + 0.02 * model.attr_head(x)               # placeholder update; cost is in encode + scoring
    sample_sparse = (time.perf_counter() - t0) * S / m_steps
    # dense |V|^2 edge-existence scoring for one sample, a few steps, extrapolated to S steps and K samples
    t0 = time.perf_counter()
    with torch.no_grad():
        for tt in steps[:dense_steps]:
            x = model.encode(ntype, attr, src[keep], dst[keep], etype[keep], tedge[keep], torch.full((n,), int(tt)), torch.zeros(n, dtype=torch.long))
            for i in range(0, n, 250):                               # chunked all-pairs scoring
                u = torch.arange(i, min(i + 250, n)).repeat_interleave(n); v = torch.arange(n).repeat(min(250, n - i))
                model.score_pairs(x, u, v)
    dense_per_step = (time.perf_counter() - t0) / dense_steps
    r = {"part": "B_graph", "threads": threads, "nodes": n, "edges": E, "node_types": N_NTYPES, "edge_types": N_ETYPES,
         "params_M": round(params / 1e6, 2), "hidden": 128, "heads": 4, "layers": 3,
         "train_sec_per_subgraph_step": round(step_s, 3),
         "sample_sec_per_subgraph_K10_S50_candidate_pairs": round(sample_sparse, 2), "candidate_pairs_per_sample": n_cand,
         "reverse_steps_measured": m_steps, "sampling_extrapolated_linearly_to_S": m_steps < S,
         "dense_pair_sec_per_step_K1": round(dense_per_step, 2),
         "dense_pair_sec_K10_S50_extrapolated": round(dense_per_step * S * K, 1),
         "peak_rss_gb": round(peak_rss_gb(), 2)}
    RESULTS["runs"].append(r); save(); print(r, flush=True)

if __name__ == "__main__":
    part = os.environ.get("BENCH_PART", "AB")
    if os.path.exists(out_json) and part == "B":           # keep Part A results already measured
        RESULTS["runs"] = [r for r in json.load(open(out_json)).get("runs", []) if r["part"] == "A_tabular"]
    if "A" in part:
        for th in thread_list:
            bench_tabular("E2-like memory features", 58168, 55, 256, 2000, th)
            bench_tabular("E1-like window counts", 40000, 256, 512, 2000, th)
            bench_tabular("E3-like PE features", 3095, 2381, 512, 600, th)
    if "B" in part:
        for n, ms in ((500, 50), (1000, 10), (2000, 5)):
            bench_graph(n, thread_list[-1], measured_steps=ms)
    save()
    print("peak RSS GB", RESULTS["peak_rss_gb"])
