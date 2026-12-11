# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""model_attr.py - ForenGraph-GEN for the untimed modalities: E2 memory-artefact graphs (9 plugin-group nodes) and
E3 PE-structure graphs. Missing or tampered node groups are reconstructed by Gaussian diffusion on their (standardised)
attribute vectors with the heterogeneous graph-transformer denoiser (no time encoding: E2 and E3 carry no time),
FiLM-conditioned on the step, the mask type and c; a detection/family head is trained jointly (lambda)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from forengraph_gen.model import HetTemporalLayer, cosine_abar, time_enc

class AttrGEN(nn.Module):
    def __init__(self, type_dims, n_rel, n_out, h=128, heads=8, layers=4, n_cond=16, cond=True, hetero=True):
        super().__init__()
        self.type_dims = type_dims; self.abar = cosine_abar(); self.cond_on = cond
        self.inp = nn.ModuleList([nn.Linear(2 * d + 1, h) for d in type_dims])           # [x_t, observed x, mask flag]
        self.out = nn.ModuleList([nn.Linear(h, d) for d in type_dims])
        self.e_type = nn.Embedding(len(type_dims), h); self.e_cond = nn.Embedding(n_cond, h); self.e_step = nn.Linear(16, h)
        self.layers = nn.ModuleList([HetTemporalLayer(h, heads, 2 * n_rel, use_time=False, hetero=hetero) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, n_out))
    def n_params(self): return sum(p.numel() for p in self.parameters())
    def forward(self, b, xt, t):
        """b: batch dict with ntype (n,), feats list per type, rows per type, masked (n,), src/dst/rel, graph (n,), n_graphs, cond (G,)"""
        n = len(b["ntype"]); h = self.e_type.embedding_dim; x = torch.zeros(n, h)
        for k, d in enumerate(self.type_dims):
            idx = b["idx"][k]
            if len(idx) == 0: continue
            obs = torch.where(b["masked"][idx][:, None], torch.zeros_like(b["x0"][k]), b["x0"][k])
            x[idx] = self.inp[k](torch.cat([xt[k], obs, b["masked"][idx][:, None].float()], 1))
        x = x + self.e_type(b["ntype"])
        c = self.e_step(time_enc(t[b["graph"]] * 10.0, 16)) + (self.e_cond(b["cond"][b["graph"]]) if self.cond_on else 0)
        src, dst, rel = torch.cat([b["src"], b["dst"]]), torch.cat([b["dst"], b["src"]]), torch.cat([b["rel"], b["rel"] + self.layers[0].n_rel // 2])
        dt = torch.zeros(len(src))
        for L in self.layers: x = L(x, src, dst, rel % self.layers[0].n_rel, dt, c)
        G = b["n_graphs"]; pooled = torch.cat([torch.zeros(G, h).index_add_(0, b["graph"], x) / torch.bincount(b["graph"], minlength=G).clamp_min(1)[:, None],
                                                torch.full((G, h), -1e9).scatter_reduce(0, b["graph"][:, None].expand(-1, h), x, "amax")], 1)
        return [self.out[k](x[b["idx"][k]]) for k in range(len(self.type_dims))], self.head(pooled)
    def loss(self, b, lam, gen, y, task="binary"):
        T = len(self.abar) - 1; t = torch.randint(1, T + 1, (b["n_graphs"],), generator=gen); a = self.abar[t]
        xt = []
        for k in range(len(self.type_dims)):
            g = b["graph"][b["idx"][k]]; ak = a[g][:, None]; x0 = b["x0"][k]
            xt.append(ak.sqrt() * x0 + (1 - ak).sqrt() * torch.randn(x0.shape, generator=gen))
        pred, logits = self(b, xt, t.float() / T)
        l = torch.zeros(()); n = 0
        for k in range(len(self.type_dims)):
            m = b["masked"][b["idx"][k]]
            if m.any(): l = l + F.mse_loss(pred[k][m], b["x0"][k][m], reduction="sum"); n += int(m.sum()) * self.type_dims[k]
        l = l / max(n, 1)
        lf = F.binary_cross_entropy_with_logits(logits.squeeze(-1), y.float()) if task == "binary" else F.cross_entropy(logits, y)
        return l + lam * lf, float(l), float(lf)
    @torch.no_grad()
    def sample(self, b, K=10, S=50, gen=None):
        T = len(self.abar) - 1; steps = torch.linspace(T, 0, S + 1).round().long(); outs, heads = [], []
        for _ in range(K):
            xt = [torch.randn(b["x0"][k].shape, generator=gen) for k in range(len(self.type_dims))]
            for i in range(S):
                t, s = int(steps[i]), int(steps[i + 1])
                pred, logits = self(b, xt, torch.full((b["n_graphs"],), t / T))
                a_t, a_s = self.abar[t], self.abar[s]
                for k in range(len(self.type_dims)):
                    eps = (xt[k] - a_t.sqrt() * pred[k]) / (1 - a_t).sqrt().clamp_min(1e-4)
                    xt[k] = a_s.sqrt() * pred[k] + (1 - a_s).sqrt() * eps if s > 0 else pred[k]
            m = [b["masked"][b["idx"][k]] for k in range(len(self.type_dims))]
            outs.append([torch.where(m[k][:, None], xt[k], b["x0"][k]) for k in range(len(self.type_dims))]); heads.append(logits)
        return outs, torch.stack(heads)
