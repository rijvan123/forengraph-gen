# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5r/cand_study.py - where do the reachable missing edges of the E1 test examples sit, and how many does each
candidate rule hold at a given slot budget? Reads the S5 test cache only."""
import os
import glob, json, sys, collections
import numpy as np, torch
def _old():
  fs = sorted(glob.glob(os.environ.get("S5_ROOT", "/work/s5") + "/cache/test/*_*.pt"))
  cat = collections.Counter(); hit = collections.Counter(); n_slots = []; nV = []
  from forengraph_gen.graphs import ALLOWED_PAIRS
  for f in fs:
      ex = torch.load(f, weights_only=False)
      tl = ex["tgt_local"]; ok = (tl[:, 0] >= 0) & (tl[:, 1] >= 0); tl = tl[ok]
      if not len(tl): continue
      isph = ex["is_ph"].numpy().astype(bool); cand = set(map(tuple, ex["cand"].numpy().tolist()))
      n = len(isph); nV.append(n); n_slots.append(len(cand))
      tg = set(map(tuple, tl[:, :2].tolist()))
      # observed adjacency (undirected) for hop distance
      adj = collections.defaultdict(set)
      for a, b in zip(ex["osrc"].tolist(), ex["odst"].tolist()): adj[a].add(b); adj[b].add(a)
      for a, b in tg:
          k = ("ph" if isph[a] else "ob") + "-" + ("ph" if isph[b] else "ob")
          if k == "ob-ob":
              h = "1" if b in adj[a] else ("2" if adj[a] & adj[b] else "3+")
              k += "/hop" + h
          cat[k] += 1; hit[k] += (a, b) in cand
  tot = sum(cat.values())
  print("examples", len(nV), "median |V|", np.median(nV), "median |C|", np.median(n_slots))
  for k, v in sorted(cat.items()): print(f"{k:14s} share {v / tot:.3f}  in S2 cand {hit[k] / v:.3f}")
  print("overall recall", sum(hit.values()) / tot)

def allpairs_stats(split="test", cap_factor=None):
    from forengraph_gen.graphs import ALLOWED_PAIRS
    fs = sorted(glob.glob(f"{os.environ.get('S5_ROOT', '/work/s5')}/cache/{split}/*_*.pt")); hitc = tot = 0; slots = []; ratio = []
    for f in fs:
        ex = torch.load(f, weights_only=False); tl = ex["tgt_local"]; tl = tl[(tl[:, 0] >= 0) & (tl[:, 1] >= 0)]
        nt = ex["ntype"].numpy(); isph = ex["is_ph"].numpy().astype(bool); n = len(nt)
        lt = np.where(isph, -1, nt)
        A = np.array([[a != b and (lt[a] == -1 or lt[b] == -1 or (lt[a], lt[b]) in ALLOWED_PAIRS) for b in range(n)] for a in range(n)]) if n <= 400 else None
        if A is None: continue
        obs = set(zip(ex["osrc"].tolist(), ex["odst"].tolist()))
        c = {(a, b) for a, b in zip(*np.nonzero(A)) if (a, b) not in obs}
        slots.append(len(c)); ratio.append(len(c) / n)
        tg = set(map(tuple, tl[:, :2].tolist())); tot += len(tg); hitc += len(tg & c)
    print(split, "all type-compatible pairs: recall", hitc / max(tot, 1), "slots median", np.median(slots), "slots/|V| median", np.median(ratio), "p90", np.percentile(ratio, 90), "max", max(ratio))

def main():
    allpairs_stats("test")

def factor_recall(split="test", factors=(6, 12, 24, 40)):
    import forengraph_gen.schema as SC
    from forengraph_gen.data import candidate_pairs_any
    fs = sorted(glob.glob(f"{os.environ.get('S5_ROOT', '/work/s5')}/cache/{split}/*_*.pt")); res = {}
    exs = [torch.load(f, weights_only=False) for f in fs]
    for F in factors:
        SC.CAND_FACTOR = F; hitc = tot = 0; ratio = []
        for ex in exs:
            tl = ex["tgt_local"]; tl = tl[(tl[:, 0] >= 0) & (tl[:, 1] >= 0)]
            nt = ex["ntype"].numpy(); isph = ex["is_ph"].numpy().astype(bool); n = len(nt)
            lt = np.where(isph, -1, nt)
            Eo = {"src": ex["osrc"].numpy(), "dst": ex["odst"].numpy()}; Et = {"src": np.zeros(0, int), "dst": np.zeros(0, int)}
            c = candidate_pairs_any(lt, np.arange(n), Eo, Et, ex["ntime"].numpy(), np.random.default_rng(0), include_targets=False)
            cs = set(map(tuple, c.tolist())); tg = set(map(tuple, tl[:, :2].tolist()))
            tot += len(tg); hitc += len(tg & cs); ratio.append(len(c) / n)
        res[F] = (hitc / tot, float(np.median(ratio)), float(np.mean(ratio)))
        print(split, "factor", F, "recall %.3f slots/|V| median %.1f mean %.1f" % res[F], flush=True)

def main():
    factor_recall(sys.argv[2] if len(sys.argv) > 2 else "test")
