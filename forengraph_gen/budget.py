# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""budget.py - S4 re-timing of the graph denoiser on real subgraphs and the S5 compute plan.
(1) Census of subgraphs over every usable D1 incident by the S2 rule (whole incident <= 2,000 nodes, else 300-s
windows, 2-hop splits above 2,000 nodes). (2) Timing of one training step and of K = 10 x S = 50 sampling on real
subgraphs of about 250, 500, 1,000 and 2,000 nodes (a 50% MCAR mask), against the S0 estimate (about 27 s per
2,000-node subgraph). (3) Projection of the S5 grid under a per-incident subgraph cap.
Usage: python3 -I scripts/run.py forengraph_gen.budget <s4_root> <out_json>"""
import collections, csv, json, sys, time
import numpy as np
import torch
from forengraph_gen.schema import SEED
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
from forengraph_gen.masks import e1_mask
from forengraph_gen.data import make_example
from forengraph_gen.model import ForenGraphGEN, N_NODE_STATES
from forengraph_gen.schema import N_EDGE_STATES
torch.set_num_threads(4)

def main():
    root, out = sys.argv[1:3]; rng = np.random.default_rng(SEED); gen = torch.Generator().manual_seed(SEED)
    rows = [r for r in csv.DictReader(open(f"{root}/out/splits/e1_d1_splits.csv")) if r["split"] != "excluded"]
    census = []; pool = []
    t0 = time.time()
    for r in rows:
        nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz"); Ef = dedup(ev, np.ones(len(ev["t"]), bool))
        subs, kinds = split_subgraphs(nodes, Ef)
        for vs, k in zip(subs, kinds):
            census.append((r["incident_id"], r["split"], k, len(vs)))
            if len(vs) >= 200: pool.append((r["incident_id"], len(vs)))
    c_s = time.time() - t0
    per_inc = collections.Counter(c[0] for c in census); sz = np.array([c[3] for c in census])
    res = {"census_s": round(c_s, 1), "subgraphs": len(census), "by_kind": dict(collections.Counter(c[2] for c in census)),
           "by_split": dict(collections.Counter(c[1] for c in census)), "nodes_median": float(np.median(sz)), "nodes_p90": float(np.percentile(sz, 90)),
           "nodes_max": int(sz.max()), "subgraphs_per_incident_max": max(per_inc.values()),
           "incidents_with_gt_20_subgraphs": sum(v > 20 for v in per_inc.values()),
           "subgraphs_if_cap_20_per_incident": int(sum(min(v, 20) for v in per_inc.values())),
           "subgraphs_if_cap_10_per_incident": int(sum(min(v, 10) for v in per_inc.values()))}
    # timing on real subgraphs near target sizes
    model = ForenGraphGEN(); opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    m_edge = torch.full((N_EDGE_STATES,), 1.0 / N_EDGE_STATES); m_node = torch.full((N_NODE_STATES,), 1.0 / N_NODE_STATES)
    timing = []
    for target in (250, 500, 1000, 2000):
        best = None
        for r in rows:
            nodes, ev = load_e1(f"{root}/out/e1_graphs/{r['incident_id']}.npz"); Ef = dedup(ev, np.ones(len(ev["t"]), bool))
            subs, _ = split_subgraphs(nodes, Ef)
            for vs in subs:
                if best is None or abs(len(vs) - target) < abs(best[2] - target): best = (r["incident_id"], vs, len(vs))
            if best and abs(best[2] - target) < 0.05 * target: break
        nodes, ev = load_e1(f"{root}/out/e1_graphs/{best[0]}.npz")
        m = e1_mask(ev, "MCAR", 0.5, rng)
        ex = make_example(nodes, ev, m, best[1], {}, 0, 0, np.zeros(32, np.float32), rng, train=True)
        t1 = time.time()
        for _ in range(3):
            l, _ = model.loss(ex, m_edge, m_node, 0.3, gen); opt.zero_grad(); l.backward(); opt.step()
        tr = (time.time() - t1) / 3
        ext = make_example(nodes, ev, m, best[1], {}, 0, 0, np.zeros(32, np.float32), rng, train=False)
        t1 = time.time(); model.sample(ext, m_edge, m_node, K=1, S=50, gen=gen); s1 = time.time() - t1
        timing.append({"subgraph_nodes": best[2], "model_nodes": int(len(ex["ntype"])), "observed_edges": int(ex["n_obs_edges"]),
                       "slots": int(len(ex["cand"])), "train_step_s": round(tr, 2), "sample_K1_S50_s": round(s1, 1),
                       "sample_K10_S50_s_projected": round(10 * s1, 1), "sample_K10_S20_s_projected": round(4 * s1, 1)})
        print(timing[-1], flush=True)
    res["timing"] = timing; res["s0_estimate"] = "about 27 s per 2,000-node subgraph for K = 10, S = 50 (candidate pairs)"
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
