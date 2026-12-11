# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/e1_run.py - E1 training and sampling jobs (one model variant x one seed per job), resumable.
Variants (lean five-seed design): 'main' ForenGraph-GEN (lambda = 0.3, 5 epochs, K = 10, S = 20); six retrained
ablations at 2 epochs evaluated with K = 5 on the 2 ablation settings of each test incident, against 'main_ep2' (the
main model's own epoch-2 checkpoint under the same protocol); R2 learned baselines (HGT one-shot, R-GCN, TGN-style,
GraphMAE-style; 5 epochs). Every job writes its outputs under out/ and is skipped when they exist."""
import os, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from forengraph_gen.schema import N_EDGE_STATES
from forengraph_gen.model import ForenGraphGEN, N_NODE_STATES, sample_batched
from forengraph_gen import baselines as B
from s5.common import CACHE, OUT, SEEDS, ABSENT, atomic_save

VARIANTS = {
    "main":             {"kw": {}, "lam": 0.3, "epochs": 5, "K": 10, "S": 20, "evals": ["cal", "test", "val", "d3", "replay", "ssweep"]},
    "abl_no_time":      {"kw": {"use_time": False}, "lam": 0.3, "epochs": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "abl_no_hetero":    {"kw": {"hetero": False}, "collapse": True, "lam": 0.3, "epochs": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "abl_no_cond":      {"kw": {"cond": False}, "lam": 0.3, "epochs": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "abl_no_crosschan": {"kw": {}, "cc": True, "lam": 0.3, "epochs": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "abl_two_stage":    {"kw": {}, "lam": 0.0, "epochs": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "abl_lambda1":      {"kw": {}, "lam": 1.0, "epochs": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "main_ep2":         {"from": "main", "epoch": 2, "K": 5, "S": 20, "evals": ["cal", "test_abl"]},
    "r2_hgt_oneshot":   {"kw": {"diffusion": False}, "lam": 0.3, "epochs": 5, "oneshot": True, "evals": ["cal", "test"]},
    "r2_rgcn":          {"link": "rgcn", "epochs": 5, "oneshot": True, "evals": ["cal", "test"]},
    "r2_tgn":           {"link": "tgn", "epochs": 5, "oneshot": True, "evals": ["cal", "test"]},
    "r2_graphmae":      {"link": "graphmae", "epochs": 5, "oneshot": True, "evals": ["cal", "test"]},
}
if os.environ.get("S5_EPOCHS"):   # revision experiment: longer training for the main model, two-stage and R2 baselines
    _E = int(os.environ["S5_EPOCHS"])
    for _v in ("main", "abl_two_stage", "r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae"): VARIANTS[_v]["epochs"] = _E
    VARIANTS["main"]["evals"] = ["cal", "test", "d3", "replay"]
    VARIANTS["main_ep2"]["epoch"] = _E

class CollapsedGEN(ForenGraphGEN):
    """'single node and edge type' ablation: observed nodes enter with one shared type (placeholders keep their
    noisy type state, which is the reconstruction target); edge relations are collapsed by hetero=False."""
    def forward(self, g, slot_state, node_state, slot_time, step, cond_id):
        node_state = torch.where(g["is_ph"].bool(), node_state, torch.zeros_like(node_state))
        return super().forward(g, slot_state, node_state, slot_time, step, cond_id)

def build_model(v):
    cfg = VARIANTS[v]
    if "link" in cfg: return {"rgcn": B.RGCNLink, "tgn": B.TGNLink, "graphmae": B.GraphMAELink}[cfg["link"]]()
    return (CollapsedGEN if cfg.get("collapse") else ForenGraphGEN)(**cfg["kw"])

def train_files(cc=False):
    fs = sorted(glob.glob(f"{CACHE}/{'train_cc' if cc else 'train'}/*.pt"))
    if os.environ.get("S5_SMOKE"): fs = fs[:int(os.environ["S5_SMOKE"])]
    return fs

def load_train(cc=False):
    return [torch.load(f, weights_only=False) for f in train_files(cc)]

def marginals():
    p = f"{CACHE}/marginals.pt" if not os.environ.get("S5_SMOKE") else f"{OUT}/marginals_smoke.pt"
    if os.path.exists(p): return torch.load(p)
    ys, yn = [], []
    for fp_ in train_files():
        for e in torch.load(fp_, weights_only=False):
            if e is not None: ys.append(e["y_slot"]); yn.append(e["y_node"])
    me = torch.bincount(torch.cat(ys), minlength=N_EDGE_STATES).float() + 1; me /= me.sum()
    mn = torch.bincount(torch.cat(yn), minlength=N_NODE_STATES).float() + 1; mn /= mn.sum()
    atomic_save((me, mn), p); return me, mn

def ckpt(v, seed, ep): return f"{OUT}/models/{v}_s{seed}_ep{ep}.pt"

def train(v, seed):
    cfg = VARIANTS[v]; os.makedirs(f"{OUT}/models", exist_ok=True)
    E = cfg["epochs"]
    if os.path.exists(ckpt(v, seed, E)): return
    torch.manual_seed(seed); rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    model = build_model(v); opt = torch.optim.AdamW(model.parameters(), lr=3e-4 if "link" not in cfg else 1e-3)
    start = 0
    for ep in range(E, 0, -1):                       # resume from the last finished epoch
        if os.path.exists(ckpt(v, seed, ep)):
            st = torch.load(ckpt(v, seed, ep), weights_only=False); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
            rng.bit_generator.state = st["rng"]; gen.set_state(st["gen"]); start = ep; break
    lazy = bool(os.environ.get("S5_LAZY"))           # revision run: load only this epoch's two draws per file (memory)
    pool = None if lazy else load_train(cfg.get("cc", False)); me, mn = marginals()
    w = torch.ones(N_EDGE_STATES); w[ABSENT] = 0.3
    log = []
    for ep in range(start, E):
        t0 = time.time()
        if lazy:
            exs = []
            for fp_ in train_files(cfg.get("cc", False)):
                x = torch.load(fp_, weights_only=False); exs += [x[d % len(x)] for d in (2 * ep, 2 * ep + 1) if x[d % len(x)] is not None]; del x
        else:
            exs = [x[d % len(x)] for x in pool for d in (2 * ep, 2 * ep + 1) if x[d % len(x)] is not None]
        order = rng.permutation(len(exs)); parts = []
        model.train()
        for i in order:
            ex = exs[i]; ex["w_slot"] = w
            if "link" in cfg:
                out = model(ex, train=True) if isinstance(model, B.GraphMAELink) else model(ex)
                loss = F.cross_entropy(out[0], ex["y_slot"], weight=w); has = ex["y_slot"] != ABSENT
                if has.any(): loss = loss + F.mse_loss(out[1][has], ex["y_time"][has])
                if isinstance(model, B.GraphMAELink): loss = loss + out[2]
                pt = {"loss": float(loss)}
            else:
                loss, pt = model.loss(ex, me, mn, cfg["lam"], gen)
            opt.zero_grad(); loss.backward()
            if not all(torch.isfinite(p_.grad).all() for p_ in model.parameters() if p_.grad is not None):
                pt = dict(pt); pt["skipped"] = 1.0; parts.append(pt); continue          # non-finite gradient: step skipped and counted
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); pt = dict(pt); pt["skipped"] = 0.0; parts.append(pt)
        rec = {"epoch": ep + 1, "examples": len(exs), "s": round(time.time() - t0, 1),
               "loss_mean": {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}}
        log.append(rec); print(v, seed, rec, flush=True)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state, "gen": gen.get_state(), "log": rec}, ckpt(v, seed, ep + 1))
        with open(f"{OUT}/models/train_log.jsonl", "a") as fh: fh.write(json.dumps({"variant": v, "seed": seed, **rec}) + "\n")

def eval_files(which):
    if which in ("test", "test_abl", "ssweep"):
        fs = sorted(glob.glob(f"{CACHE}/test/*.pt"))
        if which == "test_abl": fs = [f for f in fs if torch.load(f, weights_only=False)["abl"]]
        if which == "ssweep": fs = fs[::5]
        return fs
    return sorted(glob.glob(f"{CACHE}/{which}/*.pt"))

def load_model(v, seed):
    cfg = VARIANTS[v]
    if "from" in cfg:
        m = build_model(cfg["from"]); m.load_state_dict(torch.load(ckpt(cfg["from"], seed, cfg["epoch"]), weights_only=False)["model"]); return m
    m = build_model(v); m.load_state_dict(torch.load(ckpt(v, seed, cfg["epochs"]), weights_only=False)["model"]); return m

def evaluate(v, seed, which, part=0, nparts=1):
    cfg = VARIANTS[v]; os.makedirs(f"{OUT}/samples", exist_ok=True)
    outp = f"{OUT}/samples/{v}_s{seed}_{which}_p{part}of{nparts}.pt"
    if os.path.exists(outp): return
    fs = eval_files(which)[part::nparts]
    if os.environ.get("S5_SMOKE"): fs = fs[:int(os.environ["S5_SMOKE"])]
    if v == "abl_no_crosschan" and which == "test_abl": fs = [f.replace("/test/", "/test_cc/") for f in fs if os.path.exists(f.replace("/test/", "/test_cc/"))]
    model = load_model(v, seed).eval(); me, mn = marginals(); gen = torch.Generator().manual_seed(seed * 7 + part)
    partial = outp + ".partial"; res = torch.load(partial, weights_only=False) if os.path.exists(partial) else []
    done = {r["file"] for r in res}; last = time.time()
    Ss = [5, 10, 50] if which == "ssweep" else [cfg.get("S", 1)]
    for f in fs:
        if f in done: continue
        ex = torch.load(f, weights_only=False)
        for S in Ss:
            t0 = time.time()
            if cfg.get("oneshot"):
                with torch.no_grad():
                    if "link" in cfg: sl, th = model(ex); nl = None; det = tech = None
                    else:
                        node_state = ex["ntype"].clone()
                        xs = torch.full((len(ex["cand"]),), ABSENT); tt = torch.full((len(ex["cand"]),), 0.5)
                        sl, th, nl, det, tech = model(ex, xs, node_state, tt, torch.tensor(1.0), ex["cond"])
                r = {"probs": F.softmax(sl, -1).half(), "time": th.half(), "node_probs": None if nl is None else F.softmax(nl, -1).half(),
                     "det": None if det is None else torch.sigmoid(det).reshape(1), "tech": None if tech is None else torch.sigmoid(tech).reshape(1, -1).half()}
            else:
                K = cfg["K"]
                big = len(ex["ntype"]) > 500
                if big: s, tt, ns, det, tech = model.sample(ex, me, mn, K=K, S=S, gen=gen)
                else: s, tt, ns, det, tech = sample_batched(model, ex, me, mn, K=K, S=S, gen=gen)
                r = {"states": s.to(torch.uint8), "times": tt.half(), "nodes": ns.to(torch.uint8), "det": det.reshape(-1), "tech": tech.reshape(K, -1).half()}
            r.update({"file": f, "S": S, "sec": round(time.time() - t0, 3), "n_nodes": int(len(ex["ntype"])), "n_slots": int(len(ex["cand"]))})
            res.append(r)
        if time.time() - last > 120: atomic_save(res, partial); last = time.time()
    atomic_save(res, outp)
    if os.path.exists(partial): os.remove(partial)

def main():
    torch.set_num_threads(int(os.environ.get("S5_THREADS", "1")))
    kind, v, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if kind == "train": train(v, seed)
    else:
        which = sys.argv[4]; part, nparts = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
        evaluate(v, seed, which, part, nparts)

if __name__ == "__main__":
    main()
