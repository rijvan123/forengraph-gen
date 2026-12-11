# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/prep_e1.py - builds the E1 example pools once (identical for every seed and method):
* subgraphs by the S2 rule, capped per incident (train 4, cal 2, test 2, val 1, D3 1, replays 4), drawn with a fixed seed;
* training pool: 10 mask draws per training subgraph (family and rate uniform over the 14 E1 families x 5 rates),
  so epoch e uses draws 2e and 2e+1;
* evaluation pools: every test incident gets 4 of the 26 settings (balanced; the first 2 are the ablation settings),
  calibration incidents 2, validation incidents 2, D3 graphs 2; the 6 replay incidents get the replay operator;
* a second, channel-restricted copy for the 'no cross-channel context' ablation (training draws 0-3, ablation settings).
Resumable: an existing shard is skipped. Usage: python3 -I scripts/run.py s5.prep_e1 [workers]"""
import collections, csv, json, os, sys, time
import multiprocessing as mp
import numpy as np
import torch
from forengraph_gen.schema import SEED
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
from forengraph_gen.masks import E1_FAMILIES, RATES, EventMask
from forengraph_gen.replay import replay_mask
from forengraph_gen.model import N_TOK
from s5.common import *

def balanced_assign(ids, k_rounds, rng, pool):
    """each id gets one distinct setting per round; settings used least so far are preferred (random tie-break)."""
    use = collections.Counter(); out = {i: [] for i in ids}
    for _ in range(k_rounds):
        for i in rng.permutation(ids):
            opts = [s for s in range(len(pool)) if s not in out[i]]
            m = min(use[s] for s in opts); pick = rng.choice([s for s in opts if use[s] == m])
            out[i].append(int(pick)); use[pick] += 1
    return out

def plan():
    os.makedirs(CACHE, exist_ok=True)
    p = f"{CACHE}/plan.json"
    if os.path.exists(p): return json.load(open(p))
    rng = np.random.default_rng(SEED)
    rows = splits(); act = tactics_map(); tacs, techs = label_space(rows)
    tok_c = collections.Counter()
    for r in rows:
        if r["split"] == "train":
            nodes, _ = load_e1(graph_path(r)); tok_c.update(x for x in nodes["token"].tolist() if x)
    vocab = {t: i + 1 for i, (t, _) in enumerate(tok_c.most_common(N_TOK - 1))}
    d3 = [dict(r, split="d3", evidence_destroying="False") for r in csv.DictReader(open(f"{S4OUT}/d3_incidents.csv"))]
    incs = {}
    for r in rows + d3:
        nodes, ev = load_e1(graph_path(r)); Ef = dedup(ev, np.ones(len(ev["t"]), bool))
        subs, kinds = split_subgraphs(nodes, Ef)
        ok = [i for i, v in enumerate(subs) if len(v) >= 3]
        if not ok: continue
        cap = CAP[r["split"]]
        sel = sorted(rng.choice(ok, min(cap, len(ok)), replace=False).tolist()) if r["split"] != "replay" else ok
        incs[r["incident_id"]] = {"split": r["split"], "subs": [[int(x) for x in subs[i]] for i in sel], "kinds": [kinds[i] for i in sel],
                                  "y_det": r["evidence_destroying"] == "True", "y": y_findings(r, tacs, techs, act).tolist(),
                                  "ids": r["attack_v20_1_ids"], "first": r.get("first_event_utc", ""), "n_sub_all": len(subs)}
    assign = {}
    for sp, k in (("test", 4), ("cal", 2), ("val", 2), ("d3", 2)):
        ids = sorted(i for i, v in incs.items() if v["split"] == sp)
        a = balanced_assign(ids, 2, rng, SETTINGS)
        if k == 4:
            b = balanced_assign(ids, 2, rng, SETTINGS)
            for i in ids:   # make the second pair distinct from the first
                extra = [s for s in b[i] if s not in a[i]]
                while len(extra) < 2: extra.append(int(rng.choice([s for s in range(len(SETTINGS)) if s not in a[i] + extra])))
                a[i] = a[i] + extra[:2]
        assign.update(a)
    out = {"tactics": tacs, "techniques": techs, "vocab": vocab, "incidents": incs, "assign": assign, "settings": SETTINGS}
    json.dump(out, open(p, "w")); return out

def build_incident(args):
    iid, info, vocab = args
    sp = info["split"]; d = f"{CACHE}/{sp}"; os.makedirs(d, exist_ok=True)
    done = f"{d}/{iid}.done"
    if os.path.exists(done): return iid, 0
    r = {"incident_id": iid}
    nodes, ev = load_e1(graph_path(r)); Ef = dedup(ev, np.ones(len(ev["t"]), bool)); y = np.array(info["y"], np.float32)
    n = 0
    for si, vs in enumerate(info["subs"]):
        vs = np.array(vs, np.int64)
        if sp == "train":
            exs, excc = [], []
            for dr in range(N_DRAWS_TRAIN):
                rg = rng_for(iid, si, "train", dr); fam = E1_FAMILIES[rg.integers(len(E1_FAMILIES))]; rate = float(RATES[rg.integers(len(RATES))])
                m = make_mask(ev, fam, rate, rg)
                ex = make_example_s5(nodes, ev, m, vs, vocab, E1_FAMILIES.index(fam), info["y_det"], y, rng_for(iid, si, "c", dr), True, Ef, keep_eval=False)
                if ex["n_targets"] and len(ex["cand"]): exs.append(ex)
                else: exs.append(None)
                if dr < 4:
                    ev2, m2 = restrict_channels(ev, m)
                    e2 = make_example_s5(nodes, ev2, m2, vs, vocab, E1_FAMILIES.index(fam), info["y_det"], y, rng_for(iid, si, "c", dr), True, None, keep_eval=False)
                    excc.append(e2 if e2["n_targets"] and len(e2["cand"]) else None)
            torch.save(exs, f"{d}/{iid}_{si}.pt"); os.makedirs(f"{CACHE}/train_cc", exist_ok=True); torch.save(excc, f"{CACHE}/train_cc/{iid}_{si}.pt")
            n += sum(e is not None for e in exs)
        elif sp == "replay":
            import json as _j
            mk = _j.load(open(f"{S4OUT}/replay_markers.json"))[iid]
            rem = replay_mask(ev, mk["markers"])
            m = EventMask("replay", float(rem.mean()), rem, np.zeros(len(rem), bool), ev["t"].copy(), {})
            fam = "T1685.005" if "clear" in mk["families"] else "T1685.001"
            ex = make_example_s5(nodes, ev, m, vs, vocab, E1_FAMILIES.index(fam), info["y_det"], y, rng_for(iid, si, "c", "replay"), False, Ef)
            if ex["n_targets"] and len(ex["cand"]):
                ex.update({"incident": iid, "sub": si, "setting": -1, "family": "replay", "rate": float(rem.mean()), "n_sub_nodes": int(len(vs))})
                torch.save(ex, f"{d}/{iid}_{si}_replay.pt"); n += 1
        else:
            for k, s in enumerate(PLAN["assign"][iid]):
                fam, rate = SETTINGS[s]; rg = rng_for(iid, "eval", s)
                m = make_mask(ev, fam, rate, rg)
                ex = make_example_s5(nodes, ev, m, vs, vocab, E1_FAMILIES.index(fam), info["y_det"], y, rng_for(iid, si, "c", s), False, Ef)
                if ex["n_targets"] and len(ex["cand"]):
                    ex.update({"incident": iid, "sub": si, "setting": s, "family": fam, "rate": rate, "n_sub_nodes": int(len(vs)), "abl": k < 2})
                    torch.save(ex, f"{d}/{iid}_{si}_{s}.pt"); n += 1
                    if sp == "test" and k < 2:
                        ev2, m2 = restrict_channels(ev, m)
                        e2 = make_example_s5(nodes, ev2, m2, vs, vocab, E1_FAMILIES.index(fam), info["y_det"], y, rng_for(iid, si, "c", s), False, None)
                        if e2["n_targets"] and len(e2["cand"]):
                            e2.update({"incident": iid, "sub": si, "setting": s, "family": fam, "rate": rate, "n_sub_nodes": int(len(vs)), "abl": True})
                            os.makedirs(f"{CACHE}/test_cc", exist_ok=True); torch.save(e2, f"{CACHE}/test_cc/{iid}_{si}_{s}.pt")
    open(done, "w").write(str(n)); return iid, n

PLAN = None
def init(p):
    global PLAN; PLAN = p; torch.set_num_threads(1)

def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time(); p = plan(); print("plan", round(time.time() - t0, 1), "s", collections.Counter(v["split"] for v in p["incidents"].values()), flush=True)
    jobs = sorted(p["incidents"].items(), key=lambda kv: -sum(len(s) for s in kv[1]["subs"]))
    with mp.Pool(workers, initializer=init, initargs=(p,)) as pool:
        for k, (iid, n) in enumerate(pool.imap_unordered(build_incident, [(i, v, p["vocab"]) for i, v in jobs])):
            if k % 50 == 0: print(k, iid, n, round(time.time() - t0, 1), flush=True)
    print("done", round(time.time() - t0, 1), flush=True)

if __name__ == "__main__":
    main()
