# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/d5_prep.py - D5 PROVCON external attack-path test (S4 decision 3; analysed in place, never redistributed).
Graphs: forengraph_gen.e1_build on the hosts' Sysmon/Security/PowerShell/System XML exports with a fresh HMAC key
(kept out of every package). Ground truth: each annotated attack step's Windows event-record ids, read in the Sysmon
channel (PROVCON's provenance graphs are Sysmon-based); the step's 'anchor' edges are the Sysmon edges with those
record ids. Two settings per step, on the S2 subgraph holding most anchor edges:
  'step-erased' - every Sysmon event from 60 s before the first to 60 s after the last anchor event is removed
                  (the step's own trace erased; conditioned as T1685, Sysmon disabled or modified);
  'MCAR-0.5'    - random loss at rate 0.5 (conditioned as MCAR).
Writes cache/d5/{iid}_{step}_{setting}.pt in the E1 example format plus 'anchor_slot' (bool per candidate slot) and
'anchor_targets' (anchor edges that are targets). Usage: python3 -I scripts/run.py s5.d5_prep <d5_graphs> <d5_repo>"""
import ast, csv, json, os, sys
import numpy as np
import torch
from forengraph_gen.graphs import load_e1, dedup, split_subgraphs
from forengraph_gen.masks import E1_FAMILIES, EventMask
from forengraph_gen.schema import CH
from s5.common import *

def main():
    gdir, repo = sys.argv[1:3]; csv.field_size_limit(10 ** 9)
    P = json.load(open(f"{CACHE}/plan.json")); vocab = P["vocab"]; nlab = len(P["tactics"]) + len(P["techniques"])
    hosts = {}
    for r in csv.DictReader(open(os.path.join(os.path.dirname(gdir.rstrip("/")), "d5x", "d5_file_list.csv"))): hosts[r["descriptor"]] = r["incident_id"]
    d = f"{CACHE}/d5"; os.makedirs(d, exist_ok=True); steps = []
    for apt in sorted(os.listdir(repo)):
        a = os.path.join(repo, apt, "annotation-attack.csv")
        if not os.path.isfile(a): continue
        for r in csv.DictReader(open(a), delimiter=";"):
            ids = [int(x) for x in ast.literal_eval(r["eventId"])] if r["eventId"].strip() else []
            iid = hosts.get(f"{apt}/{r['instanceName']}")
            if not ids or not iid: continue
            nodes, ev = load_e1(f"{gdir}/{iid}.npz"); Ef = dedup(ev, np.ones(len(ev["t"]), bool))
            anc = np.isin(ev["rid"], ids) & (ev["chan"] == CH["Sysmon"])
            if not anc.any(): continue
            subs, _ = split_subgraphs(nodes, Ef)
            hit = [int(np.isin(ev["src"][anc], s).sum() + np.isin(ev["dst"][anc], s).sum()) for s in subs]
            si = int(np.argmax(hit)); vs = np.array(subs[si], np.int64)
            ta, tb = float(ev["t"][anc].min()), float(ev["t"][anc].max())
            akeys = set(zip(ev["etype"][anc].tolist(), ev["src"][anc].tolist(), ev["dst"][anc].tolist()))
            for sname, fam in (("step-erased", "T1685"), ("MCAR-0.5", "MCAR")):
                if sname == "step-erased": rem = (ev["chan"] == CH["Sysmon"]) & (ev["t"] >= ta - 60) & (ev["t"] <= tb + 60)
                else: rem = rng_for(iid, r["eventid"], "mcar").random(len(ev["t"])) < 0.5
                m = EventMask(sname, float(rem.mean()), rem, np.zeros(len(rem), bool), ev["t"].copy(), {})
                ex = make_example_s5(nodes, ev, m, vs, vocab, E1_FAMILIES.index(fam), False, np.zeros(nlab, np.float32),
                                     rng_for(iid, r["eventid"], "c", sname), False, Ef)
                if not (ex["n_targets"] and len(ex["cand"])): continue
                cand = ex["cand"].numpy(); y = ex["y_slot"].numpy()
                obs = ex["obs_nodes"]; ph = ex["ph_nodes"]; nO = len(obs)
                gid = lambda u: int(obs[u]) if u < nO else (int(ph[u - nO]) if u - nO < len(ph) and ph[u - nO] >= 0 else -1)
                aslot = np.array([(int(s), gid(a), gid(b)) in akeys for (a, b), s in zip(cand, y)], bool)
                tl = ex["tgt_local"].numpy() if torch.is_tensor(ex["tgt_local"]) else np.asarray(ex["tgt_local"])
                n_anchor_tgt = sum(1 for a, b, e, _ in tl.tolist() if (int(e), gid(a) if a >= 0 else -1, gid(b) if b >= 0 else -1) in akeys)
                ex.update({"incident": iid, "sub": si, "setting": -2 if sname == "step-erased" else -3, "family": sname, "rate": float(rem.mean()),
                           "n_sub_nodes": int(len(vs)), "abl": False, "apt": apt, "step": int(r["eventid"]), "step_desc": r["desc"],
                           "anchor_slot": aslot, "anchor_targets": int(n_anchor_tgt), "anchor_edges": len(akeys)})
                f = f"{d}/{iid}_{int(r['eventid']):02d}_{sname}.pt"; torch.save(ex, f)
                steps.append({"file": os.path.basename(f), "apt": apt, "incident": iid, "step": int(r["eventid"]), "setting": sname,
                              "anchor_edges": len(akeys), "anchor_targets": int(n_anchor_tgt), "anchor_in_cand": int(aslot.sum()),
                              "n_targets": int(ex["n_targets"]), "n_slots": int(len(cand)), "sub_nodes": int(len(vs))})
                print(steps[-1], flush=True)
    json.dump(steps, open(f"{OUT}/results/d5_steps.json", "w"), indent=1)

if __name__ == "__main__":
    main()
