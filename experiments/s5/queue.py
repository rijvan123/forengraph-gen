# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/queue.py - runs the S5 E1 jobs on N single-thread worker processes with dependencies; every job is idempotent
(skipped when its output exists), so re-running the queue after an interruption resumes the grid.
Usage: python3 -I scripts/run.py s5.queue [workers] [jobset]"""
import os, subprocess, sys, time
from s5.common import SEEDS, OUT
from s5.e1_run import VARIANTS, ckpt

def jobs(jobset="all"):
    J = []   # (name, argv, deps, output)
    order = ["main", "r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae", "abl_two_stage", "abl_no_time", "abl_no_hetero",
             "abl_no_cond", "abl_no_crosschan", "abl_lambda1"]
    for v in order:
        for s in SEEDS:
            J.append((f"train:{v}:{s}", ["train", v, str(s)], [], ckpt(v, s, VARIANTS[v]["epochs"])))
    for v in order + ["main_ep2"]:
        cfg = VARIANTS[v]; src = cfg.get("from", v)
        for s in SEEDS:
            for w in cfg["evals"]:
                n = 4 if (v == "main" and w == "test") else 1
                for p in range(n):
                    out = f"{OUT}/samples/{v}_s{s}_{w}_p{p}of{n}.pt"
                    J.append((f"eval:{v}:{s}:{w}:{p}", ["eval", v, str(s), w, str(p), str(n)], [f"train:{src}:{s}"], out))
    if jobset == "main": J = [j for j in J if ":main:" in j[0] or j[0].startswith("train:main")]
    if jobset == "rev":
        keep = ("main", "r2_hgt_oneshot", "r2_rgcn", "r2_tgn", "r2_graphmae", "abl_two_stage", "main_ep2")
        J = [j for j in J if j[0].split(":")[1] in keep]
        J = [j for j in J if j[0].startswith("eval")] + [j for j in J if j[0].startswith("train")]   # evals first once their model exists
    return J

def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4; jobset = sys.argv[2] if len(sys.argv) > 2 else "all"
    J = jobs(jobset); out_of = {n: o for n, _, _, o in J}; running = {}; os.makedirs(f"{OUT}/logs", exist_ok=True)
    pending = [j for j in J if not os.path.exists(j[3])]
    print(f"{len(J)} jobs, {len(pending)} pending", flush=True)
    failed = set()
    while pending or running:
        for n, p in list(running.items()):
            if p.poll() is not None:
                print(time.strftime("%H:%M:%S"), "finished", n, "rc", p.returncode, flush=True); del running[n]
                if p.returncode != 0: print("FAILED", n, flush=True); failed.add(n)
        for j in list(pending):
            if any(d in failed for d in j[2]): pending.remove(j); failed.add(j[0]); print("SKIPPED (failed dependency)", j[0], flush=True)
        for j in list(pending):
            if len(running) >= workers: break
            n, argv, deps, out = j
            if all(os.path.exists(out_of[d]) for d in deps if d in out_of):
                log = open(f"{OUT}/logs/{n.replace(':', '_')}.log", "a")
                running[n] = subprocess.Popen([sys.executable, "-I", "scripts/run.py", "s5.e1_run"] + argv, stdout=log, stderr=subprocess.STDOUT,
                                              env=dict(os.environ, S5_THREADS="1", OMP_NUM_THREADS="1"))
                pending.remove(j); print(time.strftime("%H:%M:%S"), "start", n, flush=True)
        time.sleep(5)
    print("all done", flush=True)

if __name__ == "__main__":
    main()
