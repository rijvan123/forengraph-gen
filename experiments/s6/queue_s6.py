# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/queue_s6.py - runs the remaining S6 jobs, keeping at most N heavy processes on the machine; a job starts only
when its dependency file exists. Usage: python3 -I s6/queue_s6.py <N>"""
import os, subprocess, sys, time
N = int(sys.argv[1]); R = os.environ.get("S5_ROOT", "/work/s5"); O = f"{R}/out"; M = os.environ.get("MAGIC_PY", "/work/venv_magic/bin/python")
ENV = dict(os.environ, OMP_NUM_THREADS="1", PYTHONWARNINGS="ignore", DGLBACKEND="pytorch", S5_ROOT=R)
SEEDS = [20261208, 20261209, 20261210, 20261211, 20261212]
jobs = []   # (name, dependency path or None, done path, command)
for p in range(4):
    jobs.append((f"csdi_eval{p}", f"{O}/models/pub_csdi_s20261208.pt", f"{O}/e23/pub_csdi_s20261208_p{p}of4.npz",
                 ["python3", "-I", "scripts/run.py", "s6.pub_csdi", "eval", "20261208", str(p), "4"]))
jobs.append(("tgn_s5", None, f"{O}/samples/pub_tgn_s20261212_test_p0of1.pt", ["bash", "s6/run_tgn.sh", "20261212"]))
for s in SEEDS:
    jobs.append((f"magic_{s}", None, f"{O}/s6_scores/pub_magic_s{s}_test.npz",
                 ["bash", "-c", f"{M} -I s6/pub_magic.py train {s} && {M} -I s6/pub_magic.py eval {s} cal && {M} -I s6/pub_magic.py eval {s} test"]))
for s in SEEDS[:3]:
    jobs.append((f"magic_gap_{s}", None, f"{O}/s6_scores/pub_magic_gap_s{s}.json", [M, "-I", "s6/pub_magic_gap.py", str(s)]))
def heavy():
    out = subprocess.run(["pgrep", "-fc", "s6.pub_|s6/pub_"], capture_output=True, text=True).stdout.strip()
    return int(out or 0)
running = {}
while jobs or running:
    for n, pr in list(running.items()):
        if pr.poll() is not None: print(time.strftime("%H:%M"), n, "rc", pr.returncode, flush=True); running.pop(n)
    for j in list(jobs):
        name, dep, done, cmd = j
        if os.path.exists(done): jobs.remove(j); continue
        if dep and not os.path.exists(dep): continue
        if heavy() >= N: break
        log = open(f"{O}/logs/s6_{name}.log", "a")
        running[name] = subprocess.Popen(cmd, cwd=R, env=ENV, stdout=log, stderr=subprocess.STDOUT); jobs.remove(j)
        print(time.strftime("%H:%M"), "start", name, flush=True); time.sleep(5)
    time.sleep(30)
print("queue done", flush=True)
