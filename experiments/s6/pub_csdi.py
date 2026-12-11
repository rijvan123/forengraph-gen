# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/pub_csdi.py - reproduced published imputation baseline: CSDI (Tashiro et al., NeurIPS 2021), official code
github.com/ermongroup/CSDI @ 7f24a436 used unchanged (main_model.CSDI_Physio, diff_models.diff_CSDI), on the S5 E2
(memory, D2) protocol. Each record is one CSDI sample with K = 55 features and L = 1 time point (CSDI's own code
skips the time transformer when L = 1). Configuration = the repository's config/base.yaml (4 residual layers,
64 channels, 8 heads, 50 diffusion steps, quadratic schedule, 'random' target strategy); training budget reduced for
the CPU workspace: 20,000 training records (the S5 kNN fit set), batch 64, 40 epochs (12,480 steps), Adam lr 1e-3, weight decay
1e-6, learning-rate drops at 75% and 90% of training (as in the repository's utils.train). Evaluation on the S5
E2 test set (4,000 time-stratified records x 5 E2 mask families, masks fixed by s5.e23_run.e2_masks), 10 samples per
record; median = point imputation. Writes out/e23/pub_csdi_s<seed>.npz; s6/analyze_s6.py scores it with the S5
E2 metrics (nRMSE, CRPS, ROC-AUC and PR-AUC at a 1% base rate of the fixed LightGBM detector).
Usage: python3 -I scripts/run.py s6.pub_csdi train <seed> | eval <seed> <part> <nparts>"""
import os, sys, time
import numpy as np
import torch
CSDI_DIR = os.environ.get("CSDI_DIR", "/work/ext/CSDI"); sys.path.append(CSDI_DIR)
import yaml
from main_model import CSDI_Physio            # official code
from forengraph_gen.schema import SEED
from s5.common import OUT
from s5.e23_run import e2_data, e2_sets, e2_masks

EPOCHS, BS, NS = int(os.environ.get("CSDI_EPOCHS", "40")), 64, 10

def batch(X, cond):
    B = len(X)
    return {"observed_data": torch.tensor(X[:, None, :]), "observed_mask": torch.ones(B, 1, X.shape[1]),
            "gt_mask": torch.tensor(cond[:, None, :].astype(np.float32)), "timepoints": torch.zeros(B, 1)}

def setup(seed):
    cfg = yaml.safe_load(open(f"{CSDI_DIR}/config/base.yaml"))
    torch.manual_seed(seed); np.random.seed(seed)
    return cfg, CSDI_Physio(cfg, torch.device("cpu"), target_dim=55)

def train(seed):
    ck = f"{OUT}/models/pub_csdi_s{seed}.pt"
    if os.path.exists(ck): return
    cfg, m = setup(seed); D = e2_data(); tr = np.where(D["split"] == "train")[0]
    fit = np.random.default_rng(SEED).choice(tr, min(20000, len(tr)), replace=False)       # = the S5 kNN fit set
    opt = torch.optim.Adam(m.parameters(), lr=cfg["train"]["lr"], weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(0.75 * EPOCHS), int(0.9 * EPOCHS)], gamma=0.1)
    Xtr = D["Xs"][fit]; rng = np.random.default_rng(seed); log = []
    for ep in range(EPOCHS):
        t0 = time.time(); m.train(); ls = []
        for b in np.array_split(rng.permutation(len(Xtr)), len(Xtr) // BS):
            loss = m(batch(Xtr[b], np.ones((len(b), 55))), is_train=1)
            opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
        sch.step(); log.append((ep, float(np.mean(ls)), round(time.time() - t0, 1))); print("csdi", seed, log[-1], flush=True)
    os.makedirs(os.path.dirname(ck), exist_ok=True); torch.save({"model": m.state_dict(), "log": log}, ck)

def evaluate(seed, part, nparts):
    out = f"{OUT}/e23/pub_csdi_s{seed}_p{part}of{nparts}.npz"; os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): return
    cfg, m = setup(seed); m.load_state_dict(torch.load(f"{OUT}/models/pub_csdi_s{seed}.pt")["model"]); m.eval()
    torch.manual_seed(seed * 7 + part)
    D = e2_data(); te, cal = e2_sets(D)
    ii = np.repeat(te, 5); ff = np.tile(np.arange(5), len(te))       # every test record x the 5 E2 families (as S5)
    M, Xin, T = e2_masks(D, ii, ff, "eval"); Mf = M[:, D["grp"]]
    sel = np.arange(len(ii))[part::nparts]
    S = np.zeros((NS, len(sel), 55), np.float16); t0 = time.time()
    for j in np.array_split(np.arange(len(sel)), max(1, len(sel) // 500)):
        b = sel[j]
        bt = batch(np.where(Mf[b], 0.0, Xin[b]).astype(np.float32), ~Mf[b])
        with torch.no_grad():
            samples, *_ = m.evaluate(bt, NS)                     # [B, n_samples, K, L]
        S[:, j] = samples[..., 0].permute(1, 0, 2).numpy()
        print("csdi impute", part, j[-1] + 1, len(sel), round(time.time() - t0), flush=True)
    np.savez_compressed(out, sel=sel, idx=ii[sel], fam=ff[sel], samples=S, impute_s=time.time() - t0)

def main():
    torch.set_num_threads(int(os.environ.get("S5_THREADS", "1")))
    if sys.argv[1] == "train": train(int(sys.argv[2]))
    else: evaluate(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))

if __name__ == "__main__":
    main()
