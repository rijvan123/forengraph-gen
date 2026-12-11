# Reproducing the results

*ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction* - Rijvan Beg <rijvan.beg@gmail.com>, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. Code: https://github.com/rijvan123/forengraph-gen · Archive: https://doi.org/10.5281/zenodo.25079281 · MIT licence.

All runs are CPU only. Seeds: 20261208-20261212 (five seeds); the base seed 20261208 is used everywhere else.
Every module is started through the isolated launcher `python3 -I scripts/run.py <module> [args]`, which puts only the
repository root and `experiments/` on `sys.path`. The experiment code keeps its working files under a workspace root
set by `S5_ROOT` (default `/work/s5`, as in the original runs).

## 1. Data and graphs (stage S4, about 2 h including downloads)

```bash
bash scripts/probe_hosts.sh > logs/host_probe.csv
# clone D1, D3 and D4 anonymously (GIT_LFS_SKIP_SMUDGE=1, sparse); D2 and ATT&CK from raw.githubusercontent.com
python3 -I scripts/d1_coverage.py dl/d1_repo data/attack/attack_v20_1_crosswalk.csv data/attack/attack_v20_1_active.csv logs/d1_coverage 6bb3c1b8aaf0023cc8bda4d6db8e6e7aab3ea85f
bash scripts/fetch_d1_all.sh logs/d1_coverage/d1_files.csv dl/d1 logs/d1_provenance.csv 6bb3c1b8aaf0023cc8bda4d6db8e6e7aab3ea85f 8
python3 -I scripts/d1_index.py logs/d1_coverage/d1_descriptors.csv logs/d1_coverage/d1_files.csv logs/d1_provenance.csv out/d1_file_list.csv out/d1_incidents.csv
python3 -I scripts/run.py forengraph_gen.e1_build out/d1_file_list.csv dl/d1 keys/hmac_e1.key out/e1_graphs out/e1_summary.csv 4
python3 -I scripts/ext_index.py dl/d3_repo dl/cand_provcon dl/d5 data/attack/attack_v20_1_crosswalk.csv data/attack/attack_v20_1_active.csv out
python3 -I scripts/run.py forengraph_gen.e2_build dl/d2/memmal_malware.csv dl/d2/memmal_benign.csv out/e2_graphs.npz logs/e2_build.json
python3 -I scripts/run.py forengraph_gen.e3_build dl/d4_repo/dataset out/e3_graphs.npz logs/e3_build.json
python3 -I scripts/run.py forengraph_gen.provenance . logs/data_provenance_log.csv out/ledger_acquired.jsonl
python3 -I scripts/run.py forengraph_gen.replay out/d1_incidents.csv out/d1_file_list.csv dl/d1 out/replay_markers.json logs/replay_profile.csv
python3 -I scripts/run.py forengraph_gen.splits .
python3 -I scripts/run.py forengraph_gen.leakage . logs/leakage_check.json 6
```

A new HMAC key gives different pseudonyms but the same graphs up to renaming. To skip this step, copy
`data/derived/*` to `out/` and `data/provenance/*` to `logs/`.

## 2. Main experiments (stage S5, about 15 h on 4 vCPUs)

```bash
export S5_ROOT=/work/s5                       # workspace root: cache/, out/, s4logs/
python3 -I scripts/run.py s5.prep_e1 4        # E1 slot cache (about 1 min per 100 incidents)
python3 -I scripts/run.py s5.queue main       # training and sampling, five seeds, resumable
python3 -I scripts/run.py s5.e1_metrics ; python3 -I scripts/run.py s5.analyze_e1
bash experiments/s5/run_e23_all.sh            # E2 and E3
python3 -I scripts/run.py s5.gap_tamper ; python3 -I scripts/run.py s5.analyze_uq ; python3 -I scripts/run.py s5.memo
python3 -I scripts/run.py s5.p1 ; python3 -I scripts/run.py s5.p6 ; python3 -I scripts/run.py s5.ledger_bench
python3 -I scripts/run.py s5.summarize ; python3 -I scripts/run.py s5.figs_s5 out/figures ; python3 -I scripts/run.py s5.tables_s5 out/tables
```

## 3. Robustness run (S5 revision, about 20 h)

`experiments/s5r/run_rev.sh` sets `S5_LAZY=1 S5_CAND=ranker S5_DRAWS=20 S5_EPOCHS=20` (learned candidate ranker,
20 epochs) and writes to `$S5_ROOT/out_r`.

## 4. Comparative analysis (S6)

Official code: twitter-research/tgn @d55bbe67, FDUDSDE/MAGIC @aa0b647e (DGL environment: `requirements-magic.txt`,
`MAGIC_DIR`, `MAGIC_PY`), ermongroup/CSDI @7f24a436. Adapters: `experiments/s6/pub_tgn.py`, `pub_magic.py`,
`pub_magic_gap.py`, `pub_csdi.py`; analysis `analyze_s6.py`; table and panel `build_s6.py`, `figs_s6.py`.

## 5. Diagrams and mathematical checks

```bash
bash figures/diagrams/make_figures.sh out/figures data/attack
python3 math/sympy_checks.py ; python3 math/analytic_bounds.py
```

Aggregate outputs of the original runs are in `results/` for comparison.
