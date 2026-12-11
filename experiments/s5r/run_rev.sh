#!/bin/bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# revision experiment driver: cache build (resumable) then the 'rev' E1 queue (idempotent). Relaunch after a restart.
cd "${S5_ROOT:-/work/s5}"
export S5_LAZY=1 S5_CACHE="${S5R_CACHE:-/work/s5r_cache}" S5_CAND=ranker S5_DRAWS=20 S5_OUT="${S5_ROOT:-/work/s5}/out_r" S5_EPOCHS=20 OMP_NUM_THREADS=1
mkdir -p out_r/logs
pgrep -f "s5.prep_e1" >/dev/null || python3 -I scripts/run.py s5.prep_e1 4 >> out_r/prep_e1b.log 2>&1
while pgrep -f "s5.prep_e1" >/dev/null; do sleep 30; done
python3 -I scripts/run.py s5.queue 4 rev >> out_r/queue.log 2>&1
