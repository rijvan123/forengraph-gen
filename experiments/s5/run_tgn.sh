#!/bin/bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# retrain and re-evaluate the TGN-style baseline after the time-scaling fix (all 5 seeds)
cd "${S5_ROOT:-/work/s5}"
for s in 20261208 20261209 20261210 20261211 20261212; do
  for a in "train r2_tgn $s" "eval r2_tgn $s cal 0 1" "eval r2_tgn $s test 0 1"; do
    OMP_NUM_THREADS=1 python3 -I scripts/run.py s5.e1_run $a >> out/logs/tgn_fix.log 2>&1; echo "$(date -u +%H:%M:%S) $a rc $?" >> out/logs/tgn_fix.log
  done
done
