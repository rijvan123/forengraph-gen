#!/bin/bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# E2 and E3 reconstructors, five seeds each, one after another (single thread); each job is skipped when done
cd "${S5_ROOT:-/work/s5}"
for s in 20261208 20261209 20261210 20261211 20261212; do
  for m in e2 e3; do
    OMP_NUM_THREADS=1 S5_THREADS=1 PYTHONWARNINGS=ignore python3 -I scripts/run.py s5.e23_run $m $s >> out/logs/e23_${m}_${s}.log 2>&1
  done
done
echo all done >> out/logs/e23_done.log
