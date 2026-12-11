#!/bin/bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# early evaluation of main seed 1 (same job definitions as the queue; the queue skips finished outputs)
cd "${S5_ROOT:-/work/s5}"
for a in "cal 0 1" "test 0 4" "test 1 4" "test 2 4" "test 3 4"; do
  set -- $a
  OMP_NUM_THREADS=1 S5_THREADS=1 PYTHONWARNINGS=ignore python3 -I scripts/run.py s5.e1_run eval main 20261208 $1 $2 $3 >> out/logs/manual_main_eval.log 2>&1
done
