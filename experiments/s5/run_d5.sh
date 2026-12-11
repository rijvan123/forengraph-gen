#!/bin/bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# D5 evaluations: ForenGraph-GEN and the R2 HGT one-shot baseline, every seed, once each checkpoint exists.
cd "${S5_ROOT:-/work/s5}"
for v in main r2_hgt_oneshot; do for s in 20261208 20261209 20261210 20261211 20261212; do
  until [ -f out/models/${v}_s${s}_ep5.pt ]; do sleep 60; done
  nice python3 -I scripts/run.py s5.e1_run eval $v $s d5 0 1 >> out/logs/d5_eval.log 2>&1
  echo "$(date -u +%H:%M:%S) d5 $v $s rc $?" >> out/logs/d5_eval.log
done; done
