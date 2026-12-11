#!/bin/bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# train and evaluate the reproduced TGN baseline for one seed
cd "${S5_ROOT:-/work/s5}"
export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
python3 -I scripts/run.py s6.pub_tgn train $1 && python3 -I scripts/run.py s6.pub_tgn eval $1 cal && python3 -I scripts/run.py s6.pub_tgn eval $1 test
