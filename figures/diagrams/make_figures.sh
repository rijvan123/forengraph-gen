#!/usr/bin/env bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
#
# Renders the six framework diagrams (Figs. 1-6) as PDF, EPS, PNG (300 dpi) and TIFF (300 dpi, LZW).
# Usage: bash make_figures.sh [OUT_DIR] [ATTACK_DIR]
#   OUT_DIR    : where the figure files go (default ../out/figures)
#   ATTACK_DIR : folder holding attack_v20_1_active.csv and attack_v20_1_crosswalk.csv (S0 crosswalk; default ../inputs/attack)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(realpath -m "${1:-$HERE/../out/figures}")
ATT=$(realpath -m "${2:-$HERE/../inputs/attack}")
mkdir -p "$OUT"
cd "$HERE"
python3 fig1_conceptual.py "$OUT"
python3 fig2_threat_model.py "$ATT" "$OUT"
python3 fig3_taxonomy.py "$OUT"
python3 fig4_architecture.py "$OUT"
python3 fig5_internal_working.py "$OUT"
python3 fig6_process_flow.py "$OUT"
ls -la "$OUT"
