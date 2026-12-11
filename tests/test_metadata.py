# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""author metadata and placeholder check (R11) passes."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_check_metadata():
    r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools/check_metadata.py"), ROOT], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
