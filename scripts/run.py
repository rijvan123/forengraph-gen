# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""run.py - launcher for isolated runs (python3 -I scripts/run.py <module> [args]); puts only the repository root and
experiments/ on sys.path, so no file inside a dataset folder can shadow a module."""
import importlib, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
importlib.import_module(mod).main()  # imported by name, so worker processes can pickle its functions
