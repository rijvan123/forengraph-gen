# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""fixed design settings match the manuscript (schema v1, S2)."""
from forengraph_gen import schema, __version__

def test_version():
    assert __version__ == "1.0.0"

def test_fixed_settings():
    assert schema.N_MAX == 2000 and schema.WINDOW_S == 300
    assert schema.K_SAMPLES == 10 and schema.S_STEPS <= 50 and schema.T_DIFF == 500
    assert schema.ALPHA == 0.10 and schema.PHI == 0.05 and schema.SEED == 20261208

def test_types():
    assert len(schema.E1_NODE_TYPES) == 7 and len(schema.E1_EDGE_TYPES) == 20
    assert schema.N_EDGE_STATES == 21 and schema.ABSENT == 20
    assert len(schema.E3_NODE_TYPES) == 7 and len(schema.E3_EDGE_TYPES) == 7
