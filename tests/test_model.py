# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""the reconstructor keeps to the compute budget (<= 5 M parameters, float32)."""
import torch
from forengraph_gen.model import ForenGraphGEN, cosine_abar

def test_parameter_budget():
    m = ForenGraphGEN(); n = sum(p.numel() for p in m.parameters())
    assert 1.5e6 < n <= 5e6
    assert all(p.dtype == torch.float32 for p in m.parameters())

def test_schedule_monotone():
    a = cosine_abar()
    assert (a[1:] <= a[:-1] + 1e-12).all() and a[0] <= 1 and a[-1] >= 0
