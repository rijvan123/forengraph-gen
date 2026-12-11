# ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25079281.svg)](https://doi.org/10.5281/zenodo.25079281)
[![Licence: MIT](https://img.shields.io/badge/Licence-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)

**Author:** Rijvan Beg ([rijvan.beg@gmail.com](mailto:rijvan.beg@gmail.com))
**Affiliation:** Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
**GitHub:** [rijvan123](https://github.com/rijvan123) · **Zenodo:** rijvan123 · **Release:** v1.0.0 · **Licence:** MIT

Code, configuration, evidence-graph schema, mask specifications, diagram sources and the data-provenance manifest
accompanying the manuscript *ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction*, submitted to *Scientific Reports*.

ForenGraph-GEN is a generative framework that reconstructs malware evidence end to end as temporal heterogeneous
graphs. Host event logs (E1), memory-forensic records (E2) and portable-executable structure (E3) become typed,
time-stamped evidence graphs; technique-conditioned masks reproduce ATT&CK v20.1 anti-forensic loss (log clearing,
disabled logging, deletion, timestomping and others) and collection loss; a mask-conditioned graph diffusion model
proposes completions, every reconstructed node, edge and time is labelled **inferred**, conformal tests accept an
inferred edge only under a false-insertion bound or abstain, and a signed hash-chained ledger keeps observed and
inferred evidence apart.

What the measured results say (details in the manuscript): gap and tamper detection works (ROC-AUC 0.86 for log
clearing, 0.91 for disabled Sysmon logging); calibrated abstention holds the false-insertion rate of accepted inferred
edges low (mean 0.012, upper 95% bound 0.020, robustness run); the ledger detected every tested relabelling attempt.
Generative reconstruction of wiped host evidence did **not** regain lost findings: edge F1 0.172 (95% CI 0.142-0.204)
is above reproduced TGN (0.106) and MAGIC (0.080) but below a heterogeneous graph transformer (0.214). This repository
lets every number be re-run.

## Repository layout

| Path | Contents |
|---|---|
| `forengraph_gen/` | the Python package: schema v1 and fixed settings (`schema.py`), E1/E2/E3 graph builders, mask and tamper generators (`masks.py`), replays, splits, leakage check, ForenGraph-GEN model (`model.py`), R0-R2 baselines, conformal abstention (`conformal.py`), ledger (`ledger.py`), statistics |
| `experiments/s5/` | main experiments: slot cache, training, sampling, metrics, P1-P6 tests, gap/tamper, uncertainty, memorisation, ledger benchmark, figures and tables |
| `experiments/s5r/` | robustness (revision) run: learned candidate ranker, 20-epoch training |
| `experiments/s6/` | official TGN, MAGIC and CSDI baselines on the same data and protocol, comparison table and panel |
| `scripts/` | host probes, D1 download with LFS pointer checks, incident index, external-set index, ATT&CK v20.1 crosswalk, isolated launcher `run.py`; `scripts/s0/` workspace benchmarks |
| `figures/diagrams/` | sources of the six framework diagrams (Figs. 1-6); `figures/supplementary/` harness diagnostics |
| `math/` | SymPy checks of the 25 equations and the analytical bounds |
| `data/derived/` | derived, pseudonymised evidence graphs, splits, replay markers and signed ledgers (no raw data; see NOTICE.md) |
| `data/provenance/` | Data Provenance Log (SHA-256 of every input), Event ID mapping, mask specifications, leakage check, replay ground truth |
| `data/attack/` | ATT&CK v20.1 active techniques, crosswalk and revocations |
| `results/` | aggregate results (JSON) and the result tables (CSV) behind Tables 2-4 and the Supplementary tables |
| `docs/` | data, reproduction, schema, ledger schema, model card |
| `tests/` | unit and integrity tests (`pytest`) |
| `tools/` | `check_metadata.py` (author fields and placeholders), `update_doi.py` (inserts the Zenodo DOI) |

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

Everything runs on CPU (the original runs used 4 vCPUs and 15.7 GB RAM). The ForenGraph-GEN denoiser has 2.06 M
parameters and works on subgraphs of at most 2,000 nodes. See `docs/reproduce.md` for the full pipeline and its run
times.

## Data

All data analysed are public and are downloaded by the scripts; no raw dataset file is redistributed. Sources,
commits, licences and hashes: `docs/data.md` and `data/provenance/data_provenance_log.csv`. Never download or run live
malware: the MOTIF binary archive was never fetched and only feature files are used.

## Trained models

Trained reconstruction weights are not released: membership-inference tests gave E1 AUC 0.50-0.67 across five seeds
(three seeds with 95% CIs above 0.5), so record leakage cannot be ruled out. Code only; see `docs/model_card.md`.

## Citation

If you use this software, please cite it (see `CITATION.cff` and `CITATION.bib`):

> Beg, R. ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction (v1.0.0). Zenodo (2026). https://doi.org/10.5281/zenodo.25079281

## Contact

Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh,
India; rijvan.beg@gmail.com.

## Licence

MIT, Copyright (c) 2026 Rijvan Beg. Derived data keep the licences of their sources (NOTICE.md).
