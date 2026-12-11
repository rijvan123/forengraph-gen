# Data

*ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction* - Rijvan Beg <rijvan.beg@gmail.com>, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. Code: https://github.com/rijvan123/forengraph-gen · Archive: https://doi.org/10.5281/zenodo.25079281 · MIT licence.

All five datasets are public. They are fetched again by the scripts; raw files are never redistributed.

| ID | Dataset | Source and version | Licence | Use |
|---|---|---|---|---|
| D1 | Splunk attack_data | https://github.com/splunk/attack_data, commit 6bb3c1b8aaf0 (Windows logs via Git LFS, each file accepted only if its SHA-256 equals the LFS pointer oid) | Apache-2.0 | E1 host evidence graphs: 837 usable incidents; 36 evidence-destroying incidents for replays |
| D2 | MemMal-D2024 | https://github.com/mpasco/MemMal-D2024, commit c0504581 | Apache-2.0 | E2 memory-forensic records (57,596 after de-duplication) |
| D3 | OTRF Security-Datasets | https://github.com/OTRF/Security-Datasets, commit d9d40ef1 | MIT | cross-source E1 test (114 graphs) |
| D4 | MOTIF | https://github.com/boozallen/MOTIF, commit 68525d48, `dataset/` only | Booz Allen Public License v1.0 | E3 PE-structure graphs (3,095 files, 454 families) |
| D5 | PROVCON | https://github.com/NUS-Curiosity/provcon, commit 57e38a58 | CC BY 4.0 stated on the publisher's data portal; no licence file in the repository | external attack-path test; analysed in place, not redistributed |
| - | MITRE ATT&CK Enterprise v20.1 STIX | https://github.com/mitre-attack/attack-stix-data | ATT&CK Terms of Use | technique IDs and crosswalk |

Derived files in `data/derived/` (pseudonymised; licences in NOTICE.md):
`e1_graphs/` (one `.npz` per D1 incident: typed nodes, typed time-stamped edges, channels, Event IDs),
`e1_graphs_d3/`, `e2_graphs.npz`, `e3_motif/e3_graphs.npz`, `splits/` (temporal, cross-source and base-rate streams),
`replay_markers.json`, incident indexes and summaries, and the acquired and derived ledgers with the public key.

Pseudonymisation: users, hosts, paths and addresses are replaced inside the parser by HMAC-SHA-256 pseudonyms under a
key generated for the training data; the key is held outside every released package, so raw identifiers are never
written.

Splits are by first event time: E1 train before 2023-07 (494 incidents), validation (64), calibration 2024 (115),
test 2025-26 (164). E2: train up to 2018 (latest 20% for calibration), test 2019-21. E3: train up to 2017,
calibration 2018, test 2019-21.

Integrity: `data/provenance/data_provenance_log.csv` (2,842 input files with SHA-256), `MANIFEST.sha256` (every file
of this repository) and `tests/test_data_integrity.py`.
