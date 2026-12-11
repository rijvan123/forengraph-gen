# Third-party notices - ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction

Repository code and documentation: MIT, Copyright (c) 2026 Rijvan Beg (rijvan.beg@gmail.com), Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India.

No raw dataset file is redistributed here. `scripts/` downloads the raw data again from the sources below; the
data-provenance log (`data/provenance/data_provenance_log.csv`) lists every file with its source URL, commit, licence,
size, SHA-256 and, for Git LFS files, the pointer hash it was checked against.

`data/derived/` holds derived, pseudonymised graphs and splits computed from public data. They keep the licence of
their source:

| Folder or file | Source | Licence of the source | Notes |
|---|---|---|---|
| `data/derived/e1_graphs/`, `d1_*`, `e1_summary.csv`, `replay_markers.json`, `splits/e1_d1_splits.csv` | Splunk attack_data, https://github.com/splunk/attack_data, commit 6bb3c1b8aaf0 | Apache-2.0 | identifiers replaced by HMAC-SHA-256 pseudonyms; the key is not released |
| `data/derived/e1_graphs_d3/`, `d3_*`, `e1_summary_d3.csv` | OTRF Security-Datasets, https://github.com/OTRF/Security-Datasets, commit d9d40ef1 | MIT | as above |
| `data/derived/e2_graphs.npz`, `splits/e2_split.npy` | MemMal-D2024, https://github.com/mpasco/MemMal-D2024, commit c0504581 | Apache-2.0 | feature records regrouped as graphs |
| `data/derived/e3_motif/`, `splits/e3_*.npy` | MOTIF, https://github.com/boozallen/MOTIF, commit 68525d48 (feature files only; the binary archive was never downloaded) | Booz Allen Public License v1.0 | see the derivative notice below |
| `data/attack/` | MITRE ATT&CK Enterprise v20.1 STIX, https://github.com/mitre-attack/attack-stix-data | ATT&CK Terms of Use | see below |

Derivative notice for `data/derived/e3_motif/` (Booz Allen Public License v1.0): "This software package is licensed
under the Booz Allen Public License. Portions of this code are Copyright © 2021 Booz Allen Hamilton. All Rights
Reserved." The licence text is at https://github.com/boozallen/MOTIF/blob/master/LICENSE.md. These files are
distributed free of charge and may not be distributed for a fee without the originator's permission.

MITRE ATT&CK: © The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE
Corporation (ATT&CK Terms of Use, https://attack.mitre.org/resources/legal-and-branding/terms-of-use/).

Not included: D5 PROVCON (https://github.com/NUS-Curiosity/provcon, commit 57e38a58) has no licence file in its
repository, so its files and graphs derived from it are not redistributed; only its file hashes appear in the
provenance log. EVTX-ATTACK-SAMPLES (no licence) was not used. The trained reconstruction weights, the HMAC
pseudonymisation key and the ledger signing key are not released.
