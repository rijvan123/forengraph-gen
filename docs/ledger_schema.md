# Forensic ledger schema

*ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction* - Rijvan Beg <rijvan.beg@gmail.com>, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. Code: https://github.com/rijvan123/forengraph-gen · Archive: https://doi.org/10.5281/zenodo.25079281 · MIT licence.

Implemented in `forengraph_gen/ledger.py` (equations (1)-(3) of the manuscript).

Two append-only JSON-lines stores: `acquired` (immutable inputs) and `derived` (graphs, masks, reconstructions).

Entry record (`"rec": "entry"`): `seq`, `store`, `kind` (e.g. `acquired_file`, `derived_artifact`, `inferred_edge`),
`ref` (path or element id), `sha256` (digest of the item bytes), `meta` (labels such as observed/inferred, stage),
`t_local` (UTC), `h_prev` and `h` with h_i = SHA-256(h_(i-1) || canonical JSON of the entry) and h_0 = 32 zero bytes.

Batch record (`"rec": "batch"`): every 256 entries, `merkle_root` over the entry hashes (last leaf duplicated when the
count is odd), `t_local`, and `sig_ed25519` = Ed25519 signature of (root || timestamp) with a local key. The signature
proves order and integrity, not absolute time to a third party (no RFC 3161 service).

Verification: `forengraph_gen.ledger.verify(path, public_key_pem)` re-checks every link, root and signature and returns
(entries, batches, errors). The released ledgers can be checked with `data/derived/ledger_acquired_pubkey.pem`; the
private key is not released. Relabelling an inferred entry as observed changes its hash and is detected
(`tests/test_ledger.py`).
