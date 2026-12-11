# Evidence-graph schema v1 and fixed settings

*ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction* - Rijvan Beg <rijvan.beg@gmail.com>, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. Code: https://github.com/rijvan123/forengraph-gen · Archive: https://doi.org/10.5281/zenodo.25079281 · MIT licence.

Defined in `forengraph_gen/schema.py` (fixed at design stage S2; S4 only added Event IDs).

- E1 node types (7): process, file, registry key, network endpoint, user, host, log channel.
- E1 edge types (20) plus the state *absent*: 21 slot states (process creation, image load, file create and delete,
  registry set, network connection, logon, script block and others; see `E1_EDGE_TYPES`). Every edge carries its event
  time, channel and Event ID. Event ID mapping: `data/provenance/S4_event_id_mapping.csv`.
- E2 (memory): Volatility plugin groups (pslist, dlllist, handles, ldrmodules, malfind, psxview, modules, svcscan,
  callbacks) as nodes, 7 relations per record.
- E3 (PE): file, header, section, import DLL, export, strings and byte nodes with 7 structural edge types.
- Fixed settings: subgraph cap 2,000 nodes; time window 300 s; K = 10 sampled completions; S <= 50 strided reverse
  steps; T = 500 diffusion steps (cosine schedule); conformal miscoverage alpha = 0.10; false-insertion bound
  phi = 0.05; candidate pairs |C| <= 6 |V_s| (rule) or 24 |V_s| (learned ranker, robustness run); seed 20261208.
- Mask families: `data/provenance/S4_mask_specifications.csv` (MCAR, MAR, MNAR and ATT&CK v20.1 techniques T1685.005,
  T1685.001, T1685, T1690, T1070.004, T1070.006 (simulated), T1014, T1055, T1055.012, T1564.004, T1027.002, ...).
- Labels: every reconstructed node, edge, time and value is labelled *inferred*; observed evidence is never overwritten.
