# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""schema.py - evidence-graph schema v1 fixed at S2 (E1 node and edge types, E2 plugin groups, E3 PE groups)."""
# ---- E1 host telemetry: 7 node types, 20 edge types (+ 'absent' = 21 edge states) -------------------------------
E1_NODE_TYPES = ["P", "F", "R", "N", "U", "H", "C"]          # process, file, registry key, network endpoint, user, host, channel
E1_EDGE_TYPES = ["PROC_CREATE", "EXEC", "RUNS_AS", "PROC_END", "PROC_ACCESS", "IMAGE_LOAD", "FILE_WRITE",
                 "FILE_TIME", "FILE_DELETE", "PIPE", "REG_WRITE", "NET_CONNECT", "NET_RESOLVE", "LOGON",
                 "ACCOUNT", "OBJ_ACCESS", "SERVICE_TASK", "SCRIPT", "SCRIPT_HOST", "LOG_CONTROL"]
ABSENT = len(E1_EDGE_TYPES)                                   # edge state 20 = 'absent' (no edge in the slot)
N_EDGE_STATES = ABSENT + 1                                    # 21 edge states, as in S2/S3
E1_CHANNELS = ["Sysmon", "Security", "PowerShell", "System"]
NT = {k: i for i, k in enumerate(E1_NODE_TYPES)}
ET = {k: i for i, k in enumerate(E1_EDGE_TYPES)}
CH = {k: i for i, k in enumerate(E1_CHANNELS)}
# Event IDs that mark log clearing or logging changes (used by the gap and tamper detector and by the replays)
CLEAR_EIDS = {("Security", 1102), ("System", 104)}            # T1685.005 Clear Windows Event Logs
LOGCFG_EIDS = {("Security", 4719), ("Security", 1100), ("Sysmon", 4), ("Sysmon", 16), ("Security", 4906),
               ("Security", 4907), ("Security", 4912), ("Security", 5447), ("System", 6006)}  # T1685.001 / T1685 cues
# ---- E2 volatile memory (D2 MemMal-D2024): 9 plugin-group nodes, 5 relation types ------------------------------
E2_GROUPS = ["pslist", "dlllist", "handles", "ldrmodules", "malfind", "psxview", "modules", "svcscan", "callbacks"]
E2_RELATIONS = {  # relation -> (src group, dst group); 7 edges per record
    "CROSS_VIEW_PROC": [("pslist", "psxview")],
    "PROC_MODULE": [("pslist", "dlllist"), ("dlllist", "ldrmodules")],
    "INJECTION": [("malfind", "ldrmodules")],
    "HANDLE": [("pslist", "handles")],
    "KERNEL": [("modules", "callbacks"), ("modules", "svcscan")],
}
# ---- E3 static PE (D4 MOTIF, EMBER feature version 2, 2,381 dimensions) -----------------------------------------
# EMBER v2 vector order: ByteHistogram 256 | ByteEntropyHistogram 256 | Strings 104 | General 10 | Header 62 |
# Sections 255 | Imports 1280 | Exports 128 | DataDirectories 30  (sum 2,381)
EMBER_V2_BLOCKS = [("byte_hist", 256), ("byte_entropy", 256), ("strings", 104), ("general", 10), ("header", 62),
                   ("sections", 255), ("imports", 1280), ("exports", 128), ("datadirs", 30)]
E3_NODE_TYPES = ["FILE", "HEADER", "SECTION", "IMPORT_DLL", "EXPORT", "STRINGS", "BYTES"]
E3_EDGE_TYPES = ["HAS_HEADER", "HAS_SECTION", "NEXT_SECTION", "IMPORTS", "EXPORTS", "HAS_STRINGS", "HAS_BYTES"]
E3_NODE_BLOCKS = {"FILE": ["general"], "HEADER": ["header", "datadirs"], "SECTION": ["sections"],
                  "IMPORT_DLL": ["imports"], "EXPORT": ["exports"], "STRINGS": ["strings"],
                  "BYTES": ["byte_hist", "byte_entropy"]}
# ---- fixed design settings (S2/S3) ------------------------------------------------------------------------------
N_MAX = 2000        # subgraph node cap
WINDOW_S = 300      # time-window length (s)
K_SAMPLES = 10      # sampled completions per subgraph
S_STEPS = 50        # strided reverse steps (<= 50)
T_DIFF = 500        # diffusion steps, cosine schedule
ALPHA = 0.10        # conformal miscoverage for type sets and intervals
PHI = 0.05          # false-insertion (FDR) bound for accepted inferred edges
CAND_FACTOR = 6     # |C| <= 6 |V_s| candidate pairs
SEED = 20261208
