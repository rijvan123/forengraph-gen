# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/rules.py - rule-based ATT&CK v20.1 technique findings on an evidence graph (the A3 rule check of the S1 angle):
each rule reads one typed edge with the coarse attributes of its end nodes (node type, executable basename of a
process, file directory class, network address class) and fires a technique ID. Findings on complete evidence are the
reference; findings on degraded and reconstructed evidence are scored against them (finding recovery). Rules never
read identities (pseudonymised) and fire on inferred edges only through the edge type and the observed end node."""
from forengraph_gen.schema import ET, NT

TOKEN_RULES = {   # process image basename (lower case) -> v20.1 technique
    "wevtutil.exe": "T1685.005", "fltmc.exe": "T1685", "auditpol.exe": "T1685.001", "powershell.exe": "T1059.001", "pwsh.exe": "T1059.001",
    "cmd.exe": "T1059.003", "wscript.exe": "T1059.005", "cscript.exe": "T1059.005", "mshta.exe": "T1218.005", "rundll32.exe": "T1218.011",
    "regsvr32.exe": "T1218.010", "msiexec.exe": "T1218.007", "installutil.exe": "T1218.004", "certutil.exe": "T1105", "bitsadmin.exe": "T1197",
    "schtasks.exe": "T1053.005", "at.exe": "T1053.002", "sc.exe": "T1543.003", "wmic.exe": "T1047", "reg.exe": "T1112", "net.exe": "T1087",
    "net1.exe": "T1087", "whoami.exe": "T1033", "hostname.exe": "T1082", "systeminfo.exe": "T1082", "ipconfig.exe": "T1016", "netstat.exe": "T1049",
    "tasklist.exe": "T1057", "vssadmin.exe": "T1490", "wbadmin.exe": "T1490", "bcdedit.exe": "T1490", "nltest.exe": "T1482", "csc.exe": "T1027.004",
    "ping.exe": "T1018", "quser.exe": "T1033", "cmdkey.exe": "T1555", "mavinject.exe": "T1218.013", "odbcconf.exe": "T1218.008",
}
EDGE_RULES = {"LOG_CONTROL": "T1685.00x", "FILE_DELETE": "T1070.004", "FILE_TIME": "T1070.006", "SCRIPT": "T1059.001",
              "SERVICE_TASK": "T1543/T1053", "ACCOUNT": "T1098/T1136", "PIPE": "T1559"}
INV_ET = {v: k for k, v in ET.items()}

def fire(etype, s_type, s_tok, d_type, d_tok, d_a1, d_a2):
    """findings of one edge. s_tok/d_tok are process basenames ('' when unknown, e.g. a reconstructed placeholder)."""
    out = set(); name = INV_ET.get(int(etype), "")
    if name in EDGE_RULES: out.add(EDGE_RULES[name])
    if name == "PROC_CREATE" and d_tok in TOKEN_RULES: out.add(TOKEN_RULES[d_tok])
    if name == "EXEC" and s_tok in TOKEN_RULES: out.add(TOKEN_RULES[s_tok])
    if name == "PROC_ACCESS" and d_tok == "lsass.exe": out.add("T1003.001")
    if name == "REG_WRITE" and s_tok not in ("", "svchost.exe", "services.exe", "trustedinstaller.exe", "tiworker.exe") and not s_tok.startswith("splunk"): out.add("T1112")
    if name == "NET_CONNECT" and d_type == NT["N"] and d_a2 == 2: out.add("T1071")
    if name == "EXEC" and d_type == NT["F"] and d_a1 == 5: out.add("T1204.002")      # image run from a temporary directory
    if name == "IMAGE_LOAD" and d_type == NT["F"] and d_a1 in (5, 6) and d_a2 == 2: out.add("T1574.002")   # DLL loaded from temp or user folders
    return out

def findings(edges, nodes, extra_tok=None):
    """edges: iterable of (etype, src, dst) with global node ids (ids >= len(nodes['type']) are reconstructed placeholders,
    whose type comes from extra_tok[id] = (type, '') ). Returns the set of fired technique IDs."""
    out = set(); n0 = len(nodes["type"]); typ, a1, a2 = nodes["type"], nodes["a1"], nodes["a2"]; tok = nodes["token_lc"]
    for e, s, d in edges:
        if s < n0: st, stk = int(typ[s]), tok[s]
        else: st, stk = extra_tok.get(s, (0, ""))
        if d < n0: dt, dtk, da1, da2 = int(typ[d]), tok[d], int(a1[d]), int(a2[d])
        else: (dt, dtk), da1, da2 = extra_tok.get(d, (0, "")), 0, 0
        out |= fire(e, st, stk, dt, dtk, da1, da2)
    return out
