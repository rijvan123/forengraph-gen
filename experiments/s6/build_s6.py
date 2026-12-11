# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/build_s6.py - Table 4 (comparison with the state of the art; editable, colour-free; title above, notes below,
description paragraph), Supplementary Table S2 (comparable methods 2021-2026), both as .docx + .csv, and the
numbers/text blocks the S6 record uses. Values: 'measured' = computed here or in S5 on the same data and protocol;
'reported' = quoted from the cited paper. Usage: python3 -I scripts/run.py s6.build_s6 <out_dir>"""
import csv, json, os, sys
import numpy as np
from docx.shared import Pt
from s5.tables_s5 import new_doc, table, para, write_csv, f2, ci
from s6.tableS2_data import COLS, ROWS
from s5.common import OUT

def L(p): return json.load(open(f"{OUT}/results/{p}"))
def pct(a, b): return 100 * (a - b) / b if b else float("nan")

T4_HEAD = ["Method [reference]", "Values", "E1 edge F1 [95% CI]", "E1 recovery ratio R [95% CI]", "E1 TPR at FPR = 1% [95% CI]",
           "E2 memory: nRMSE; PR-AUC at 1% base rate", "Gap detection AUC, T1685.005 (E1)"]

def table4_rows(S6):
    E1 = S6["e1"]; E2 = S6.get("e2", {}); G = S6.get("gap", {}); s5 = E2.get("S5", {}); G5 = L("gap_tamper.json")["E1"]
    def e1c(m):
        if m not in E1: return ["-"] * 3
        a = E1[m]["all"]; sr = E1[m].get("slot_roc") or {}
        return [ci(a["mean"]["edge_f1"], a["ci"]["edge_f1"], 3), ci(a["mean"]["R"], a["ci"].get("R"), 3),
                ci(sr.get("tpr_fpr1"), sr.get("tpr_fpr1_ci"), 3) if sr else "-"]
    g = s5.get("ForenGraph-GEN_detect", {})
    rows = [
        ["ForenGraph-GEN (this work)", "measured"] + e1c("main") +
        [f'{f2(s5["recon"]["ForenGraph-GEN"]["nrmse"], 2)}; {f2(g.get("prauc1_rec"), 3)}' if s5 else "-", f'{f2(G5["T1685.005"]["auc_mean"], 3)} (gap/tamper detector)'],
        ["HGT one-shot (R2) [C142]", "measured (S5 tier R2, re-implemented)"] + e1c("r2_hgt_oneshot") + ["-", "-"],
        ["R-GCN (R2) [C059]", "measured (S5 tier R2, re-implemented)"] + e1c("r2_rgcn") + ["-", "-"],
        ["TGN, official code [C052]", "measured (reproduced, same slots)"] + e1c("pub_tgn") + ["-", "-"],
        ["MAGIC, official code [C154]", "measured (reproduced, same slots and gap test)"] + e1c("pub_magic") +
        ["-", f'{f2(G["T1685.005"]["magic_auc_mean"], 3)} (graph-level kNN rule)' if G.get("T1685.005") else "-"],
        ["CSDI, official code [C141]", "measured (reproduced, same E2 masks)", "-", "-", "-",
         f'{f2(E2["CSDI (official code)"]["nrmse"], 2)}; {f2(E2["CSDI (official code)"]["prauc1"], 3)}' if "CSDI (official code)" in E2 else "-", "-"],
        ["kNN imputation, k = 5 (R1)", "measured (S5 tier R1)", "-", "-", "-",
         f'{f2(s5["recon"]["kNN (k = 5)"]["nrmse"], 2)}; {f2(s5["detect"]["kNN (k = 5)"]["prauc1"], 3)}' if s5 else "-", "-"],
        ["HunterAgent [C143]", "reported (own benchmarks; preprint)", "mean F1 0.861; precision >= 0.84 at 70% log wiping (own attack-trace benchmarks)", "-", "-", "-", "-"],
        ["MeMalDet, complete evidence [C127]", "reported (D2, temporal split)", "-", "-", "-",
         f'accuracy 0.9882, F1 0.9872 (reported); our complete-evidence detector PR-AUC {f2(g.get("prauc1_full"), 3)} (measured)', "-"],
        ["MOTIF LightGBM, complete evidence [C128]", "reported (D4, 5-fold CV, closed set)", "-", "-", "-",
         "family accuracy 0.724 (reported); E3 temporal open-set kNN accuracy 0.089 (measured)", "-"],
    ]
    return rows

def build_tables(S6, d):
    rows = table4_rows(S6)
    write_csv(f"{d}/Table4_comparison_state_of_the_art.csv", T4_HEAD, rows)
    doc = new_doc(landscape=True)
    para(doc, "Comparison of ForenGraph-GEN with state-of-the-art graph-completion, provenance and imputation methods on the same data and protocol, with complete-evidence references.", "Table 4. ")
    table(doc, T4_HEAD, rows, size=7)
    para(doc, NOTES4(S6), "Notes. ", size=7)
    para(doc, DESC4(S6), size=8)
    doc.save(f"{d}/Table4_comparison_state_of_the_art.docx")
    head = ["Strand", "Method", "Venue and year", "DOI / identifier", "Status", "Code (commit checked in S6) and dependencies", "Task",
            "Data in the paper", "Headline result (reported)", "M", "H", "T", "U", "Use in this study"]
    write_csv(f"{d}/TableS2_comparable_methods.csv", head, ROWS)
    doc = new_doc(landscape=True)
    para(doc, "Comparable methods 2021-2026 (with canonical reference points) found in the S6 research pass and verified item by item.", "Supplementary Table S2. ")
    table(doc, head, ROWS, size=6)
    para(doc, "M, handles missing or deleted evidence; H, heterogeneous node and edge types; T, edge times; U, uncertainty or abstention; y, yes; n, no; "
              "p, partly. Headline results are reported in the cited papers and are not comparable across rows (different data, tasks and protocols); "
              "values 'as reported by' come from the named comparison paper. Each row was checked on 10 December 2026 against its OpenAlex/Crossref "
              "record (none retracted), its publisher, proceedings or arXiv page and, where named, its official repository at the commit shown. "
              "No row reports conformal coverage or abstention for reconstructed evidence. PIDS, provenance-based intrusion detection system; "
              "V.U.N., valid, unique and novel; AP, average precision; MRR, mean reciprocal rank; CRPS, continuous ranked probability score; "
              "CV, cross-validation.", "Notes. ", size=7)
    doc.save(f"{d}/TableS2_comparable_methods.docx")
    return rows

def NOTES4(S6):
    E1 = S6["e1"]; m = E1["main"]["all"]["mean"]
    return ("E1, Windows event-log evidence graphs (D1 test incidents 2025-26, 394 masked subgraphs, five seeds, the same 26 mask settings and "
            "candidate slots for every method); E2, memory-forensic records (D2, 4,000 test records x 5 masks); TPR, true-positive rate; FPR, false-positive "
            "rate (edge existence over candidate slots, pooled); R, recovery ratio of rule-based ATT&CK v20.1 findings (equation (22)); nRMSE, root mean "
            "squared error of standardised features on masked groups; PR-AUC at 1%, precision-recall area of the fixed malicious-record detector at a 1% "
            "base rate. CIs: incident-cluster bootstrap (E1) and record bootstrap (E2). Reproduced rows run the official repositories (TGN @d55bbe67, MAGIC "
            "@aa0b647e, CSDI @7f24a436) through thin adapters on the S5 inputs; TGN and MAGIC predict edge existence only, so their edge type and time come "
            "from the shared training-split heuristic. The revision run (stronger candidate ranker, 20 epochs) gave ForenGraph-GEN edge F1 0.210 [0.164, "
            "0.278] against HGT one-shot 0.257 (Holm P = 0.03), R = 0 for all methods (robustness check). Reported values are quoted from the cited paper "
            "and use different data or protocols: they are not ranked against measured values. '-' not applicable.")

def DESC4(S6):
    E1 = S6["e1"]; f = lambda k: E1[k]["all"]["mean"]["edge_f1"] if k in E1 else float("nan")
    best = max([k for k in ("r2_hgt_oneshot", "r2_rgcn", "pub_tgn", "pub_magic") if k in E1], key=f)
    return (f"Table 4 places ForenGraph-GEN beside re-implemented and officially reproduced baselines on identical E1 slots and E2 masks, with reported "
            f"complete-evidence references for context. Read the measured columns across rows; reported rows are context only. On E1, edge F1 is "
            f"{f2(f('main'), 3)} for ForenGraph-GEN against {f2(f(best), 3)} for the best baseline ({E1[best]['name']}), and no method restores findings "
            f"(R at most 0.03). The comparison therefore supports objective O3 - calibrated abstention instead of fabricated evidence - rather than a "
            f"reconstruction advantage (O2).")

def main():
    d = sys.argv[1]; os.makedirs(d, exist_ok=True); S6 = L("s6_summary.json"); build_tables(S6, d); print("tables saved", d)

if __name__ == "__main__":
    main()
