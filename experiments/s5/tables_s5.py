# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s5/tables_s5.py - Tables 2 and 3 (editable Word tables, colour-free, title above, notes below) plus CSV copies
and Supplementary Table S6 (per-period results). Numbers are read from the S5 result files ('measured'); Table 2's
dataset facts come from the S4 Data Provenance Log ('measured' at S4). Usage: python3 -I scripts/run.py s5.tables_s5 <out_dir>"""
import csv, json, os, sys
import numpy as np
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT
from s5.common import OUT
from s5.analyze_e1 import NAMES

R = lambda p: json.load(open(f"{OUT}/results/{p}")) if os.path.exists(f"{OUT}/results/{p}") else None
def f2(v, d=2): return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
def ci(v, c, d=2): return f"{f2(v, d)} [{f2(c[0], d)}, {f2(c[1], d)}]" if c else f2(v, d)
def fp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)): return "n/a"
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"

def new_doc(landscape=False):
    d = Document(); st = d.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(8)
    s = d.sections[0]
    if landscape: s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(1.8)
    d.core_properties.author = "Rijvan Beg"; return d

def table(d, head, rows, size=7.5):
    t = d.add_table(rows=1, cols=len(head)); t.style = "Table Grid"
    for i, h in enumerate(head):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
    for row in rows:
        cs = t.add_row().cells
        for i, v in enumerate(row):
            cs[i].text = ""; r = cs[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    return t

def para(d, text, bold_lead=None, size=8):
    p = d.add_paragraph()
    if bold_lead: r = p.add_run(bold_lead); r.bold = True; r.font.size = Pt(size)
    r = p.add_run(text); r.font.size = Pt(size); return p

def write_csv(path, head, rows):
    with open(path, "w", newline="") as fh: w = csv.writer(fh); w.writerow(head); w.writerows(rows)

TABLE2_HEAD = ["Dataset (modality)", "Version / commit", "Licence", "Records used", "Split (by first event time)", "Base rate", "Mask families and rates"]
def table2_rows():
    return [
        ["D1 Splunk attack_data (E1, Windows event logs)", "6bb3c1b8aaf0 (7 Dec 2026)", "Apache-2.0", "837 incident graphs; 5.40 M events, 99.85% mapped",
         "train < 2023-07 (494); val (64); calibration 2024 (115); test 2025-26 (164); 6 replays held out", "evidence-destroying 15/3/8/10 (train/val/cal/test)",
         "MCAR, MAR, MNAR at 0.1-0.9; T1685.005 (+ keep-clear variant), T1685.001, T1685, T1690, T1070.004, T1070.006 (simulated), 4 benign-loss at 0.5"],
        ["D3 OTRF Security-Datasets (E1, cross-source)", "d9d40ef1", "MIT", "114 host graphs; 0.79 M events, 89.42% mapped", "test only (never trained on)", "n/a (all attack recordings)", "as D1"],
        ["D5 PROVCON (E1, external attack paths)", "57e38a58 (10 May 2025)", "CC BY 4.0 (portal); analysed in place, not redistributed", "11 host graphs; 15 annotated Windows attack steps",
         "test only", "n/a", "step-erased (Sysmon window +-60 s of the step) and MCAR 0.5"],
        ["D2 MemMal-D2024 (E2, memory-forensic records)", "c0504581", "Apache-2.0", "57,596 records (572 duplicates dropped); 9 plugin groups, 55 features",
         "train <= 2018 (13,333; latest 20% = calibration 3,307); test 2019-21 (40,956; 4,000 stratified evaluated x 5 masks)", "49.3% malicious; scored at 1% by re-weighting",
         "group loss, T1014, T1055, T1055.012, T1564"],
        ["D4 MOTIF (E3, PE structure graphs)", "68525d48 (dataset/ only)", "BAPL v1.0", "3,095 files, 454 family labels, 46,069 nodes",
         "train <= 2017 (1,323); calibration 2018 (516); test 2019-21 (1,256; 943 from unseen families)", "open-set 75.1% of test files", "group loss, T1027.002, T1027, header tampering"],
    ]

def table3(S, E23, U):
    rows = []; M = S["methods"]; T = S.get("tests_main_vs_baselines", {})
    def e1row(m, tier, ref=None):
        a = M[m]["all"]; mn = a["mean"]; c = a["ci"]
        test = T.get(f"main_vs_{m}_edge_f1") if m != "main" else None
        pv = fp(test["p_holm"]) if test else ("ref." if m in ("main", "main_ep2") else "")
        if ref and m != ref and S.get("P3", {}).get("ablation_drops", {}).get(m): pv = fp(S["P3"]["ablation_drops"][m]["p_holm"])
        return [tier, NAMES[m], ci(mn["edge_f1"], c.get("edge_f1")), f2(mn["mrr"]), f2(mn["time_mae_s_median"], 1), f2(mn["crps"]),
                ci(mn["R"], c.get("R")), f2(mn["fir_pooled"]), f"{f2(mn.get('path_recall_thr'))} / {f2(mn.get('path_f1_thr'))}", pv]
    for m, tier in (("main", "E1 proposed"), ("r2_hgt_oneshot", "E1 R2"), ("r2_rgcn", "E1 R2"), ("r2_tgn", "E1 R2"), ("r2_graphmae", "E1 R2"),
                    ("r1_cn", "E1 R1"), ("r1_aa", "E1 R1"), ("r1_lastseen", "E1 R1")):
        if m in M: rows.append(e1row(m, tier))
    for m in ("main_ep2", "abl_two_stage", "abl_lambda1", "abl_no_time", "abl_no_hetero", "abl_no_cond", "abl_no_crosschan"):
        if m in M: rows.append(e1row(m, "E1 ablation", ref="main_ep2"))
    if E23:
        r2 = E23["E2"]["recon"]
        for name in ("ForenGraph-GEN", "CSDI-style diffusion", "MICE", "kNN (k = 5)", "train mean"):
            if name not in r2: continue
            v = r2[name]; det = None
            if name == "ForenGraph-GEN":
                sd = list(E23["E2"]["seeds"].values()); det = f"PR-AUC@1% {np.mean([s['prauc1_rec'] for s in sd]):.3f} (degraded {np.mean([s['prauc1_deg'] for s in sd]):.3f}, complete {np.mean([s['prauc1_full'] for s in sd]):.3f}); R {f2(np.mean([s['R_prauc1'] for s in sd]))}"
                pv = fp(r2.get("vs_best", {}).get("paired_boot_diff_mse", {}).get("p_boot"))
            else:
                dd = E23["E2"]["detect"].get(name, {}); det = f"PR-AUC@1% {f2(dd.get('prauc1'), 3)}"; pv = ""
            rows.append(["E2 memory", name, f"nRMSE {ci(v['nrmse'], v.get('nrmse_ci'))}", "", "", f2(v["crps"]), det, "", "", pv])
        r3 = E23["E3"]["recon"]; sd3 = list(E23["E3"]["seeds"].values())
        for name in ("ForenGraph-GEN", "kNN (k = 5 files)", "train mean"):
            if name not in r3: continue
            v = r3[name]
            det = (f"kNN family acc. {np.mean([s['acc_rec'] for s in sd3]):.3f} (degraded {np.mean([s['acc_deg'] for s in sd3]):.3f}, complete {np.mean([s['acc_full'] for s in sd3]):.3f}); R undefined (complete = degraded)"
                   if name == "ForenGraph-GEN" else "")
            cov = f"{np.mean([s['conformal']['coverage_known'] for s in sd3]):.3f}" if name == "ForenGraph-GEN" else ""
            rows.append(["E3 PE", name, f"nRMSE {ci(v['nrmse'], v.get('nrmse_ci'))}", "", "", "", det, "", cov, ""])
    head = ["Tier", "Method", "Edge F1 [95% CI] / nRMSE", "MRR", "Edge-time error (s, median)", "CRPS", "Recovery ratio R [95% CI] / downstream", "FIR (pooled)", "Attack-path recall / F1 (E1); coverage (E3)", "Holm P vs ForenGraph-GEN"]
    return head, rows

def main():
    d_out = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/tables"; os.makedirs(d_out, exist_ok=True)
    S = R("summary.json"); E23 = R("e23.json"); U = R("e1_uq.json")
    # Table 2
    d = new_doc(landscape=True)
    para(d, " Datasets, provenance, splits and mask protocols.", bold_lead="Table 2.")
    table(d, TABLE2_HEAD, table2_rows())
    para(d, "Notes: versions are repository commits read at acquisition (S4, 9 December 2026); every file is SHA-256 hashed in the Data Provenance Log and in the signed evidence ledger. "
            "Splits follow the first event time of each incident (D1) or the year of first appearance (D2, D4), so every test item post-dates every training item. Base rates for D1 count "
            "evidence-destroying incidents. ATT&CK identifiers are v20.1; T1070.006 (timestomping) is simulated by shifting file-event times. MCAR, missing completely at random; MAR, missing at random; MNAR, missing not at random.", size=7)
    d.save(f"{d_out}/Table2_datasets_splits_masks.docx"); write_csv(f"{d_out}/Table2_datasets_splits_masks.csv", TABLE2_HEAD, table2_rows())
    # Table 3
    head, rows = table3(S, E23, U)
    d = new_doc(landscape=True)
    para(d, " Main results for every tier and every ablation on the temporal test (2025-26), five seeds.", bold_lead="Table 3.")
    table(d, head, rows, size=7)
    p4 = S.get("P4", {}); p5 = S.get("P5") or {}
    para(d, "Notes: E1 values pool the 26 mask settings over 134 test incidents (ablations: the 2 ablation settings per incident; ablations train for 2 epochs and sample K = 5, "
            "so they are compared with ForenGraph-GEN at 2 epochs). Edge F1 at the threshold that maximises F1 on the 2024 calibration split, on the S2 candidate slots; "
            "edge-time error over correctly predicted edges; CRPS on the normalised log-time scale; R = recovery ratio of rule-based ATT&CK v20.1 findings (equation (22)); "
            "FIR = false-insertion rate of conformally accepted edges (BH, phi = 0.05). 95% CIs from 2,000 incident-cluster bootstrap resamples; P values from the paired "
            "cluster bootstrap, Holm-corrected within each family (baselines; ablations). "
            f"Type-set coverage (alpha = 0.10): {f2(p4.get('within_period_state_all'), 3)} within period and {f2(p4.get('shift_state_edge'), 3)} on edge slots under the 2024-to-2025/26 shift; "
            f"mean per-incident FIR {f2(p5.get('mean_fir'), 3)} (upper 95% bound {f2(p5.get('upper95'), 3)}). E2: nRMSE in training standard deviations on masked or flagged plugin groups; "
            "downstream = LightGBM malicious-record detection. E3: nRMSE on masked or tampered PE nodes; downstream = kNN family attribution on files of seen families; coverage = "
            "LAC family-set coverage on seen families. All values measured.", size=7)
    d.save(f"{d_out}/Table3_main_results_ablations.docx"); write_csv(f"{d_out}/Table3_main_results_ablations.csv", head, rows)
    # Supplementary Table S6: per-period results
    dec = S.get("decay", {}); ps = [p for p in dec if not p.startswith("AUT") and p != "na"]
    h6 = ["Period", "Incidents", "Examples", "Edge F1", "Finding F1 degraded", "Finding F1 reconstructed"]
    r6 = [[p, dec[p]["incidents"], dec[p]["n"], f2(dec[p]["edge_f1"], 3), f2(dec[p]["finding_f1_deg"], 3), f2(dec[p]["finding_f1_rec"], 3)] for p in ps]
    d = new_doc(); para(d, " Per-period results of ForenGraph-GEN on the temporal test (five seeds).", bold_lead="Supplementary Table S6."); table(d, h6, r6)
    d.save(f"{d_out}/TableS6_per_period.docx"); write_csv(f"{d_out}/TableS6_per_period.csv", h6, r6)
    print("tables saved", d_out, flush=True)

if __name__ == "__main__":
    main()
