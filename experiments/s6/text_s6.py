# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""s6/text_s6.py - text blocks of the S6 record, filled from out/results/s6_summary.json (measured) and the verified
reported values. Writes out/results/s6_text.json. Usage: python3 -I scripts/run.py s6.text_s6"""
import json
import numpy as np
from s5.common import OUT

def f(x, n=3): return "-" if x is None else f"{x:.{n}f}"
def pp(a, b): return f"{100*(a-b):+.1f} percentage points ({100*(a-b)/b:+.0f}% relative)"

def main():
    S = json.load(open(f"{OUT}/results/s6_summary.json")); E1 = S["e1"]; T = S["e1_tests"]; E2 = S.get("e2", {}); G = S.get("gap", {})
    ef = lambda m: E1[m]["all"]["mean"]["edge_f1"]; R = lambda m: E1[m]["all"]["mean"]["R"]; sr = lambda m: E1[m]["slot_roc"]
    ci = lambda m: E1[m]["all"]["ci"]["edge_f1"]
    main_, tg, mg, hgt = ef("main"), ef("pub_tgn"), ef("pub_magic"), ef("r2_hgt_oneshot")
    tt, tm = T["main_vs_pub_tgn_edge_f1"], T["main_vs_pub_magic_edge_f1"]
    c = E2.get("CSDI (official code)"); k = E2.get("kNN (k = 5) recomputed"); s5 = E2.get("S5", {})
    fg = s5.get("recon", {}).get("ForenGraph-GEN", {}); g = s5.get("ForenGraph-GEN_detect", {})
    gm, g5 = G["T1685.005"]["magic_auc_mean"], G["T1685.005"]["s5_auc_mean"]
    TX = {}
    TX["summary"] = [
        f"Two published baselines were reproduced from their official code on the S5 data and protocol, plus a third generative one: TGN (twitter-research/tgn) and MAGIC (FDUDSDE/MAGIC) on the E1 evidence-graph slots, MAGIC also on the S5 gap test, and CSDI (ermongroup/CSDI) on the E2 memory masks. All three ran on the 4-vCPU CPU workspace.",
        f"E1 edge F1 (measured, 5 seeds): ForenGraph-GEN {f(main_)} [{f(ci('main')[0])}, {f(ci('main')[1])}] against official TGN {f(tg)} and official MAGIC {f(mg)}; paired differences {f(tt['diff'])} (Holm P {f(tt['p_holm'],3)}) and {f(tm['diff'])} (Holm P {f(tm['p_holm'],3)}). The re-implemented HGT one-shot tier stays the strongest baseline ({f(hgt)}). No method restores rule-based findings (R at most 0.03 for every method).",
        (f"E2 (measured): official CSDI nRMSE {f(c['nrmse'],2)} and detector PR-AUC at 1% {f(c['prauc1'])}, against ForenGraph-GEN {f(fg.get('nrmse'),2)} / {f(g.get('prauc1_rec'))} and kNN {f(k['nrmse'],2)} / {f(k['prauc1'])}. CSDI has a higher point error than kNN and ForenGraph-GEN but the best downstream detection of the imputers." if c else "E2: CSDI results pending."),
        f"Gap detection (measured): MAGIC's graph-level anomaly rule does not separate degraded from complete incidents (T1685.005 ROC-AUC {f(gm)}), while the ForenGraph-GEN gap/tamper detector reaches {f(g5)}. This supports leading the paper with gap and tamper detection and calibrated abstention.",
        "Table 4 (10 rows, title, notes, description paragraph), Supplementary Table S2 (38 rows: 36 methods from 2018-2026 plus 2 complete-evidence references, each verified) and Fig. 7c (comparison panel) are built. The Reference Verification Log gains S6 columns and 19 new supplementary rows (C200-C218).",
    ]
    TX["scope"] = [
        "Research pass: at least 15 comparable methods from 2021-2026 across provenance analysis, link completion, graph diffusion and imputation (36 found and kept, plus 2 oracle rows).",
        "Verification pass: every row checked against OpenAlex/Crossref (retraction flag), the publisher, proceedings or arXiv page, and, where code is named, the official repository at a pinned commit.",
        "Reproduce at least two published baselines from public code through the git proxy on the same data and protocol: done for TGN and MAGIC (E1), plus CSDI (E2) as the generative baseline. DiGress was not run (see Deviations).",
        "Keep MeMalDet (D2) and the MOTIF LightGBM baseline (D4) as complete-evidence oracle rows: done, with reported values quoted exactly and labelled 'reported'.",
        "Build Table 4 (at most 10 rows), Supplementary Table S2 and the comparison panel of Fig. 7, with titles, notes and description paragraphs (R10): done.",
    ]
    TX["research"] = [
        "The research pass searched four strands: provenance-graph intrusion detection and attack investigation; graph reconstruction, link completion and temporal link prediction; graph generation by diffusion; and missing-data imputation with deep or diffusion models. It kept 36 methods (14 provenance, 10 link completion, 7 graph diffusion, 5 imputation) and the two complete-evidence references. Supplementary Table S2 lists them with venue, identifier, peer-review status, code and dependencies, task, data, headline reported result and four capability flags.",
        "Each row was verified on 10 December 2026. OpenAlex returned a record for 32 of the 34 rows queried by DOI or title, none retracted; the two misses (MirGuard, SGDM) were confirmed on the arXiv abstract page and the PMLR 235 proceedings page. ProvSyn is now published in RAID 2026 (LNCS, DOI 10.1007/978-3-032-42929-2_19). Repository commits were read through the git proxy for KAIROS, ThreaTrace, Flash, OCR-APT, DyGLib, DiGress, TGN, MAGIC and CSDI.",
        "Reported oracle values, verified at source: MeMalDet reaches up to 98.82% accuracy and 98.72% F1 on unseen obfuscated memory samples under temporal splits (publisher abstract; the ScienceDirect and ResearchGate pages returned bot checks and were not bypassed, so the abstract was read from the OpenAlex record of DOI 10.1016/j.cose.2024.103864). MOTIF: LightGBM on EMBER features 0.724 +- 0.021 family accuracy and MalConv2 0.487 +- 0.017, 5-fold stratified cross-validation on 2,964 files from 323 families (arXiv 2111.15031, Table 7); no macro-F1 is reported.",
        "No method in the table reports conformal coverage or abstention for reconstructed evidence. HunterAgent (arXiv 2605.29269, preprint) already reconstructs attack traces under simulated anti-forensics (mean F1 86.1%; path hallucination 61.5% to 6.4%; precision >= 84% at 70% log wiping), so the manuscript must not claim to be first to reconstruct under anti-forensics.",
    ]
    TX["repro_rows"] = [
        ["TGN", "github.com/twitter-research/tgn @d55bbe67", "Workspace Python, PyTorch (CPU)", "memory (GRU), graph attention 1 layer x 2 heads, 10 neighbours, batch 200, Adam 1e-4, 5 epochs, node features 100-d, edge features = 20 edge-type one-hot", "Self-supervised stream loss plus the shared slot loss at the masked window; edge existence -> slot probability; edge type and time from the shared training-split heuristic; times shifted to >= 0 (timestomped events precede t0)", "~15-20 min per epoch for 768 training subgraphs"],
        ["MAGIC", "github.com/FDUDSDE/MAGIC @aa0b647e", "Separate venv: Python 3.11, torch 2.2.1, DGL 2.1.0", "masked graph autoencoder, hidden 64, 3 layers, mask rate 0.5, alpha 3, Adam 1e-3, 5 epochs", "Observed edges + self loops; MAGIC loss plus slot loss on the official edge-reconstruction head; gap test: MAGIC's graph-level kNN anomaly rule (k = 10) on complete vs degraded incidents", "~45-65 s per epoch; gap test ~1-2 min per seed"],
        ["CSDI", "github.com/ermongroup/CSDI @7f24a436", "Workspace Python, PyTorch + linear_attention_transformer", "official CSDI_Physio backbone (55 features x 1 step), 40 epochs, batch 64, Adam 1e-3, 10 samples per case, median as point estimate", "Trained on the S5 E2 fit set (20,000 complete training records); scored on the S5 E2 test masks (20,005 cases)", "~210-270 s per epoch; evaluation in 4 parallel parts"],
    ]
    TX["repro_notes"] = [
        "Adapters touch only input and output formats: the official model classes, losses and samplers are imported unchanged. TGN and MAGIC are link scorers, not generators, so they receive the same candidate slots, edge-type/time heuristic and calibration-tuned threshold as the S5 R2 tier; this is the fairest available protocol and is stated in the Table 4 notes.",
        "Official TGN scores lower than the S5 TGN-style re-implementation on edge F1 (paired difference in Section 5.1). The official model keeps a per-node memory that starts empty on each short masked subgraph, so its memory module adds little here; the S5 re-implementation used a static node encoder. Both are reported.",
    ]
    TX["e1_text"] = [
        f"Against the two officially reproduced baselines ForenGraph-GEN is higher on edge F1: {pp(main_, tg)} over TGN and {pp(main_, mg)} over MAGIC (measured). Against the re-implemented R2 tier it is lower: {pp(main_, hgt)} against HGT one-shot. Slot-level ROC-AUC is {f(sr('main')['auc'])} for ForenGraph-GEN, {f(sr('pub_tgn')['auc'])} for TGN and {f(sr('pub_magic')['auc'])} for MAGIC; TPR at FPR = 1% is {f(sr('main')['tpr_fpr1'])}, {f(sr('pub_tgn')['tpr_fpr1'])} and {f(sr('pub_magic')['tpr_fpr1'])}. MAGIC's slot ROC-AUC is at chance: its masked-feature objective does not rank the deleted edges above other candidates, and its F1 comes mainly from the shared type/time heuristic and threshold.",
        f"No method restores rule-based findings: R is {f(R('main'))} for ForenGraph-GEN, {f(R('pub_tgn'))} for TGN and {f(R('pub_magic'))} for MAGIC, and the largest value of any method is {f(R('r2_rgcn'))} (R-GCN). The comparison therefore does not change the S5 conclusion: reconstruction of anti-forensically removed evidence is not achieved by any compared method on E1, and the contribution is detection, separation of observed and inferred provenance, and calibrated abstention.",
    ]
    TX["e2_text"] = ([
        f"Official CSDI reaches nRMSE {f(c['nrmse'],2)} [{f(c['nrmse_ci'][0],2)}, {f(c['nrmse_ci'][1],2)}] and CRPS {f(c['crps'])}; the S5 CSDI-style re-implementation reached {f(s5['recon']['CSDI-style diffusion']['nrmse'],2)}, ForenGraph-GEN {f(fg['nrmse'],2)} and kNN {f(s5['recon']['kNN (k = 5)']['nrmse'],2)} (all measured). For the downstream detector, PR-AUC at a 1% base rate is {f(c['prauc1'])} with CSDI imputations, {f(g['prauc1_rec'])} with ForenGraph-GEN, {f(k['prauc1'])} with kNN and {f(g['prauc1_full'])} with complete evidence. Official CSDI therefore gives the best downstream detection of any imputer, {pp(c['prauc1'], g['prauc1_rec'])} over ForenGraph-GEN and within {100*(g['prauc1_full']-c['prauc1']):.1f} points of complete evidence, although its point error is higher. A lower point error therefore did not translate into better detection on E2 (an observation, not a tested explanation). ForenGraph-GEN keeps a lower nRMSE and CRPS than official CSDI on E2, but it is not the best memory imputer for detection.",
        f"The kNN baseline recomputed in S6 gives nRMSE {f(k['nrmse'],2)} (S5: {f(s5['recon']['kNN (k = 5)']['nrmse'],2)}), which confirms the masks and scaling match the S5 protocol.",
    ] if c else ["CSDI results pending."])
    TX["gap_text"] = [
        f"MAGIC's graph-level detector, trained on complete training subgraphs and applied to complete and degraded test incidents, stays at or below chance for every technique-based and benign mask family (T1685.005: {f(gm)}; T1685: {f(G['T1685']['magic_auc_mean'])}) and reaches only {f(G['MNAR']['magic_auc_mean'])} for MNAR and {f(G['MCAR']['magic_auc_mean'])} for MCAR. The ForenGraph-GEN gap/tamper detector reaches {f(g5)} on T1685.005 and {f(G['T1685']['s5_auc_mean'])} on T1685 (S5, measured). An unsupervised APT detector looks for anomalous activity; a log with a removed slice still looks benign, so detecting the removal needs the explicit gap features ForenGraph-GEN uses.",
    ]
    TX["fig7c_caption"] = ("Comparison with reproduced and re-implemented baselines on the same data and protocol; sub-panels from left to right. (i) E1 edge F1 over candidate slots for "
        "ForenGraph-GEN, the re-implemented R2 tier (HGT one-shot, R-GCN, GraphMAE-style, TGN-style) and two baselines reproduced from official code "
        "(TGN, MAGIC; hatched), with 95% incident-cluster bootstrap intervals over five seeds. (ii) Recovery ratio R of rule-based ATT&CK v20.1 findings; "
        "no method exceeds 0.03. (iii) True-positive rate at a 1% false-positive rate for edge existence. (iv) E2 memory evidence: precision-recall "
        "area of the fixed malicious-record detector at a 1% base rate after imputation by ForenGraph-GEN, official CSDI (hatched), the S5 CSDI-style "
        "model, kNN and MICE, with complete and degraded evidence as references. All values measured.")
    TX["fig7c_desc"] = ("The panel asks whether published methods, run from their own code under the identical protocol, reconstruct deleted evidence better "
        "than ForenGraph-GEN. Read panels (i) and (iii) for edge recovery, panel (ii) for whether recovered edges restore investigative findings, and panel "
        "(iv) for memory features. ForenGraph-GEN exceeds both reproduced graph baselines but not the re-implemented HGT tier, official CSDI gives "
        "the best memory imputation for detection, and no method restores findings, which supports reporting reconstruction as a negative result and leading with detection and abstention.")
    TX["discussion"] = [
        f"Compared on identical E1 slots, ForenGraph-GEN exceeded the officially reproduced TGN and MAGIC baselines in edge F1 by {pp(main_, tg)} and {pp(main_, mg)}, but trailed the heterogeneous graph transformer tier by {pp(main_, hgt)}. None of the compared methods restored rule-based findings (R at most 0.03), so higher edge recovery did not translate into recovered investigative conclusions. This agrees with the re-evaluation of provenance detectors showing that simpler models often match complex ones on shared benchmarks [Sometimes Simpler is Better, Table S2].",
        f"Provenance detectors such as MAGIC, KAIROS and Flash assume an intact audit stream; MAGIC's graph-level rule did not detect the removal of a log slice (ROC-AUC {f(gm)} for T1685.005), whereas explicit gap features reached {f(g5)}. Reconstruction-oriented work closest to ours either repairs capture gaps deterministically on Linux (IMPROV) or reconstructs traces with an LLM proposer and a symbolic verifier (HunterAgent, reported mean F1 86.1% on its own benchmarks); neither reports calibrated coverage or abstention for inferred evidence, which ForenGraph-GEN provides (mean false-insertion rate 0.012 in the revision run).",
        f"On memory evidence, official CSDI gave the best detection after imputation (PR-AUC at 1% {f(c['prauc1'])} against {f(g['prauc1_rec'])} for ForenGraph-GEN), yet every imputer stayed below the complete-evidence ceiling ({f(g['prauc1_full'])}); the reported MeMalDet accuracy (98.82%) and MOTIF LightGBM family accuracy (0.724) describe complete-evidence, closed-set conditions and are not reachable references for degraded or open-set evidence (E3 temporal open-set kNN accuracy 0.089, measured).",
    ]
    TX["revision"] = [
        "The S5 revision run (stronger LightGBM candidate ranker with recall 0.945, 20 training epochs, five seeds) is the robustness check for the comparison. Measured: ForenGraph-GEN edge F1 0.210 [0.164, 0.278] against HGT one-shot 0.257 (Holm P = 0.03), GraphMAE-style 0.239, R-GCN 0.230 and TGN-style 0.120; R = 0 for every method; P5 (false-insertion bound) and P2b (end-to-end vs two-stage path recall, +0.022 [0.001, 0.048], P = 0.044) now pass.",
        "The ranking of ForenGraph-GEN against the graph baselines is therefore stable across candidate rules and training length: it beats the TGN family, trails HGT, and no method recovers findings. The official TGN and MAGIC baselines were run on the main S5 slots only; the revision slots were not re-run for them because the conclusion does not depend on it.",
    ]
    TX["refs"] = [
        "Supplementary Table S2 holds 38 rows. Twenty-one S1 candidates are used at S6 (Table 4 or Table S2), each re-checked on 10 December 2026. Nineteen methods not in the S1 log were added as C200-C218 with status 'new at S6' and the reference type 'Supplementary (Table S2)'. They are cited only in the supplement and do not count against the main 69-item list unless S7 promotes one. S8 trims the main list to 65 or fewer and adds full author lists for the supplementary rows.",
        "Table 4 cites eight candidates: C142 (HGT), C059 (link-prediction review, for R-GCN), C052 (DGNN survey, for TGN; TGN has no peer-reviewed version), C154 (MAGIC), C141 (CSDI), C143 (HunterAgent), C127 (MeMalDet) and C128 (MOTIF).",
    ]
    TX["deviations"] = [
        "DiGress was not reproduced. Its dense all-pairs denoiser needs about 55 min per 2,000-node subgraph on this CPU (S0 measurement), which would take weeks for the test set, and its code also needs PyG and graph-tool. CSDI was run as the generative baseline instead, as the prompt allows.",
        "KAIROS, Flash, ThreaTrace and OCR-APT were not reproduced. They need PyG extension wheels from data.pyg.org, which is blocked in the workspace, and DARPA-scale preprocessing that does not fit Windows event-log graphs. Under the host rule nothing was mirrored or routed around; they are listed with their reported values in Table S2.",
        "TGN and MAGIC score edge existence only. They share the S5 heuristic for edge type and time, the candidate slots and the calibration-tuned threshold. Their F1 therefore measures slot ranking under the same downstream rules.",
        "Official TGN's memory buffers depend on the number of nodes and are not saved in checkpoints. The model is evaluated with a fresh memory per subgraph, as in its own inductive setting.",
        "Reported rows (HunterAgent, MeMalDet, MOTIF) use different data and protocols and are not ranked against measured rows.",
        "The ScienceDirect and ResearchGate pages for MeMalDet showed bot checks and were not bypassed. The abstract came from OpenAlex, and only the abstract figures are quoted.",
    ]
    TX["files"] = [
        "S6_record_10-Dec-2026.docx (this record)",
        "Table4_comparison_state_of_the_art.docx/.csv; TableS2_comparable_methods.docx/.csv",
        "S6_figures/: Fig7c_comparison_panel (PDF, EPS, PNG, TIFF) and Fig7_degradation_reconstruction_comparison_S6 (rebuilt Fig. 7 with the reproduced baselines)",
        "S6_Reference_Verification_Log_10-Dec-2026.csv (S1 log with S6 columns plus C200-C218)",
        "s6_comparative.zip: adapters, analysis, figure, table and record scripts, logs, s6_summary.json, research notes and report, SHA-256 manifest. Model checkpoints are kept in the workspace and are not packaged.",
    ]
    json.dump(TX, open(f"{OUT}/results/s6_text.json", "w"), indent=1)
    print("text saved")

if __name__ == "__main__":
    main()
