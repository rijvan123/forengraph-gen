# Model card: ForenGraph-GEN reconstructor

*ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction* - Rijvan Beg <rijvan.beg@gmail.com>, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. Code: https://github.com/rijvan123/forengraph-gen · Archive: https://doi.org/10.5281/zenodo.25079281 · MIT licence.

**Model.** Mask- and technique-conditioned graph diffusion over one evidence subgraph: discrete diffusion over
node and edge types and edge existence, Gaussian diffusion over edge times; denoiser = heterogeneous temporal graph
transformer (4 layers, width 128, 8 heads, basis-decomposed relation projections), 2.06 M parameters; trained end to
end with detection and technique heads; K = 10 samples, S = 20 steps in the main runs.

**Intended use.** Research on evidence loss and reconstruction. Every output element is *inferred* and must never be
presented as recovered, acquired or original evidence. Use it with the conformal acceptance test and abstention.

**Measured behaviour (E1, five seeds, 2025-26 test incidents).** Edge F1 0.172 (95% CI 0.142-0.204); heterogeneous
graph transformer 0.214, official TGN 0.106, official MAGIC 0.080. No method regained findings lost to anti-forensic
masks. Robustness run: edge F1 0.210; accepted inferred edges' mean false-insertion rate 0.012 (upper bound 0.020).
Gap and tamper detection ROC-AUC 0.86 (T1685.005) and 0.91 (T1685). Cross-source (D3) conformal calibration breaks
without target-source recalibration.

**Release decision.** The prompt-level rule for this project releases trained reconstruction models only if the
memorisation tests show no record leakage. Membership-inference AUC on E1 was 0.535, 0.497, 0.669, 0.583 and 0.641
for the five seeds (three seeds' 95% CIs lie above 0.5); E3 gave 0.67 (confounded by temporal shift). Leakage cannot
be ruled out, so **trained weights are not released**; the code retrains them (`docs/reproduce.md`). The R0 LightGBM
detectors and per-slot prediction files are also left out.
