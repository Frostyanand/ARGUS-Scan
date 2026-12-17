# ARGUS Diabetic Retinopathy Grading — Demo Benchmark Report

**Model Version:** `dr-v1.0.0-demo` | **Members Loaded:** m1_dinov3_f0, m2_convnext_f0, m2_convnext_f1, m3_effnet_f0
**Calibration Hash:** `sha256:51e8a2ef3c7b6c06a990bd6853c5fc6f4ade66fbf3f6236067dd4a742833526f`
**Thresholds (fitted on Set C):** `tau_q=0.2309`, `t_ref=0.7508`, `t_vt=0.1025`, `sigma_thr=0.7433`, `ood_thr=14.8558`, Stacker Active: `True`

## Gate 1 — IQA (Unseen EyeQ)
- Accuracy: **0.9139** (Gate >= 0.85) | Reject Recall: **0.8782** (Gate >= 0.85)

## Main Cohort Benchmarks (Frozen Thresholds)
| Cohort | N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ t_ref | Spec @ t_ref | ECE | Abstain % | G4 Auto-Clear |
|---|---|---|---|---|---|---|---|---|
| int_test | 8899 | 0.869 (0.859–0.878) | 0.968 (0.964–0.972) | 0.707 | 0.984 | 0.028 | 39.4% | 1/445 |
| int_EyePACS | 4389 | 0.829 (0.807–0.850) | 0.964 (0.955–0.973) | 0.684 | 0.988 | 0.015 | 32.8% | 1/107 |
| int_DDR | 3599 | 0.867 (0.853–0.880) | 0.974 (0.969–0.979) | 0.673 | 0.993 | 0.079 | 44.3% | 0/275 |
| int_APTOS | 515 | 0.916 (0.897–0.934) | 0.977 (0.966–0.987) | 0.849 | 0.929 | 0.053 | 48.9% | 0/43 |
| int_DeepDRiD | 396 | 0.905 (0.855–0.942) | 0.988 (0.975–0.996) | 0.957 | 0.906 | 0.074 | 64.0% | 0/20 |
| Messidor-2 | 1726 | 0.860 (0.839–0.879) | 0.983 (0.977–0.988) | 0.859 | 0.967 | 0.060 | 58.4% | 0/35 |
| Messidor-2_noDME | 1726 | 0.860 (0.842–0.879) | 0.982 (0.975–0.987) | 0.857 | 0.961 | 0.061 | 58.4% | 0/35 |
| IDRiD | 508 | 0.812 (0.779–0.844) | 0.969 (0.956–0.981) | 0.847 | 0.979 | 0.044 | 79.7% | 0/62 |
| IDRiD_noDME | 508 | 0.812 (0.776–0.846) | 0.969 (0.957–0.980) | 0.847 | 0.979 | 0.044 | 79.7% | 0/62 |

## Additional Safety & Shortcut Audits
- **Messidor-2 2-Half Site Recalibration Sim:** AUROC=0.983, Sens=0.901, Spec=0.951
- **M1 Embedding Linear Probe (dataset identity on int_test):** Accuracy = 0.8083
- **Grad-CAM DDR Lesion Energy:** 0.0365 vs random baseline 0.0114 (3.20x enrichment)
- **Synthetic Cataract Blur Stress Test:**
  - `sigma=0.0`: IQA Rejected = 8.8%, Silent rDR Miss = 7.5%
  - `sigma=2.0`: IQA Rejected = 16.0%, Silent rDR Miss = 14.3%
  - `sigma=4.0`: IQA Rejected = 71.8%, Silent rDR Miss = 6.8%
  - `sigma=8.0`: IQA Rejected = 100.0%, Silent rDR Miss = 0.0%