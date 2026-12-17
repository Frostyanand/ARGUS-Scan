# ARGUS Diabetic Retinopathy Grading — Demo Benchmark Report

**Model Version:** `dr-v2.0.0-demo` | **Members Loaded:** m1_dinov3_f0, m2_convnext_f0, m2_convnext_f1, m3_effnet_f0, m3_effnet_f1
**Calibration Hash:** `sha256:21d458d7d7d8ea878d108ee93e03fca1dfed0d9cf084a46cb7b0a085b8daa478`
**Thresholds (fitted on Set C):** `tau_q=0.2309`, `t_ref=0.7393`, `t_vt=0.1831`, `sigma_thr=0.4983`, `ood_thr=32.0572`, Stacker Active: `True`

## Gate 1 — IQA (Unseen EyeQ)
- Accuracy: **0.9139** (Gate >= 0.85) | Reject Recall: **0.8782** (Gate >= 0.85)

## Main Cohort Benchmarks (Frozen Thresholds)
| Cohort | N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ t_ref | Spec @ t_ref | ECE | Abstain % | G4 Auto-Clear |
|---|---|---|---|---|---|---|---|---|
| int_test | 8899 | 0.883 (0.873–0.892) | 0.972 (0.968–0.976) | 0.729 | 0.984 | 0.031 | 13.0% | 3/445 |
| int_EyePACS | 4389 | 0.834 (0.814–0.855) | 0.967 (0.958–0.975) | 0.681 | 0.989 | 0.009 | 11.2% | 2/107 |
| int_DDR | 3599 | 0.891 (0.879–0.904) | 0.980 (0.976–0.984) | 0.711 | 0.993 | 0.079 | 15.5% | 1/275 |
| int_APTOS | 515 | 0.922 (0.902–0.941) | 0.973 (0.961–0.984) | 0.863 | 0.926 | 0.044 | 12.2% | 0/43 |
| int_DeepDRiD | 396 | 0.907 (0.855–0.944) | 0.988 (0.976–0.996) | 0.963 | 0.919 | 0.066 | 13.2% | 0/20 |
| Messidor-2 | 1726 | 0.871 (0.853–0.887) | 0.985 (0.980–0.989) | 0.844 | 0.979 | 0.043 | 20.6% | 0/35 |
| Messidor-2_noDME | 1726 | 0.871 (0.853–0.888) | 0.983 (0.977–0.988) | 0.844 | 0.975 | 0.043 | 20.6% | 0/35 |
| IDRiD | 508 | 0.820 (0.788–0.849) | 0.976 (0.964–0.985) | 0.881 | 0.963 | 0.044 | 24.0% | 0/62 |
| IDRiD_noDME | 508 | 0.820 (0.787–0.849) | 0.976 (0.965–0.985) | 0.881 | 0.963 | 0.044 | 24.0% | 0/62 |

## Additional Safety & Shortcut Audits
- **Messidor-2 2-Half Site Recalibration Sim:** AUROC=0.985, Sens=0.911, Spec=0.956
- **M1 Embedding Linear Probe (dataset identity on int_test):** Accuracy = 0.7929
- **Grad-CAM DDR Lesion Energy:** 0.0363 vs random baseline 0.0114 (3.18x enrichment)
- **DDR Lesion Occlusion Test (n=203):** lesion fill score drop = +0.2428 vs control mask drop = -0.0402
- **Synthetic Cataract Blur Stress Test:**
  - `sigma=0.0`: IQA Rejected = 8.8%, Silent rDR Miss = 5.0%
  - `sigma=2.0`: IQA Rejected = 16.0%, Silent rDR Miss = 12.4%
  - `sigma=4.0`: IQA Rejected = 71.8%, Silent rDR Miss = 7.5%
  - `sigma=8.0`: IQA Rejected = 100.0%, Silent rDR Miss = 0.0%