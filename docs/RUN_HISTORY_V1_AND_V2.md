# ARGUS-Scan Training & Benchmark History: v1 -> v2

This document preserves the complete architecture, training configuration, diagnostic findings, and benchmark results for **v1 (`dr-v1.0.0-demo`)** alongside the upgraded **v2 (`dr-v2.0.0-demo`)** release.

---

## 1. Version 1 (`dr-v1.0.0-demo`) — Initial Overnight Baseline

### What Was Built in v1
- **Pipeline & Preprocessing:**
  - Ingested EyePACS, APTOS 2019, DDR, DeepDRiD, Messidor-2, IDRiD, and EyeQ into a 512px FOV-cropped cache (`dr/cache_512`) with patient-grouped splits, 5-band MIH + dHash256 + DINOv2-B deduplication, and `QuotaBalancedDDPSampler`.
  - **Gate 1 (IQA):** `convnext_tiny` classifier trained on EyeQ (`good`, `usable`, `reject`) to block ungradable/blurry/artifact captures before grading.
  - **Stage A / B Grader Architecture:** Multi-task `DRGraderModel` (`GeM` / `ViTCLSPatchPool` + continuous regression head `s_hat` + 5-class CORN ordinal logits `ord_logits`).
  - **Stage C Meta-Stacker & Uncertainty:** LightGBM meta-stacker fusing per-model predictions + image-level metadata/paired-eye context, calibrated with per-model ordinal temperature scaling (`T_ord`), Platt `p_referable` / `p_vtdr`, Adaptive Conformal Prediction Sets (APS), inter-architecture dispersion (`sigma_s`), and `M1` Mahalanobis OOD distance.
- **v1 Models Trained (4 models across 4 parallel Kaggle 2x T4 kernels):**
  - `iqa_ema.pt` (Gate 1 IQA)
  - `m1_dinov3_f0` (`vit_large_patch16_dinov3.lvd1689m`, 384px, fold 0)
  - `m2_convnext_f0` (`convnext_base.fb_in22k_ft_in1k_384`, 512px, fold 0)
  - `m2_convnext_f1` (`convnext_base.fb_in22k_ft_in1k_384`, 512px, fold 1)
  - `m3_effnet_f0` (`tf_efficientnetv2_m.in21k_ft_in1k`, 512px, fold 0)

### v1 Per-Model & Gate 1 Performance
- **Gate 1 IQA (Unseen EyeQ, `n = 6,957`):** Accuracy = **0.9139** (Gate >= 0.85), Reject Recall = **0.8782** (Gate >= 0.85).
- **Per-Model Evaluation (from v1 diagnostic audit):**
  - `m1_dinov3_f0`: `int_test` QWK = `0.486`, rDR AUROC = `0.866` | `Messidor-2` QWK = `0.399`, rDR AUROC = `0.874` *(under-trained)*
  - `m2_convnext_f0`: `int_test` QWK = `0.826`, rDR AUROC = `0.950` | `Messidor-2` QWK = `0.817`, rDR AUROC = `0.973`
  - `m2_convnext_f1`: `int_test` QWK = `0.880`, rDR AUROC = `0.969` | `Messidor-2` QWK = `0.801`, rDR AUROC = `0.972`
  - `m3_effnet_f0`: `int_test` QWK = `0.842`, rDR AUROC = `0.955` | `Messidor-2` QWK = `0.829`, rDR AUROC = `0.976`

### v1 Ensemble Calibration & Thresholds (`dr-v1.0.0-demo`)
- **Calibration Hash:** `sha256:51e8a2ef3c7b6c06a990bd6853c5fc6f4ade66fbf3f6236067dd4a742833526f`
- **Temperatures (`T_ord`):** `m1_dinov3_f0 = 0.5680`, `m2_convnext_f0 = 0.7252`, `m2_convnext_f1 = 0.9388`, `m3_effnet_f0 = 0.9877`
- **Thresholds (fitted on Set C):** `tau_q = 0.2309`, `t_ref = 0.7508`, `t_vt = 0.1025`, `aps_q_hat = 0.9334`, `sigma_thr = 0.7433`, `ood_thr = 14.8558`
- **Stage C Stacker Gate:** `passed = True` (`paired_qwk`: `0.7191 -> 0.8163`, `+0.0972`; `paired_auc`: `0.9444 -> 0.9520`, `+0.0076`; `single_qwk`: `0.8576 -> 0.9119`)

### v1 Cohort Benchmarks (Frozen Thresholds)
| Cohort | N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ `t_ref` | Spec @ `t_ref` | ECE | Abstain % | G4 Auto-Clear |
|---|---:|---|---|---|---|---|---|---|
| `int_test` | 8899 | 0.869 (0.859–0.878) | 0.968 (0.964–0.972) | 0.707 | 0.984 | 0.028 | 39.4% | 1/445 |
| `int_EyePACS` | 4389 | 0.829 (0.807–0.850) | 0.964 (0.955–0.973) | 0.684 | 0.988 | 0.015 | 32.8% | 1/107 |
| `int_DDR` | 3599 | 0.867 (0.853–0.880) | 0.974 (0.969–0.979) | 0.673 | 0.993 | 0.079 | 44.3% | 0/275 |
| `int_APTOS` | 515 | 0.916 (0.897–0.934) | 0.977 (0.966–0.987) | 0.849 | 0.929 | 0.053 | 48.9% | 0/43 |
| `int_DeepDRiD` | 396 | 0.905 (0.855–0.942) | 0.988 (0.975–0.996) | 0.957 | 0.906 | 0.074 | 64.0% | 0/20 |
| `Messidor-2` | 1726 | 0.860 (0.839–0.879) | 0.983 (0.977–0.988) | 0.859 | 0.967 | 0.060 | 58.4% | 0/35 |
| `Messidor-2_noDME` | 1726 | 0.860 (0.842–0.879) | 0.982 (0.975–0.987) | 0.857 | 0.961 | 0.061 | 58.4% | 0/35 |
| `IDRiD` | 508 | 0.812 (0.779–0.844) | 0.969 (0.956–0.981) | 0.847 | 0.979 | 0.044 | 79.7% | 0/62 |
| `IDRiD_noDME` | 508 | 0.812 (0.776–0.846) | 0.969 (0.957–0.980) | 0.847 | 0.979 | 0.044 | 79.7% | 0/62 |

- **v1 Additional Safety Audits:**
  - Messidor-2 2-Half Site Recalibration Sim: `AUROC = 0.983`, `Sens = 0.901`, `Spec = 0.951`
  - M1 Embedding Linear Probe (dataset identity on `int_test`): `0.8083`
  - Grad-CAM DDR Lesion Energy (`n = 222`): `0.0365` vs `0.0114` random (`3.20x` enrichment)
  - Blur Stress Test (`sigma = 0 / 2 / 4 / 8`): IQA Reject `8.8% / 16.0% / 71.8% / 100.0%`; Silent rDR Miss `7.5% / 14.3% / 6.8% / 0.0%`

### Diagnosed v1 Gaps
1. **M1 (`DINOv3-L`) EMA Cold-Start & Speed Bottleneck:** Fixed `0.9995` EMA decay averaged ~1,250 steps with untrained head weights (`0.9995^1250 = 0.535`), dragging weights toward random initialization (`0.486` QWK).
2. **Over-Conservative Abstention (`39.4%–79.7%`):** Under-trained `M1` inflated inter-model dispersion and wide Conformal APS boundary uncertainty (`aps_q_hat = 0.9334`).
3. **Domain-Skewed `t_ref` Calibration:** Set C was heavily `DDR`-dominated without domain balancing.
4. **Missing Causal Occlusion Audit & Live GPU UI:** Master Plan Part J.5 lesion occlusion test was not yet implemented, and there was no local RTX 4050 live inference server.

---

## 2. Version 2 (`dr-v2.0.0-demo`) — Upgraded 5-Model Ensemble & Calibration

### What Changed in v2
1. **Fixed `M1` (`DINOv3-L`) Training (`dr/src/dr/train/train_grader.py`):**
   - Implemented `WarmupModelEma` (step-dependent decay ramp so early random steps are discarded quickly).
   - Added `--freeze_bottom_blocks 12` (`160` bottom tensors frozen, `164` trainable) and `--layer_decay 0.80` with `epoch_size=24000`, enabling 4 full Stage A epochs within the Kaggle T4 window.
2. **Resumed CNNs + Added 5th Ensemble Member (`m3_effnet_f1`):**
   - Resumed `m2_convnext_f0` and `m3_effnet_f0` from v1 EMA checkpoints (`--resume_ckpt`, `--resume_lr_scale 0.5`) and ran Stage B Noise Audit fine-tuning (`EyePACS` down-weighted `7.39%`/`6.86%`, `APTOS` `4.06%`/`2.30%`). Both passed Gate 4 (`0.8872 >= 0.8869` and `0.8810 >= 0.8795`).
   - Retained intact v1 `m2_convnext_f1` (`k4`) and trained a new 5th member `m3_effnet_f1` (`k4_m3_f1`, fold 1).
3. **Post-Ensemble Calibration & Abstention Budget Search (`dr/src/dr/infer/calibrate.py`, `report.py`):**
   - Added `apply_temperature_probs` and `fit_ensemble_temperature` (`ens_temperature = 0.8199`).
   - Balanced Set C 50/50 between `DDR` and `DeepDRiD` when fitting `t_ref` (`min_sens=0.93`, `min_wilson_lb=0.88`), and searched APS / dispersion thresholds under a `<= 10%` Set C abstention budget.
4. **Causal Lesion Occlusion Audit (`dr/src/dr/eval/gradcam_audit.py`):**
   - Implemented Part J.5 occlusion test on DDR segmentation masks (`grade >= 2`, `n = 203`), comparing probability drop when masking ground-truth lesions (`gt_m > 0`) with FOV-mean fill vs. a 180-degree rotated control mask (`np.rot90(gt_m, 2)`).
5. **Local RTX 4050 Live Web UI (`dr/src/dr/infer/ui_server.py`):**
   - Built FastAPI + React/HTML local workstation server loading `iqa_ema.pt` + all 5 DR models in FP32 with `torch.amp.autocast("cuda", dtype=torch.float16)`, non-blocking startup, 8-view dihedral TTA, Grad-CAM overlays, and ~1.5s warmed GPU latency.

### v2 Per-Model Training & 8-View TTA OOF Results
| Member | Stage A Epochs | Stage B Epochs | Gate 4 Result | Final 8-View TTA OOF |
|---|---:|---:|---|---|
| `m1_dinov3_f0` | 4 (24k/ep) | 0 (budget guard) | Kept Stage A EMA (`0.8674`) | **macroQWK `0.8736`**, poolQWK `0.8118`, rDR AUC `0.9516` |
| `m2_convnext_f0` | 4 (resumed) | 1 | **PASSED** (`0.8872 >= 0.8869`) | **macroQWK `0.8867`**, poolQWK `0.8389`, rDR AUC `0.9603` |
| `m2_convnext_f1` | 4 (v1 intact) | 0 | Kept Stage A EMA (`0.8663`) | `int_test` QWK `0.880` / rDR AUC `0.969` |
| `m3_effnet_f0` | 3 (resumed) | 1 | **PASSED** (`0.8810 >= 0.8795`) | **macroQWK `0.8832`**, poolQWK `0.8328`, rDR AUC `0.9539` |
| `m3_effnet_f1` | 4 (new fold 1) | 0 (budget guard) | Kept Stage A EMA (`0.8471`) | **macroQWK `0.8545`**, poolQWK `0.8149`, rDR AUC `0.9492` |

### v2 Ensemble Calibration & Thresholds (`dr-v2.0.0-demo`)
- **Calibration Hash:** `sha256:21d458d7d7d8ea878d108ee93e03fca1dfed0d9cf084a46cb7b0a085b8daa478`
- **Temperatures (`T_ord`):** `m1_dinov3_f0 = 0.8128`, `m2_convnext_f0 = 1.0613`, `m2_convnext_f1 = 0.9388`, `m3_effnet_f0 = 1.1848`, `m3_effnet_f1 = 1.0689`; **`ens_temperature = 0.8199`**
- **Thresholds (fitted on Set C):** `tau_q = 0.2309`, `t_ref = 0.7393`, `t_vt = 0.1831`, `aps_q_hat = 0.7999`, `sigma_thr = 0.4983`, `ood_thr = 32.0572`
- **Stage C Stacker Gate:** `passed = True` (`paired_qwk`: `0.8166 -> 0.8390`, `+0.0224`; `paired_auc`: `0.9568 -> 0.9640`, `+0.0072`; `single_qwk`: `0.9292 -> 0.9289`)

### v2 Cohort Benchmarks (Frozen Thresholds)
| Cohort | N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ `t_ref` | Spec @ `t_ref` | ECE | Abstain % | Non-Abstained QWK / Sens | G4 Auto-Clear |
|---|---:|---|---|---|---|---|---|---|---|
| `C` (cal) | 2839 | 0.929 | 0.992 | 0.920 | 0.970 | 0.011 | **9.1%** | 0.943 / 0.988 | 6/202 |
| `int_test` | 8899 | **0.883** (0.873–0.892) | **0.972** (0.968–0.976) | 0.729 *(0.931 @ 90% spec)* | 0.984 | 0.031 | **13.0%** | 0.913 / 0.880 | 3/445 |
| `int_EyePACS` | 4389 | 0.834 (0.814–0.855) | 0.967 (0.958–0.975) | 0.681 | 0.989 | 0.009 | 11.2% | 0.876 / 0.849 | 2/107 |
| `int_DDR` | 3599 | 0.891 (0.879–0.904) | 0.980 (0.976–0.984) | 0.711 | 0.993 | 0.079 | 15.5% | 0.916 / 0.862 | 1/275 |
| `int_APTOS` | 515 | 0.922 (0.902–0.941) | 0.973 (0.961–0.984) | 0.863 | 0.926 | 0.044 | 12.2% | 0.940 / 0.994 | 0/43 |
| `int_DeepDRiD` | 396 | 0.907 (0.855–0.944) | 0.988 (0.976–0.996) | 0.963 | 0.919 | 0.066 | 13.2% | 0.960 / 0.987 | 0/20 |
| `Messidor-2` | 1726 | **0.871** (0.853–0.887) | **0.985** (0.980–0.989) | 0.844 *(0.952 @ 90% spec)* | 0.979 | 0.043 | **20.6%** | 0.911 / 0.971 | **0/35** |
| `Messidor-2_noDME` | 1726 | 0.871 (0.853–0.888) | 0.983 (0.977–0.988) | 0.844 | 0.975 | 0.043 | 20.6% | 0.911 / 0.971 | 0/35 |
| `IDRiD` | 508 | **0.820** (0.788–0.849) | **0.976** (0.964–0.985) | 0.881 | 0.963 | 0.044 | **24.0%** | 0.887 / 0.989 | **0/62** |
| `IDRiD_noDME` | 508 | 0.820 (0.787–0.849) | 0.976 (0.965–0.985) | 0.881 | 0.963 | 0.044 | 24.0% | 0.887 / 0.989 | 0/62 |

- **v2 Additional Safety & Causal Audits:**
  - **Messidor-2 2-Half Site Recalibration Sim:** `AUROC = 0.985`, `Sens = 0.911`, `Spec = 0.956`
  - **M1 Embedding Linear Probe (dataset identity on `int_test`):** `0.7929` (improved domain invariance vs `0.8083` in v1)
  - **Grad-CAM DDR Lesion Energy (`n = 222`):** `0.0363` vs `0.0114` random (`3.18x` enrichment)
  - **Part J.5 DDR Lesion Occlusion Test (`n = 203`, `grade >= 2`):** lesion fill score drop = **`+0.2428`** vs rotated control mask drop = **`-0.0402`** (`6.04x` ratio)
  - **Synthetic Cataract Blur Stress Test (`sigma = 0 / 2 / 4 / 8`):** IQA Rejected `8.8% / 16.0% / 71.8% / 100.0%`; Silent rDR Miss `5.0% / 12.4% / 7.5% / 0.0%`
