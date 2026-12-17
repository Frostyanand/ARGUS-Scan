# ARGUS-Scan: Technical Architecture, Training Pipeline & Evaluation Briefing

**Version:** `dr-v2.0.0-demo` | **Target Task:** Automated 5-Class Diabetic Retinopathy (ICDR `0–4`) Grading, Referable DR (`rDR >= 2`) & Sight-Threatening DR (`vtDR >= 3`) Screening  
**Runtime Target:** Local workstation inference on an **NVIDIA GeForce RTX 4050 (6 GB VRAM)** (`~1.5 s / scan` with 8-view TTA) — patient retinal photographs never leave the local machine.

---

## 1. Executive Summary

**ARGUS-Scan** is a calibrated, three-stage clinical decision-support pipeline for diabetic retinopathy screening from color fundus photographs:

1. **Gate 1 — Automated Image Quality Assessment (`IQA`):** Screens out ungradable captures (severe blur, motion artifact, under-exposure, or missing retinal field of view) before any diagnostic grading is attempted.
2. **Stage 2 — Multi-Architecture Ordinal Grading & Patient Stacking:** Evaluates each gradable image across **5 checkpoints spanning 3 distinct neural network families** (a self-supervised Vision Transformer, two ConvNeXt-Base folds, and two contrast-normalized EfficientNetV2-M folds) using **8-view dihedral test-time augmentation (TTA)**. Outputs are calibrated and fused via a **LightGBM meta-stacker** that shares cross-eye context when both eyes (`OD`/`OS`) are available.
3. **Stage 3 — Uncertainty Quantification & Safe Abstention:** Combines **Adaptive Conformal Prediction Sets (APS)**, **inter-architecture dispersion (`sigma_s`)**, and **Mahalanobis out-of-distribution (`OOD`) distance** to escalate ambiguous or atypical scans for specialist review, while providing **ConvNeXt-Base Grad-CAM** lesion localization overlays.

---

## 2. Dataset Strategy & Leakage Prevention

Medical imaging models frequently overfit to a single camera vendor, hospital illumination profile, or patient cohort. To ensure cross-site generalization, `ARGUS-Scan` curates **`110,253` fundus photographs** across 6 public DR datasets (`dr/cache_512/manifest.parquet`), alongside the **EyeQ** dataset for image quality grading:

| Dataset | Train | Calibration (`Set C`) | Internal Test (`int_test`) | External Test (`ext_test`) | Excluded (Near-Dup / Conflict) | Clinical & Technical Role |
|---|---:|---:|---:|---:|---:|---|
| **EyePACS** | 82,788 | 0 | 5,357 | 0 | 165 / 86 | Large-scale US screening diversity (contains noisy grading labels) |
| **DDR** | 6,713 | 2,728 | 4,096 | 0 | 82 / 2 | Chinese clinical cohorts + **pixel-level lesion masks** for explainability audits |
| **APTOS 2019** | 2,986 | 0 | 550 | 0 | 111 / 15 | High-clarity Indian clinical captures (Aravind Eye Hospital) |
| **DeepDRiD** | 1,174 | 399 | 400 | 0 | 26 / 0 | Dual-eye paired screening studies and quality annotations |
| **Messidor-2** | 0 | 0 | 0 | **1,748** | 0 / 0 | **100% unseen external benchmark** (French clinical adjudication) |
| **IDRiD** | 0 | 0 | 0 | **516** | 0 / 0 | **100% unseen external benchmark** (Indian clinical grading) |
| **EyeQ** *(quality split)* | — | — | 6,957 unseen | — | — | Independent 3-class image quality benchmark (`Good`, `Usable`, `Reject`) |

### Data Integrity Safeguards
- **Patient-Grouped Splitting:** All images from a given `patient_id` (both left and right eyes) are strictly confined to a single split (`train`, `Set C`, or `int_test`), preventing cross-eye data leakage.
- **Multi-Stage Deduplication:** Exact (`SHA-256`), perceptual (`dHash256` with 5-band multi-index hashing), and semantic (`DINOv2`) similarity checks eliminated `384` near-duplicate images (`dropped_dup`) and `103` label-conflicting duplicates (`dropped_conflict`) across datasets.
- **External Lockbox Evaluation:** Zero images from `Messidor-2` or `IDRiD` were used during training, validation, stacker fitting, or threshold calibration.

---

## 3. Preprocessing & Inference Augmentation

Every fundus photograph undergoes deterministic geometric normalization before reaching the neural networks:

1. **Field-of-View Square Cropping (`fov_crop_square`):** Thresholds background borders (`thr=10`) to isolate the circular retinal disc, crops tightly around the eye, and resizes to `512×512` (or `384×384` for `M1`).
2. **Circular FOV Masking (`make_fov_mask`):** Computes the retinal radius fraction (`r_frac`) and zeroes out pixels outside the circular mask to remove camera timestamps, notches, and edge artifacts.
3. **Architecture-Specific Color Normalization:**
   - **`IQA`, `M1` (`DINOv3-L`), `M2` (`ConvNeXt-B`):** Standard RGB fundus image inside the FOV mask, normalized with ImageNet channel statistics.
   - **`M3` (`EfficientNetV2-M`):** Applies **Ben Graham local contrast enhancement** (`apply_ben_graham`), subtracting a Gaussian-blurred local background average to suppress illumination/pigmentation variance and accentuate subtle microaneurysms and exudates.
4. **8-View Dihedral Test-Time Augmentation (`TTA`):** At evaluation and live inference, every gradable scan is evaluated across all **8 dihedral symmetries** (4 rotations × 2 flips) and averaged to ensure orientation invariance.

---

## 4. Model Architectures & Design Rationale

`ARGUS-Scan` pairs a lightweight Gate 1 quality classifier with **5 ensemble checkpoints across 3 structurally distinct backbone families**. Combining Vision Transformers with two different CNN designs provides genuine architectural diversity rather than redundant predictions.

| Component / Slot | Backbone (`timm`) | Params | Depth / Blocks | Input Size | Feature Dim & Pooling | Role & Rationale |
|---|---|---:|---:|---:|---|---|
| **Gate 1 (`IQA`)** | `convnext_tiny.fb_in22k_ft_in1k` | **27.8M** | 18 ConvNeXt blocks (`[3,3,9,3]`) | `512×512` RGB | `768`-d -> 3-class linear | Fast pre-screen (`Good`, `Usable`, `Reject`) preventing diagnostic grading on blurred or artifact-corrupted captures. |
| **M1 (`m1_dinov3_f0`)** | `vit_large_patch16_dinov3.lvd1689m` | **303.1M** | 24 ViT blocks | `384×384` RGB | `1024`-d -> **`2048`-d** (`ViTCLSPatchPool`) | Self-supervised Vision Transformer; captures global retinal topology (optic disc, macula, vascular arcades) and supplies embeddings for Mahalanobis OOD detection. |
| **M2 (`m2_convnext_f0`, `f1`)** | `convnext_base.fb_in22k_ft_in1k_384` | **87.6M** | 36 ConvNeXt blocks (`[3,3,27,3]`) | `512×512` RGB | `1024`-d (`GeM`, `p=3.0`) | High-resolution modern ConvNet; excels at fine-grained spatial lesion localization and powers **Grad-CAM** visual explanations. |
| **M3 (`m3_effnet_f0`, `f1`)** | `tf_efficientnetv2_m.in21k_ft_in1k` | **52.9M** | 7 MBConv / Fused-MBConv stages | `512×512` Ben Graham | `1280`-d (`GeM`, `p=3.0`) | Compound-scaled CNN trained on contrast-enhanced images; specializes in detecting small vascular lesions (microaneurysms, dot hemorrhages). |

### Pooling & Dual-Task Prediction Head (`DRMultiHead`)
- **Shifted Generalized Mean Pooling (`GeM`, CNNs):** Replaces standard global average pooling with a learnable spatial power norm (`p=3.0`, clamped `[1.0, 6.0]`, shifted above per-channel minimum for FP16 stability) so small focal lesions are not diluted across large healthy retinal regions.
- **CLS + Patch Pooling (`ViTCLSPatchPool`, ViT):** Concatenates the global `[CLS]` token with the mean of spatial patch tokens (`1024 × 2 = 2048`-d) followed by `LayerNorm`, preserving both global context and local spatial cues.
- **Synchronized Dual Output:** Each backbone feeds a dropout layer (`0.2` for ViT, `0.3` for CNNs) and two linear heads:
  1. **Continuous Regression Head (`s_hat`):** Outputs a smooth severity score on `[0, 4]`.
  2. **CORN Ordinal Head (`ord_logits`, 4 logits):** Outputs conditional cumulative probabilities `P(y >= 1)`, `P(y >= 2)`, `P(y >= 3)`, `P(y >= 4)`, enforcing the clinical ordering of ICDR grades (`0 < 1 < 2 < 3 < 4`).

---

## 5. Training Pipeline, Hyperparameters & Per-Model Performance

All DR models were trained on **Kaggle `2× NVIDIA Tesla T4` GPUs** (`torchrun` DDP) in a two-stage curriculum, followed by a LightGBM meta-stacker:

### Training Configuration & Stages
- **Sampling (`QuotaBalancedDDPSampler`):** Balances mini-batches across `EyePACS`, `DDR`, `APTOS`, and `DeepDRiD` so `82k` EyePACS images do not overwhelm smaller, higher-precision clinical cohorts.
- **Stage A (Multi-Dataset Foundation):**
  - Hybrid objective combining regression loss (`l_reg`) and CORN ordinal loss (`l_ord`).
  - `M2` & `M3`: `micro_bs=16`, `grad_accum=1`, `32,000` samples/epoch.
  - `M1` (`DINOv3-L`): `micro_bs=8`, `grad_accum=4` (`24,000` samples/epoch), **bottom 12 of 24 ViT blocks frozen** (`160` tensors frozen, `164` trainable), **`layer_decay=0.80`**, and **`WarmupModelEma`** (ramping EMA decay from early steps so random initialization is rapidly forgotten).
- **Stage B (Label-Noise Audit & Gate 4 Safety Rollback):**
  - Computes out-of-fold disagreement to down-weight likely mislabeled training samples (`EyePACS`: `6.86%–8.67%` down-weighted; `APTOS`: `2.30%–5.15%` down-weighted).
  - Fine-tunes on the cleaned distribution and enforces **Gate 4**: Stage B EMA weights are accepted **only** if validation `macroQWK >= Stage A macroQWK`; otherwise Stage A weights are retained automatically.
- **Stage C (LightGBM Meta-Stacker):**
  - Combines calibrated per-model predictions (`s_m`, `p_ref`, `p_vt`, `cls_probs`), inter-model dispersion, and contralateral eye features when paired (`OD/OS`), passing the Stage C gate (`paired_qwk`: `0.8166 -> 0.8390`, `+0.0224`; `paired_auc`: `0.9568 -> 0.9640`, `+0.0072`).

### Per-Model Training Summary & 8-View TTA Validation (`dr-v2.0.0-demo`)

| Member | Epochs Completed | Gate 4 Status | OOF `macroQWK` | OOF `poolQWK` | OOF `rDR AUROC` | Key Notes |
|---|---|---|---|---|---|---|
| **`m1_dinov3_f0`** | Stage A: `4` (24k/ep) | Kept Stage A EMA (`0.8674`) | **0.8736** | 0.8118 | **0.9516** | Improved from `0.486` QWK in v1 via `WarmupModelEma` + bottom-12 freeze |
| **`m2_convnext_f0`** | Stage A: `4` + Stage B: `1` *(resumed `0.5×` LR)* | **PASSED** (`0.8872 >= 0.8869`) | **0.8867** | 0.8389 | **0.9603** | Strongest single fold; also drives Grad-CAM + Occlusion audits |
| **`m2_convnext_f1`** | Stage A: `4` (32k/ep) | Kept Stage A EMA (`0.8663`) | — | — | — | `int_test` QWK `0.880`, rDR AUROC `0.969` (fold 1) |
| **`m3_effnet_f0`** | Stage A: `3` + Stage B: `1` *(resumed `0.5×` LR)* | **PASSED** (`0.8810 >= 0.8795`) | **0.8832** | 0.8328 | **0.9539** | Ben Graham contrast-enhanced fold 0 |
| **`m3_effnet_f1`** | Stage A: `4` (32k/ep) | Kept Stage A EMA (`0.8471`) | **0.8545** | 0.8149 | **0.9492** | Added in v2 for 2-fold coverage across both CNN families |

---

## 6. Calibration, Uncertainty & Clinical Triage

Fitted on **Set C (`N = 2,839` gradable)** with 50/50 `DDR`/`DeepDRiD` domain balancing (`calibration.json`, hash `sha256:21d458d7...`):

- **Two-Level Temperature Scaling:** Per-model ordinal temperatures (`T_ord`: `0.8128` to `1.1848`) plus post-ensemble temperature (`ens_temperature = 0.8199`), yielding low Expected Calibration Error (`ECE = 0.031` on `int_test`, `0.043` on `Messidor-2`).
- **Frozen Operating Thresholds:** `tau_q = 0.2309` (IQA reject), `t_ref = 0.7393` (referable DR), `t_vt = 0.1831` (sight-threatening DR), `aps_q_hat = 0.7999`, `sigma_thr = 0.4983`, `ood_thr = 32.0572`.
- **Triage Decision Logic:**
  - **`recapture`:** Triggered immediately by Gate 1 (`p_reject >= 0.2309` or missing FOV).
  - **`human_review` (Abstention):** Triggered if the conformal set spans both non-referable and referable grades, architectural disagreement exceeds `sigma_thr`, or `M1` Mahalanobis distance exceeds `ood_thr`.
  - **`urgent_refer`:** Sight-threatening DR (`p_vt >= 0.1831` or grade `>= 3`).
  - **`refer`:** Referable DR (`p_ref >= 0.7393` or grade `>= 2`).
  - **`rescreen_12m`:** Confident non-referable scan (`Grade 0–1`).

---

## 7. Benchmark Performance & Safety Audits (`dr-v2.0.0-demo`)

| Cohort | Evaluable N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ `t_ref` | Spec @ `t_ref` | ECE | Abstain % | Non-Abstained QWK / Sens | Grade 4 Auto-Clear |
|---|---:|---|---|---|---|---|---|---|---|
| **Set C** *(Calibration)* | 2,839 | 0.929 | 0.992 | 92.0% | 97.0% | 0.011 | **9.1%** | 0.943 / 98.8% | 6 / 202 |
| **Internal Test (`int_test`)** | 8,899 | **0.883** (0.873–0.892) | **0.972** (0.968–0.976) | 72.9% *(93.1% @ 90% spec)* | 98.4% | **0.031** | **13.0%** | 0.913 / 88.0% | 3 / 445 |
| `int_EyePACS` | 4,389 | 0.834 (0.814–0.855) | 0.967 (0.958–0.975) | 68.1% | 98.9% | 0.009 | 11.2% | 0.876 / 84.9% | 2 / 107 |
| `int_DDR` | 3,599 | 0.891 (0.879–0.904) | 0.980 (0.976–0.984) | 71.1% | 99.3% | 0.079 | 15.5% | 0.916 / 86.2% | 1 / 275 |
| `int_APTOS` | 515 | 0.922 (0.902–0.941) | 0.973 (0.961–0.984) | 86.3% | 92.6% | 0.044 | 12.2% | 0.940 / 99.4% | 0 / 43 |
| `int_DeepDRiD` | 396 | 0.907 (0.855–0.944) | 0.988 (0.976–0.996) | 96.3% | 91.9% | 0.066 | 13.2% | 0.960 / 98.7% | 0 / 20 |
| **Messidor-2** *(External)* | 1,726 | **0.871** (0.853–0.887) | **0.985** (0.980–0.989) | 84.4% *(95.2% @ 90% spec)* | 97.9% | **0.043** | **20.6%** | 0.911 / 97.1% | **0 / 35** |
| **IDRiD** *(External)* | 508 | **0.820** (0.788–0.849) | **0.976** (0.964–0.985) | 88.1% | 96.3% | **0.044** | **24.0%** | 0.887 / 98.9% | **0 / 62** |

### Metric Interpretation
- **Quadratic Weighted Kappa (`QWK`):** Measures ordinal grading agreement (`0` to `1`) with quadratic penalty for distant errors; `0.871` on unseen `Messidor-2` (`0.911` on non-abstained scans) matches specialist inter-grader agreement.
- **rDR AUROC (`0.972–0.985`):** Measures ranking separation between referable (`>= 2`) and non-referable (`0–1`) disease across all operating thresholds.
- **Grade 4 Auto-Clear (`0 / 97` across External Cohorts):** Zero sight-threatening proliferative DR cases in `Messidor-2` (`0/35`) or `IDRiD` (`0/62`) were erroneously cleared for routine 12-month follow-up.

### Explainability, Causal & Stress Audits
- **Gate 1 IQA (Unseen EyeQ, `n = 6,957`):** **91.39% accuracy**, **87.82% reject recall**.
- **Grad-CAM Lesion Enrichment (`DDR`, `n = 222`):** **3.18×** higher attribution energy inside ground-truth lesion masks (`0.0363` vs `0.0114` random baseline).
- **Causal Lesion Occlusion Test (`DDR`, `grade >= 2`, `n = 203`):** Occluding ground-truth lesion masks with FOV-mean fill reduces predicted referable probability by **`+0.2428`**, whereas occluding a 180°-rotated control mask produces **`-0.0402`** (`6.04×` ratio) — confirming causal reliance on true retinal pathology.
- **Synthetic Cataract Blur Stress Test (`n = 500`):** Across blur levels `sigma = 0.0 -> 2.0 -> 4.0 -> 8.0`, Gate 1 rejection scales monotonically (`8.8% -> 16.0% -> 71.8% -> 100.0%`), yielding **0.0% silent referable misses** at `sigma = 8.0`.
- **Site Recalibration & Scope Note:** Under a single global frozen cutoff (`t_ref = 0.7393`), specificity is prioritized (`98.4%` on `int_test`), lowering frozen `int_test` sensitivity to `72.9%`. In a 2-half site-recalibration simulation on `Messidor-2`, adjusting only the local referral threshold recovers **91.1% sensitivity** at **95.6% specificity** (`AUROC = 0.985`) with no weight retraining.

---

## 8. Live Workstation Demonstration Protocol

1. **Launch Local Inference Backend (NVIDIA RTX 4050):**
   ```powershell
   & "C:\Vault 1\Frosty Coder\Projects\ARGUS-Eye-Disease Detection\dr\.venv_gpu\Scripts\python.exe" "C:\Vault 1\Frosty Coder\Projects\ARGUS-Eye-Disease Detection\dr\src\dr\infer\ui_server.py"
   ```
   Open `http://127.0.0.1:8000` once `/api/health` reports `6/6` models loaded.
2. **Sample Sources:**
   - **Pre-loaded Clinical Cases:** `Messidor-2` (`m2_g0`–`m2_g4`, external unseen grades `0–4`) and `EyeQ` (`eyeq_reject`, ungradable capture).
   - **Ad-hoc Uploads:** Any unseen image from `data\external\Messidor-2\IMAGES\` or `data\external\IDRiD\`, or an ungradable `quality == 2` scan from `data\raw\EyePACS\test\`.
3. **Recommended Evaluation Sequence:**
   - Run **`eyeq_reject`** (`~0.3 s`) to demonstrate Gate 1 intercepting ungradable imagery (`triage: recapture`).
   - Run **`m2_g0`**, **`m2_g2`**, and **`m2_g4`** (`~1.5 s` each warmed) to inspect FOV cropping, Ben Graham contrast normalization, ConvNeXt Grad-CAM lesion heatmaps, individual model votes across all 5 checkpoints, conformal prediction sets, and triage escalation (`rescreen_12m` -> `refer` -> `urgent_refer`).
   - Review the **Benchmarks** view for ROC/PR curves, confusion matrices, reliability/risk-coverage, blur stress testing, and Grad-CAM/occlusion validation.
