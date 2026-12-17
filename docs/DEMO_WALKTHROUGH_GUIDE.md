# ARGUS-Scan: Friendly Demo Walkthrough & Presenter Guide

Use this guide during your demo to explain **what ARGUS-Scan does, why every piece was built this way, and what the numbers mean** — in clear, non-jargon language.

---

## 1. The 30-Second Elevator Pitch

**ARGUS-Scan** is a local AI screening system for **Diabetic Retinopathy (DR)** from retinal fundus photographs. It runs **entirely on a local laptop/clinic GPU** (here, an **NVIDIA RTX 4050**) so patient images never leave the machine.

Instead of a single black-box classifier that guesses on every image, ARGUS-Scan runs a **3-stage clinical safety pipeline**:
1. **Gate 1 — Image Quality Check (`IQA`):** Rejects blurry, dark, or artifact-ruined photos before grading.
2. **Stage 2 — 3-Architecture AI Ensemble:** Combines **5 checkpoints across 3 distinct model families** (Vision Transformer + ConvNeXt + EfficientNetV2), each evaluated across 8 rotated/flipped views (`8-view TTA`), plus an optional **2-eye patient meta-stacker**.
3. **Stage 3 — Uncertainty & Human Escalation:** Measures disagreement, probability calibration, and out-of-distribution distance. When uncertain, it **abstains** and routes the scan to an eye specialist instead of guessing. Every graded scan also includes a **Grad-CAM heatmap** showing where the AI looked.

---

## 2. Dataset Strategy (110,253 Images Across 6+ Datasets)

Medical AI fails when trained on only one camera or hospital. We combined **7 public datasets** (`110,253` DR images in `dr/cache_512/manifest.parquet`, plus `EyeQ` for image quality):

| Dataset | Train | Calibration (`Set C`) | Internal Test (`int_test`) | External Test (`ext_test`) | Dropped (Dup / Conflict) | Role in System |
|---|---:|---:|---:|---:|---:|---|
| **EyePACS** | 82,788 | 0 | 5,357 | 0 | 165 / 86 | Large-scale US screening diversity (with label noise) |
| **DDR** | 6,713 | 2,728 | 4,096 | 0 | 82 / 2 | Chinese clinical cameras + **pixel-level lesion masks** for explainability audits |
| **APTOS 2019** | 2,986 | 0 | 550 | 0 | 111 / 15 | Indian clinic cameras (Aravind Eye Hospital) |
| **DeepDRiD** | 1,174 | 399 | 400 | 0 | 26 / 0 | Dual-eye paired screening + quality labels |
| **Messidor-2** | 0 | 0 | 0 | **1,748** | 0 / 0 | **100% unseen external benchmark** (French clinical grading) |
| **IDRiD** | 0 | 0 | 0 | **516** | 0 / 0 | **100% unseen external benchmark** (Indian clinical grading) |
| **EyeQ** *(separate quality split)* | — | — | 6,957 unseen | — | — | Trains & tests Gate 1 Image Quality Classifier (`good` / `usable` / `reject`) |

### Key Data Hygiene Rules (Why Professors Care About This)
- **Zero Patient Leakage:** Both eyes of the same patient always stay in the exact same split (`train`, `Set C`, or `int_test`), so the model cannot "cheat" by memorizing a patient's left eye to guess their right eye.
- **Cross-Dataset Deduplication:** We ran cryptographic (`sha256`), perceptual (`dHash256` + 5-band MIH), and semantic (`DINOv2`) duplicate detection across all datasets, removing `384` near-duplicates (`dropped_dup`) and `103` conflicting-label duplicates (`dropped_conflict`).
- **True External Lockbox (`Messidor-2` & `IDRiD`):** Zero images from Messidor-2 or IDRiD ever touched training or threshold tuning.

---

## 3. Preprocessing Pipeline (What Happens to Every Photo)

1. **FOV Square Crop (`fov_crop_square` at `512×512`):** Detects the circular retina against the black camera border (`thr=10`), crops tightly around the eye, and pads to a clean square so camera aspect ratios don't bias the model.
2. **FOV Masking (`make_fov_mask`):** Masks out everything outside the circular retina (`radius_frac`) so corner watermarks or black borders are zeroed out.
3. **Architecture-Specific Input Normalization:**
   - **DINOv3 (`384×384`) & ConvNeXt (`512×512`):** Standard RGB fundus image inside the FOV mask.
   - **EfficientNetV2 (`512×512`):** Applies **Ben Graham local contrast enhancement** (subtracts Gaussian-blurred background color to make tiny microaneurysms and hemorrhages pop out regardless of lighting/skin tone).
4. **8-View Dihedral Test-Time Augmentation (`TTA`):** At inference, every image is evaluated in **8 orientations** (4 rotations × 2 flips) and averaged to make predictions rotation-invariant.

---

## 4. Model Architecture (3 Complementary AI Families)

Using 3 genuinely different neural architectures reduces blind spots:

| Role | Backbone (`timm`) | Input | Why It Is Included |
|---|---|---|---|
| **Gate 1: Quality** (`IQA`) | `convnext_tiny` (`iqa_ema.pt`) | `512px` RGB | Fast 3-class quality filter (`good`, `usable`, `reject`) that catches blur, glare, or dark captures before grading. |
| **M1: Vision Transformer** (`m1_dinov3_f0`) | `vit_large_patch16_dinov3.lvd1689m` | `384px` RGB | Self-supervised ViT-Large (`ViTCLSPatchPool`); captures global retinal structure (optic disc, macula, vessel arcade). |
| **M2: Modern ConvNet** (`m2_convnext_f0`, `f1`) | `convnext_base.fb_in22k_ft_in1k_384` | `512px` RGB | High-resolution CNN (`GeM` pooling); captures fine spatial lesions and powers **Grad-CAM** lesion heatmaps. |
| **M3: Contrast CNN** (`m3_effnet_f0`, `f1`) | `tf_efficientnetv2_m.in21k_ft_in1k` | `512px` Ben Graham | EfficientNetV2-M (`GeM` pooling) trained on contrast-normalized retina images; excels on subtle microaneurysms. |

### Dual-Head Output (`DRMultiHead`)
Every DR model outputs **two synchronized predictions** for each eye:
- **Continuous Regression Head (`s_hat`):** Predicts a smooth disease severity score (`0.0` to `4.0`).
- **Ordinal Classification Head (`CORN` logits):** Predicts cumulative probabilities `P(grade >= 1)`, `P(grade >= 2)`, `P(grade >= 3)`, `P(grade >= 4)`, enforcing natural disease ordering (`0 < 1 < 2 < 3 < 4`).

---

## 5. Training & Calibration Pipeline (How We Built `v2`)

### Training (`Kaggle 2× T4` GPUs across both accounts in parallel)
1. **Quota-Balanced Sampling (`QuotaBalancedDDPSampler`):** Prevents massive `EyePACS` (`82k` images) from drowning out smaller, cleaner clinical datasets like `APTOS` and `DeepDRiD`.
2. **Stage A (Multi-Dataset Foundation):**
   - Trained with hybrid loss (`Regression` + `CORN Ordinal`) and cosine schedule.
   - For `M1` (`DINOv3-L`), **v2** froze the bottom 12 transformer blocks (`160` frozen / `164` trainable tensors), used `layer_decay=0.80`, and added `WarmupModelEma` — fixing v1's slow EMA cold-start and jumping `M1` from **`0.486` -> `0.8736` OOF QWK**.
3. **Stage B (Noise-Cleaned Fine-Tuning + Gate 4 Safety Rollback):**
   - Automatically audits noisy training labels (down-weighting ~`6.9–7.4%` of `EyePACS` and ~`2.3–4.1%` of `APTOS`), fine-tunes, and runs **Gate 4**: Stage B weights are kept **only** if validation macro-QWK beats Stage A (`m2_convnext_f0` and `m3_effnet_f0` both passed Gate 4).
4. **Stage C (LightGBM Meta-Stacker):**
   - Fuses all 5 models' calibrated predictions and, when both eyes (`OD/OS`) of a patient are present, shares cross-eye context (`paired_qwk`: `0.8166 -> 0.8390`, `+0.0224`).

### Calibration & Safety Thresholds (Fitted on `Set C`, 50/50 `DDR/DeepDRiD` Weighted)
- **Temperature Scaling (`T_ord` per model + `ens_temperature = 0.8199`):** Makes predicted probabilities honest (`ECE = 0.031` on `int_test`).
- **3 Abstention Guardrails (v2 cut abstention from `39–80%` down to `9.1%` on Set C / `13.0%` on `int_test`):**
  1. **Conformal Uncertainty (`aps_q_hat = 0.7999`):** Abstains if the prediction set spans both referable (`>= 2`) and non-referable (`<= 1`) grades.
  2. **Model Disagreement (`sigma_thr = 0.4983`):** Abstains if `DINOv3`, `ConvNeXt`, and `EfficientNetV2` strongly disagree.
  3. **Out-of-Distribution (`ood_thr = 32.0572`):** Abstains if `M1` embeddings look unlike any training retina.
- **Clinical Triage Mapping:**
  - `ungradable` (`p_reject >= 0.2309` or no FOV) -> **`recapture`**
  - `abstained` (high uncertainty) -> **`human_review`**
  - `vtdr` (`p_vt >= 0.1831` or grade >= 3) -> **`urgent_refer`**
  - `referable` (`p_ref >= 0.7393` or grade >= 2) -> **`refer`**
  - Otherwise (Grade 0–1, confident) -> **`rescreen_12m`**

---

## 6. Results Summary (Plain-English Cheat Sheet)

| Metric | What It Means | v2 Result |
|---|---|---|
| **Gate 1 IQA (EyeQ, `n=6,957`)** | How well it catches blurry/unusable photos | **91.4% Accuracy**, **87.8% Reject Recall** |
| **QWK (`int_test`, `n=8,899`)** | Severity grading agreement (`0–4`) across 4 internal cohorts | **0.883** (`0.913` when not abstaining) |
| **QWK (`Messidor-2`, `n=1,726`)** | Severity grading on **completely unseen** French clinic data | **0.871** (`0.911` when not abstaining) |
| **QWK (`IDRiD`, `n=508`)** | Severity grading on **completely unseen** Indian clinic data | **0.820** (`0.887` when not abstaining) |
| **rDR AUROC** | Separates "needs referral" (`>=2`) vs "routine" (`0–1`) | **0.972** (`int_test`), **0.985** (`Messidor-2`), **0.976** (`IDRiD`) |
| **Grade 4 Auto-Clear** | Blindness-risk cases mistakenly marked healthy | **0 / 35 (`0%`)** on Messidor-2, **0 / 62 (`0%`)** on IDRiD, **3 / 445** on `int_test` |
| **Abstention Rate** | % of scans escalated to human review (v1 -> v2) | `39.4%` -> **13.0%** (`int_test`), `58.4%` -> **20.6%** (`M2`), `79.7%` -> **24.0%** (`IDRiD`) |
| **Grad-CAM Lesion Enrichment (`n=222`)** | How much more attention falls on real DR lesions vs random retina | **3.18× enrichment** |
| **Causal Lesion Occlusion (`n=203`)** | Disease score drop when doctor-labeled lesions are covered vs rotated control | **`+0.2428`** drop on lesions vs **`-0.0402`** on control (**6.04×**) |
| **Blur Stress Test (`σ=8.0`, `n=500`)** | Behavior under severe synthetic cataract blur | **100.0% rejected at Gate 1**, **0.0% silent misses** |
| **Local RTX 4050 Latency** | End-to-end 8-view TTA + Grad-CAM on your laptop GPU | **~1.5 seconds / scan** (`~0.3s` for Gate 1 rejections) |

### Honest Limitation to Mention (and How It's Solved)
Under one single frozen threshold (`t_ref = 0.7393`), the model is ultra-strict against false alarms (`98.4%` specificity on `int_test`), so frozen sensitivity is `72.9%` on `int_test` (`84.4%` on `Messidor-2`). However, the ranking power is already **`93.1%`–`95.2%` sensitivity at `90%` specificity**, and a quick **2-half site recalibration simulation on Messidor-2** yields **`91.1%` sensitivity & `95.6%` specificity** without retraining any neural weights.

---

## 7. Quick Demo Checklist

1. **Start server:**
   ```powershell
   & "C:\Vault 1\Frosty Coder\Projects\ARGUS-Eye-Disease Detection\dr\.venv_gpu\Scripts\python.exe" "C:\Vault 1\Frosty Coder\Projects\ARGUS-Eye-Disease Detection\dr\src\dr\infer\ui_server.py"
   ```
2. **Open browser:** `http://127.0.0.1:8000` (wait ~2 min on first boot for `6/6` models to load into RTX 4050 VRAM).
3. **Click `EyeQ Reject` first** -> shows Gate 1 blocking ungradable captures (`recapture`, `~0.3s`).
4. **Click `Messidor-2 Grade 0`, `Grade 2`, `Grade 4`** -> shows FOV crop, Ben Graham contrast view, Grad-CAM lesion heatmap, all 5 model votes, conformal set, and triage (`~1.5s` each).
5. **Drag-and-drop any random unseen image** from `data\external\Messidor-2\IMAGES\` or `data\external\IDRiD\` if asked for an unscripted test.
6. **Open Benchmarks tab** -> walk through the 5 validation plots (`ROC/PR`, `Confusion Matrices`, `Reliability & Risk-Coverage`, `Blur Stress Test`, `Grad-CAM Showcase`).
