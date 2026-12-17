# ARGUS-Scan

Local diabetic retinopathy screening from color fundus photographs.

ARGUS-Scan executes a calibrated three-stage screening pipeline entirely on local workstation hardware so patient retinal images never leave the machine:

1. **Image Quality Gate:** ConvNeXt-Tiny classifier (`good`, `usable`, `reject`) flags ungradable captures caused by motion blur, under-exposure, or media opacity before grading.
2. **Multi-Architecture ICDR Grading:** 8-view dihedral test-time augmentation across DINOv3 ViT-L/16, ConvNeXt-Base, and contrast-normalized EfficientNetV2-M, fused via calibrated ordinal probabilities and LightGBM stacking for ICDR grades `0–4`, referable DR (`rDR`), and sight-threatening DR (`vtDR`).
3. **Uncertainty & Human Abstention:** Adaptive conformal prediction sets, inter-architecture dispersion, and Mahalanobis out-of-distribution checks route ambiguous or atypical cases to specialist review, paired with ConvNeXt-Base Grad-CAM lesion localization.

---

## Validation Summary (Frozen Operating Thresholds)

| Cohort | N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ `t_ref` | Spec @ `t_ref` | ECE | Abstain % | PDR Auto-Clear |
|---|---:|---|---|---|---|---|---|---|
| Internal Multi-Center Test | 8,899 | 0.883 (0.873–0.892) | 0.972 (0.968–0.976) | 72.9% *(93.1% @ 90% spec)* | 98.4% | 0.031 | 13.0% | 3 / 445 |
| Messidor-2 (External) | 1,726 | 0.871 (0.853–0.887) | 0.985 (0.980–0.989) | 84.4% *(95.2% @ 90% spec)* | 97.9% | 0.043 | 20.6% | 0 / 35 |
| IDRiD (External) | 508 | 0.820 (0.788–0.849) | 0.976 (0.964–0.985) | 88.1% | 96.3% | 0.044 | 24.0% | 0 / 62 |

- **Unseen EyeQ Quality Gate (n = 6,957):** 91.4% accuracy, 87.8% reject recall.
- **DDR Lesion Localization (n = 222):** 3.18× Grad-CAM energy enrichment inside ground-truth lesion masks.
- **DDR Causal Lesion Occlusion (n = 203):** `+0.2428` referable-score drop when occluding lesions vs `-0.0402` on rotated control masks (`6.04×`).
- **Messidor-2 2-Half Site Recalibration Sim:** `0.985` AUROC, `91.1%` sensitivity, `95.6%` specificity.
- **Synthetic Cataract Blur Stress Test (`σ = 8.0`, n = 500):** 100.0% rejected at Gate 1, 0.0% silent referable miss.

For full v1 (`dr-v1.0.0-demo`) vs. v2 (`dr-v2.0.0-demo`) training logs, per-model metrics, and ablation comparisons, see [docs/RUN_HISTORY_V1_AND_V2.md](docs/RUN_HISTORY_V1_AND_V2.md).

---

## Local Workstation Quick Start (Windows 10 / 11)

1. **Clone the repository**
   ```bat
   git clone https://github.com/Frostyanand/ARGUS-Scan.git
   cd ARGUS-Scan
   ```
2. **Run one-click setup**
   ```bat
   setup.bat
   ```
   `setup.bat` creates an isolated Python virtual environment, installs CUDA or CPU PyTorch and runtime dependencies, downloads and verifies model checkpoints into `dr\outputs\models\`, and builds `ARGUS-Scan.exe`.
3. **Launch ARGUS-Scan**
   Double-click `ARGUS-Scan.exe` (or run it from terminal). It starts the local FastAPI inference server on loopback (`127.0.0.1`) and opens the screening workspace in your default browser. Closing the launcher window stops the backend and releases GPU memory.

---

## Model Weights Hosting

Model weights (`dr-v2.0.0-demo`) are excluded from Git and hosted externally as a ZIP archive containing:

- `iqa_ema.pt`
- `cal_artifacts.pkl`
- `m1_dinov3_f0_ema.pt`
- `m2_convnext_f0_ema.pt`
- `m2_convnext_f1_ema.pt`
- `m3_effnet_f0_ema.pt`
- `m3_effnet_f1_ema.pt`

`setup.bat` automatically downloads and verifies the hosted `2.16 GB` v2 archive via [scripts/download_models.py](scripts/download_models.py). To use a custom mirror or offline copy, set `ARGUS_MODELS_ZIP_URL` or run `python scripts\download_models.py --local-zip <path>`.

---

## Product Website Deployment (Vercel)

`vercel.json` builds `web/` with `VITE_DEPLOY_TARGET=vercel` into `web/dist` for hosting the product overview and validation site. On Vercel, the primary CTA links directly to this GitHub repository; when running locally via `ARGUS-Scan.exe`, the same interface detects the local FastAPI server and opens the interactive screening workspace at `/scan`.

---

## Intended Use

ARGUS-Scan is clinical decision-support and screening research software. It is not cleared as an autonomous diagnostic medical device; all screening outputs and abstained cases require oversight by a qualified eye care professional.
