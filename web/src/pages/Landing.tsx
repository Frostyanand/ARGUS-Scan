import React from "react";
import { HeroInspector } from "../components/HeroInspector";
import { GITHUB_REPO_URL } from "../config";
import { COHORT_BENCHMARKS, SAFETY_AUDITS } from "../data/benchmarks";
import type { HealthState, RuntimeMode } from "../types/api";

interface LandingProps {
  mode: RuntimeMode;
  health: HealthState | null;
  onNavigate: (path: string) => void;
}

export const Landing: React.FC<LandingProps> = ({ mode, health, onNavigate }) => {
  const renderLocalStatus = () => {
    if (mode !== "local" || !health) return null;
    if (health.error) {
      return (
        <div className="hero-local-meta">
          <span className="status-dot status-dot--error" />
          <span>{health.error}</span>
        </div>
      );
    }
    if (health.ready) {
      return (
        <div className="hero-local-meta">
          <span className="status-dot status-dot--ready" />
          <span>
            Local engine ready · {health.device} · {health.models_loaded.length} graders + quality gate
          </span>
        </div>
      );
    }
    const prog =
      health.progress.total > 0
        ? ` (${health.progress.loaded}/${health.progress.total})`
        : "";
    return (
      <div className="hero-local-meta">
        <span className="status-dot status-dot--loading" />
        <span>
          {health.status_msg}
          {prog} · {health.device}
        </span>
      </div>
    );
  };

  return (
    <main>
      <section className="hero-section">
        <div className="container">
          <div className="hero-grid">
            <div>
              <div className="eyebrow">Diabetic Retinopathy Screening</div>
              <h1 className="hero-title">
                Local diabetic retinopathy screening from color fundus photographs.
              </h1>
              <p className="hero-lead">
                ARGUS-Scan performs automated image-quality triage, five-grade ICDR assessment,
                and lesion localization directly on your clinical workstation. Patient retinal
                images never leave local hardware.
              </p>

              <div className="hero-cta-row">
                {mode === "local" ? (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => onNavigate("/scan")}
                  >
                    Open Screening Workspace
                  </button>
                ) : (
                  <a
                    href={GITHUB_REPO_URL}
                    target="_blank"
                    rel="noreferrer"
                    className="btn-primary"
                  >
                    Get ARGUS-Scan
                  </a>
                )}
                <a href="#validation" className="link-inline">
                  Review validation data
                </a>
              </div>

              {renderLocalStatus()}
            </div>

            <HeroInspector />
          </div>

          <div className="spec-strip" aria-label="System specifications">
            <div className="spec-cell">
              <div className="spec-label">Clinical Output</div>
              <div className="spec-value">ICDR 0–4, rDR, vtDR, Triage</div>
            </div>
            <div className="spec-cell">
              <div className="spec-label">Execution Model</div>
              <div className="spec-value">100% Offline Local Inference</div>
            </div>
            <div className="spec-cell">
              <div className="spec-label">Compute Support</div>
              <div className="spec-value">NVIDIA CUDA GPU or CPU</div>
            </div>
            <div className="spec-cell">
              <div className="spec-label">Workstation Target</div>
              <div className="spec-value">Windows 10 / 11 Desktop</div>
            </div>
          </div>
        </div>
      </section>

      <section id="pipeline" className="band">
        <div className="container">
          <div className="band-header">
            <div className="band-index">01 / ARCHITECTURE</div>
            <div>
              <h2 className="band-title">Three-Stage Clinical Pipeline</h2>
              <p className="band-desc">
                Each fundus photograph passes through sequential quality screening, multi-architecture
                severity grading, and calibrated uncertainty abstention before a triage recommendation
                is issued.
              </p>
            </div>
          </div>

          <div className="ruled-3">
            <div className="ruled-col">
              <div className="col-kicker">STAGE 01 · QUALITY GATE</div>
              <h3 className="col-title">Automated Image Quality Triage</h3>
              <p className="col-body">
                A dedicated ConvNeXt-Tiny quality classifier evaluates field-of-view integrity,
                focus sharpness, and illumination before grading. Ungradable captures caused by
                motion blur or severe media opacity are flagged for recapture.
              </p>
              <div className="col-metric">91.4% accuracy on unseen EyeQ</div>
            </div>

            <div className="ruled-col">
              <div className="col-kicker">STAGE 02 · GRADING ENSEMBLE</div>
              <h3 className="col-title">Multi-Architecture ICDR Assessment</h3>
              <p className="col-body">
                Evaluates eight dihedral orientations across three distinct visual backbones:
                DINOv3 ViT-L/16, ConvNeXt-Base, and contrast-normalized EfficientNetV2-M. Calibrated
                ordinal probabilities and LightGBM stacking output ICDR grades 0–4 plus referable DR
                and sight-threatening DR risk.
              </p>
              <div className="col-metric">8-view dihedral test-time augmentation</div>
            </div>

            <div className="ruled-col">
              <div className="col-kicker">STAGE 03 · CLINICAL SAFETY</div>
              <h3 className="col-title">Uncertainty &amp; Human Abstention</h3>
              <p className="col-body">
                Conformal prediction sets, cross-backbone score dispersion, and Mahalanobis
                out-of-distribution checks identify borderline or atypical presentations and route
                them to human specialist review instead of issuing an overconfident grade.
              </p>
              <div className="col-metric">0 / 97 PDR auto-clears across externals</div>
            </div>
          </div>
        </div>
      </section>

      <section id="validation" className="band">
        <div className="container">
          <div className="band-header">
            <div className="band-index">02 / VALIDATION</div>
            <div>
              <h2 className="band-title">External &amp; Internal Validation</h2>
              <p className="band-desc">
                All operating thresholds, temperature parameters, and conformal quantiles were
                frozen on the calibration split prior to single-pass evaluation on held-out
                external cohorts.
              </p>
            </div>
          </div>

          <div className="table-wrap">
            <table className="clinical-table">
              <thead>
                <tr>
                  <th>Cohort</th>
                  <th>Source</th>
                  <th className="num">N</th>
                  <th className="num">QWK (95% CI)</th>
                  <th className="num">rDR AUROC (95% CI)</th>
                  <th className="num">Sens @ t_ref</th>
                  <th className="num">Spec @ t_ref</th>
                  <th className="num">ECE</th>
                  <th className="num">PDR Auto-Clear</th>
                </tr>
              </thead>
              <tbody>
                {COHORT_BENCHMARKS.map((row) => (
                  <tr key={row.cohort}>
                    <td>
                      <strong>{row.cohort}</strong>
                    </td>
                    <td>{row.setting}</td>
                    <td className="num">{row.n.toLocaleString()}</td>
                    <td className="num">{row.qwk}</td>
                    <td className="num">{row.auroc}</td>
                    <td className="num">{row.sens}</td>
                    <td className="num">{row.spec}</td>
                    <td className="num">{row.ece}</td>
                    <td className="num">{row.pdrAutoClear}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="audit-strip">
            {SAFETY_AUDITS.map((item) => (
              <div className="audit-cell" key={item.label}>
                <div className="spec-label">{item.label}</div>
                <div className="audit-val">{item.value}</div>
                <div className="col-body">{item.detail}</div>
              </div>
            ))}
          </div>

          <div className="clinical-note">
            <strong>Intended Use Notice:</strong> ARGUS-Scan is clinical decision-support and
            screening research software. It is not cleared as an autonomous diagnostic medical
            device; all triage outputs and abstained cases require oversight by a qualified eye care
            professional.
          </div>
        </div>
      </section>

      <section id="deployment" className="band" style={{ borderBottom: "none" }}>
        <div className="container">
          <div className="band-header">
            <div className="band-index">03 / WORKSTATION SETUP</div>
            <div>
              <h2 className="band-title">One-Click Local Installation</h2>
              <p className="band-desc">
                Model weights are excluded from the source repository and downloaded automatically
                during setup. Once installed, ARGUS-Scan runs offline without external network calls.
              </p>
            </div>
          </div>

          <div className="ruled-3">
            <div className="ruled-col">
              <div className="col-kicker">STEP 01</div>
              <h3 className="col-title">Clone the Repository</h3>
              <p className="col-body">
                Retrieve the application source, calibration profile, and setup scripts from GitHub.
              </p>
              <div className="cmd-block">
                git clone https://github.com/Frostyanand/Project-ARGUS.git
              </div>
            </div>

            <div className="ruled-col">
              <div className="col-kicker">STEP 02</div>
              <h3 className="col-title">Run Automated Setup</h3>
              <p className="col-body">
                Creates an isolated Python environment, installs GPU or CPU dependencies, downloads
                and verifies model checkpoints, and compiles the desktop launcher.
              </p>
              <div className="cmd-block">setup.bat</div>
            </div>

            <div className="ruled-col">
              <div className="col-kicker">STEP 03</div>
              <h3 className="col-title">Launch ARGUS-Scan</h3>
              <p className="col-body">
                Starts the local FastAPI inference server bound to loopback and opens the screening
                workspace in your default browser.
              </p>
              <div className="cmd-block">ARGUS-Scan.exe</div>
            </div>
          </div>

          <div style={{ marginTop: "28px", display: "flex", alignItems: "center", gap: "18px" }}>
            {mode === "local" ? (
              <button
                type="button"
                className="btn-primary"
                onClick={() => onNavigate("/scan")}
              >
                Open Screening Workspace
              </button>
            ) : (
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="btn-primary"
              >
                Get ARGUS-Scan on GitHub
              </a>
            )}
          </div>
        </div>
      </section>

      <footer className="site-footer">
        <div className="container">
          <div className="footer-inner" style={{ borderTop: "1px solid var(--border)", paddingTop: "24px" }}>
            <span>ARGUS-Scan · Model dr-v1.0.0 · Local Retinal Screening System</span>
            <a href={GITHUB_REPO_URL} target="_blank" rel="noreferrer" className="link-inline">
              GitHub Repository
            </a>
          </div>
        </div>
      </footer>
    </main>
  );
};
