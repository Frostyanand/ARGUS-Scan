import React, { useState } from "react";
import { ArgusLogo } from "../components/ArgusLogo";
import { HeroStage } from "../components/HeroStage";
import { PipelineWalkthrough } from "../components/PipelineWalkthrough";
import { SeverityExplorer } from "../components/SeverityExplorer";
import { GITHUB_REPO_URL } from "../config";
import { COHORT_BENCHMARKS } from "../data/benchmarks";
import { useReveal } from "../hooks/useReveal";
import type { HealthState, RuntimeMode } from "../types/api";

interface LandingProps {
  mode: RuntimeMode;
  health: HealthState | null;
  onNavigate: (path: string) => void;
}

const ArrowRight: React.FC = () => (
  <svg
    className="btn-arrow"
    width="15"
    height="15"
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden="true"
  >
    <path
      d="M3.5 8H12.5M12.5 8L8.5 4M12.5 8L8.5 12"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const Landing: React.FC<LandingProps> = ({ mode, health, onNavigate }) => {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const revUnderstanding = useReveal<HTMLElement>();
  const revPipeline = useReveal<HTMLElement>();
  const revPrivacy = useReveal<HTMLElement>();
  const revValidation = useReveal<HTMLElement>();
  const revInstall = useReveal<HTMLElement>();

  const copyCommand = (id: string, cmd: string) => {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(cmd).catch(() => {});
    }
    setCopiedId(id);
    window.setTimeout(() => {
      setCopiedId((cur) => (cur === id ? null : cur));
    }, 1800);
  };

  const renderLocalStatus = () => {
    if (mode !== "local" || !health) return null;
    const dotClass = health.error
      ? "status-dot--error"
      : health.ready
        ? "status-dot--ready"
        : "status-dot--loading";

    const text = health.error
      ? health.error
      : health.ready
        ? `Local engine ready · ${health.device} · ${health.models_loaded.length} graders + quality gate`
        : `${health.status_msg}${
            health.progress.total > 0
              ? ` (${health.progress.loaded}/${health.progress.total})`
              : ""
          } · ${health.device}`;

    return (
      <div className="hero-local-meta">
        <span className={`status-dot ${dotClass}`} />
        <span>{text}</span>
      </div>
    );
  };

  return (
    <main>
      <section className="hero-section">
        <div className="container">
          <div className="hero-masthead">
            <div>
              <div className="eyebrow">Offline Retinal Screening Software</div>
              <h1 className="hero-title">
                Catch diabetic eye disease early—right on your own computer.
              </h1>
            </div>

            <div className="hero-lead-col">
              <p className="hero-lead">
                ARGUS-Scan evaluates color retinal photographs for image clarity, grades diabetic
                retinopathy across five clinical stages, and highlights visible lesions locally—so
                patient scans never leave your workstation.
              </p>

              <div className="hero-cta-row">
                {mode === "local" ? (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => onNavigate("/scan")}
                  >
                    <span>Open Screening Workspace</span>
                    <ArrowRight />
                  </button>
                ) : (
                  <a
                    href={GITHUB_REPO_URL}
                    target="_blank"
                    rel="noreferrer"
                    className="btn-primary"
                  >
                    <span>Get ARGUS-Scan</span>
                    <ArrowRight />
                  </a>
                )}

                <a href="#interactive-preview" className="link-inline">
                  <span>Try interactive lens</span>
                  <svg
                    className="btn-arrow"
                    width="14"
                    height="14"
                    viewBox="0 0 16 16"
                    fill="none"
                    aria-hidden="true"
                  >
                    <path
                      d="M8 3.5V12.5M8 12.5L4 8.5M8 12.5L12 8.5"
                      stroke="currentColor"
                      strokeWidth="1.6"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </a>
              </div>

              {renderLocalStatus()}
            </div>
          </div>

          <HeroStage />
        </div>
      </section>

      <section
        id="understanding"
        ref={revUnderstanding.ref}
        className={`band reveal ${revUnderstanding.visible ? "is-visible" : ""}`}
      >
        <div className="container">
          <div className="band-header">
            <div className="band-index">01 / CLINICAL CONTEXT</div>
            <div>
              <h2 className="band-title">Why Early Screening Matters</h2>
              <p className="band-desc">
                Diabetic retinopathy damages microscopic blood vessels in the back of the eye.
                Earlier stages typically cause zero noticeable vision changes—making retinal
                screening essential before permanent damage occurs. Select any stage below to see
                how it affects the retina.
              </p>
            </div>
          </div>

          <SeverityExplorer />
        </div>
      </section>

      <section
        id="how-it-works"
        ref={revPipeline.ref}
        className={`band band--alt reveal ${revPipeline.visible ? "is-visible" : ""}`}
      >
        <div className="container">
          <div className="band-header">
            <div className="band-index">02 / ARCHITECTURE</div>
            <div>
              <h2 className="band-title">How ARGUS-Scan Evaluates Every Image</h2>
              <p className="band-desc">
                Instead of outputting a single opaque score, every photograph passes through three
                sequential safety and grading checks designed to prevent false reassurance.
              </p>
            </div>
          </div>

          <PipelineWalkthrough />
        </div>
      </section>

      <section
        ref={revPrivacy.ref}
        className={`band reveal ${revPrivacy.visible ? "is-visible" : ""}`}
      >
        <div className="container">
          <div className="band-header">
            <div className="band-index">03 / WORKSTATION DESIGN</div>
            <div>
              <h2 className="band-title">Built for Privacy, Speed, and Clinical Clarity</h2>
              <p className="band-desc">
                Designed as self-contained desktop screening software with zero cloud dependencies
                after setup.
              </p>
            </div>
          </div>

          <div className="feature-grid-2x2">
            <div className="feature-cell">
              <div className="feature-icon-wrap" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                  <rect
                    x="5"
                    y="11"
                    width="14"
                    height="9"
                    rx="2"
                    stroke="currentColor"
                    strokeWidth="1.6"
                  />
                  <path
                    d="M8 11V7a4 4 0 1 1 8 0v4"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                  />
                </svg>
              </div>
              <h3 className="feature-title">100% Offline Execution</h3>
              <p className="feature-copy">
                All quality checks, neural inference, and heatmap rendering run locally on loopback
                (<span className="mono">127.0.0.1</span>). No retinal images or reports are uploaded
                to external servers.
              </p>
            </div>

            <div className="feature-cell">
              <div className="feature-icon-wrap" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                  <rect
                    x="6"
                    y="6"
                    width="12"
                    height="12"
                    rx="2"
                    stroke="currentColor"
                    strokeWidth="1.6"
                  />
                  <path
                    d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                  />
                </svg>
              </div>
              <h3 className="feature-title">NVIDIA GPU &amp; CPU Ready</h3>
              <p className="feature-copy">
                Setup automatically detects an NVIDIA GPU for CUDA acceleration and falls back to
                standard CPU execution seamlessly when no discrete GPU is present.
              </p>
            </div>

            <div className="feature-cell">
              <div className="feature-icon-wrap" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M2.5 12S6.5 5.5 12 5.5 21.5 12 21.5 12 17.5 18.5 12 18.5 2.5 12 2.5 12Z"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinejoin="round"
                  />
                  <circle cx="12" cy="12" r="3" stroke="currentColor" strokeWidth="1.6" />
                </svg>
              </div>
              <h3 className="feature-title">Visual Lesion Localization</h3>
              <p className="feature-copy">
                Every graded scan generates a ConvNeXt-Base Grad-CAM attention overlay alongside the
                original and contrast-enhanced views so reviewers can inspect what triggered the
                grade.
              </p>
            </div>

            <div className="feature-cell">
              <div className="feature-icon-wrap" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M9 12l2 2 4-4"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                  <path
                    d="M12 3l7 3v6c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6l7-3Z"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
              <h3 className="feature-title">Frozen, Verifiable Calibration</h3>
              <p className="feature-copy">
                Operating thresholds, temperature scalars, and conformal quantiles are locked and
                cryptographically hashed before external validation, with structured JSON export per
                scan.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section
        id="validation"
        ref={revValidation.ref}
        className={`band band--alt reveal ${revValidation.visible ? "is-visible" : ""}`}
      >
        <div className="container">
          <div className="band-header">
            <div className="band-index">04 / EVIDENCE</div>
            <div>
              <h2 className="band-title">Validated Across Independent Retinal Cohorts</h2>
              <p className="band-desc">
                Evaluated once with frozen operating thresholds on held-out internal splits and two
                independent external clinical datasets (Messidor-2 and IDRiD).
              </p>
            </div>
          </div>

          <div className="evidence-kpis">
            <div className="evidence-kpi">
              <div className="evidence-kpi-label">Messidor-2 External</div>
              <div className="evidence-kpi-val">0.985 AUROC</div>
              <p className="evidence-kpi-desc">
                95% CI (0.980–0.989) across 1,726 adjudicated retinal photographs with 97.9%
                specificity.
              </p>
            </div>

            <div className="evidence-kpi">
              <div className="evidence-kpi-label">Urgent Case Safety</div>
              <div className="evidence-kpi-val">0 / 97 missed</div>
              <p className="evidence-kpi-desc">
                Zero proliferative DR (Grade 4) cases erroneously auto-cleared across Messidor-2
                (0/35) and IDRiD (0/62).
              </p>
            </div>

            <div className="evidence-kpi">
              <div className="evidence-kpi-label">Lesion Grounding</div>
              <div className="evidence-kpi-val">3.18× DDR</div>
              <p className="evidence-kpi-desc">
                Grad-CAM attention energy concentrates 3.18× higher inside annotated DDR lesion
                masks than random baseline.
              </p>
            </div>
          </div>

          <div className="table-wrap table-wrap--desktop">
            <table className="clinical-table">
              <thead>
                <tr>
                  <th>Cohort</th>
                  <th>Source</th>
                  <th className="num">N</th>
                  <th className="num">QWK (95% CI)</th>
                  <th className="num">rDR AUROC (95% CI)</th>
                  <th className="num">Sensitivity</th>
                  <th className="num">Specificity</th>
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

          <div className="cohort-cards-mobile" aria-label="Validation benchmark summary by cohort">
            {COHORT_BENCHMARKS.map((row) => (
              <article className="cohort-card" key={row.cohort}>
                <div className="cohort-card-head">
                  <div>
                    <div className="cohort-card-title">{row.cohort}</div>
                    <div className="cohort-card-source">{row.setting}</div>
                  </div>
                  <span className="cohort-card-n mono">n = {row.n.toLocaleString()}</span>
                </div>
                <div className="cohort-card-grid">
                  <div className="cohort-stat">
                    <span className="cohort-stat-label">QWK (95% CI)</span>
                    <span className="cohort-stat-val mono">{row.qwk}</span>
                  </div>
                  <div className="cohort-stat">
                    <span className="cohort-stat-label">rDR AUROC (95% CI)</span>
                    <span className="cohort-stat-val mono">{row.auroc}</span>
                  </div>
                  <div className="cohort-stat">
                    <span className="cohort-stat-label">Sensitivity</span>
                    <span className="cohort-stat-val mono">{row.sens}</span>
                  </div>
                  <div className="cohort-stat">
                    <span className="cohort-stat-label">Specificity</span>
                    <span className="cohort-stat-val mono">{row.spec}</span>
                  </div>
                  <div className="cohort-stat">
                    <span className="cohort-stat-label">Calibration (ECE)</span>
                    <span className="cohort-stat-val mono">{row.ece}</span>
                  </div>
                  <div className="cohort-stat">
                    <span className="cohort-stat-label">PDR Auto-Clear</span>
                    <span className="cohort-stat-val mono">{row.pdrAutoClear}</span>
                  </div>
                </div>
              </article>
            ))}
          </div>

          <div className="metric-legend">
            <strong>Plain-English Guide:</strong>{" "}
            <strong>rDR AUROC</strong> measures how cleanly the model separates referable cases
            from healthy/mild ones (1.000 is perfect). <strong>QWK</strong> measures five-grade
            severity agreement with specialist graders. <strong>ECE</strong> measures probability
            calibration error (closer to 0 is better). <strong>PDR Auto-Clear</strong> counts
            sight-threatening Grade 4 cases mistakenly cleared without referral.
          </div>

          <div className="clinical-note">
            <strong>Intended Use Notice:</strong> ARGUS-Scan is clinical decision-support and
            screening research software. It is not cleared as an autonomous diagnostic medical
            device; all screening outputs and deferred cases require review by a qualified eye care
            professional.
          </div>
        </div>
      </section>

      <section
        id="install"
        ref={revInstall.ref}
        className={`band reveal ${revInstall.visible ? "is-visible" : ""}`}
        style={{ borderBottom: "none" }}
      >
        <div className="container">
          <div className="band-header">
            <div className="band-index">05 / GET STARTED</div>
            <div>
              <h2 className="band-title">Ready to Run in Three Steps</h2>
              <p className="band-desc">
                Clone the repository, run the automated setup script to install dependencies and
                download model weights, and launch the local workstation interface.
              </p>
            </div>
          </div>

          <div className="install-grid">
            <div className="install-step">
              <div>
                <div className="pipeline-step-num">STEP 01</div>
                <h3 className="pipeline-step-title">Clone Repository</h3>
                <p className="pipeline-step-summary">
                  Download the application code, calibration profile, and setup scripts from GitHub.
                </p>
              </div>
              <div className="cmd-box">
                <span className="cmd-text">
                  git clone https://github.com/Frostyanand/ARGUS-Scan.git
                </span>
                <button
                  type="button"
                  className="copy-btn"
                  onClick={() =>
                    copyCommand(
                      "clone",
                      "git clone https://github.com/Frostyanand/ARGUS-Scan.git"
                    )
                  }
                >
                  {copiedId === "clone" ? "Copied" : "Copy"}
                </button>
              </div>
            </div>

            <div className="install-step">
              <div>
                <div className="pipeline-step-num">STEP 02</div>
                <h3 className="pipeline-step-title">Run One-Click Setup</h3>
                <p className="pipeline-step-summary">
                  Sets up Python, installs GPU or CPU PyTorch, fetches model weights, and compiles
                  the desktop launcher.
                </p>
              </div>
              <div className="cmd-box">
                <span className="cmd-text">setup.bat</span>
                <button
                  type="button"
                  className="copy-btn"
                  onClick={() => copyCommand("setup", "setup.bat")}
                >
                  {copiedId === "setup" ? "Copied" : "Copy"}
                </button>
              </div>
            </div>

            <div className="install-step">
              <div>
                <div className="pipeline-step-num">STEP 03</div>
                <h3 className="pipeline-step-title">Launch ARGUS-Scan</h3>
                <p className="pipeline-step-summary">
                  Double-click the executable to start the local inference engine and open the
                  screening workspace.
                </p>
              </div>
              <div className="cmd-box">
                <span className="cmd-text">ARGUS-Scan.exe</span>
                <button
                  type="button"
                  className="copy-btn"
                  onClick={() => copyCommand("exe", "ARGUS-Scan.exe")}
                >
                  {copiedId === "exe" ? "Copied" : "Copy"}
                </button>
              </div>
            </div>
          </div>

          <div className="install-cta-row">
            {mode === "local" ? (
              <button
                type="button"
                className="btn-primary"
                onClick={() => onNavigate("/scan")}
              >
                <span>Open Screening Workspace</span>
                <ArrowRight />
              </button>
            ) : (
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="btn-primary"
              >
                <span>Get ARGUS-Scan on GitHub</span>
                <ArrowRight />
              </a>
            )}
          </div>
        </div>
      </section>

      <footer className="site-footer">
        <div className="container">
          <div
            className="footer-inner"
            style={{ borderTop: "1px solid var(--border)", paddingTop: "28px" }}
          >
            <ArgusLogo />
            <div className="footer-links">
              <a href="#understanding" className="nav-link">
                Understanding DR
              </a>
              <a href="#how-it-works" className="nav-link">
                How It Works
              </a>
              <a href="#validation" className="nav-link">
                Validation
              </a>
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="link-inline"
              >
                GitHub Repository
              </a>
              <span className="mono" style={{ fontSize: "12px", color: "var(--ink-tertiary)" }}>
                Model dr-v2.0.0
              </span>
            </div>
          </div>
        </div>
      </footer>
    </main>
  );
};
