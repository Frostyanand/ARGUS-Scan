import React, { useEffect, useRef, useState } from "react";
import { RetinalCurtainViewer } from "../components/RetinalCurtainViewer";
import { GITHUB_REPO_URL } from "../config";
import type { HealthState, PredictResponse, RuntimeMode, SampleItem, SamplesResponse } from "../types/api";

interface WorkspaceProps {
  mode: RuntimeMode;
  checking: boolean;
  health: HealthState | null;
  onNavigate: (path: string) => void;
}

type ViewportTab = "curtain" | "compare" | "gradcam_b64" | "raw_b64" | "fov_b64" | "graham_b64";

const ICDR_LABELS = [
  "Grade 0 — No Apparent DR",
  "Grade 1 — Mild NPDR",
  "Grade 2 — Moderate NPDR",
  "Grade 3 — Severe NPDR",
  "Grade 4 — Proliferative DR",
];

const SHORT_GRADES = ["0: No DR", "1: Mild", "2: Moderate", "3: Severe", "4: PDR"];

const BACKBONE_NAMES: Record<string, string> = {
  m1_dinov3_f0: "DINOv3 ViT-L/16 (Fold 0)",
  m2_convnext_f0: "ConvNeXt-Base (Fold 0)",
  m2_convnext_f1: "ConvNeXt-Base (Fold 1)",
  m3_effnet_f0: "EfficientNetV2-M Graham (Fold 0)",
  m3_effnet_f1: "EfficientNetV2-M Graham (Fold 1)",
};

const ABSTAIN_REASON_TEXT: Record<string, string> = {
  conformal_boundary: "Uncertainty range spans across the referral decision boundary.",
  ensemble_disagreement: "Individual model predictions diverged beyond calibrated tolerance.",
  ood: "Retinal appearance differs significantly from calibrated training cohorts.",
  severe_error_guard: "High sight-threatening risk conflicted with a lower ordinal grade.",
  inconsistent_low_pref_high_grade: "Ordinal grade and referral probability disagreed.",
};

function getTriageDisplay(res: PredictResponse) {
  const { decision } = res;
  switch (decision.triage) {
    case "rescreen_12m":
      return {
        label: "Rescreen in 12 Months",
        tone: "routine" as const,
        summary: "No referable diabetic retinopathy detected within calibrated uncertainty bounds.",
      };
    case "refer":
      return {
        label: "Refer to Ophthalmology",
        tone: "refer" as const,
        summary: "Findings exceed the calibrated threshold for referable diabetic retinopathy.",
      };
    case "urgent_refer":
      return {
        label: "Urgent Ophthalmology Referral",
        tone: "urgent" as const,
        summary: "Sight-threatening diabetic retinopathy threshold exceeded.",
      };
    case "human_grader":
      return {
        label: "Defer to Human Specialist",
        tone: "refer" as const,
        summary: "Safety checks flagged this scan for manual review prior to clinical reporting.",
      };
    case "recapture":
    default:
      return {
        label: "Recapture Required",
        tone: "urgent" as const,
        summary:
          decision.ungradable_reason === "no_fov"
            ? "Circular retinal field-of-view could not be isolated in the uploaded image."
            : "Image quality gate rejected the capture due to insufficient clarity or illumination.",
      };
  }
}

export const Workspace: React.FC<WorkspaceProps> = ({ mode, checking, health, onNavigate }) => {
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [ttaViews, setTtaViews] = useState<8 | 1>(8);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [activeTab, setActiveTab] = useState<ViewportTab>("curtain");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (mode !== "local") return;
    let cancelled = false;
    fetch("/api/samples")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: SamplesResponse | null) => {
        if (!cancelled && data && Array.isArray(data.samples)) {
          setSamples(data.samples);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [mode]);

  if (checking) {
    return (
      <div className="container workspace-wrap">
        <div className="rail-panel" style={{ maxWidth: "560px" }}>
          <div className="rail-heading">Workstation Check</div>
          <p className="feature-copy">Checking local inference backend availability...</p>
        </div>
      </div>
    );
  }

  if (mode !== "local") {
    return (
      <div className="container workspace-wrap" style={{ paddingTop: "56px" }}>
        <div className="rail-panel" style={{ maxWidth: "620px", margin: "0 auto", padding: "32px" }}>
          <div className="eyebrow">Local Workstation Required</div>
          <h1 style={{ fontFamily: "var(--font-display)", fontSize: "24px", fontWeight: 700, marginBottom: "12px" }}>
            Screening inference runs locally on your computer.
          </h1>
          <p className="feature-copy" style={{ marginBottom: "24px" }}>
            To protect patient privacy and avoid transmitting retinal photographs over the internet,
            ARGUS-Scan executes all models on local hardware. Clone the repository and run{" "}
            <span className="mono">setup.bat</span> followed by <span className="mono">ARGUS-Scan.exe</span>.
          </p>
          <div style={{ display: "flex", gap: "12px", flexWrap: "wrap" }}>
            <a href={GITHUB_REPO_URL} target="_blank" rel="noreferrer" className="btn-primary">
              Get ARGUS-Scan on GitHub
            </a>
            <button type="button" className="btn-secondary" onClick={() => onNavigate("/")}>
              Return to Overview
            </button>
          </div>
        </div>
      </div>
    );
  }

  const runPredict = async (fd: FormData) => {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload?.detail || `Server returned HTTP ${res.status}`);
      }
      const typed = payload as PredictResponse;
      setResult(typed);
      if (typed.visuals.raw_b64 && typed.visuals.gradcam_b64) {
        setActiveTab("curtain");
      } else if (typed.visuals.fov_b64) {
        setActiveTab("fov_b64");
      } else {
        setActiveTab("raw_b64");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Inference request failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleFile = (file: File | undefined | null) => {
    if (!file) return;
    setSelectedFile(file);
    setSelectedSampleId(null);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("tta_views", String(ttaViews));
    void runPredict(fd);
  };

  const handleSample = (sampleId: string) => {
    setSelectedSampleId(sampleId);
    setSelectedFile(null);
    const fd = new FormData();
    fd.append("sample_id", sampleId);
    fd.append("tta_views", String(ttaViews));
    void runPredict(fd);
  };

  const handleRerun = () => {
    if (selectedFile) {
      handleFile(selectedFile);
    } else if (selectedSampleId) {
      handleSample(selectedSampleId);
    }
  };

  const handleDownloadJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result.decision, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${result.decision.image_uid || "argus-report"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const engineNotReady = Boolean(health?.error || (health?.missing_models?.length ?? 0) > 0);
  const verdict = result ? getTriageDisplay(result) : null;

  const availableTabs: { key: ViewportTab; label: string }[] = result
    ? [
        ...(result.visuals.raw_b64 && result.visuals.gradcam_b64
          ? [
              { key: "curtain" as const, label: "Interactive Lens" },
              { key: "compare" as const, label: "Side-by-Side" },
            ]
          : []),
        ...(result.visuals.gradcam_b64
          ? [{ key: "gradcam_b64" as const, label: "Lesion Map" }]
          : []),
        ...(result.visuals.raw_b64
          ? [{ key: "raw_b64" as const, label: "Original" }]
          : []),
        ...(result.visuals.fov_b64
          ? [{ key: "fov_b64" as const, label: "Field of View" }]
          : []),
        ...(result.visuals.graham_b64
          ? [{ key: "graham_b64" as const, label: "Contrast Enhanced" }]
          : []),
      ]
    : [];

  return (
    <div className="container workspace-wrap">
      <div className="workspace-shell">
        <aside className="rail-panel">
          <div className="rail-heading">1. Retinal Photograph</div>
          <div
            role="button"
            tabIndex={0}
            className={`dropzone ${dragActive ? "dropzone--active" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              handleFile(e.dataTransfer.files?.[0]);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.tif,.tiff,image/*"
              style={{ display: "none" }}
              onChange={(e) => {
                handleFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <div className="dropzone-title">Drop fundus photograph</div>
            <div className="dropzone-sub">or click to browse · PNG, JPEG, TIFF</div>
          </div>

          <div className="rail-heading" style={{ marginTop: "18px", marginBottom: "6px" }}>
            Inference Mode
          </div>
          <div className="segmented" role="group" aria-label="Test-time augmentation mode">
            <button
              type="button"
              className={`segmented-btn ${ttaViews === 8 ? "active" : ""}`}
              onClick={() => setTtaViews(8)}
            >
              Standard (8-view)
            </button>
            <button
              type="button"
              className={`segmented-btn ${ttaViews === 1 ? "active" : ""}`}
              onClick={() => setTtaViews(1)}
            >
              Fast (1-view)
            </button>
          </div>

          {(selectedFile || selectedSampleId) && (
            <div className="file-meta-row">
              <div className="file-name">
                Active: {selectedFile ? selectedFile.name : selectedSampleId}
              </div>
              <div style={{ display: "flex", gap: "8px" }}>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  style={{ flex: 1 }}
                  disabled={submitting}
                  onClick={handleRerun}
                >
                  Re-run Scan
                </button>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  disabled={submitting}
                  onClick={() => {
                    setSelectedFile(null);
                    setSelectedSampleId(null);
                    setResult(null);
                    setErrorMsg(null);
                  }}
                >
                  Clear
                </button>
              </div>
            </div>
          )}

          {samples.length > 0 && (
            <div className="sample-list">
              <div className="rail-heading">Local Reference Cases</div>
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className="sample-btn"
                  disabled={submitting}
                  onClick={() => handleSample(s.id)}
                >
                  <span className="sample-btn-title">{s.label}</span>
                  <span className="sample-btn-sub">{s.dataset}</span>
                </button>
              ))}
            </div>
          )}

          <div className="rail-telemetry">
            <div>Compute: {health?.device ?? "Detecting..."}</div>
            <div>
              Engine:{" "}
              {health?.ready
                ? `${health.models_loaded.length} graders + quality gate`
                : health?.status_msg ?? "Loading..."}
            </div>
            {result?.meta?.latency_ms !== undefined && (
              <div>
                Last scan: {result.meta.latency_ms} ms ({result.meta.tta_views ?? 1}×)
              </div>
            )}
          </div>
        </aside>

        <section aria-live="polite" style={{ minWidth: 0 }}>
          {engineNotReady && (
            <div className="alert-banner">
              <strong>Engine Setup Incomplete:</strong>{" "}
              {health?.error || "Model checkpoints are missing from dr/outputs/models/."} Run{" "}
              <span className="mono">setup.bat</span> from the repository root to download and
              verify checkpoints.
            </div>
          )}

          {errorMsg && (
            <div className="alert-banner">
              <strong>Analysis Error:</strong> {errorMsg}
            </div>
          )}

          {submitting && (
            <div className="rail-panel" style={{ marginBottom: "16px" }}>
              <div className="progress-bar-track">
                <div className="progress-bar-fill" />
              </div>
              <div style={{ fontSize: "14px", fontWeight: 500 }}>
                Running quality gate, {ttaViews}-view ensemble grading, and lesion localization...
              </div>
            </div>
          )}

          {!result && !submitting && (
            <div className="rail-panel" style={{ padding: "40px 28px" }}>
              <div className="eyebrow">Ready for Screening</div>
              <h2
                style={{
                  fontFamily: "var(--font-display)",
                  fontSize: "22px",
                  fontWeight: 700,
                  marginBottom: "10px",
                }}
              >
                Select or drop a macula-centered color fundus photograph.
              </h2>
              <p className="feature-copy" style={{ maxWidth: "58ch" }}>
                ARGUS-Scan evaluates capture quality first, computes calibrated five-grade ICDR
                probabilities across three model architectures, renders a Grad-CAM lesion attention
                lens, and flags uncertain cases for specialist review.
              </p>
            </div>
          )}

          {result && verdict && (
            <>
              <div className={`verdict-card verdict-card--${verdict.tone}`}>
                <div className="verdict-top">
                  <div>
                    <div className="verdict-kicker">
                      {result.decision.image_uid} · {result.meta.device} · {result.meta.latency_ms} ms
                      {result.meta.truth ? ` · Reference: ${result.meta.truth.label}` : ""}
                    </div>
                    <h1 className="verdict-title">{verdict.label}</h1>
                  </div>

                  <div className="verdict-grade">
                    {result.decision.grade !== undefined
                      ? ICDR_LABELS[result.decision.grade] ?? `Grade ${result.decision.grade}`
                      : "Ungradable"}
                    {result.decision.grade_flagged ? " (Flagged)" : ""}
                  </div>
                </div>

                <p className="verdict-rationale">{verdict.summary}</p>

                {(result.abstain_reasons?.length ?? 0) > 0 && (
                  <div className="verdict-rationale" style={{ color: "var(--status-refer)" }}>
                    {result.abstain_reasons!
                      .map((r) => ABSTAIN_REASON_TEXT[r] || r)
                      .join(" ")}
                  </div>
                )}
              </div>

              {availableTabs.length > 0 && (
                <div className="viewport-box">
                  <div className="stage-toolbar">
                    <div className="dark-tab-group" role="tablist" aria-label="Processed retinal views">
                      {availableTabs.map((t) => (
                        <button
                          key={t.key}
                          type="button"
                          role="tab"
                          aria-selected={activeTab === t.key}
                          className={`dark-tab-btn ${activeTab === t.key ? "active" : ""}`}
                          onClick={() => setActiveTab(t.key)}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>
                    <span
                      className="mono"
                      style={{ fontSize: "11px", color: "var(--ink-darkroom-muted)" }}
                    >
                      {result.decision.model_version}
                    </span>
                  </div>

                  <div className="viewport-darkroom">
                    {activeTab === "curtain" &&
                    result.visuals.raw_b64 &&
                    result.visuals.gradcam_b64 ? (
                      <>
                        <RetinalCurtainViewer
                          leftSrc={result.visuals.raw_b64}
                          rightSrc={result.visuals.gradcam_b64}
                          leftLabel="Original"
                          rightLabel="Lesion Attention"
                        />
                        <div className="stage-hint">
                          Drag the lens divider across the eye to inspect highlighted pathology.
                        </div>
                      </>
                    ) : activeTab === "compare" &&
                      result.visuals.raw_b64 &&
                      result.visuals.gradcam_b64 ? (
                      <div className="viewport-compare">
                        <div className="viewport-compare-item">
                          <img src={result.visuals.raw_b64} alt="Uploaded fundus photograph" />
                          <div className="viewport-compare-cap">Original Fundus</div>
                        </div>
                        <div className="viewport-compare-item">
                          <img src={result.visuals.gradcam_b64} alt="ConvNeXt lesion attention map" />
                          <div className="viewport-compare-cap">Lesion Attention (Grad-CAM)</div>
                        </div>
                      </div>
                    ) : (
                      <img
                        className="viewport-single"
                        src={
                          activeTab === "curtain" || activeTab === "compare"
                            ? result.visuals.gradcam_b64 || result.visuals.raw_b64
                            : result.visuals[activeTab]
                        }
                        alt="Retinal inspection view"
                      />
                    )}
                  </div>
                </div>
              )}

              <div className="readout-grid">
                <div className="readout-col">
                  <div className="rail-heading">Clinical Risk &amp; Quality</div>
                  <div className="kv-row">
                    <span className="kv-label">Referable DR (≥ G2)</span>
                    <span className="kv-val">
                      {result.decision.p_referable !== undefined
                        ? `${(result.decision.p_referable * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Sight-Threatening DR</span>
                    <span className="kv-val">
                      {result.decision.p_vtdr !== undefined
                        ? `${(result.decision.p_vtdr * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Quality · Good</span>
                    <span className="kv-val">
                      {result.decision.quality
                        ? `${(result.decision.quality.good * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Quality · Usable</span>
                    <span className="kv-val">
                      {result.decision.quality
                        ? `${(result.decision.quality.usable * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Quality · Reject</span>
                    <span className="kv-val">
                      {result.decision.quality
                        ? `${(result.decision.quality.reject * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                </div>

                <div className="readout-col">
                  <div className="rail-heading">ICDR Grade Distribution</div>
                  {(result.decision.grade_probs ?? [0, 0, 0, 0, 0]).map((p, idx) => (
                    <div className="grade-bar-row" key={SHORT_GRADES[idx]}>
                      <span>{SHORT_GRADES[idx]}</span>
                      <div className="grade-bar-track">
                        <div
                          className="grade-bar-fill"
                          style={{ width: `${Math.min(100, Math.max(0, p * 100)).toFixed(1)}%` }}
                        />
                      </div>
                      <span className="mono" style={{ textAlign: "right" }}>
                        {(p * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>

                <div className="readout-col">
                  <div className="rail-heading">Safety &amp; Uncertainty</div>
                  <div className="kv-row">
                    <span className="kv-label">Conformal Grade Set</span>
                    <span className="kv-val">
                      {result.decision.uncertainty
                        ? `[${result.decision.uncertainty.conformal_set.join(", ")}]`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Ensemble Dispersion</span>
                    <span className="kv-val">
                      {result.decision.uncertainty
                        ? result.decision.uncertainty.sigma_s.toFixed(4)
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">OOD Distance</span>
                    <span className="kv-val">
                      {result.decision.uncertainty
                        ? result.decision.uncertainty.ood_score.toFixed(2)
                        : "N/A"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Continuous Score</span>
                    <span className="kv-val">
                      {result.continuous_score !== undefined ? result.continuous_score : "N/A"}
                    </span>
                  </div>
                </div>
              </div>

              <details className="appendix-box">
                <summary className="appendix-summary">
                  Technical Appendix: Per-Backbone Outputs &amp; Structured Report
                </summary>
                <div className="appendix-content">
                  {Object.keys(result.per_model).length > 0 && (
                    <div className="table-wrap" style={{ marginBottom: "16px" }}>
                      <table className="clinical-table">
                        <thead>
                          <tr>
                            <th>Architecture Member</th>
                            <th className="num">Ordinal Score</th>
                            <th className="num">Predicted Grade</th>
                            <th className="num">P(Referable)</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(result.per_model).map(([k, v]) => (
                            <tr key={k}>
                              <td>{BACKBONE_NAMES[k] || k}</td>
                              <td className="num">{v.score}</td>
                              <td className="num">{v.grade}</td>
                              <td className="num">{(v.p_referable * 100).toFixed(1)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  <div
                    style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}
                  >
                    <span className="mono" style={{ fontSize: "12px", color: "var(--ink-secondary)" }}>
                      Structured Decision Payload
                    </span>
                    <button type="button" className="btn-secondary btn-sm" onClick={handleDownloadJson}>
                      Download JSON Report
                    </button>
                  </div>

                  <pre className="json-pre">{JSON.stringify(result.decision, null, 2)}</pre>
                </div>
              </details>
            </>
          )}
        </section>
      </div>
    </div>
  );
};
