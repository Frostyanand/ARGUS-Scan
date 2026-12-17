import React, { useState } from "react";
import { RetinalCurtainViewer } from "./RetinalCurtainViewer";

type ViewPreset = "curtain" | "fundus" | "attention";

interface DemoCase {
  id: string;
  tabLabel: string;
  datasetTag: string;
  headline: string;
  explanation: string;
  fundusSrc: string;
  gradcamSrc: string;
  qualityPct: string;
  referablePct: number;
  vtdrPct: number;
  triageAction: string;
  gradeLabel: string;
}

const DEMO_CASES: DemoCase[] = [
  {
    id: "case-1",
    tabLabel: "Sample 01 · Macular Exudates",
    datasetTag: "DDR External Validation · Case 007-1853-100",
    headline: "Moderate Diabetic Retinopathy Detected — Specialist Referral Advised",
    explanation:
      "Warm regions highlight scattered microaneurysms and hard exudate clusters near the macula and superior temporal arcade, matching physician-annotated lesion masks.",
    fundusSrc: "/clinical/case-1-fundus.png",
    gradcamSrc: "/clinical/case-1-gradcam.png",
    qualityPct: "98.8%",
    referablePct: 91.1,
    vtdrPct: 4.9,
    triageAction: "Refer to Ophthalmology",
    gradeLabel: "ICDR Grade 2 (Moderate NPDR)",
  },
  {
    id: "case-2",
    tabLabel: "Sample 02 · Focal Hemorrhage",
    datasetTag: "DDR External Validation · Case 007-2403-100",
    headline: "Focal Retinal Pathology Localized — Referable Threshold Crossed",
    explanation:
      "Attention concentrates directly on an inferior retinal hemorrhage while keeping background vessels unhighlighted, confirming evidence-based grading.",
    fundusSrc: "/clinical/case-2-fundus.png",
    gradcamSrc: "/clinical/case-2-gradcam.png",
    qualityPct: "99.4%",
    referablePct: 87.6,
    vtdrPct: 6.2,
    triageAction: "Refer to Ophthalmology",
    gradeLabel: "ICDR Grade 2 (Moderate NPDR)",
  },
];

export const HeroStage: React.FC = () => {
  const [caseIdx, setCaseIdx] = useState(0);
  const [viewMode, setViewMode] = useState<ViewPreset>("curtain");
  const [transitioning, setTransitioning] = useState(false);

  const active = DEMO_CASES[caseIdx];

  const handleCaseSwitch = (idx: number) => {
    if (idx === caseIdx) return;
    setTransitioning(true);
    window.setTimeout(() => {
      setCaseIdx(idx);
      setTransitioning(false);
    }, 150);
  };

  return (
    <div className="hero-stage" id="interactive-preview">
      <div className="stage-toolbar stage-toolbar--hero">
        <div className="dark-tab-group stage-sample-tabs" role="tablist" aria-label="Sample retinal scans">
          {DEMO_CASES.map((item, idx) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={caseIdx === idx}
              className={`dark-tab-btn ${caseIdx === idx ? "active" : ""}`}
              onClick={() => handleCaseSwitch(idx)}
            >
              {item.tabLabel}
            </button>
          ))}
        </div>

        <div className="dark-tab-group stage-mode-tabs" role="tablist" aria-label="Display mode">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "curtain"}
            className={`dark-tab-btn ${viewMode === "curtain" ? "active" : ""}`}
            onClick={() => setViewMode("curtain")}
          >
            Interactive Lens
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "fundus"}
            className={`dark-tab-btn ${viewMode === "fundus" ? "active" : ""}`}
            onClick={() => setViewMode("fundus")}
          >
            Original Fundus
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "attention"}
            className={`dark-tab-btn ${viewMode === "attention" ? "active" : ""}`}
            onClick={() => setViewMode("attention")}
          >
            Lesion Map
          </button>
        </div>
      </div>

      <div className="hero-stage-body">
        <div className="stage-visual-pane">
          {viewMode === "curtain" ? (
            <RetinalCurtainViewer
              leftSrc={active.fundusSrc}
              rightSrc={active.gradcamSrc}
              leftLabel="Color Fundus"
              rightLabel="Lesion Attention"
              transitioning={transitioning}
            />
          ) : (
            <div className="curtain-root" style={{ cursor: "default" }}>
              <img
                src={viewMode === "fundus" ? active.fundusSrc : active.gradcamSrc}
                alt={
                  viewMode === "fundus"
                    ? "Color fundus photograph"
                    : "ConvNeXt Grad-CAM lesion attention heatmap"
                }
                className={`curtain-img ${transitioning ? "transitioning" : ""}`}
              />
              <span className="curtain-tag curtain-tag--left">
                {viewMode === "fundus" ? "Color Fundus" : "ConvNeXt-B Grad-CAM"}
              </span>
            </div>
          )}
          <div className="stage-hint">
            {viewMode === "curtain"
              ? "Drag the lens divider left or right to compare the raw retina against model attention."
              : "Switch to Interactive Lens to compare fundus vessels and lesion attention in place."}
          </div>
        </div>

        <div className="stage-readout-pane">
          <div className={`stage-readout-content ${transitioning ? "transitioning" : ""}`}>
            <div className="stage-kicker">{active.datasetTag}</div>
            <h2 className="stage-verdict-title">{active.headline}</h2>
            <p className="stage-verdict-copy">{active.explanation}</p>

            <div className="stage-meters">
              <div>
                <div className="stage-meter-row">
                  <span className="stage-meter-label">Image Quality Check</span>
                  <span className="stage-meter-val">Passed · {active.qualityPct} gradable</span>
                </div>
                <div className="stage-meter-track">
                  <div className="stage-meter-fill" style={{ width: active.qualityPct }} />
                </div>
              </div>

              <div>
                <div className="stage-meter-row">
                  <span className="stage-meter-label">Referable DR Likelihood</span>
                  <span className="stage-meter-val">{active.referablePct.toFixed(1)}%</span>
                </div>
                <div className="stage-meter-track">
                  <div
                    className="stage-meter-fill"
                    style={{ width: `${active.referablePct}%`, background: "#e59f4c" }}
                  />
                </div>
              </div>

              <div className="stage-meter-row">
                <span className="stage-meter-label">Sight-Threatening Risk</span>
                <span className="stage-meter-val">{active.vtdrPct.toFixed(1)}% (Negative)</span>
              </div>

              <div className="stage-meter-row">
                <span className="stage-meter-label">Clinical Grade</span>
                <span className="stage-meter-val">{active.gradeLabel}</span>
              </div>

              <div className="stage-meter-row">
                <span className="stage-meter-label">Recommended Action</span>
                <span className="stage-meter-val" style={{ color: "#f3c178" }}>
                  {active.triageAction}
                </span>
              </div>
            </div>
          </div>

          <div className="stage-foot-note">
            <span>3.18× DDR lesion enrichment vs. baseline</span>
            <span>Runs 100% locally via ARGUS-Scan.exe</span>
          </div>
        </div>
      </div>
    </div>
  );
};
