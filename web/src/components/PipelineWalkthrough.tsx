import React, { useState } from "react";

interface PipelineStep {
  num: string;
  title: string;
  shortDesc: string;
  detailHeading: string;
  detailBody: string;
  stats: { value: string; label: string }[];
}

const STEPS: PipelineStep[] = [
  {
    num: "STEP 01",
    title: "Checks photo quality before grading",
    shortDesc:
      "Rejects blurry, dark, or cataract-obscured captures up front so poor photographs are never falsely marked healthy.",
    detailHeading: "Automated Image Quality Gate (ConvNeXt-Tiny)",
    detailBody:
      "Every uploaded photograph is first cropped around its circular retinal field of view and scored across three quality tiers: Good, Usable, or Reject. Captures below the calibrated quality floor immediately request a recapture instead of risking a false clearance.",
    stats: [
      { value: "91.4%", label: "Classification accuracy on 6,957 unseen EyeQ scans" },
      { value: "100%", label: "Severe cataract blur (σ = 8.0) intercepted with 0% silent miss" },
    ],
  },
  {
    num: "STEP 02",
    title: "Three distinct AI architectures inspect 8 views",
    shortDesc:
      "A Vision Transformer and two independent CNN families grade 8 rotated/flipped orientations for consensus.",
    detailHeading: "Multi-Family Ensemble + Calibrated Stacking",
    detailBody:
      "Rather than relying on a single network, ARGUS-Scan evaluates DINOv3 ViT-L/16, two ConvNeXt-Base folds, and two Ben Graham contrast-normalized EfficientNetV2-M folds across 8 dihedral views. A calibrated LightGBM stacker fuses those ordinal outputs into ICDR 0–4 probabilities and referral risk.",
    stats: [
      { value: "0.985", label: "External referable DR AUROC on Messidor-2 (1,726 eyes)" },
      { value: "3.18×", label: "Grad-CAM attention enrichment inside DDR lesion masks" },
    ],
  },
  {
    num: "STEP 03",
    title: "Knows when to ask a human specialist",
    shortDesc:
      "Borderline uncertainty, model disagreement, or unusual anatomy triggers specialist review rather than a guess.",
    detailHeading: "Conformal Prediction & Out-of-Distribution Guard",
    detailBody:
      "If the calibrated conformal grade set straddles the referral boundary, if ensemble members disagree beyond tolerance, or if Mahalanobis distance flags atypical retinal features, ARGUS-Scan abstains cleanly and routes the case to a human grader.",
    stats: [
      { value: "0 / 97", label: "Proliferative DR cases auto-cleared across Messidor-2 & IDRiD" },
      { value: "97.9%", label: "Specificity on Messidor-2 external grading at frozen thresholds" },
    ],
  },
];

export const PipelineWalkthrough: React.FC = () => {
  const [activeIdx, setActiveIdx] = useState(0);
  const active = STEPS[activeIdx];

  return (
    <div className="pipeline-grid">
      <div className="pipeline-steps" role="tablist" aria-label="Screening pipeline stages">
        {STEPS.map((step, idx) => (
          <button
            key={step.num}
            type="button"
            role="tab"
            aria-selected={activeIdx === idx}
            className={`pipeline-step-btn ${activeIdx === idx ? "active" : ""}`}
            onClick={() => setActiveIdx(idx)}
          >
            <div className="pipeline-step-num">{step.num}</div>
            <div className="pipeline-step-title">{step.title}</div>
            <p className="pipeline-step-summary">{step.shortDesc}</p>
          </button>
        ))}
      </div>

      <div className="pipeline-detail" role="tabpanel">
        <div>
          <div className="eyebrow" style={{ marginBottom: "8px" }}>
            {active.num} · TECHNICAL DETAIL
          </div>
          <h3 className="severity-heading">{active.detailHeading}</h3>
          <p className="severity-copy" style={{ marginTop: "10px" }}>
            {active.detailBody}
          </p>
        </div>

        <div className="pipeline-stat-grid">
          {active.stats.map((st) => (
            <div className="pipeline-stat-box" key={st.label}>
              <div className="pipeline-stat-val">{st.value}</div>
              <div className="pipeline-stat-label">{st.label}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
