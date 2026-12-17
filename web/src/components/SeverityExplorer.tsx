import React, { useState } from "react";

interface StageInfo {
  grade: number;
  shortName: string;
  clinicalName: string;
  color: string;
  plainSummary: string;
  eyeChanges: string;
  symptoms: string;
  clinicalCriteria: string;
  referralStatus: string;
  argusAction: string;
}

const STAGES: StageInfo[] = [
  {
    grade: 0,
    shortName: "No Apparent DR",
    clinicalName: "ICDR Grade 0 · No Apparent Diabetic Retinopathy",
    color: "var(--status-routine)",
    plainSummary:
      "Healthy retinal blood vessels with no visible diabetic micro-damage on the photograph.",
    eyeChanges:
      "Blood vessels supply oxygen across the retina normally without small bulges, leaks, or swelling.",
    symptoms: "None. Vision feels normal.",
    clinicalCriteria: "No microaneurysms, hemorrhages, exudates, or neovascularization.",
    referralStatus: "Non-referable · Routine monitoring",
    argusAction: "Rescreen in 12 months when image quality passes and uncertainty is low.",
  },
  {
    grade: 1,
    shortName: "Mild NPDR",
    clinicalName: "ICDR Grade 1 · Mild Non-Proliferative DR",
    color: "var(--status-mild)",
    plainSummary:
      "Early microscopic bulges (microaneurysms) appear on tiny retinal vessels—the earliest visible warning sign.",
    eyeChanges:
      "Small localized weak spots form in capillary walls, though larger blood flow remains intact.",
    symptoms: "Typically zero symptoms. Patients rarely notice any blur or vision loss.",
    clinicalCriteria: "Microaneurysms only, with no retinal hemorrhages or hard exudates.",
    referralStatus: "Non-referable · Closer glycemic & annual retinal follow-up",
    argusAction: "Rescreen in 12 months unless borderline uncertainty triggers specialist review.",
  },
  {
    grade: 2,
    shortName: "Moderate NPDR",
    clinicalName: "ICDR Grade 2 · Moderate Non-Proliferative DR",
    color: "var(--status-refer)",
    plainSummary:
      "More retinal vessels become blocked or leak fluid and lipids into surrounding retinal tissue.",
    eyeChanges:
      "Small dot/blot hemorrhages and hard exudates begin accumulating. This is the critical threshold for specialist referral.",
    symptoms: "Often still symptom-free unless swelling reaches the central macula.",
    clinicalCriteria: "More than just microaneurysms, but less than Severe NPDR criteria.",
    referralStatus: "Referable DR · Ophthalmology evaluation advised",
    argusAction: "Flags scan as Referable DR and highlights lesion regions via Grad-CAM.",
  },
  {
    grade: 3,
    shortName: "Severe NPDR",
    clinicalName: "ICDR Grade 3 · Severe Non-Proliferative DR",
    color: "var(--status-severe)",
    plainSummary:
      "Widespread retinal blood vessels are occluded, starving parts of the retina of oxygen.",
    eyeChanges:
      "Multiple quadrants show extensive hemorrhages or venous beading, signaling imminent risk of fragile new vessel growth.",
    symptoms: "May still feel mild or patchy, even while risk of sudden vision loss rises sharply.",
    clinicalCriteria:
      "Any 4-2-1 rule feature: >20 intraretinal hemorrhages in 4 quadrants, venous beading in 2+, or IRMA in 1+.",
    referralStatus: "Sight-Threatening DR · Urgent referral",
    argusAction: "Triggers Urgent Ophthalmology Referral and protects against low-grade undercalling.",
  },
  {
    grade: 4,
    shortName: "Proliferative DR",
    clinicalName: "ICDR Grade 4 · Proliferative Diabetic Retinopathy",
    color: "var(--status-urgent)",
    plainSummary:
      "Fragile abnormal blood vessels grow across the retina or optic disc and can bleed or cause detachment.",
    eyeChanges:
      "Without prompt treatment (laser photocoagulation or anti-VEGF therapy), vitreous hemorrhage or scar contraction threatens permanent blindness.",
    symptoms: "Floaters, dark cobwebs, sudden blur, or partial vision loss.",
    clinicalCriteria: "Neovascularization on disc/elsewhere or vitreous/preretinal hemorrhage.",
    referralStatus: "Sight-Threatening DR · Immediate urgent ophthalmology care",
    argusAction: "0 / 97 PDR cases missed (auto-cleared) across Messidor-2 and IDRiD external validations.",
  },
];

export const SeverityExplorer: React.FC = () => {
  const [selected, setSelected] = useState(2);
  const stage = STAGES[selected];

  return (
    <div>
      <div className="severity-tabs" role="tablist" aria-label="Diabetic retinopathy severity stages">
        {STAGES.map((s, idx) => (
          <button
            key={s.grade}
            type="button"
            role="tab"
            aria-selected={selected === idx}
            className={`severity-tab ${selected === idx ? "active" : ""}`}
            onClick={() => setSelected(idx)}
          >
            <div className="severity-tab-grade">
              <span className="severity-dot" style={{ background: s.color }} />
              <span>GRADE {s.grade}</span>
            </div>
            <div className="severity-tab-name">{s.shortName}</div>
          </button>
        ))}
      </div>

      <div className="severity-panel" role="tabpanel">
        <div className="severity-col">
          <div className="stage-kicker" style={{ color: stage.color }}>
            {stage.clinicalName}
          </div>
          <h3 className="severity-heading">{stage.plainSummary}</h3>

          <div className="severity-sub-label">What is happening in the eye</div>
          <p className="severity-copy">{stage.eyeChanges}</p>

          <div className="severity-sub-label">What a person typically notices</div>
          <p className="severity-copy">{stage.symptoms}</p>
        </div>

        <div className="severity-col" style={{ background: "var(--bg-canvas)" }}>
          <div className="rail-heading">Clinical Grading &amp; Triage</div>
          <div className="severity-meta-list">
            <div className="severity-meta-item" style={{ borderTop: "none", paddingTop: 0 }}>
              <div className="severity-sub-label" style={{ marginTop: 0 }}>
                ICDR Clinical Criteria
              </div>
              <p className="severity-copy">{stage.clinicalCriteria}</p>
            </div>

            <div className="severity-meta-item">
              <div className="severity-sub-label" style={{ marginTop: 0 }}>
                Clinical Action
              </div>
              <p className="severity-copy" style={{ color: "var(--ink-primary)", fontWeight: 500 }}>
                {stage.referralStatus}
              </p>
            </div>

            <div className="severity-meta-item">
              <div className="severity-sub-label" style={{ marginTop: 0 }}>
                ARGUS-Scan Behavior
              </div>
              <p className="severity-copy">{stage.argusAction}</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
