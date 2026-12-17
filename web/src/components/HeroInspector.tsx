import React, { useState } from "react";

type ViewMode = "fundus" | "gradcam" | "split";

const CASES = [
  {
    id: "case-1",
    label: "Case 01",
    fundusSrc: "/clinical/case-1-fundus.png",
    gradcamSrc: "/clinical/case-1-gradcam.png",
    annotation: "DDR Audit Case 007-1853-100 · ICDR Grade 2 (Moderate NPDR)",
  },
  {
    id: "case-2",
    label: "Case 02",
    fundusSrc: "/clinical/case-2-fundus.png",
    gradcamSrc: "/clinical/case-2-gradcam.png",
    annotation: "DDR Audit Case 007-2403-100 · ICDR Grade 2 (Moderate NPDR)",
  },
];

export const HeroInspector: React.FC = () => {
  const [caseIdx, setCaseIdx] = useState(0);
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const active = CASES[caseIdx];

  return (
    <div className="inspector-frame">
      <div className="inspector-bar">
        <div className="tab-group" role="tablist" aria-label="Retinal view mode">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "fundus"}
            className={`tab-btn ${viewMode === "fundus" ? "active" : ""}`}
            onClick={() => setViewMode("fundus")}
          >
            Fundus
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "gradcam"}
            className={`tab-btn ${viewMode === "gradcam" ? "active" : ""}`}
            onClick={() => setViewMode("gradcam")}
          >
            Lesion Attention
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "split"}
            className={`tab-btn ${viewMode === "split" ? "active" : ""}`}
            onClick={() => setViewMode("split")}
          >
            Split Compare
          </button>
        </div>

        <div className="tab-group" role="group" aria-label="Sample case">
          {CASES.map((c, idx) => (
            <button
              key={c.id}
              type="button"
              className={`tab-btn ${caseIdx === idx ? "active" : ""}`}
              onClick={() => setCaseIdx(idx)}
            >
              {c.label}
            </button>
          ))}
        </div>
      </div>

      <div className="inspector-darkroom">
        {viewMode === "split" ? (
          <div className="inspector-split">
            <div className="inspector-split-item">
              <img src={active.fundusSrc} alt="Color fundus photograph" />
              <div className="inspector-split-cap">Color Fundus</div>
            </div>
            <div className="inspector-split-item">
              <img src={active.gradcamSrc} alt="Grad-CAM retinal lesion attention overlay" />
              <div className="inspector-split-cap">ConvNeXt-B Grad-CAM</div>
            </div>
          </div>
        ) : (
          <img
            className="inspector-single"
            src={viewMode === "fundus" ? active.fundusSrc : active.gradcamSrc}
            alt={
              viewMode === "fundus"
                ? "Color fundus photograph"
                : "Grad-CAM retinal lesion attention overlay"
            }
          />
        )}
      </div>

      <div className="inspector-foot">
        <span>{active.annotation}</span>
        <span>3.20× DDR lesion enrichment</span>
      </div>
    </div>
  );
};
