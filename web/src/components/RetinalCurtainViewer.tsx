import React, { useRef, useState } from "react";

interface RetinalCurtainViewerProps {
  leftSrc: string;
  rightSrc: string;
  leftLabel?: string;
  rightLabel?: string;
  leftAlt?: string;
  rightAlt?: string;
  transitioning?: boolean;
  initialSplit?: number;
}

export const RetinalCurtainViewer: React.FC<RetinalCurtainViewerProps> = ({
  leftSrc,
  rightSrc,
  leftLabel = "Color Fundus",
  rightLabel = "Lesion Attention",
  leftAlt = "Color fundus photograph",
  rightAlt = "Grad-CAM lesion attention heatmap overlay",
  transitioning = false,
  initialSplit = 52,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [splitPct, setSplitPct] = useState<number>(initialSplit);
  const [dragging, setDragging] = useState<boolean>(false);

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const raw = ((clientX - rect.left) / rect.width) * 100;
    const clamped = Math.min(96, Math.max(4, raw));
    setSplitPct(Math.round(clamped * 10) / 10);
  };

  return (
    <div
      ref={containerRef}
      className="curtain-root"
      role="slider"
      tabIndex={0}
      aria-label="Retinal fundus and lesion attention comparison slider"
      aria-valuemin={4}
      aria-valuemax={96}
      aria-valuenow={Math.round(splitPct)}
      onPointerDown={(e) => {
        setDragging(true);
        e.currentTarget.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      }}
      onPointerMove={(e) => {
        if (!dragging) return;
        updateFromClientX(e.clientX);
      }}
      onPointerUp={(e) => {
        if (dragging) {
          setDragging(false);
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      }}
      onPointerCancel={() => setDragging(false)}
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          setSplitPct((p) => Math.max(4, p - 5));
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          setSplitPct((p) => Math.min(96, p + 5));
        }
      }}
    >
      <img
        src={rightSrc}
        alt={rightAlt}
        className={`curtain-img ${transitioning ? "transitioning" : ""}`}
      />
      <img
        src={leftSrc}
        alt={leftAlt}
        className={`curtain-img ${transitioning ? "transitioning" : ""}`}
        style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
      />

      <div className="curtain-divider" style={{ left: `${splitPct}%` }}>
        <div className="curtain-handle" aria-hidden="true">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
            <path
              d="M5.5 4.5L2.5 8L5.5 11.5M10.5 4.5L13.5 8L10.5 11.5"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      </div>

      <span className="curtain-tag curtain-tag--left">{leftLabel}</span>
      <span className="curtain-tag curtain-tag--right">{rightLabel}</span>
    </div>
  );
};
