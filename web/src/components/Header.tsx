import React from "react";
import { GITHUB_REPO_URL } from "../config";
import type { HealthState, RuntimeMode } from "../types/api";

interface HeaderProps {
  mode: RuntimeMode;
  health: HealthState | null;
  currentPath: string;
  onNavigate: (path: string) => void;
}

export const Header: React.FC<HeaderProps> = ({ mode, health, currentPath, onNavigate }) => {
  const onScanRoute = currentPath === "/scan";

  const handleAnchor = (e: React.MouseEvent<HTMLAnchorElement>, hash: string) => {
    if (onScanRoute) {
      e.preventDefault();
      onNavigate("/");
      window.setTimeout(() => {
        const el = document.getElementById(hash);
        if (el) el.scrollIntoView({ behavior: "smooth" });
      }, 60);
    }
  };

  const renderStatusLabel = () => {
    if (mode !== "local" || !health) return null;
    if (health.error) return "Engine Attention Required";
    if (health.ready) return `Ready · ${health.device}`;
    if (health.progress.total > 0) {
      return `Loading (${health.progress.loaded}/${health.progress.total})`;
    }
    return health.status_msg;
  };

  return (
    <header className="site-header">
      <div className="site-header-inner">
        <a
          href="/"
          className="brand-link"
          onClick={(e) => {
            e.preventDefault();
            onNavigate("/");
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
        >
          <svg width="20" height="20" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <rect width="32" height="32" rx="2" fill="#0D5C63" />
            <circle cx="16" cy="16" r="9" stroke="#F7F8F7" strokeWidth="1.7" />
            <circle cx="16" cy="16" r="2.8" stroke="#F7F8F7" strokeWidth="1.7" />
            <line x1="16" y1="3.5" x2="16" y2="8.5" stroke="#F7F8F7" strokeWidth="1.7" />
            <line x1="16" y1="23.5" x2="16" y2="28.5" stroke="#F7F8F7" strokeWidth="1.7" />
            <line x1="3.5" y1="16" x2="8.5" y2="16" stroke="#F7F8F7" strokeWidth="1.7" />
            <line x1="23.5" y1="16" x2="28.5" y2="16" stroke="#F7F8F7" strokeWidth="1.7" />
          </svg>
          <span>ARGUS-Scan</span>
          <span className="brand-divider" aria-hidden="true" />
          <span className="brand-sub">Retinal Screening</span>
        </a>

        <nav className="header-nav" aria-label="Primary navigation">
          <a href="#pipeline" className="nav-link" onClick={(e) => handleAnchor(e, "pipeline")}>
            Pipeline
          </a>
          <a href="#validation" className="nav-link" onClick={(e) => handleAnchor(e, "validation")}>
            Validation
          </a>
          <a href="#deployment" className="nav-link" onClick={(e) => handleAnchor(e, "deployment")}>
            Deployment
          </a>
        </nav>

        <div className="header-actions">
          {mode === "local" && onScanRoute && (
            <>
              <span className="header-status">{renderStatusLabel()}</span>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("/")}
              >
                Overview
              </button>
            </>
          )}

          {mode === "local" && !onScanRoute && (
            <button
              type="button"
              className="btn-primary"
              onClick={() => onNavigate("/scan")}
            >
              Open Screening Workspace
            </button>
          )}

          {mode === "cloud" && (
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="btn-primary"
            >
              Get ARGUS-Scan
            </a>
          )}
        </div>
      </div>
    </header>
  );
};
