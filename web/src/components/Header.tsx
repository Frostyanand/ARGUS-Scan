import React, { useEffect, useState } from "react";
import { GITHUB_REPO_URL } from "../config";
import type { HealthState, RuntimeMode } from "../types/api";
import { ArgusLogo } from "./ArgusLogo";

interface HeaderProps {
  mode: RuntimeMode;
  health: HealthState | null;
  currentPath: string;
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

export const Header: React.FC<HeaderProps> = ({ mode, health, currentPath, onNavigate }) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const onScanRoute = currentPath === "/scan";

  useEffect(() => {
    setMenuOpen(false);
  }, [currentPath]);

  const handleAnchor = (e: React.MouseEvent<HTMLAnchorElement>, hash: string) => {
    setMenuOpen(false);
    if (onScanRoute) {
      e.preventDefault();
      onNavigate("/");
      window.setTimeout(() => {
        const el = document.getElementById(hash);
        if (el) el.scrollIntoView({ behavior: "smooth" });
      }, 60);
    }
  };

  const renderStatus = () => {
    if (mode !== "local" || !health) return null;
    const dotClass = health.error
      ? "status-dot--error"
      : health.ready
        ? "status-dot--ready"
        : "status-dot--loading";

    const label = health.error
      ? "Attention Required"
      : health.ready
        ? `Ready · ${health.device}`
        : health.progress.total > 0
          ? `Loading (${health.progress.loaded}/${health.progress.total})`
          : health.status_msg;

    return (
      <span className="header-status">
        <span className={`status-dot ${dotClass}`} />
        <span>{label}</span>
      </span>
    );
  };

  return (
    <header className="site-header">
      <div className="container site-header-inner">
        <a
          href="/"
          className="brand-link"
          onClick={(e) => {
            e.preventDefault();
            onNavigate("/");
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
        >
          <ArgusLogo />
        </a>

        <nav className="header-nav" aria-label="Primary navigation">
          <a
            href="#understanding"
            className="nav-link"
            onClick={(e) => handleAnchor(e, "understanding")}
          >
            Understanding DR
          </a>
          <a
            href="#how-it-works"
            className="nav-link"
            onClick={(e) => handleAnchor(e, "how-it-works")}
          >
            How It Works
          </a>
          <a
            href="#validation"
            className="nav-link"
            onClick={(e) => handleAnchor(e, "validation")}
          >
            Validation
          </a>
          <a
            href="#install"
            className="nav-link"
            onClick={(e) => handleAnchor(e, "install")}
          >
            Install
          </a>
        </nav>

        <div className="header-actions">
          {mode === "local" && onScanRoute && (
            <>
              <span className="header-status-desktop">{renderStatus()}</span>
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => onNavigate("/")}
              >
                Overview
              </button>
            </>
          )}

          {mode === "local" && !onScanRoute && (
            <button
              type="button"
              className="btn-primary header-cta"
              onClick={() => onNavigate("/scan")}
            >
              <span className="header-cta-full">Open Screening Workspace</span>
              <span className="header-cta-short">Open Scan</span>
              <ArrowRight />
            </button>
          )}

          {mode === "cloud" && (
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="btn-primary header-cta"
            >
              <span className="header-cta-full">Get ARGUS-Scan</span>
              <span className="header-cta-short">Get App</span>
              <ArrowRight />
            </a>
          )}

          <button
            type="button"
            className={`mobile-menu-btn ${menuOpen ? "is-open" : ""}`}
            aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={menuOpen}
            aria-controls="mobile-nav-drawer"
            onClick={() => setMenuOpen((v) => !v)}
          >
            <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              {menuOpen ? (
                <path
                  d="M5 5L15 15M15 5L5 15"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
              ) : (
                <path
                  d="M3 5.5H17M3 10H17M3 14.5H17"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
              )}
            </svg>
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav
          id="mobile-nav-drawer"
          className="mobile-nav-drawer"
          aria-label="Mobile navigation"
        >
          <div className="container mobile-nav-inner">
            <a
              href="#understanding"
              className="mobile-nav-link"
              onClick={(e) => handleAnchor(e, "understanding")}
            >
              Understanding DR
            </a>
            <a
              href="#how-it-works"
              className="mobile-nav-link"
              onClick={(e) => handleAnchor(e, "how-it-works")}
            >
              How It Works
            </a>
            <a
              href="#validation"
              className="mobile-nav-link"
              onClick={(e) => handleAnchor(e, "validation")}
            >
              Validation
            </a>
            <a
              href="#install"
              className="mobile-nav-link"
              onClick={(e) => handleAnchor(e, "install")}
            >
              Install
            </a>
            {mode === "local" && health && (
              <div className="mobile-nav-status">{renderStatus()}</div>
            )}
          </div>
        </nav>
      )}
    </header>
  );
};
