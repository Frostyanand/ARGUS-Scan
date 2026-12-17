import React from "react";

interface ArgusLogoProps {
  theme?: "light" | "dark";
}

export const ArgusLogo: React.FC<ArgusLogoProps> = ({ theme = "light" }) => {
  const isDark = theme === "dark";
  return (
    <span className={`argus-logo ${isDark ? "argus-logo--dark" : ""}`}>
      <svg
        width="28"
        height="28"
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
        className="argus-logo-mark"
      >
        <rect
          width="32"
          height="32"
          rx="6"
          fill={isDark ? "#102326" : "#071718"}
        />
        <path
          d="M5.5 16C8.1 10.9 11.8 8.2 16 8.2C20.2 8.2 23.9 10.9 26.5 16"
          stroke="#2EC4B6"
          strokeWidth="1.9"
          strokeLinecap="round"
        />
        <path
          d="M26.5 16C23.9 21.1 20.2 23.8 16 23.8C11.8 23.8 8.1 21.1 5.5 16"
          stroke="#80DED6"
          strokeWidth="1.9"
          strokeLinecap="round"
        />
        <circle cx="16" cy="16" r="4.6" stroke="#F3F6F6" strokeWidth="1.75" />
        <circle cx="16" cy="16" r="1.7" fill="#2EC4B6" />
      </svg>
      <span className="argus-wordmark">
        <span className="argus-wordmark-main">ARGUS</span>
        <span className="argus-wordmark-sep">/</span>
        <span className="argus-wordmark-sub">Scan</span>
      </span>
    </span>
  );
};
