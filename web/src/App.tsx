import React, { useEffect, useState } from "react";
import { Header } from "./components/Header";
import { useRuntimeMode } from "./config";
import { Landing } from "./pages/Landing";
import { Workspace } from "./pages/Workspace";

function normalizePath(pathname: string): string {
  return pathname === "/scan" ? "/scan" : "/";
}

export const App: React.FC = () => {
  const { mode, checking, health } = useRuntimeMode();
  const [path, setPath] = useState<string>(() => normalizePath(window.location.pathname));

  useEffect(() => {
    const onPopState = () => {
      setPath(normalizePath(window.location.pathname));
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigate = (nextPath: string) => {
    const normalized = normalizePath(nextPath);
    if (window.location.pathname !== normalized) {
      window.history.pushState({}, "", normalized);
    }
    setPath(normalized);
    window.scrollTo({ top: 0 });
  };

  return (
    <>
      <Header mode={mode} health={health} currentPath={path} onNavigate={navigate} />
      {path === "/scan" ? (
        <Workspace mode={mode} checking={checking} health={health} onNavigate={navigate} />
      ) : (
        <Landing mode={mode} health={health} onNavigate={navigate} />
      )}
    </>
  );
};
