import { useEffect, useState } from "react";
import type { HealthState, RuntimeMode } from "./types/api";

export const GITHUB_REPO_URL =
  import.meta.env.VITE_GITHUB_URL || "https://github.com/Frostyanand/Project-ARGUS";

export const IS_CLOUD_BUILD = import.meta.env.VITE_DEPLOY_TARGET === "vercel";

interface RuntimeHookResult {
  mode: RuntimeMode;
  checking: boolean;
  health: HealthState | null;
}

export function useRuntimeMode(): RuntimeHookResult {
  const [mode, setMode] = useState<RuntimeMode>("cloud");
  const [checking, setChecking] = useState<boolean>(!IS_CLOUD_BUILD);
  const [health, setHealth] = useState<HealthState | null>(null);

  useEffect(() => {
    if (IS_CLOUD_BUILD) {
      setMode("cloud");
      setChecking(false);
      return;
    }

    let cancelled = false;
    let timerId: number | undefined;

    const probe = async () => {
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 1800);
      try {
        const res = await fetch("/api/health", {
          signal: controller.signal,
          cache: "no-store",
        });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = (await res.json()) as HealthState;
        if (cancelled) return;
        if (data && data.mode === "local") {
          setMode("local");
          setHealth(data);
          setChecking(false);
          if (!data.ready && !data.error) {
            timerId = window.setTimeout(probe, 2000);
          }
          return;
        }
        setMode("cloud");
        setChecking(false);
      } catch {
        if (cancelled) return;
        setMode("cloud");
        setChecking(false);
      } finally {
        window.clearTimeout(timeout);
      }
    };

    probe();

    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, []);

  return { mode, checking, health };
}
