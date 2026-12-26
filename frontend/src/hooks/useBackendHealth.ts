"use client";

import { useEffect, useState } from "react";

import { checkBackendHealth } from "@/services/healthService";
import type { ConnectionStatus } from "@/types/health";

export function useBackendHealth() {
  const [status, setStatus] =
    useState<ConnectionStatus>("checking");

  const [version, setVersion] = useState<string | null>(null);

  const [lastChecked, setLastChecked] =
    useState<string | null>(null);

  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();

    async function checkHealth() {
      try {
        const response = await checkBackendHealth(
          controller.signal,
        );

        if (controller.signal.aborted) return;

        setStatus("connected");
        setVersion(response.version);
      } catch {
        if (controller.signal.aborted) return;

        setStatus("disconnected");
        setVersion(null);
      } finally {
        if (!controller.signal.aborted) {
          setLastChecked(new Date().toLocaleTimeString());
        }
      }
    }

    void checkHealth();

    return () => controller.abort();
  }, [attempt]);

  function refresh() {
    setStatus("checking");
    setAttempt((previous) => previous + 1);
  }

  return {
    status,
    version,
    lastChecked,
    refresh,
  };
}