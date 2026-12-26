import type { HealthResponse } from "@/types/health";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export async function checkBackendHealth(
  signal: AbortSignal,
): Promise<HealthResponse> {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/health`,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal: AbortSignal.any([
        signal,
        AbortSignal.timeout(5000),
      ]),
    },
  );

  if (!response.ok) {
    throw new Error(`API returned HTTP ${response.status}`);
  }

  const data: unknown = await response.json();

  if (
    typeof data !== "object" ||
    data === null ||
    !("status" in data) ||
    data.status !== "ok" ||
    !("version" in data) ||
    typeof data.version !== "string"
  ) {
    throw new Error("Invalid health response");
  }

  return {
    status: data.status,
    version: data.version,
  };
}