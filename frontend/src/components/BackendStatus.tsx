"use client";

import { useBackendHealth } from "@/hooks/useBackendHealth";

const statusConfig = {
  checking: {
    label: "Checking connection",
    dot: "bg-amber-400 animate-pulse",
    text: "text-amber-300",
  },
  connected: {
    label: "Connected",
    dot: "bg-emerald-400",
    text: "text-emerald-300",
  },
  disconnected: {
    label: "Disconnected",
    dot: "bg-red-400",
    text: "text-red-300",
  },
};

export default function BackendStatus() {
  const { status, version, lastChecked, refresh } =
    useBackendHealth();

  const current = statusConfig[status];

  return (
    <section className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6 shadow-2xl sm:p-8">
      <div className="flex items-center justify-between gap-4">
        <h2 className="text-xl font-semibold text-white">
          Backend status
        </h2>

        <span className="rounded-lg border border-slate-700 px-3 py-1 text-xs text-slate-400">
          REST API
        </span>
      </div>

      <div
        role="status"
        className="mt-8 flex items-center gap-3"
      >
        <span
          className={`h-3 w-3 rounded-full ${current.dot}`}
        />

        <span
          className={`text-lg font-medium ${current.text}`}
        >
          {current.label}
        </span>
      </div>

      <div className="mt-8 space-y-5">
        <div className="flex justify-between gap-4 border-b border-slate-800 pb-4">
          <span className="text-slate-400">Framework</span>
          <span>FastAPI</span>
        </div>

        <div className="flex justify-between gap-4 border-b border-slate-800 pb-4">
          <span className="text-slate-400">API version</span>
          <span>{version ? `v${version}` : "—"}</span>
        </div>

        <div className="flex justify-between gap-4">
          <span className="text-slate-400">Last checked</span>
          <span>{lastChecked ?? "—"}</span>
        </div>
      </div>

      {status === "disconnected" && (
        <p className="mt-6 rounded-xl border border-red-900 bg-red-950/40 p-4 text-sm text-red-300">
          Unable to reach the API. Check the backend server
          and frontend configuration.
        </p>
      )}

      <button
        type="button"
        onClick={refresh}
        disabled={status === "checking"}
        className="mt-8 w-full rounded-xl bg-cyan-400 px-5 py-3 font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-50"
      >
        {status === "checking"
          ? "Checking..."
          : "Check connection"}
      </button>
    </section>
  );
}