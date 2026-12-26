import BackendStatus from "@/components/BackendStatus";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export default function Home() {
  return (
    <main className="dashboard-background min-h-screen">
      <header className="border-b border-slate-800/80">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-cyan-400 font-bold text-slate-950">
              DV
            </div>

            <span className="text-xl font-bold tracking-tight">
              DigitVision
              <span className="text-cyan-400"> AI</span>
            </span>
          </div>

          <a
            href={`${API_URL}/docs`}
            target="_blank"
            rel="noopener noreferrer"
            className="rounded-lg border border-slate-700 px-4 py-2 text-sm text-slate-300 transition hover:border-cyan-400 hover:text-cyan-400"
          >
            API Docs ↗
          </a>
        </div>
      </header>

      <div className="mx-auto grid min-h-[80vh] max-w-7xl items-center gap-16 px-6 py-16 lg:grid-cols-2">
        <section>
          <div className="mb-6 inline-flex rounded-full border border-cyan-900 bg-cyan-950/40 px-4 py-2 text-xs font-medium tracking-widest text-cyan-300 uppercase">
            Computer Vision Platform
          </div>

          <h1 className="text-5xl leading-tight font-bold tracking-tight text-white sm:text-6xl lg:text-7xl">
            DigitVision
            <span className="text-cyan-400"> AI</span>
          </h1>

          <p className="mt-6 max-w-lg text-lg leading-8 text-slate-400">
            A handwritten digit recognition platform built
            with deep learning, computer vision and
            full-stack web technologies.
          </p>

          <div className="mt-8 flex flex-wrap gap-3">
            {["Next.js", "TypeScript", "FastAPI", "Python"].map(
              (technology) => (
                <span
                  key={technology}
                  className="rounded-lg border border-slate-800 bg-slate-900 px-4 py-2 text-sm text-slate-300"
                >
                  {technology}
                </span>
              ),
            )}
          </div>

          <p className="mt-10 text-sm text-slate-500">
            Phase 01 · Application foundation
          </p>
        </section>

        <div className="w-full max-w-lg lg:justify-self-end">
          <BackendStatus />
        </div>
      </div>

      <footer className="border-t border-slate-800 px-6 py-6 text-center text-sm text-slate-500">
        DigitVision AI · Development Environment
      </footer>
    </main>
  );
}