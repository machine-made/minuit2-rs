import { useState } from "react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import type { CaseMeta } from "../cases.ts";

interface CodeDrawerProps {
  meta: CaseMeta;
}

export function CodeDrawer({ meta }: CodeDrawerProps) {
  const [copied, setCopied] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  const cliCommand = `cargo run --release --example astro_${meta.id}`;

  async function copyCommand() {
    try {
      await navigator.clipboard.writeText(cliCommand);
      setCopied(true);
      setCopyFailed(false);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopyFailed(true);
    }
  }

  return (
    <DialogPrimitive.Root>
      <DialogPrimitive.Trigger asChild>
        <button
          type="button"
          className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-xs font-medium text-slate-100 transition hover:border-sky-400 hover:text-sky-200"
        >
          Show Rust code
        </button>
      </DialogPrimitive.Trigger>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-slate-950/80" />
        <DialogPrimitive.Content className="fixed top-1/2 left-1/2 z-50 max-h-[88vh] w-[min(92vw,720px)] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900 p-6 text-slate-100 shadow-2xl">
          <div className="flex items-start justify-between gap-4">
            <div>
              <DialogPrimitive.Title className="text-lg font-semibold text-slate-50">
                {meta.title} — Rust & Native Reproduction
              </DialogPrimitive.Title>
              <DialogPrimitive.Description className="mt-1 text-xs text-slate-300">
                Identical Rust model source (`examples/astro_shared/mod.rs`)
                compiled natively and to WebAssembly.
              </DialogPrimitive.Description>
            </div>
            <DialogPrimitive.Close asChild>
              <button
                type="button"
                aria-label="Close code dialog"
                className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-sky-400"
              >
                Close
              </button>
            </DialogPrimitive.Close>
          </div>

          <div className="mt-4 space-y-4">
            <div>
              <h4 className="mb-1 text-xs font-semibold tracking-wider text-slate-400 uppercase">
                Physical model
              </h4>
              <div className="rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 font-mono text-xs text-sky-300">
                {meta.formula}
              </div>
            </div>

            <div>
              <h4 className="mb-1 text-xs font-semibold tracking-wider text-slate-400 uppercase">
                minuit2-rs minimization pipeline
              </h4>
              <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-3.5 font-mono text-xs leading-relaxed text-slate-200">
                {meta.rustSnippet}
              </pre>
              <p className="mt-2 text-xs text-slate-300">
                If the EDM stays above its limit, a second MIGRAD run goes on
                from there with tolerance 1e-5. The minimum status then says so.
                {meta.id === "rotation"
                  ? " This case has one more pass from the fitted values, which gives the last digits."
                  : null}
              </p>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between">
                <h4 className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
                  Run native reference binary
                </h4>
                <button
                  type="button"
                  onClick={() => void copyCommand()}
                  className="rounded-md border border-slate-700 bg-slate-800 px-2 py-0.5 text-xs text-slate-200 hover:border-sky-400"
                >
                  {copyFailed
                    ? "Copy failed"
                    : copied
                      ? "Copied"
                      : "Copy command"}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-3.5 font-mono text-xs text-emerald-300">
                {cliCommand}
              </pre>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-300">
              Data provenance:{" "}
              <a
                href={meta.sourceUrl}
                target="_blank"
                rel="noreferrer"
                className="text-sky-300 underline hover:text-sky-200"
              >
                {meta.sourceLabel}
              </a>
              . Strategy 0 makes the fewest calls. Strategy 1 computes gradients
              more exactly. Strategy 2 (native default) also runs HESSE before
              MIGRAD.
            </div>
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
