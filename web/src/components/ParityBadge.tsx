import { useEffect, useRef, useState } from "react";
import { animate } from "motion/mini";
import { formatSci, formatUlp, sig, sigSigned } from "../format.ts";
import { compareWithNative, NATIVE_REFS } from "../nativeRefs.ts";
import type { FitResult } from "../types.ts";

interface ParityBadgeProps {
  result: FitResult;
  isDefault: boolean;
  animationOff: boolean;
  onReset: () => void;
}

export function ParityBadge({
  result,
  isDefault,
  animationOff,
  onReset,
}: ParityBadgeProps) {
  const [expanded, setExpanded] = useState(false);
  const detailsRef = useRef<HTMLDivElement | null>(null);
  const comparison = compareWithNative(result);
  const nativeRef = NATIVE_REFS[result.case];

  useEffect(() => {
    if (!expanded || animationOff || !detailsRef.current) return;
    const controls = animate(
      detailsRef.current,
      { opacity: [0, 1], transform: ["translateY(-4px)", "translateY(0px)"] },
      { duration: 0.16, ease: "easeOut" },
    );
    return () => controls.stop();
  }, [expanded, animationOff]);

  if (!comparison || !nativeRef) return null;

  if (!isDefault) {
    const deltaChi2 = result.chi2 - nativeRef.chi2;
    return (
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/40 bg-amber-950/60 px-3 py-1 text-xs font-medium text-amber-200 tabular-nums">
          <span
            className="h-2 w-2 rounded-full bg-amber-400"
            aria-hidden="true"
          />
          Custom fit · Δχ² = {sigSigned(deltaChi2, 4)} vs native
        </span>
        <button
          type="button"
          onClick={onReset}
          className="rounded-full border border-slate-600 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-100 transition hover:border-sky-400 hover:text-sky-200"
        >
          Reset to native
        </button>
      </div>
    );
  }

  const badgeTone = comparison.withinTolerance
    ? "border-emerald-400/40 bg-emerald-950/60 text-emerald-200 hover:border-emerald-300"
    : "border-rose-400/40 bg-rose-950/60 text-rose-200 hover:border-rose-300";

  const statusText = comparison.bitIdentical
    ? "Fit values + HESSE = Native · 0 ULP"
    : comparison.withinTolerance
      ? `Fit values + HESSE ≈ Native · Δmax ${formatSci(comparison.maxValueRel)} (${formatUlp(comparison.maxUlp)})`
      : `Parity mismatch · Δmax ${formatSci(comparison.maxValueRel)}`;

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium transition tabular-nums ${badgeTone}`}
      >
        <span
          className={`h-2 w-2 rounded-full ${comparison.withinTolerance ? "bg-emerald-400" : "bg-rose-400"}`}
          aria-hidden="true"
        />
        <span>{statusText}</span>
        <span className="text-[11px] opacity-80">{expanded ? "▲" : "▼"}</span>
      </button>

      {expanded ? (
        <div
          ref={detailsRef}
          className="mt-2 rounded-xl border border-slate-700 bg-slate-900/95 p-3 text-xs text-slate-200 shadow-xl"
        >
          <div className="mb-2 flex items-center justify-between gap-4 border-b border-slate-800 pb-1.5">
            <span className="font-semibold text-slate-100">
              WASM vs Native Reference JSON
            </span>
            <span className="font-mono text-emerald-300">
              {comparison.withinTolerance ? "PASS this case" : "CHECK"}
            </span>
          </div>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 font-mono tabular-nums sm:grid-cols-3">
            <div>
              <dt className="text-[11px] text-slate-400">χ² WASM / Native</dt>
              <dd className="text-slate-100">
                {sig(result.chi2, 6)} / {sig(nativeRef.chi2, 6)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-400">Max |Δθ/θ|</dt>
              <dd className="text-slate-100">
                {formatSci(comparison.maxValueRel)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-400">Max |Δσ/σ|</dt>
              <dd className="text-slate-100">
                {formatSci(comparison.maxErrRel)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-400">Max float ULP</dt>
              <dd className="text-slate-100">{formatUlp(comparison.maxUlp)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-400">nfcn WASM / Native</dt>
              <dd className="text-slate-100">
                {comparison.nfcnWasm} / {comparison.nfcnNative}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-400">Max |Δθ|/σ</dt>
              <dd className="text-slate-100">
                {formatSci(comparison.maxSigmaDiff)}
              </dd>
            </div>
          </dl>
        </div>
      ) : null}
    </div>
  );
}
