import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as TabsPrimitive from "@radix-ui/react-tabs";
import { animate } from "motion/mini";
import { CASES, caseMeta } from "./cases.ts";
import { hesseSigma, poorFit } from "./chartUtils.ts";
import { contourPointCount, curveXs, profileRange } from "./curveSampling.ts";
import { CodeDrawer } from "./components/CodeDrawer.tsx";
import { ContourChart } from "./components/ContourChart.tsx";
import { CorrelationMatrix } from "./components/CorrelationMatrix.tsx";
import { MainChart } from "./components/MainChart.tsx";
import { type Controls, ParameterDeck } from "./components/ParameterDeck.tsx";
import { ParityBadge } from "./components/ParityBadge.tsx";
import { ProfileChart } from "./components/ProfileChart.tsx";
import { TraceChart } from "./components/TraceChart.tsx";
import { sig } from "./format.ts";
import { isDefaultFit } from "./nativeRefs.ts";
import type { ContourResult, FitResult, ProfileResult } from "./types.ts";

interface WorkerReply {
  id: number;
  ok: boolean;
  result?: FitResult;
  profile?: ProfileResult;
  contour?: ContourResult;
  ys?: number[];
  ms?: number;
  error?: string;
}

const pageParams = new URLSearchParams(window.location.search);
const initialCase = CASES.some((entry) => entry.id === pageParams.get("case"))
  ? (pageParams.get("case") as string)
  : "transit";
const parityMode = pageParams.get("parity") === "1";
const animationOff =
  pageParams.get("anim") === "0" ||
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** The panels below the summary, in the order in which they appear. */
const Panel = {
  Fit: 0,
  Trace: 1,
  Parameters: 2,
  Contour: 3,
  Profile: 4,
  Correlation: 5,
  Count: 6,
} as const;

export function App() {
  const workerRef = useRef<Worker | null>(null);
  const pendingRef = useRef<
    Map<
      number,
      {
        worker: Worker;
        resolve: (reply: WorkerReply) => void;
        reject: (error: Error) => void;
      }
    >
  >(new Map());
  const nextIdRef = useRef(1);
  const fitTokenRef = useRef(0);
  const fitDoneRef = useRef(Promise.resolve());
  const fitPendingRef = useRef(false);
  const contourWorkerRef = useRef<Worker | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const prevCaseRef = useRef<string | null>(null);
  const defaultControlsRef = useRef<Record<string, Controls>>({});

  const [caseId, setCaseId] = useState(initialCase);
  const [result, setResult] = useState<FitResult | null>(null);
  const [status, setStatus] = useState<
    "loading" | "fitting" | "ready" | "error"
  >("loading");
  /** Settings of the shown fit. */
  const [fittedWith, setFittedWith] = useState<{
    controls: Controls | undefined;
    strategy: number;
  }>({ controls: undefined, strategy: 2 });
  const [errorText, setErrorText] = useState("");
  const [lastMs, setLastMs] = useState<number | null>(null);
  const [strategy, setStrategy] = useState(2);
  const [controls, setControls] = useState<Record<string, Controls>>({});
  const [progress, setProgress] = useState(1);
  const [replayNonce, setReplayNonce] = useState(0);
  const [parityText, setParityText] = useState("");

  const [selectedParam, setSelectedParam] = useState(0);
  const [profile, setProfile] = useState<ProfileResult | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);

  const [contourAxes, setContourAxes] = useState<[number, number]>([1, 2]);
  const [contourOverride, setContourOverride] = useState<ContourResult | null>(
    null,
  );
  const [contourLoading, setContourLoading] = useState(false);
  /** Number of failed fits. Each one traces the shown contour again. */
  const [failedFits, setFailedFits] = useState(0);

  const [curvePoints, setCurvePoints] = useState<[number, number][] | null>(
    null,
  );
  const [hiresCurvePoints, setHiresCurvePoints] = useState<
    [number, number][] | null
  >(null);
  const [rvPhaseFolded, setRvPhaseFolded] = useState(true);
  // Number of panels on the page, in the order of `Panel`.
  const [panelCount, setPanelCount] = useState(0);

  const meta = caseMeta(caseId);

  /** Stop a worker and reject the requests that it can no longer answer. */
  const stopWorker = useCallback((worker: Worker | null, reason: string) => {
    worker?.terminate();
    for (const [id, pending] of pendingRef.current) {
      if (pending.worker !== worker) continue;
      pendingRef.current.delete(id);
      pending.reject(new Error(reason));
    }
  }, []);

  const startWorker = useCallback(() => {
    const worker = new Worker("/worker.js", { type: "module" });
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      const reply = event.data;
      const pending = pendingRef.current.get(reply.id);
      if (!pending) return;
      pendingRef.current.delete(reply.id);
      if (reply.ok) {
        pending.resolve(reply);
      } else {
        pending.reject(new Error(reply.error ?? "worker request failed"));
      }
    };
    worker.onerror = (event) =>
      stopWorker(worker, event.message || "worker error");
    return worker;
  }, [stopWorker]);

  /** Start the worker for the fits. After a crash the next request starts a new one. */
  const startMainWorker = useCallback(() => {
    const worker = startWorker();
    workerRef.current = worker;
    worker.onerror = (event) => {
      const reason = event.message || "worker error";
      // First forget the worker: a waiting fit goes on as soon as the requests are rejected.
      if (workerRef.current === worker) workerRef.current = null;
      // A fit that was running shows the error itself.
      if (!fitPendingRef.current) {
        setStatus("error");
        setErrorText(reason);
      }
      stopWorker(worker, reason);
    };
    return worker;
  }, [startWorker, stopWorker]);

  useEffect(() => {
    startMainWorker();
    return () => {
      const worker = workerRef.current;
      workerRef.current = null;
      stopWorker(worker, "worker stopped");
    };
  }, [startMainWorker, stopWorker]);

  const callWorker = useCallback(
    (
      payload: Record<string, unknown>,
      worker: Worker = workerRef.current ?? startMainWorker(),
    ) => {
      return new Promise<WorkerReply>((resolve, reject) => {
        const id = nextIdRef.current;
        nextIdRef.current += 1;
        pendingRef.current.set(id, { worker, resolve, reject });
        worker.postMessage({ id, ...payload });
      });
    },
    [startMainWorker],
  );

  const runFit = useCallback(
    async (
      targetCase: string,
      starts: number[] | null,
      fixed: boolean[] | null,
      fitStrategy: number,
    ) => {
      const token = ++fitTokenRef.current;
      fitPendingRef.current = true;
      setStatus("fitting");
      stopWorker(contourWorkerRef.current, "a new fit started");
      setContourLoading(false);
      setProfileLoading(false);
      // The plots of the shown fit stay until a new fit takes its place.
      try {
        // One fit at a time. Of the requests made during a fit only the last one runs.
        await fitDoneRef.current;
        if (token !== fitTokenRef.current) return null;
        const request = callWorker({
          type: "fit",
          caseId: targetCase,
          starts,
          fixed,
          strategy: fitStrategy,
        });
        fitDoneRef.current = request.then(
          () => {},
          () => {},
        );
        const reply = await request;
        if (token !== fitTokenRef.current) return null;
        fitPendingRef.current = false;
        const fitted = reply.result;
        if (!fitted) throw new Error("missing fit result");

        setResult(fitted);
        setProfile(null);
        setContourOverride(null);
        setCurvePoints(null);
        setHiresCurvePoints(null);
        setFittedWith({
          controls: {
            starts: fitted.specs.map((spec) => spec.start),
            fixed: fitted.specs.map((spec) => spec.fixed),
          },
          strategy: fitStrategy,
        });
        setLastMs(reply.ms ?? 0);
        setStatus("ready");
        setErrorText("");
        if (starts === null && fixed === null) {
          defaultControlsRef.current[fitted.case] = {
            starts: fitted.specs.map((spec) => spec.start),
            fixed: fitted.specs.map((spec) => spec.fixed),
          };
        }
        setControls((previous) => {
          if (previous[fitted.case]) return previous;
          return {
            ...previous,
            [fitted.case]: {
              starts: fitted.specs.map((spec) => spec.start),
              fixed: fitted.specs.map((spec) => spec.fixed),
            },
          };
        });

        const freeIndices = fitted.specs
          .map((spec, idx) => (spec.fixed ? -1 : idx))
          .filter((idx) => idx >= 0);

        const defaultProfileParam = freeIndices.includes(fitted.contour_axes[0])
          ? fitted.contour_axes[0]
          : (freeIndices[0] ?? 0);
        const caseChanged = prevCaseRef.current !== fitted.case;
        prevCaseRef.current = fitted.case;
        setSelectedParam((prev) =>
          caseChanged || !freeIndices.includes(prev)
            ? defaultProfileParam
            : prev,
        );

        const [defX, defY] = fitted.contour_axes;
        if (freeIndices.includes(defX) && freeIndices.includes(defY)) {
          setContourAxes([defX, defY]);
        } else if (freeIndices.length >= 2) {
          setContourAxes([freeIndices[0] as number, freeIndices[1] as number]);
        }
        return fitted;
      } catch (error) {
        if (token !== fitTokenRef.current) return null;
        fitPendingRef.current = false;
        setStatus("error");
        setErrorText(error instanceof Error ? error.message : String(error));
        // The start of this fit stopped the contour of the shown fit.
        setFailedFits((count) => count + 1);
        return null;
      }
    },
    [callWorker, stopWorker],
  );

  // Initial load or parity mode
  useEffect(() => {
    if (parityMode) return;
    void runFit(initialCase, null, null, 2);
  }, [runFit]);

  // Mount one panel per task. All of them in one task block the first load for over 50 ms.
  const fittedCase = result?.case ?? null;
  useEffect(() => setPanelCount(0), [fittedCase]);
  useEffect(() => {
    if (fittedCase === null || panelCount === Panel.Count) return;
    const timer = window.setTimeout(() => setPanelCount(panelCount + 1), 0);
    return () => window.clearTimeout(timer);
  }, [fittedCase, panelCount]);

  useEffect(() => {
    if (!parityMode) return;
    void (async () => {
      const output: unknown[] = [];
      for (const entry of CASES) {
        try {
          const reply = await callWorker({
            type: "fit",
            caseId: entry.id,
            starts: null,
            fixed: null,
            strategy: 2,
          });
          const fitted = reply.result;
          if (!fitted) throw new Error("missing fit result");
          output.push({
            case: entry.id,
            chi2: fitted.chi2,
            values: fitted.parameters.map((param) => param.value),
            hesse_fresh: fitted.parameters.map((param) => param.hesse_fresh),
            nfcn_total: fitted.nfcn_total,
          });
        } catch (error) {
          output.push({
            case: entry.id,
            error: error instanceof Error ? error.message : String(error),
          });
        }
      }
      setParityText(JSON.stringify(output));
    })();
  }, [callWorker]);

  // Evaluation trace replay (eased 60fps loop honoring prefers-reduced-motion)
  // and Motion WAAPI entrance transition on case body change.
  useEffect(() => {
    if (result === null || animationOff) {
      setProgress(1);
      return;
    }
    let frame = 0;
    const started = performance.now();
    const duration = 1400;
    setProgress(0);
    const tick = (now: number) => {
      const linear = Math.min(1, (now - started) / duration);
      const eased = 1 - (1 - linear) * (1 - linear) * (1 - linear);
      setProgress(eased);
      if (linear < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [result, replayNonce]);

  useEffect(() => {
    if (result === null || animationOff || !bodyRef.current) return;
    const controls = animate(
      bodyRef.current,
      { opacity: [0, 1], transform: ["translateY(6px)", "translateY(0px)"] },
      { duration: 0.22, ease: "easeOut" },
    );
    return () => controls.stop();
  }, [result?.case]);

  // Dense smooth curve evaluation in Rust/WASM
  useEffect(() => {
    if (result === null) return;
    // The old samples do not fit the new fit or axis.
    setCurvePoints(null);
    setHiresCurvePoints(null);
    const xs = curveXs(
      result.case,
      result.data.map((row) => row[0] ?? 0),
      result.parameters.map((param) => param.value),
      rvPhaseFolded,
    );
    if (!xs) return;
    let cancelled = false;
    const values = result.parameters.map((p) => p.value);
    const pairs = (ys: number[] | undefined): [number, number][] =>
      xs.map((x, idx) => [x, ys?.[idx] ?? Number.NaN]);
    void callWorker({
      type: "curve",
      caseId: result.case,
      values,
      xs,
      instrument: 0,
    })
      .then((reply) => {
        if (cancelled || !reply.ys) return;
        setCurvePoints(pairs(reply.ys));
      })
      .catch(() => {
        if (!cancelled) setCurvePoints(null);
      });
    const wantHires = result.case === "radial_velocity" && !rvPhaseFolded;
    if (wantHires) {
      void callWorker({
        type: "curve",
        caseId: result.case,
        values,
        xs,
        instrument: 1,
      })
        .then((reply) => {
          if (cancelled || !reply.ys) return;
          setHiresCurvePoints(pairs(reply.ys));
        })
        .catch(() => {
          if (!cancelled) setHiresCurvePoints(null);
        });
    }
    return () => {
      cancelled = true;
    };
  }, [result, rvPhaseFolded, callWorker]);

  // Live 1D likelihood profile scan in Rust/WASM
  useEffect(() => {
    setProfileLoading(false);
    if (result === null) return;
    setProfile(null);
    const param = result.parameters[selectedParam];
    const spec = result.specs[selectedParam];
    if (!param || !spec || spec.fixed) {
      setProfile(null);
      return;
    }
    const sigma =
      hesseSigma(result, selectedParam) ??
      Math.max(spec.step * 2, Math.abs(param.value) * 0.05, 1e-4);
    const [lo, hi] = profileRange(param.value, sigma, spec.lower, spec.upper);
    if (!(hi > lo)) return;

    let cancelled = false;
    setProfileLoading(true);
    void callWorker({
      type: "profile",
      caseId: result.case,
      values: result.parameters.map((p) => p.value),
      fixed: result.specs.map((s) => s.fixed),
      paramIndex: selectedParam,
      lo,
      hi,
      nPoints: 19,
    })
      .then((reply) => {
        if (!cancelled && reply.profile) {
          setProfile(reply.profile);
        }
      })
      .catch(() => {
        // leave previous profile cleared on failure
      })
      .finally(() => {
        if (!cancelled) setProfileLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [result, selectedParam, callWorker]);

  // The fit brings a coarse contour of the default axes. This traces the
  // shown contour with enough points for a smooth line, in its own worker.
  useEffect(() => {
    if (result === null || parityMode || fitPendingRef.current) return;
    const [axisX, axisY] = contourAxes;
    const isFree = (index: number) => result.specs[index]?.fixed === false;
    if (!isFree(axisX) || !isFree(axisY)) return;
    let cancelled = false;
    const hasCoarseContour =
      axisX === result.contour_axes[0] && axisY === result.contour_axes[1];
    // The shown contour stays until this one is there. The chart ignores a
    // contour of other axes, and each new fit clears it.
    setContourLoading(!hasCoarseContour);
    // A later task, so that the first picture and a dragged slider stay quick.
    const timer = window.setTimeout(() => {
      if (fitPendingRef.current) return;
      const worker = startWorker();
      contourWorkerRef.current = worker;
      void callWorker(
        {
          type: "contour",
          caseId: result.case,
          values: result.parameters.map((p) => p.value),
          fixed: result.specs.map((s) => s.fixed),
          strategy: fittedWith.strategy,
          axisX,
          axisY,
          nPoints: contourPointCount(result.case),
        },
        worker,
      )
        .then((reply) => {
          const fine = reply.contour;
          if (cancelled || fitPendingRef.current || !fine) return;
          // A trace without points does not replace the coarse contour.
          if (fine.points.length > 0 || !hasCoarseContour)
            setContourOverride(fine);
        })
        .catch(() => {
          // The coarse contour stays.
        })
        .finally(() => {
          worker.terminate();
          if (!cancelled) setContourLoading(false);
        });
    }, 150);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      stopWorker(contourWorkerRef.current, "the contour changed");
    };
  }, [
    result,
    contourAxes,
    fittedWith.strategy,
    failedFits,
    startWorker,
    stopWorker,
    callWorker,
  ]);

  const handleSelectContourAxes = useCallback(
    (axisX: number, axisY: number) => setContourAxes([axisX, axisY]),
    [],
  );

  const currentControls = controls[caseId];
  const defaultFit = useMemo(() => {
    if (!result) return true;
    return isDefaultFit(
      defaultControlsRef.current[result.case],
      fittedWith.controls,
      fittedWith.strategy,
    );
  }, [result, fittedWith]);

  const frameValues = useMemo(() => {
    if (result === null || progress >= 1 || result.trace.length === 0)
      return null;
    const index = Math.min(
      result.trace.length - 1,
      Math.floor(progress * result.trace.length),
    );
    const entry = result.trace[index];
    if (!entry || entry.length !== result.parameters.length + 1) return null;
    return entry.slice(1) as number[];
  }, [result, progress]);

  const frameChi2 = useMemo(() => {
    if (result === null || progress >= 1 || result.trace.length === 0)
      return null;
    const index = Math.min(
      result.trace.length - 1,
      Math.floor(progress * result.trace.length),
    );
    const value = result.trace[index]?.[0] as number | undefined;
    return value !== undefined &&
      Number.isFinite(value) &&
      value > 0 &&
      value < 1e29
      ? value
      : null;
  }, [result, progress]);

  function switchCase(next: string) {
    if (next === caseId) return;
    setCaseId(next);
    setResult(null);
    setProgress(1);
    const existing = controls[next];
    void runFit(
      next,
      existing ? existing.starts : null,
      existing ? existing.fixed : null,
      strategy,
    );
  }

  function refitWith(nextStrategy: number) {
    setStrategy(nextStrategy);
    const existing = controls[caseId];
    void runFit(
      caseId,
      existing ? existing.starts : null,
      existing ? existing.fixed : null,
      nextStrategy,
    );
  }

  function resetControls() {
    setStrategy(2);
    const savedDefaults = defaultControlsRef.current[caseId];
    setControls((previous) => {
      const next = { ...previous };
      if (savedDefaults) {
        next[caseId] = {
          starts: [...savedDefaults.starts],
          fixed: [...savedDefaults.fixed],
        };
      } else {
        delete next[caseId];
      }
      return next;
    });
    void runFit(caseId, null, null, 2);
  }

  function updateStart(index: number, value: number) {
    if (!currentControls) return;
    const starts = [...currentControls.starts];
    starts[index] = value;
    setControls((previous) => ({
      ...previous,
      [caseId]: { ...currentControls, starts },
    }));
  }

  // The value comes with the call: the state may not hold it yet.
  function commitStart(index: number, value: number) {
    if (!currentControls) return;
    const starts = [...currentControls.starts];
    starts[index] = value;
    updateStart(index, value);
    void runFit(caseId, starts, currentControls.fixed, strategy);
  }

  function updateFixed(index: number, value: boolean) {
    if (!currentControls) return;
    const fixed = [...currentControls.fixed];
    fixed[index] = value;
    setControls((previous) => ({
      ...previous,
      [caseId]: { ...currentControls, fixed },
    }));
    void runFit(caseId, currentControls.starts, fixed, strategy);
  }

  const poorFitRatio = result === null ? null : poorFit(result);
  const fullPlotReady =
    status === "ready" &&
    result !== null &&
    panelCount === Panel.Count &&
    profile !== null &&
    (result.case === "rotation" || curvePoints !== null);

  return (
    <div className="min-h-screen bg-[#080d17] text-slate-50">
      <pre id="parity-result" hidden>
        {parityText}
      </pre>

      <TabsPrimitive.Root
        value={caseId}
        onValueChange={switchCase}
        className="mx-auto max-w-[1400px] px-4 py-6 sm:px-6 lg:px-8"
      >
        <header className="mb-6 flex flex-col gap-4 border-b border-slate-800/80 pb-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="rounded-md border border-sky-400/30 bg-sky-950/50 px-2 py-0.5 font-mono text-[11px] font-semibold tracking-wider text-sky-300 uppercase">
                minuit2-rs · WebAssembly
              </span>
              <span className="font-mono text-xs text-slate-400">
                MIGRAD · HESSE · MINOS · MnContours
              </span>
            </div>
            <CodeDrawer meta={meta} />
          </div>

          <div className="flex flex-col gap-2 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl">
                Astronomy Fits in the Browser
              </h1>
              <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-300">
                Five open astronomy datasets fitted live inside a Web Worker
                using the exact Rust models and minimizer compiled to
                WebAssembly — adjust starts, toggle fixed parameters, and verify
                browser = native parity.
              </p>
            </div>
          </div>

          <TabsPrimitive.List
            aria-label="Astronomy cases"
            className="flex flex-wrap gap-2"
          >
            {CASES.map((entry) => (
              <TabsPrimitive.Trigger
                key={entry.id}
                value={entry.id}
                className="case-tab"
                // Only the panel of the shown case exists.
                {...(entry.id === caseId ? {} : { "aria-controls": undefined })}
              >
                <span>{entry.shortTitle}</span>
                <span className="ml-1.5 hidden font-mono text-[11px] opacity-75 sm:inline">
                  {entry.instrument}
                </span>
              </TabsPrimitive.Trigger>
            ))}
          </TabsPrimitive.List>
        </header>

        <main data-fit-ready={fullPlotReady ? "true" : "false"}>
          <TabsPrimitive.Content value={caseId} tabIndex={-1}>
            <section className="panel mb-5">
              <div className="flex flex-col gap-3 border-b border-slate-800/80 pb-4 lg:flex-row lg:items-start lg:justify-between">
                <div className="max-w-3xl">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-xl font-semibold tracking-tight text-slate-50">
                      {meta.title}
                    </h2>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                      {meta.instrument}
                    </span>
                  </div>
                  <p className="mt-1 text-sm font-medium text-sky-300">
                    {meta.lesson}
                  </p>
                  <p className="mt-1 text-sm leading-relaxed text-slate-300">
                    {meta.detail}
                  </p>
                </div>

                {result !== null ? (
                  <div className="shrink-0">
                    <ParityBadge
                      result={result}
                      isDefault={defaultFit}
                      animationOff={animationOff}
                      onReset={resetControls}
                    />
                  </div>
                ) : null}
              </div>

              {status === "error" ? (
                <div
                  className="mt-4 rounded-xl border border-rose-500/40 bg-rose-950/60 px-4 py-3 text-sm text-rose-200"
                  role="alert"
                >
                  <p>Fit failed: {errorText}</p>
                  {result !== null ? (
                    <p className="mt-1">
                      The plots and values below are those of the last good fit.
                    </p>
                  ) : (
                    <button
                      type="button"
                      onClick={resetControls}
                      className="mt-3 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-500"
                    >
                      Reset defaults
                    </button>
                  )}
                </div>
              ) : result === null ? (
                <p className="py-12 text-center font-mono text-sm text-slate-300">
                  {status === "fitting"
                    ? "Running MIGRAD + HESSE + MINOS in Web Worker…"
                    : "Initializing WebAssembly engine…"}
                </p>
              ) : (
                <>
                  <div className="fit-meta mt-4 grid grid-cols-2 gap-3 font-mono text-xs tabular-nums sm:grid-cols-3 lg:grid-cols-6">
                    <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
                      <div className="text-[11px] text-slate-400">χ²</div>
                      <div className="text-sm font-semibold text-slate-50">
                        {sig(frameChi2 ?? result.chi2, 6)}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
                      <div className="text-[11px] text-slate-400">
                        Data points
                      </div>
                      <div className="text-sm font-semibold text-slate-50">
                        {result.data_points}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
                      <div className="text-[11px] text-slate-400">
                        FCN calls
                      </div>
                      <div className="text-sm font-semibold text-slate-50">
                        {result.nfcn_total}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
                      <div className="text-[11px] text-slate-400">EDM</div>
                      <div className="text-sm font-semibold text-slate-50">
                        {sig(result.edm, 3)}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
                      <div className="text-[11px] text-slate-400">
                        Minimum status
                      </div>
                      <div
                        className={`text-sm font-semibold ${result.valid ? "text-emerald-300" : "text-rose-300"}`}
                      >
                        {result.valid ? "Valid" : "Invalid"}
                      </div>
                      {result.wider_limit ? (
                        <div className="text-[11px] text-slate-400">
                          second run, tolerance 1e-5
                        </div>
                      ) : null}
                    </div>
                    <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
                      <div className="text-[11px] text-slate-400">
                        Worker time
                      </div>
                      <div className="text-sm font-semibold text-slate-50">
                        {lastMs !== null ? `${sig(lastMs, 3)} ms` : "—"}
                      </div>
                    </div>
                  </div>
                  {poorFitRatio !== null ? (
                    <p
                      className="mt-3 rounded-lg border border-amber-500/40 bg-amber-950/50 px-3 py-2 text-sm text-amber-200"
                      role="status"
                    >
                      This fit does not describe the data: χ² per degree of
                      freedom is {sig(poorFitRatio, 3)}, and a good fit has
                      about 1. Try other start values.
                    </p>
                  ) : null}
                </>
              )}
            </section>

            {result !== null && panelCount > Panel.Fit ? (
              <div ref={bodyRef} key={result.case} className="space-y-5">
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                  <div className="flex flex-col gap-5 lg:col-span-7">
                    <section className="panel">
                      <MainChart
                        result={result}
                        meta={meta}
                        curvePoints={curvePoints}
                        hiresCurvePoints={hiresCurvePoints}
                        rvPhaseFolded={rvPhaseFolded}
                        onToggleRvPhase={setRvPhaseFolded}
                      />
                    </section>
                    {panelCount > Panel.Trace ? (
                      <section className="panel">
                        <TraceChart
                          result={result}
                          progress={progress}
                          onReplay={() => setReplayNonce((n) => n + 1)}
                        />
                      </section>
                    ) : null}
                  </div>

                  <div className="lg:col-span-5">
                    {panelCount > Panel.Parameters ? (
                      <ParameterDeck
                        result={result}
                        meta={meta}
                        controls={currentControls}
                        frameValues={frameValues}
                        strategy={strategy}
                        selectedParam={selectedParam}
                        fitting={status === "fitting"}
                        onSelectParam={setSelectedParam}
                        onUpdateStart={updateStart}
                        onCommitStart={commitStart}
                        onToggleFixed={updateFixed}
                        onRefit={refitWith}
                        onReset={resetControls}
                      />
                    ) : null}
                  </div>
                </div>

                {panelCount > Panel.Contour ? (
                  <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
                    <section className="panel">
                      <h3 className="text-base font-semibold text-slate-50">
                        2D Confidence Contour
                      </h3>
                      <p className="mb-3 text-xs text-slate-400">
                        Exact profiled Δχ² = 1 contour vs linear HESSE ellipse.
                      </p>
                      <ContourChart
                        result={result}
                        contourOverride={contourOverride}
                        axisX={contourAxes[0]}
                        axisY={contourAxes[1]}
                        loading={contourLoading}
                        onSelectAxes={handleSelectContourAxes}
                      />
                    </section>

                    {panelCount > Panel.Profile ? (
                      <section className="panel">
                        <h3 className="text-base font-semibold text-slate-50">
                          1D Δχ² Likelihood Profile
                        </h3>
                        <p className="mb-3 text-xs text-slate-400">
                          Profiled scan (other parameters re-minimized) vs HESSE
                          parabola and fixed slice.
                        </p>
                        <ProfileChart
                          result={result}
                          profile={profile}
                          selectedParam={selectedParam}
                          loading={profileLoading}
                          onSelectParam={setSelectedParam}
                        />
                      </section>
                    ) : null}

                    {panelCount > Panel.Correlation ? (
                      <section className="panel">
                        <h3 className="text-base font-semibold text-slate-50">
                          HESSE Correlation Matrix
                        </h3>
                        <p className="mb-3 text-xs text-slate-400">
                          Linear parameter correlation ρ(i, j) from the inverse
                          Hessian.
                        </p>
                        <CorrelationMatrix result={result} />
                      </section>
                    ) : null}
                  </div>
                ) : null}
              </div>
            ) : null}
          </TabsPrimitive.Content>
        </main>

        <footer className="mt-8 border-t border-slate-800/80 pt-5 text-xs leading-relaxed text-slate-400">
          <p>
            Dataset:{" "}
            <a
              href={meta.sourceUrl}
              target="_blank"
              rel="noreferrer"
              className="text-sky-300 underline hover:text-sky-200"
            >
              {meta.sourceLabel}
            </a>
            . All five tables are vendored in the repository with verified
            SHA-256 checksums and licences. Zero external runtime network
            requests (strict same-origin CSP).
          </p>
          <p className="mt-1">
            Built with Bun, React, Tailwind CSS, Radix UI, Motion, and d3-scale.
            Reduced motion is respected via <code>prefers-reduced-motion</code>.
          </p>
        </footer>
      </TabsPrimitive.Root>
    </div>
  );
}
