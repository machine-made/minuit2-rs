import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as SliderPrimitive from "@radix-ui/react-slider";
import * as SwitchPrimitive from "@radix-ui/react-switch";
import { scaleLinear, scaleLog } from "d3-scale";
import { CASES, caseMeta, type CaseMeta } from "./cases.ts";
import { sig, sigSigned } from "./format.ts";
import type { FitResult, Spec } from "./types.ts";
import "./styles.css";

interface WorkerReply {
  id: number;
  ok: boolean;
  result?: FitResult;
  ms?: number;
  error?: string;
}

interface Controls {
  starts: number[];
  fixed: boolean[];
}

const pageParams = new URLSearchParams(window.location.search);
const initialCase = CASES.some((entry) => entry.id === pageParams.get("case"))
  ? (pageParams.get("case") as string)
  : "transit";
const parityMode = pageParams.get("parity") === "1";
const animationOff =
  pageParams.get("anim") === "0" ||
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function sliderRange(spec: Spec): [number, number] {
  const width = Math.max(10 * spec.step, Math.abs(spec.start) * 0.4, spec.step);
  let lo = spec.start - width / 2;
  let hi = spec.start + width / 2;
  if (spec.lower !== null) lo = Math.max(lo, spec.lower);
  if (spec.upper !== null) hi = Math.min(hi, spec.upper);
  if (!(hi > lo)) {
    lo = spec.start - spec.step;
    hi = spec.start + spec.step;
  }
  return [lo, hi];
}

function makeScale(log: boolean, domain: number[], range: number[]) {
  const scale = log ? scaleLog() : scaleLinear();
  return scale.domain(domain).range(range);
}

function paddedDomain(values: number[], log: boolean): [number, number] {
  const finite = values.filter(
    (value) => Number.isFinite(value) && (!log || value > 0),
  );
  if (finite.length === 0) return [0, 1];
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  if (log) return [lo / 1.2, hi * 1.2];
  const span = hi - lo === 0 ? Math.abs(hi) || 1 : hi - lo;
  return [lo - span * 0.04, hi + span * 0.04];
}

function logTicks(domain: number[]): number[] {
  const lo = domain[0] ?? 1;
  const hi = domain[1] ?? 10;
  const start = Math.ceil(Math.log10(lo));
  const end = Math.floor(Math.log10(hi));
  const step = Math.max(1, Math.ceil((end - start) / 5));
  const ticks: number[] = [];
  for (let exponent = start; exponent <= end; exponent += step) {
    ticks.push(Math.pow(10, exponent));
  }
  return ticks;
}

function MainChart({ result, meta }: { result: FitResult; meta: CaseMeta }) {
  const width = 720;
  const height = 420;
  const margin = { left: 68, right: 18, top: 14, bottom: 46 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const xs = result.data.map((row) => row[0] as number);
  const yValues: number[] = [];
  for (const row of result.data) {
    yValues.push(
      (row[1] as number) - (row[2] as number),
      (row[1] as number) + (row[2] as number),
    );
  }
  yValues.push(...result.model.filter((value) => Number.isFinite(value)));
  const scaleX = makeScale(meta.logX, paddedDomain(xs, meta.logX), [
    margin.left,
    margin.left + plotW,
  ]);
  const yDomain = paddedDomain(yValues, meta.logY);
  const scaleY = makeScale(meta.logY, yDomain, [
    margin.top + plotH,
    margin.top,
  ]);
  const xTicks = meta.logX ? logTicks(scaleX.domain()) : scaleX.ticks(7);
  const yTicks = meta.logY ? logTicks(scaleY.domain()) : scaleY.ticks(6);
  const modelPoints = result.data
    .map(
      (row, index) =>
        [row[0] as number, result.model[index] as number] as [number, number],
    )
    .filter((pair) => Number.isFinite(pair[1]))
    .sort((a, b) => a[0] - b[0]);
  const modelPath = modelPoints
    .map(
      (pair, index) =>
        `${index === 0 ? "M" : "L"}${scaleX(pair[0]).toFixed(1)},${scaleY(pair[1]).toFixed(1)}`,
    )
    .join(" ");
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart"
      role="img"
      aria-label={`${meta.title} data and fitted model`}
    >
      {yTicks.map((tick) => (
        <line
          key={`hy${tick}`}
          x1={margin.left}
          x2={margin.left + plotW}
          y1={scaleY(tick)}
          y2={scaleY(tick)}
          className="grid"
        />
      ))}
      {xTicks.map((tick) => (
        <line
          key={`hx${tick}`}
          x1={scaleX(tick)}
          x2={scaleX(tick)}
          y1={margin.top}
          y2={margin.top + plotH}
          className="grid"
        />
      ))}
      {result.data.map((row, index) => {
        const x = row[0] as number;
        const y = row[1] as number;
        const sigma = row[2] as number;
        const lo = meta.logY
          ? Math.max(y - sigma, yDomain[0] * 1.02)
          : y - sigma;
        const hi = y + sigma;
        const px = scaleX(x);
        return (
          <g key={index} className="bar">
            <line x1={px} x2={px} y1={scaleY(lo)} y2={scaleY(hi)} />
            <line x1={px - 4} x2={px + 4} y1={scaleY(hi)} y2={scaleY(hi)} />
            <line x1={px - 4} x2={px + 4} y1={scaleY(lo)} y2={scaleY(lo)} />
          </g>
        );
      })}
      <path d={modelPath} className="model-line" fill="none" />
      {result.data.map((row, index) => (
        <circle
          key={index}
          cx={scaleX(row[0] as number)}
          cy={scaleY(row[1] as number)}
          r={2.7}
          className="point"
        />
      ))}
      <line
        x1={margin.left}
        x2={margin.left + plotW}
        y1={margin.top + plotH}
        y2={margin.top + plotH}
        className="axis"
      />
      <line
        x1={margin.left}
        x2={margin.left}
        y1={margin.top}
        y2={margin.top + plotH}
        className="axis"
      />
      {xTicks.map((tick) => (
        <text
          key={`tx${tick}`}
          x={scaleX(tick)}
          y={margin.top + plotH + 18}
          textAnchor="middle"
          className="tick"
        >
          {sig(tick, 3)}
        </text>
      ))}
      {yTicks.map((tick) => (
        <text
          key={`ty${tick}`}
          x={margin.left - 8}
          y={(scaleY(tick) as number) + 4}
          textAnchor="end"
          className="tick"
        >
          {sig(tick, 3)}
        </text>
      ))}
      <text
        x={margin.left + plotW / 2}
        y={height - 8}
        textAnchor="middle"
        className="axis-title"
      >
        {meta.xLabel}
      </text>
      <text
        x={16}
        y={margin.top + plotH / 2}
        textAnchor="middle"
        className="axis-title"
        transform={`rotate(-90 16 ${margin.top + plotH / 2})`}
      >
        {meta.yLabel}
      </text>
    </svg>
  );
}

function ContourChart({ result }: { result: FitResult }) {
  const width = 360;
  const height = 300;
  const margin = { left: 58, right: 14, top: 12, bottom: 38 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const [axisI, axisJ] = result.contour_axes;
  const nameI = result.parameters[axisI]?.name ?? "";
  const nameJ = result.parameters[axisJ]?.name ?? "";
  const centre: [number, number] = [
    result.parameters[axisI]?.value ?? 0,
    result.parameters[axisJ]?.value ?? 0,
  ];
  const ellipse: [number, number][] = [];
  const cov = result.covariance;
  const c00 = cov?.[axisI]?.[axisI] ?? null;
  const c01 = cov?.[axisI]?.[axisJ] ?? null;
  const c11 = cov?.[axisJ]?.[axisJ] ?? null;
  if (c00 !== null && c01 !== null && c11 !== null && c00 > 0) {
    const a = Math.sqrt(c00);
    const b = c01 / a;
    const d = Math.sqrt(Math.max(c11 - b * b, 0));
    for (let step = 0; step <= 64; step += 1) {
      const theta = (step / 64) * Math.PI * 2;
      const cos = Math.cos(theta);
      ellipse.push([
        centre[0] + a * cos,
        centre[1] + b * cos + d * Math.sin(theta),
      ]);
    }
  }
  const allX = [
    ...result.contour.map((point) => point[0] as number),
    ...ellipse.map((point) => point[0]),
    centre[0],
  ];
  const allY = [
    ...result.contour.map((point) => point[1] as number),
    ...ellipse.map((point) => point[1]),
    centre[1],
  ];
  const domainX = paddedDomain(allX, false);
  const domainY = paddedDomain(allY, false);
  const scaleX = makeScale(false, domainX, [margin.left, margin.left + plotW]);
  const scaleY = makeScale(false, domainY, [margin.top + plotH, margin.top]);
  const toPath = (points: [number, number][]) =>
    points
      .map(
        (point, index) =>
          `${index === 0 ? "M" : "L"}${scaleX(point[0]).toFixed(1)},${scaleY(point[1]).toFixed(1)}`,
      )
      .join(" ");
  const contourPath =
    result.contour.length > 0
      ? `${toPath(result.contour.map((p) => [p[0] as number, p[1] as number]))} Z`
      : "";
  const ellipsePath = ellipse.length > 0 ? `${toPath(ellipse)} Z` : "";
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart"
      role="img"
      aria-label={`Contour of ${nameJ} against ${nameI}`}
    >
      {ellipsePath ? (
        <path d={ellipsePath} className="ellipse" fill="none" />
      ) : null}
      {contourPath ? (
        <path d={contourPath} className="contour-line" fill="none" />
      ) : null}
      {result.contour.map((point, index) => (
        <circle
          key={index}
          cx={scaleX(point[0] as number)}
          cy={scaleY(point[1] as number)}
          r={3}
          className="contour-point"
        />
      ))}
      <circle
        cx={scaleX(centre[0])}
        cy={scaleY(centre[1])}
        r={3.5}
        className="centre-dot"
      />
      <text
        x={margin.left + plotW / 2}
        y={height - 6}
        textAnchor="middle"
        className="axis-title"
      >
        {nameI}
      </text>
      <text
        x={14}
        y={margin.top + plotH / 2}
        textAnchor="middle"
        className="axis-title"
        transform={`rotate(-90 14 ${margin.top + plotH / 2})`}
      >
        {nameJ}
      </text>
    </svg>
  );
}

function TraceChart({
  result,
  progress,
}: {
  result: FitResult;
  progress: number;
}) {
  const width = 720;
  const height = 130;
  const margin = { left: 58, right: 14, top: 10, bottom: 26 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const usable = result.trace
    .map((entry, index) => [index, entry[0] as number] as [number, number])
    .filter(
      (pair) => Number.isFinite(pair[1]) && pair[1] > 0 && pair[1] < 1e29,
    );
  if (usable.length < 2) return null;
  const yDomain = paddedDomain(
    usable.map((pair) => pair[1]),
    true,
  );
  const scaleX = makeScale(
    false,
    [0, Math.max(1, result.trace.length - 1)],
    [margin.left, margin.left + plotW],
  );
  const scaleY = makeScale(true, yDomain, [margin.top + plotH, margin.top]);
  const path = usable
    .map(
      (pair, index) =>
        `${index === 0 ? "M" : "L"}${scaleX(pair[0]).toFixed(1)},${scaleY(pair[1]).toFixed(1)}`,
    )
    .join(" ");
  const markerIndex = Math.min(
    result.trace.length - 1,
    Math.floor(progress * result.trace.length),
  );
  const markerValue = result.trace[markerIndex]?.[0] as number | undefined;
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart"
      role="img"
      aria-label="Chi-squared over the recorded evaluations"
    >
      <path d={path} className="trace-line" fill="none" />
      {markerValue !== undefined &&
      Number.isFinite(markerValue) &&
      markerValue > 0 &&
      markerValue < 1e29 ? (
        <circle
          cx={scaleX(markerIndex)}
          cy={scaleY(markerValue)}
          r={4}
          className="centre-dot"
        />
      ) : null}
      <text x={margin.left} y={height - 6} className="tick">
        evaluation 0
      </text>
      <text
        x={margin.left + plotW}
        y={height - 6}
        textAnchor="end"
        className="tick"
      >
        {result.trace.length} recorded evaluations (sampled)
      </text>
      <text
        x={margin.left - 8}
        y={margin.top + 4}
        textAnchor="end"
        className="tick"
      >
        chi2
      </text>
    </svg>
  );
}

function correlation(result: FitResult, i: number, j: number): number | null {
  const cov = result.covariance;
  if (cov === null) return null;
  const cij = cov[i]?.[j] ?? null;
  const cii = cov[i]?.[i] ?? null;
  const cjj = cov[j]?.[j] ?? null;
  if (cij === null || cii === null || cjj === null || cii <= 0 || cjj <= 0)
    return null;
  return cij / Math.sqrt(cii * cjj);
}

function App() {
  const workerRef = useRef<Worker | null>(null);
  const pendingRef = useRef<
    Map<
      number,
      {
        resolve: (value: { result: FitResult; ms: number }) => void;
        reject: (error: Error) => void;
      }
    >
  >(new Map());
  const nextIdRef = useRef(1);
  const [caseId, setCaseId] = useState(initialCase);
  const [result, setResult] = useState<FitResult | null>(null);
  const [status, setStatus] = useState<
    "loading" | "fitting" | "ready" | "error"
  >("loading");
  const [errorText, setErrorText] = useState("");
  const [lastMs, setLastMs] = useState<number | null>(null);
  const [strategy, setStrategy] = useState(2);
  const [controls, setControls] = useState<Record<string, Controls>>({});
  const [progress, setProgress] = useState(1);
  const [parityText, setParityText] = useState("");
  const meta = caseMeta(caseId);

  useEffect(() => {
    const worker = new Worker("/worker.js", { type: "module" });
    workerRef.current = worker;
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      const reply = event.data;
      const pending = pendingRef.current.get(reply.id);
      if (!pending) return;
      pendingRef.current.delete(reply.id);
      if (reply.ok && reply.result) {
        pending.resolve({ result: reply.result, ms: reply.ms ?? 0 });
      } else {
        pending.reject(new Error(reply.error ?? "worker fit failed"));
      }
    };
    worker.onerror = (event) => {
      setStatus("error");
      setErrorText(event.message || "worker error");
    };
    return () => worker.terminate();
  }, []);

  const requestFit = useCallback(
    (
      targetCase: string,
      starts: number[] | null,
      fixed: boolean[] | null,
      fitStrategy: number,
    ) => {
      return new Promise<{ result: FitResult; ms: number }>(
        (resolve, reject) => {
          const worker = workerRef.current;
          if (worker === null) {
            reject(new Error("worker not ready"));
            return;
          }
          const id = nextIdRef.current;
          nextIdRef.current += 1;
          pendingRef.current.set(id, { resolve, reject });
          worker.postMessage({
            id,
            type: "fit",
            caseId: targetCase,
            starts,
            fixed,
            strategy: fitStrategy,
          });
        },
      );
    },
    [],
  );

  const runFit = useCallback(
    async (
      targetCase: string,
      starts: number[] | null,
      fixed: boolean[] | null,
      fitStrategy: number,
    ) => {
      setStatus("fitting");
      try {
        const { result: fitted, ms } = await requestFit(
          targetCase,
          starts,
          fixed,
          fitStrategy,
        );
        setResult(fitted);
        setLastMs(ms);
        setStatus("ready");
        setErrorText("");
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
        return fitted;
      } catch (error) {
        setStatus("error");
        setErrorText(error instanceof Error ? error.message : String(error));
        return null;
      }
    },
    [requestFit],
  );

  useEffect(() => {
    if (parityMode) return;
    void runFit(initialCase, null, null, 2);
  }, [runFit]);

  useEffect(() => {
    if (!parityMode) return;
    void (async () => {
      const output: unknown[] = [];
      for (const entry of CASES) {
        try {
          const { result: fitted } = await requestFit(entry.id, null, null, 2);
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
  }, [requestFit]);

  useEffect(() => {
    if (result === null || animationOff) {
      setProgress(1);
      return;
    }
    let frame = 0;
    const started = performance.now();
    const duration = 1600;
    const tick = (now: number) => {
      const value = Math.min(1, (now - started) / duration);
      setProgress(value);
      if (value < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [result]);

  const currentControls = controls[caseId];
  const frameValues = ((): number[] | null => {
    if (result === null || progress >= 1 || result.trace.length === 0)
      return null;
    const index = Math.min(
      result.trace.length - 1,
      Math.floor(progress * result.trace.length),
    );
    const entry = result.trace[index];
    if (!entry || entry.length !== result.parameters.length + 1) return null;
    return entry.slice(1) as number[];
  })();
  const frameChi2 = ((): number | null => {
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
  })();

  function switchCase(next: string) {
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
    if (result === null) return;
    const fresh: Controls = {
      starts: result.specs.map((spec) => spec.start),
      fixed: result.specs.map((spec) => spec.fixed),
    };
    setControls((previous) => ({ ...previous, [result.case]: fresh }));
    void runFit(caseId, null, null, strategy);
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

  function updateFixed(index: number, value: boolean) {
    if (!currentControls) return;
    const fixed = [...currentControls.fixed];
    fixed[index] = value;
    setControls((previous) => ({
      ...previous,
      [caseId]: { ...currentControls, fixed },
    }));
  }

  return (
    <div className="page">
      <pre id="parity-result" hidden>
        {parityText}
      </pre>
      <header className="hero">
        <p className="eyebrow">minuit2-rs · WebAssembly</p>
        <h1>Minuit2 in the browser</h1>
        <p className="lede">
          Five astronomy datasets fitted live on this page. The models and the
          minimizer are the same Rust code that runs natively — open a case,
          move a start value, fix a parameter, and watch MIGRAD, HESSE and MINOS
          redo the fit.
        </p>
        <nav className="case-tabs" aria-label="Cases">
          {CASES.map((entry) => (
            <button
              key={entry.id}
              type="button"
              className={entry.id === caseId ? "tab active" : "tab"}
              aria-pressed={entry.id === caseId}
              onClick={() => switchCase(entry.id)}
            >
              {entry.title}
            </button>
          ))}
        </nav>
      </header>

      <main>
        <section className="card">
          <h2>{meta.title}</h2>
          <p className="lesson">{meta.lesson}</p>
          <p className="detail">{meta.detail}</p>
          {status === "error" ? (
            <p className="error-box" role="alert">
              Fit failed: {errorText}
            </p>
          ) : result === null ? (
            <p className="status">
              {status === "fitting"
                ? "Fitting in the worker…"
                : "Loading the engine…"}
            </p>
          ) : (
            <>
              <MainChart result={result} meta={meta} />
              <div className="fit-meta">
                <span>
                  chi2 = <strong>{sig(frameChi2 ?? result.chi2, 6)}</strong>
                </span>
                <span>{result.data_points} data points</span>
                <span>nfcn = {result.nfcn_total}</span>
                <span>edm = {sig(result.edm, 3)}</span>
                <span className={result.valid ? "ok" : "bad"}>
                  {result.valid ? "minimum valid" : "minimum not valid"}
                </span>
                {lastMs !== null ? (
                  <span>fit took {sig(lastMs, 3)} ms in the worker</span>
                ) : null}
                {progress < 1 ? (
                  <span>replaying the recorded evaluations…</span>
                ) : null}
              </div>
            </>
          )}
        </section>

        {result !== null ? (
          <>
            <section className="card">
              <TraceChart result={result} progress={progress} />
            </section>
            <div className="two-col">
              <section className="card">
                <h3>Parameters</h3>
                <p className="hint">
                  Values animate through the recorded MIGRAD path. Move a start,
                  toggle fixed, then refit.
                </p>
                <div className="table-scroll">
                  <table className="params">
                    <thead>
                      <tr>
                        <th>Parameter</th>
                        <th>Value</th>
                        <th>HESSE</th>
                        <th>MINOS − / +</th>
                        <th>Start</th>
                        <th>Fixed</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.parameters.map((param, index) => {
                        const spec = result.specs[index] as Spec;
                        const [lo, hi] = sliderRange(spec);
                        const shown = frameValues?.[index] ?? param.value;
                        return (
                          <tr key={param.name}>
                            <td className="mono">{param.name}</td>
                            <td className="mono">
                              {sig(
                                typeof shown === "number" &&
                                  Number.isFinite(shown)
                                  ? shown
                                  : param.value,
                                5,
                              )}
                            </td>
                            <td className="mono">{sig(param.hesse_fresh)}</td>
                            <td className="mono">
                              {param.minos_valid
                                ? `${sigSigned(param.minos_lower)} / ${sigSigned(param.minos_upper)}`
                                : "—"}
                            </td>
                            <td>
                              <SliderPrimitive.Root
                                className="slider-root"
                                min={lo}
                                max={hi}
                                step={(hi - lo) / 200}
                                value={[
                                  currentControls?.starts[index] ?? spec.start,
                                ]}
                                disabled={
                                  !currentControls ||
                                  (currentControls.fixed[index] as boolean)
                                }
                                onValueChange={(values) => {
                                  const next = values[0];
                                  if (next !== undefined)
                                    updateStart(index, next);
                                }}
                              >
                                <SliderPrimitive.Track className="slider-track">
                                  <SliderPrimitive.Range className="slider-range" />
                                </SliderPrimitive.Track>
                                <SliderPrimitive.Thumb
                                  className="slider-thumb"
                                  aria-label={`Start value for ${param.name}`}
                                />
                              </SliderPrimitive.Root>
                            </td>
                            <td>
                              <SwitchPrimitive.Root
                                className="switch-root"
                                checked={
                                  currentControls?.fixed[index] ?? spec.fixed
                                }
                                disabled={!currentControls}
                                onCheckedChange={(value) =>
                                  updateFixed(index, value)
                                }
                                aria-label={`Fix ${param.name}`}
                              >
                                <SwitchPrimitive.Thumb className="switch-thumb" />
                              </SwitchPrimitive.Root>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div className="controls">
                  <button
                    type="button"
                    className="primary"
                    disabled={status === "fitting"}
                    onClick={() => refitWith(strategy)}
                  >
                    Refit MIGRAD + HESSE + MINOS
                  </button>
                  <button
                    type="button"
                    disabled={status === "fitting"}
                    onClick={resetControls}
                  >
                    Reset starts
                  </button>
                  <span
                    className="strategy"
                    role="group"
                    aria-label="MIGRAD strategy"
                  >
                    strategy
                    {[0, 1, 2].map((level) => (
                      <button
                        key={level}
                        type="button"
                        className={strategy === level ? "seg active" : "seg"}
                        aria-pressed={strategy === level}
                        disabled={status === "fitting"}
                        onClick={() => refitWith(level)}
                      >
                        {level}
                      </button>
                    ))}
                  </span>
                </div>
              </section>
              <section className="card">
                <h3>
                  Contour: {result.parameters[result.contour_axes[0]]?.name} ×{" "}
                  {result.parameters[result.contour_axes[1]]?.name}
                </h3>
                <p className="hint">
                  Profiled delta chi2 = 1 points with the HESSE covariance
                  ellipse.
                </p>
                <ContourChart result={result} />
                <h3>Correlation (HESSE)</h3>
                <CorrelationHeatmap result={result} />
              </section>
            </div>
          </>
        ) : null}

        <section className="card">
          <h3>Run it natively</h3>
          <p className="detail">
            The browser fit uses the registered starts in the shared Rust
            source. The same case as a native binary writes the reference JSON
            with values, HESSE errors, MINOS errors and contour points:
          </p>
          <pre className="code">{`cargo run --release --example astro_${caseId}`}</pre>
          <details>
            <summary>
              Slower start? Change the fitting strategy above and refit — 0, 1
              and 2 mirror the native defaults.
            </summary>
            <p className="detail">
              Strategy 0 runs MIGRAD plain, strategy 1 adds a HESSE rebuild at
              the start, and strategy 2 also calls HESSE and forces effort when
              the minimum is not yet valid. The native examples default to
              strategy 2.
            </p>
          </details>
        </section>
      </main>

      <footer className="foot">
        <p>
          Data:{" "}
          <a href={meta.sourceUrl} target="_blank" rel="noreferrer">
            {meta.sourceLabel}
          </a>
          . All five tables are vendored in the repository with licences and
          hashes. The page makes no runtime network requests beyond its own
          static files.
        </p>
        <p>
          Built with Bun, React, Radix and d3-scale. Motion is honoured via
          prefers-reduced-motion.
        </p>
      </footer>
    </div>
  );
}

function CorrelationHeatmap({ result }: { result: FitResult }) {
  const names = result.parameters.map((param) => param.name);
  return (
    <table className="heatmap" aria-label="HESSE correlation matrix">
      <thead>
        <tr>
          <th></th>
          {names.map((name, index) => (
            <th key={name} title={name}>
              P{index}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {names.map((name, i) => (
          <tr key={name}>
            <th title={name}>P{i}</th>
            {names.map((other, j) => {
              const value = correlation(result, i, j);
              const magnitude = value === null ? 0 : Math.abs(value);
              const background =
                value === null
                  ? "transparent"
                  : value >= 0
                    ? `rgba(37, 99, 235, ${(magnitude * 0.75).toFixed(3)})`
                    : `rgba(220, 38, 38, ${(magnitude * 0.75).toFixed(3)})`;
              return (
                <td
                  key={other}
                  style={{ backgroundColor: background }}
                  title={`${name} vs ${other}: ${value === null ? "—" : value.toFixed(3)}`}
                >
                  {value === null ? "—" : sig(value, 2)}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const rootElement = document.getElementById("root");
if (rootElement) {
  createRoot(rootElement).render(<App />);
}
