import { useMemo, useState } from "react";
import type { CaseMeta } from "../cases.ts";
import { logTicks, makeScale, paddedDomain } from "../chartUtils.ts";
import { sig, sigSigned } from "../format.ts";
import type { FitResult } from "../types.ts";

interface MainChartProps {
  result: FitResult;
  meta: CaseMeta;
  curvePoints: [number, number][] | null;
  hiresCurvePoints: [number, number][] | null;
  rvPhaseFolded: boolean;
  onToggleRvPhase: (phaseFolded: boolean) => void;
}

interface PlotPoint {
  index: number;
  x: number;
  y: number;
  sigma: number;
  model: number;
  residualSigma: number;
  isHires: boolean;
}

export function MainChart({
  result,
  meta,
  curvePoints,
  hiresCurvePoints,
  rvPhaseFolded,
  onToggleRvPhase,
}: MainChartProps) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const isRv = meta.id === "radial_velocity";
  const isRotation = meta.id === "rotation";

  const period = result.parameters[0]?.value ?? 4.23;
  const hiresOffset = result.parameters[6]?.value ?? 0;
  const yStar = result.parameters[0]?.value ?? 0.5;

  const points: PlotPoint[] = useMemo(() => {
    return result.data.map((row, index) => {
      const rawX = row[0] ?? 0;
      const rawY = row[1] ?? 0;
      const sigma = Math.max(row[2] ?? 1e-12, 1e-12);
      const rawModel = result.model[index] ?? rawY;
      const isHires = isRv && (row[3] ?? 0) > 0.5;

      let x = rawX;
      let y = rawY;
      let model = rawModel;
      if (isRv && rvPhaseFolded && period > 0) {
        const phase = (((rawX / period) % 1) + 1) % 1;
        x = phase;
        if (isHires) {
          y = rawY - hiresOffset;
          model = rawModel - hiresOffset;
        }
      }
      const residualSigma = (rawY - rawModel) / sigma;
      return { index, x, y, sigma, model, residualSigma, isHires };
    });
  }, [result, isRv, rvPhaseFolded, period, hiresOffset]);

  const rotationComponents = useMemo(() => {
    if (!isRotation) return null;
    const rows = result.data
      .map((row, index) => {
        const r = row[0] ?? 0;
        const vGas = Math.abs(row[3] ?? 0);
        const vDisk = Math.sqrt(Math.max(0, yStar)) * Math.abs(row[4] ?? 0);
        const vTot = result.model[index] ?? 0;
        const vHaloSq = Math.max(
          0,
          vTot * vTot - vGas * vGas - yStar * (row[4] ?? 0) * (row[4] ?? 0),
        );
        return { r, vGas, vDisk, vHalo: Math.sqrt(vHaloSq) };
      })
      .sort((a, b) => a.r - b.r);
    return rows;
  }, [isRotation, result, yStar]);

  const width = 760;
  const mainHeight = 360;
  const resHeight = 122;
  const margin = { left: 70, right: 20, top: 18, bottom: 38 };
  const resMargin = { left: 70, right: 20, top: 12, bottom: 34 };
  const plotW = width - margin.left - margin.right;
  const plotH = mainHeight - margin.top - margin.bottom;
  const resPlotH = resHeight - resMargin.top - resMargin.bottom;

  const xs = points.map((p) => p.x);
  const yValues: number[] = [];
  for (const p of points) {
    yValues.push(p.y - p.sigma, p.y + p.sigma, p.model);
  }
  if (curvePoints) {
    for (const pair of curvePoints) {
      if (Number.isFinite(pair[1])) yValues.push(pair[1]);
    }
  }
  if (hiresCurvePoints && !rvPhaseFolded) {
    for (const pair of hiresCurvePoints) {
      if (Number.isFinite(pair[1])) yValues.push(pair[1]);
    }
  }
  if (rotationComponents) {
    for (const c of rotationComponents) {
      yValues.push(c.vGas, c.vDisk, c.vHalo);
    }
  }

  const xDomain: [number, number] =
    isRv && rvPhaseFolded ? [-0.03, 1.03] : paddedDomain(xs, meta.logX);
  const yDomain = paddedDomain(yValues, meta.logY);

  const scaleX = makeScale(meta.logX && !(isRv && rvPhaseFolded), xDomain, [
    margin.left,
    margin.left + plotW,
  ]);
  const scaleY = makeScale(meta.logY, yDomain, [
    margin.top + plotH,
    margin.top,
  ]);

  const xTicks =
    meta.logX && !(isRv && rvPhaseFolded)
      ? logTicks(scaleX.domain())
      : scaleX.ticks(7);
  const yTicks = meta.logY ? logTicks(scaleY.domain()) : scaleY.ticks(6);

  const rawCurve: [number, number][] =
    curvePoints && curvePoints.length > 1
      ? curvePoints
          .map(([cx, cy]) =>
            isRv && rvPhaseFolded && period > 0
              ? ([cx / period, cy] as [number, number])
              : ([cx, cy] as [number, number]),
          )
          .filter((pair) => Number.isFinite(pair[1]))
          .sort((a, b) => a[0] - b[0])
      : // The velocities lie many orbits apart, so a line between them is wrong.
        (isRv ? [] : points)
          .map((p) => [p.x, p.model] as [number, number])
          .filter((pair) => Number.isFinite(pair[1]))
          .sort((a, b) => a[0] - b[0]);

  const toLinePath = (pairs: [number, number][]) =>
    pairs
      .map(
        (pair, idx) =>
          `${idx === 0 ? "M" : "L"}${scaleX(pair[0]).toFixed(1)},${scaleY(pair[1]).toFixed(1)}`,
      )
      .join(" ");

  const modelPath = toLinePath(rawCurve);
  const hiresPath =
    isRv && !rvPhaseFolded && hiresCurvePoints && hiresCurvePoints.length > 1
      ? toLinePath(
          hiresCurvePoints
            .filter((pair) => Number.isFinite(pair[1]))
            .sort((a, b) => a[0] - b[0]),
        )
      : "";

  // Residuals scale
  const maxAbsRes = Math.max(
    2.6,
    ...points.map((p) => Math.abs(p.residualSigma)).filter(Number.isFinite),
  );
  const resLimit = Math.ceil(maxAbsRes * 1.15);
  // The labels at two sigma overlap when some residuals are far larger.
  const resTick = resLimit > 10 ? Math.round(resLimit * 0.7) : 2;
  const scaleResY = makeScale(
    false,
    [-resLimit, resLimit],
    [resMargin.top + resPlotH, resMargin.top],
  );

  const activePoint =
    hoverIndex !== null
      ? (points.find((p) => p.index === hoverIndex) ?? null)
      : null;
  const activeXLabel = isRv && rvPhaseFolded ? "Orbital phase" : meta.xLabel;

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-3 text-slate-300">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded bg-sky-400" />
            <span>Minuit2 model</span>
          </span>
          {isRv ? (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-slate-100" />
                <span>APF</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rotate-45 bg-amber-400" />
                <span>HIRES {rvPhaseFolded ? "(−Δ offset)" : ""}</span>
              </span>
              {!rvPhaseFolded ? (
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 border-t border-dashed border-amber-400" />
                  <span>HIRES model</span>
                </span>
              ) : null}
            </>
          ) : (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-slate-100" />
              <span>Observed ± 1σ</span>
            </span>
          )}
          {isRotation ? (
            <>
              <span className="inline-flex items-center gap-1.5 text-emerald-300">
                <span className="h-0.5 w-3.5 border-t border-dashed border-emerald-400" />
                <span>Gas</span>
              </span>
              <span className="inline-flex items-center gap-1.5 text-amber-300">
                <span className="h-0.5 w-3.5 border-t border-dashed border-amber-400" />
                <span>√Y★·Disk</span>
              </span>
              <span className="inline-flex items-center gap-1.5 text-indigo-300">
                <span className="h-0.5 w-3.5 border-t border-dashed border-indigo-400" />
                <span>Burkert halo</span>
              </span>
            </>
          ) : null}
        </div>

        {isRv ? (
          <div
            className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5"
            role="group"
            aria-label="Radial velocity x-axis mode"
          >
            <button
              type="button"
              onClick={() => onToggleRvPhase(true)}
              aria-pressed={rvPhaseFolded}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                rvPhaseFolded
                  ? "bg-sky-400 text-slate-950"
                  : "text-slate-300 hover:text-slate-100"
              }`}
            >
              Phase-folded
            </button>
            <button
              type="button"
              onClick={() => onToggleRvPhase(false)}
              aria-pressed={!rvPhaseFolded}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                !rvPhaseFolded
                  ? "bg-sky-400 text-slate-950"
                  : "text-slate-300 hover:text-slate-100"
              }`}
            >
              Time series
            </button>
          </div>
        ) : null}
      </div>

      <svg
        viewBox={`0 0 ${width} ${mainHeight}`}
        className="chart"
        role="img"
        aria-label={`${meta.title} data and fitted model`}
        onMouseLeave={() => setHoverIndex(null)}
      >
        {yTicks.map((tick) => (
          <line
            key={`hy${tick}`}
            x1={margin.left}
            x2={margin.left + plotW}
            y1={scaleY(tick)}
            y2={scaleY(tick)}
            className="plot-grid"
          />
        ))}
        {xTicks.map((tick) => (
          <line
            key={`hx${tick}`}
            x1={scaleX(tick)}
            x2={scaleX(tick)}
            y1={margin.top}
            y2={margin.top + plotH}
            className="plot-grid"
          />
        ))}

        {rotationComponents ? (
          <>
            <path
              d={toLinePath(rotationComponents.map((c) => [c.r, c.vGas]))}
              fill="none"
              stroke="#34d399"
              strokeWidth={1.4}
              strokeDasharray="4 4"
              opacity={0.85}
            />
            <path
              d={toLinePath(rotationComponents.map((c) => [c.r, c.vDisk]))}
              fill="none"
              stroke="#fbbf24"
              strokeWidth={1.5}
              strokeDasharray="6 3"
              opacity={0.9}
            />
            <path
              d={toLinePath(rotationComponents.map((c) => [c.r, c.vHalo]))}
              fill="none"
              stroke="#818cf8"
              strokeWidth={1.5}
              strokeDasharray="3 3"
              opacity={0.9}
            />
          </>
        ) : null}

        {points.map((p) => {
          const lo = meta.logY
            ? Math.max(p.y - p.sigma, yDomain[0] * 1.02)
            : p.y - p.sigma;
          const hi = p.y + p.sigma;
          const px = scaleX(p.x);
          return (
            <g key={`bar-${p.index}`} className="bar">
              <line x1={px} x2={px} y1={scaleY(lo)} y2={scaleY(hi)} />
              <line
                x1={px - 3.5}
                x2={px + 3.5}
                y1={scaleY(hi)}
                y2={scaleY(hi)}
              />
              <line
                x1={px - 3.5}
                x2={px + 3.5}
                y1={scaleY(lo)}
                y2={scaleY(lo)}
              />
            </g>
          );
        })}

        <path d={modelPath} className="model-line" fill="none" />
        {hiresPath ? (
          <path
            d={hiresPath}
            fill="none"
            stroke="#fbbf24"
            strokeWidth={1.6}
            strokeDasharray="5 4"
          />
        ) : null}

        {points.map((p) => {
          const cx = scaleX(p.x);
          const cy = scaleY(p.y);
          const isActive = hoverIndex === p.index;
          if (p.isHires) {
            return (
              <polygon
                key={`pt-${p.index}`}
                points={`${cx},${cy - 4.2} ${cx + 4.2},${cy} ${cx},${cy + 4.2} ${cx - 4.2},${cy}`}
                fill={isActive ? "#38bdf8" : "#fbbf24"}
                stroke="#080d17"
                strokeWidth={1}
                className="cursor-crosshair"
                onMouseEnter={() => setHoverIndex(p.index)}
              />
            );
          }
          return (
            <circle
              key={`pt-${p.index}`}
              cx={cx}
              cy={cy}
              r={isActive ? 4.5 : 2.9}
              fill={isActive ? "#38bdf8" : "#f8fafc"}
              stroke="#080d17"
              strokeWidth={0.9}
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIndex(p.index)}
            />
          );
        })}

        {activePoint ? (
          <line
            x1={scaleX(activePoint.x)}
            x2={scaleX(activePoint.x)}
            y1={margin.top}
            y2={margin.top + plotH}
            stroke="#38bdf8"
            strokeWidth={1}
            strokeDasharray="3 3"
            opacity={0.65}
          />
        ) : null}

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
            y={margin.top + plotH + 17}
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
          x={16}
          y={margin.top + plotH / 2}
          textAnchor="middle"
          className="axis-title"
          transform={`rotate(-90 16 ${margin.top + plotH / 2})`}
        >
          {meta.yLabel}
        </text>
      </svg>

      {/* Synced Normalized Residuals (y - model) / sigma */}
      <svg
        viewBox={`0 0 ${width} ${resHeight}`}
        className="chart mt-1"
        role="img"
        aria-label="Normalized fit residuals in sigma units"
        onMouseLeave={() => setHoverIndex(null)}
      >
        <rect
          x={resMargin.left}
          y={scaleResY(1)}
          width={plotW}
          height={Math.max(0, scaleResY(-1) - scaleResY(1))}
          fill="#38bdf8"
          opacity={0.08}
        />
        <line
          x1={resMargin.left}
          x2={resMargin.left + plotW}
          y1={scaleResY(0)}
          y2={scaleResY(0)}
          stroke="#64748b"
          strokeDasharray="4 4"
          strokeWidth={1}
        />
        {[-resTick, 0, resTick].map((tick) => (
          <text
            key={`ry${tick}`}
            x={resMargin.left - 8}
            y={(scaleResY(tick) as number) + 4}
            textAnchor="end"
            className="tick"
          >
            {tick > 0 ? `+${tick}σ` : `${tick}σ`}
          </text>
        ))}
        {points.map((p) => {
          const cx = scaleX(p.x);
          const cy = scaleResY(p.residualSigma);
          const zeroY = scaleResY(0);
          const isActive = hoverIndex === p.index;
          return (
            <g
              key={`res-${p.index}`}
              onMouseEnter={() => setHoverIndex(p.index)}
              className="cursor-crosshair"
            >
              <line
                x1={cx}
                x2={cx}
                y1={zeroY}
                y2={cy}
                stroke={Math.abs(p.residualSigma) > 2 ? "#fb7185" : "#475569"}
                strokeWidth={1}
              />
              <circle
                cx={cx}
                cy={cy}
                r={isActive ? 4 : 2.3}
                fill={
                  isActive
                    ? "#38bdf8"
                    : Math.abs(p.residualSigma) > 2
                      ? "#fb7185"
                      : p.isHires
                        ? "#fbbf24"
                        : "#cbd5e1"
                }
              />
            </g>
          );
        })}
        <line
          x1={resMargin.left}
          x2={resMargin.left + plotW}
          y1={resMargin.top + resPlotH}
          y2={resMargin.top + resPlotH}
          className="axis"
        />
        <line
          x1={resMargin.left}
          x2={resMargin.left}
          y1={resMargin.top}
          y2={resMargin.top + resPlotH}
          className="axis"
        />
        <text
          x={resMargin.left + plotW / 2}
          y={resHeight - 6}
          textAnchor="middle"
          className="axis-title"
        >
          {activeXLabel}
        </text>
        <text
          x={16}
          y={resMargin.top + resPlotH / 2}
          textAnchor="middle"
          className="axis-title"
          transform={`rotate(-90 16 ${resMargin.top + resPlotH / 2})`}
        >
          (y−m)/σ
        </text>
      </svg>

      <input
        type="range"
        className="mt-1 h-6 w-full accent-sky-400"
        min={0}
        max={points.length - 1}
        value={hoverIndex ?? 0}
        aria-label="Data point to inspect"
        aria-valuetext={
          activePoint
            ? `point ${activePoint.index + 1}, residual ${sigSigned(activePoint.residualSigma, 3)} sigma`
            : "no point selected"
        }
        onFocus={() => setHoverIndex((index) => index ?? 0)}
        onChange={(event) => setHoverIndex(Number(event.target.value))}
      />
      <div className="min-h-[20px] font-mono text-xs text-slate-300 tabular-nums">
        {activePoint ? (
          <span>
            point #{activePoint.index + 1}: x=
            {isRv && !rvPhaseFolded
              ? activePoint.x.toFixed(5)
              : sig(activePoint.x, 4)}{" "}
            · y=
            {sig(activePoint.y, 4)} ± {sig(activePoint.sigma, 3)} · model=
            {sig(activePoint.model, 4)} · residual=
            {sigSigned(activePoint.residualSigma, 3)}σ
          </span>
        ) : (
          <span className="text-slate-400">
            Hover a data point or move the slider to inspect its fitted model
            value and normalized residual.
          </span>
        )}
      </div>
    </div>
  );
}
