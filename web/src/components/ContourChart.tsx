import { formatAxisTick, makeScale, paddedDomain } from "../chartUtils.ts";
import type { ContourResult, FitResult } from "../types.ts";

interface ContourChartProps {
  result: FitResult;
  contourOverride: ContourResult | null;
  axisX: number;
  axisY: number;
  loading: boolean;
  onSelectAxes: (axisX: number, axisY: number) => void;
}

export function ContourChart({
  result,
  contourOverride,
  axisX,
  axisY,
  loading,
  onSelectAxes,
}: ContourChartProps) {
  const freeIndices = result.specs
    .map((spec, idx) => (spec.fixed ? -1 : idx))
    .filter((idx) => idx >= 0);

  const width = 400;
  const height = 310;
  const margin = { left: 60, right: 16, top: 14, bottom: 44 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const activePoints: number[][] =
    contourOverride &&
    contourOverride.axis_x === axisX &&
    contourOverride.axis_y === axisY
      ? contourOverride.points
      : axisX === result.contour_axes[0] && axisY === result.contour_axes[1]
        ? result.contour
        : [];

  const nameI = result.parameters[axisX]?.name ?? "";
  const nameJ = result.parameters[axisY]?.name ?? "";
  const centre: [number, number] = [
    result.parameters[axisX]?.value ?? 0,
    result.parameters[axisY]?.value ?? 0,
  ];

  const ellipse: [number, number][] = [];
  const cov = result.covariance;
  const c00 = cov?.[axisX]?.[axisX] ?? null;
  const c01 = cov?.[axisX]?.[axisY] ?? null;
  const c11 = cov?.[axisY]?.[axisY] ?? null;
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
    ...activePoints.map((point) => point[0] as number),
    ...ellipse.map((point) => point[0]),
    centre[0],
  ];
  const allY = [
    ...activePoints.map((point) => point[1] as number),
    ...ellipse.map((point) => point[1]),
    centre[1],
  ];
  const domainX = paddedDomain(allX, false);
  const domainY = paddedDomain(allY, false);
  const scaleX = makeScale(false, domainX, [margin.left, margin.left + plotW]);
  const scaleY = makeScale(false, domainY, [margin.top + plotH, margin.top]);
  const xTicks = scaleX.ticks(4);
  const yTicks = scaleY.ticks(5);

  const toPath = (points: [number, number][]) =>
    points
      .map(
        (point, index) =>
          `${index === 0 ? "M" : "L"}${scaleX(point[0]).toFixed(1)},${scaleY(point[1]).toFixed(1)}`,
      )
      .join(" ");

  // The line joins every point. At most 16 of them get a mark.
  const markCount = Math.min(16, activePoints.length);
  const markedPoints = Array.from(
    { length: markCount },
    (_, index) =>
      activePoints[
        Math.floor((index * activePoints.length) / markCount)
      ] as number[],
  );

  const contourPath =
    activePoints.length > 0
      ? `${toPath(activePoints.map((p) => [p[0] as number, p[1] as number]))} Z`
      : "";
  const ellipsePath = ellipse.length > 0 ? `${toPath(ellipse)} Z` : "";

  return (
    <div>
      {freeIndices.length >= 2 ? (
        <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
          <label className="inline-flex items-center gap-1.5 text-slate-300">
            <span>X:</span>
            <select
              aria-label="Contour X parameter"
              value={axisX}
              onChange={(event) => {
                const nextX = Number(event.target.value);
                const nextY =
                  nextX === axisY
                    ? (freeIndices.find((idx) => idx !== nextX) ?? axisY)
                    : axisY;
                onSelectAxes(nextX, nextY);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-100"
            >
              {freeIndices.map((idx) => (
                <option key={idx} value={idx}>
                  {result.parameters[idx]?.name}
                </option>
              ))}
            </select>
          </label>
          <label className="inline-flex items-center gap-1.5 text-slate-300">
            <span>Y:</span>
            <select
              aria-label="Contour Y parameter"
              value={axisY}
              onChange={(event) => {
                const nextY = Number(event.target.value);
                const nextX =
                  nextY === axisX
                    ? (freeIndices.find((idx) => idx !== nextY) ?? axisX)
                    : axisX;
                onSelectAxes(nextX, nextY);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-100"
            >
              {freeIndices.map((idx) => (
                <option key={idx} value={idx}>
                  {result.parameters[idx]?.name}
                </option>
              ))}
            </select>
          </label>
          {loading ? (
            <span className="font-mono text-sky-300">updating…</span>
          ) : null}
        </div>
      ) : (
        <p className="mb-2 text-xs text-amber-300">
          At least two free parameters are needed to trace a 2D contour.
        </p>
      )}

      <div className="mb-1.5 flex flex-wrap items-center gap-4 text-xs text-slate-300">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 rounded bg-sky-400" />
          <span>MnContours Δχ² = 1</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 border-t-2 border-dashed border-amber-400" />
          <span>HESSE 1σ ellipse</span>
        </span>
      </div>
      {activePoints.length === 0 && !loading && freeIndices.length >= 2 ? (
        <p className="mb-1.5 text-xs text-amber-300">
          No contour could be traced for these parameters.
        </p>
      ) : null}

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart"
        role="img"
        aria-label={`2D confidence contour of ${nameJ} against ${nameI}`}
      >
        {yTicks.map((tick) => (
          <line
            key={`cy${tick}`}
            x1={margin.left}
            x2={margin.left + plotW}
            y1={scaleY(tick)}
            y2={scaleY(tick)}
            className="plot-grid"
          />
        ))}
        {xTicks.map((tick) => (
          <line
            key={`cx${tick}`}
            x1={scaleX(tick)}
            x2={scaleX(tick)}
            y1={margin.top}
            y2={margin.top + plotH}
            className="plot-grid"
          />
        ))}
        {ellipsePath ? (
          <path d={ellipsePath} className="ellipse" fill="none" />
        ) : null}
        {contourPath ? (
          <path d={contourPath} className="contour-line" fill="none" />
        ) : null}
        {markedPoints.map((point, index) => (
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
          r={4}
          className="centre-dot"
        />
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
            y={margin.top + plotH + 16}
            textAnchor="middle"
            className="tick"
          >
            {formatAxisTick(tick, domainX)}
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
            {formatAxisTick(tick, domainY)}
          </text>
        ))}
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
    </div>
  );
}
