import { logTicks, makeScale, paddedDomain } from "../chartUtils.ts";
import { sig } from "../format.ts";
import type { FitResult } from "../types.ts";

interface TraceChartProps {
  result: FitResult;
  progress: number;
  onReplay: () => void;
}

export function TraceChart({ result, progress, onReplay }: TraceChartProps) {
  const width = 760;
  const height = 132;
  const margin = { left: 66, right: 16, top: 12, bottom: 28 };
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
  const yTicks = logTicks(scaleY.domain()).slice(0, 4);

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
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            MIGRAD evaluation trace
          </h3>
          <p className="text-xs text-slate-400">
            Real χ² path recorded inside the Rust FCN wrapper (
            {result.nfcn_total} calls total, {result.trace.length} sampled).
          </p>
        </div>
        <button
          type="button"
          onClick={onReplay}
          className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-sky-400 hover:text-sky-200"
        >
          Replay trace
        </button>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart"
        role="img"
        aria-label="Chi-squared over the recorded evaluations"
      >
        {yTicks.map((tick) => (
          <g key={`ty-${tick}`}>
            <line
              x1={margin.left}
              x2={margin.left + plotW}
              y1={scaleY(tick)}
              y2={scaleY(tick)}
              className="plot-grid"
            />
            <text
              x={margin.left - 8}
              y={(scaleY(tick) as number) + 4}
              textAnchor="end"
              className="tick"
            >
              {sig(tick, 2)}
            </text>
          </g>
        ))}
        <path d={path} className="trace-line" fill="none" />
        {markerValue !== undefined &&
        Number.isFinite(markerValue) &&
        markerValue > 0 &&
        markerValue < 1e29 ? (
          <circle
            cx={scaleX(markerIndex)}
            cy={scaleY(markerValue)}
            r={4.2}
            className="centre-dot"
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
        <text x={margin.left} y={height - 6} className="tick">
          eval 0
        </text>
        <text
          x={margin.left + plotW}
          y={height - 6}
          textAnchor="end"
          className="tick"
        >
          sample {markerIndex + 1} / {result.trace.length}
        </text>
        <text
          x={14}
          y={margin.top + plotH / 2}
          textAnchor="middle"
          className="axis-title"
          transform={`rotate(-90 14 ${margin.top + plotH / 2})`}
        >
          χ²
        </text>
      </svg>
    </div>
  );
}
