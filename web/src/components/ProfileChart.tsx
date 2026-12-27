import { useId } from "react";
import {
  formatAxisTick,
  hesseSigma,
  makeScale,
  paddedDomain,
} from "../chartUtils.ts";
import type { FitResult, ProfileResult } from "../types.ts";

interface ProfileChartProps {
  result: FitResult;
  profile: ProfileResult | null;
  selectedParam: number;
  loading: boolean;
  onSelectParam: (index: number) => void;
}

export function ProfileChart({
  result,
  profile,
  selectedParam,
  loading,
  onSelectParam,
}: ProfileChartProps) {
  const freeParams = result.parameters
    .map((param, index) => ({
      index,
      name: param.name,
      fixed: result.specs[index]?.fixed ?? false,
    }))
    .filter((entry) => !entry.fixed);

  const param = result.parameters[selectedParam];
  const spec = result.specs[selectedParam];

  const width = 400;
  const height = 270;
  const margin = { left: 52, right: 16, top: 14, bottom: 42 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const clipId = useId();
  // After a change of the parameter, the old scan stays until the new one arrives.
  const shown = profile?.param_index === selectedParam ? profile : null;
  const points = shown?.points ?? [];
  const slicePoints = shown?.slice_points ?? [];
  const xs = points.map((p) => p.x);
  const xDomain =
    xs.length > 1
      ? [Math.min(...xs), Math.max(...xs)]
      : paddedDomain([param?.value ?? 0], false);

  const best = param?.value ?? 0;
  const sigma = hesseSigma(result, selectedParam);
  const profileValues = points.flatMap((point) =>
    point.profile !== null && Number.isFinite(point.profile)
      ? [point.profile]
      : [],
  );
  const yCeiling = Math.min(
    9.5,
    Math.max(5.0, 0, ...profileValues.map((value) => Math.min(9.5, value))),
  );
  const scaleX = makeScale(false, xDomain, [margin.left, margin.left + plotW]);
  const scaleY = makeScale(
    false,
    [0, yCeiling],
    [margin.top + plotH, margin.top],
  );
  const xTicks = scaleX.ticks(4);
  const yTicks = [0, 1, 4, 9].filter((v) => v <= yCeiling);

  // The plot area clips the lines. Values cut before they are joined would
  // bend the last segment.
  const toPath = (vals: Array<[number, number]>) =>
    vals
      .map(
        ([x, y], idx) =>
          `${idx === 0 ? "M" : "L"}${scaleX(x).toFixed(1)},${scaleY(Math.max(0, y)).toFixed(1)}`,
      )
      .join(" ");

  // A point without a value is a gap in the line.
  const toSegments = (vals: Array<[number, number | null]>): string[] => {
    const segments: string[] = [];
    let current: Array<[number, number]> = [];
    const flush = () => {
      if (current.length > 1) segments.push(toPath(current));
      current = [];
    };
    for (const [x, y] of vals) {
      if (y === null || !Number.isFinite(y)) flush();
      else current.push([x, y]);
    }
    flush();
    return segments;
  };
  const profileSegments = toSegments(
    points.map((point) => [point.x, point.profile]),
  );
  const slicePath = toSegments(slicePoints).join(" ");
  const hessePath =
    sigma !== null && sigma > 0 && slicePoints.length > 1
      ? toPath(
          slicePoints.map(([x]) => {
            const z = (x - best) / sigma;
            return [x, z * z];
          }),
        )
      : "";

  const minosLo =
    param?.minos_valid && param.minos_lower !== null
      ? best + param.minos_lower
      : null;
  const minosHi =
    param?.minos_valid && param.minos_upper !== null
      ? best + param.minos_upper
      : null;

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-1.5">
        {freeParams.map((item) => (
          <button
            key={item.index}
            type="button"
            onClick={() => onSelectParam(item.index)}
            aria-pressed={item.index === selectedParam}
            className={`rounded-lg border px-2 py-1 font-mono text-xs transition ${
              item.index === selectedParam
                ? "border-sky-400 bg-sky-400/20 text-sky-200"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500"
            }`}
          >
            {item.name}
          </button>
        ))}
        {loading ? (
          <span className="ml-1 font-mono text-xs text-sky-300">scanning…</span>
        ) : null}
      </div>

      <div className="mb-1.5 flex flex-wrap items-center gap-3 text-xs text-slate-300">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 rounded bg-sky-400" />
          <span>Profiled Δχ²</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 border-t-2 border-dashed border-amber-400" />
          <span>HESSE parabola</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 border-t border-dotted border-indigo-300" />
          <span>Fixed slice</span>
        </span>
      </div>
      {profileValues.length < points.length ? (
        <p className="mb-1.5 text-xs text-amber-300">
          The profile has gaps. There the refit failed, or it found a better fit
          than the one shown.
        </p>
      ) : null}

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart"
        role="img"
        aria-label={`1D likelihood profile for ${param?.name ?? "parameter"}`}
      >
        {minosLo !== null && minosHi !== null ? (
          <rect
            x={scaleX(Math.max(xDomain[0] ?? minosLo, minosLo))}
            y={margin.top}
            width={Math.max(
              0,
              scaleX(Math.min(xDomain[1] ?? minosHi, minosHi)) -
                scaleX(Math.max(xDomain[0] ?? minosLo, minosLo)),
            )}
            height={plotH}
            fill="#38bdf8"
            opacity={0.09}
          />
        ) : null}

        {[1, 4].map((level) =>
          level <= yCeiling ? (
            <g key={`lvl-${level}`}>
              <line
                x1={margin.left}
                x2={margin.left + plotW}
                y1={scaleY(level)}
                y2={scaleY(level)}
                stroke="#475569"
                strokeDasharray="4 4"
                strokeWidth={1}
              />
              <text
                x={margin.left + plotW - 4}
                y={(scaleY(level) as number) - 4}
                textAnchor="end"
                className="tick"
              >
                Δχ²={level} ({level === 1 ? "1σ" : "2σ"})
              </text>
            </g>
          ) : null,
        )}

        {spec?.lower !== null &&
        spec?.lower !== undefined &&
        spec.lower >= (xDomain[0] ?? -Infinity) &&
        spec.lower <= (xDomain[1] ?? Infinity) ? (
          <line
            x1={scaleX(spec.lower)}
            x2={scaleX(spec.lower)}
            y1={margin.top}
            y2={margin.top + plotH}
            stroke="#fb7185"
            strokeDasharray="3 3"
            strokeWidth={1.4}
          />
        ) : null}

        {spec?.upper !== null &&
        spec?.upper !== undefined &&
        spec.upper >= (xDomain[0] ?? -Infinity) &&
        spec.upper <= (xDomain[1] ?? Infinity) ? (
          <line
            x1={scaleX(spec.upper)}
            x2={scaleX(spec.upper)}
            y1={margin.top}
            y2={margin.top + plotH}
            stroke="#fb7185"
            strokeDasharray="3 3"
            strokeWidth={1.4}
          />
        ) : null}

        <defs>
          <clipPath id={clipId}>
            <rect x={margin.left} y={margin.top} width={plotW} height={plotH} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId})`}>
          {slicePath ? (
            <path
              d={slicePath}
              fill="none"
              stroke="#818cf8"
              strokeWidth={1.4}
              strokeDasharray="2 3"
            />
          ) : null}
          {hessePath ? (
            <path d={hessePath} className="ellipse" fill="none" />
          ) : null}
          {profileSegments.map((segment, index) => (
            <path
              key={`profile-${index}`}
              d={segment}
              className="contour-line"
              fill="none"
            />
          ))}
        </g>

        <circle cx={scaleX(best)} cy={scaleY(0)} r={4} className="centre-dot" />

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
            key={`px${tick}`}
            x={scaleX(tick)}
            y={margin.top + plotH + 16}
            textAnchor="middle"
            className="tick"
          >
            {formatAxisTick(tick, xDomain)}
          </text>
        ))}
        {yTicks.map((tick) => (
          <text
            key={`py${tick}`}
            x={margin.left - 8}
            y={(scaleY(tick) as number) + 4}
            textAnchor="end"
            className="tick"
          >
            {tick}
          </text>
        ))}
        <text
          x={margin.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          className="axis-title"
        >
          {param?.name ?? ""}
        </text>
        <text
          x={14}
          y={margin.top + plotH / 2}
          textAnchor="middle"
          className="axis-title"
          transform={`rotate(-90 14 ${margin.top + plotH / 2})`}
        >
          Δχ²
        </text>
      </svg>
    </div>
  );
}
