import * as SliderPrimitive from "@radix-ui/react-slider";
import * as SwitchPrimitive from "@radix-ui/react-switch";
import type { CaseMeta } from "../cases.ts";
import { sliderRange } from "../chartUtils.ts";
import { sig, sigSigned } from "../format.ts";
import type { FitResult, Spec } from "../types.ts";

export interface Controls {
  starts: number[];
  fixed: boolean[];
}

interface ParameterDeckProps {
  result: FitResult;
  meta: CaseMeta;
  controls: Controls | undefined;
  frameValues: number[] | null;
  strategy: number;
  selectedParam: number;
  fitting: boolean;
  onSelectParam: (index: number) => void;
  onUpdateStart: (index: number, value: number) => void;
  onCommitStart: (index: number, value: number) => void;
  onToggleFixed: (index: number, fixed: boolean) => void;
  onRefit: (strategy: number) => void;
  onReset: () => void;
}

function formatBounds(spec: Spec): string {
  if (spec.lower !== null && spec.upper !== null) {
    return `[${sig(spec.lower, 3)}, ${sig(spec.upper, 3)}]`;
  }
  if (spec.lower !== null) return `≥ ${sig(spec.lower, 3)}`;
  if (spec.upper !== null) return `≤ ${sig(spec.upper, 3)}`;
  return "free";
}

export function ParameterDeck({
  result,
  meta,
  controls,
  frameValues,
  strategy,
  selectedParam,
  fitting,
  onSelectParam,
  onUpdateStart,
  onCommitStart,
  onToggleFixed,
  onRefit,
  onReset,
}: ParameterDeckProps) {
  return (
    <section className="panel flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-slate-50">
            Parameters & controls
          </h3>
          <p className="text-xs text-slate-400">
            Drag a start slider or toggle Fixed to refit live in the Web Worker.
          </p>
        </div>
        <div
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs"
          role="group"
          aria-label="MIGRAD strategy"
        >
          <span className="px-2 text-slate-400">Strategy</span>
          {[0, 1, 2].map((level) => (
            <button
              key={level}
              type="button"
              disabled={fitting}
              aria-pressed={strategy === level}
              onClick={() => onRefit(level)}
              className={`rounded-md px-2.5 py-1 font-mono font-semibold transition ${
                strategy === level
                  ? "bg-sky-400 text-slate-950"
                  : "text-slate-300 hover:text-slate-100"
              }`}
            >
              {level}
            </button>
          ))}
        </div>
      </div>

      <div className="rounded-lg border border-sky-400/25 bg-sky-950/30 px-3 py-2 text-xs text-sky-200">
        {meta.experimentHint}
      </div>

      <div className="flex flex-col gap-2.5">
        {result.parameters.map((param, index) => {
          const spec = result.specs[index] as Spec;
          const [lo, hi] = sliderRange(spec);
          const isFixed = controls?.fixed[index] ?? spec.fixed;
          const startValue = controls?.starts[index] ?? spec.start;
          const shown = frameValues?.[index] ?? param.value;
          const displayValue =
            typeof shown === "number" && Number.isFinite(shown)
              ? shown
              : param.value;
          const selected = index === selectedParam && !isFixed;
          const humanLabel = meta.paramLabels[param.name] ?? param.name;

          return (
            <div
              key={param.name}
              className={`rounded-xl border p-3 transition ${
                selected
                  ? "border-sky-400/70 bg-slate-900/95"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  disabled={isFixed}
                  onClick={() => onSelectParam(index)}
                  className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5 text-left disabled:cursor-default"
                >
                  <span className="text-sm font-semibold text-slate-100">
                    {humanLabel}
                  </span>
                  <span className="font-mono text-xs text-slate-400">
                    {param.name}
                  </span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                    {formatBounds(spec)}
                  </span>
                </button>

                <div className="flex shrink-0 items-center gap-2">
                  <span className="text-xs text-slate-400">
                    {isFixed ? "Fixed" : "Free"}
                  </span>
                  <SwitchPrimitive.Root
                    className="switch-root"
                    checked={isFixed}
                    disabled={!controls || fitting}
                    onCheckedChange={(checked) => onToggleFixed(index, checked)}
                    aria-label={`Fix ${param.name}`}
                  >
                    <SwitchPrimitive.Thumb className="switch-thumb" />
                  </SwitchPrimitive.Root>
                </div>
              </div>

              <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-2 font-mono text-xs tabular-nums sm:grid-cols-3">
                <div className="min-w-0">
                  <div className="text-[11px] text-slate-400">Value</div>
                  <div className="text-sm font-semibold text-slate-50 whitespace-nowrap">
                    {sig(displayValue, 5)}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-[11px] text-slate-400">HESSE ±</div>
                  <div className="text-slate-200 whitespace-nowrap">
                    {isFixed ? "fixed" : sig(result.errors[index] ?? null, 4)}
                  </div>
                </div>
                <div className="col-span-2 min-w-0 sm:col-span-1">
                  <div className="text-[11px] text-slate-400">MINOS − / +</div>
                  <div className="text-slate-200 whitespace-nowrap">
                    {isFixed
                      ? "fixed"
                      : param.minos_valid
                        ? `${sigSigned(param.minos_lower, 3)} / ${sigSigned(param.minos_upper, 3)}`
                        : "—"}
                  </div>
                </div>
              </div>

              <div className="mt-2.5 flex items-center gap-3">
                <span className="w-24 shrink-0 font-mono text-[11px] text-slate-400 tabular-nums whitespace-nowrap">
                  start {sig(startValue, 4)}
                </span>
                <SliderPrimitive.Root
                  className="slider-root flex-1"
                  min={lo}
                  max={hi}
                  step={(hi - lo) / 200}
                  value={[Math.min(hi, Math.max(lo, startValue))]}
                  disabled={!controls || fitting}
                  onValueChange={(values) => {
                    const next = values[0];
                    if (next !== undefined) onUpdateStart(index, next);
                  }}
                  onValueCommit={(values) => {
                    const next = values[0];
                    if (next !== undefined) onCommitStart(index, next);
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
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-1 flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={fitting}
          onClick={() => onRefit(strategy)}
          className="rounded-lg bg-sky-400 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-sky-300 disabled:opacity-50"
        >
          {fitting ? "Fitting in Worker…" : "Refit MIGRAD + HESSE + MINOS"}
        </button>
        <button
          type="button"
          disabled={fitting}
          onClick={onReset}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-500 disabled:opacity-50"
        >
          Reset defaults
        </button>
      </div>
    </section>
  );
}
