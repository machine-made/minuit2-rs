import { scaleLinear, scaleLog } from "d3-scale";
import type { Spec } from "./types.ts";

export function makeScale(log: boolean, domain: number[], range: number[]) {
  const scale = log ? scaleLog() : scaleLinear();
  return scale.domain(domain).range(range);
}

export function paddedDomain(values: number[], log: boolean): [number, number] {
  const finite = values.filter(
    (value) => Number.isFinite(value) && (!log || value > 0),
  );
  if (finite.length === 0) return [0, 1];
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  if (log) return [lo / 1.25, hi * 1.25];
  const span = hi - lo === 0 ? Math.abs(hi) || 1 : hi - lo;
  return [lo - span * 0.06, hi + span * 0.06];
}

export function logTicks(domain: number[]): number[] {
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

export function sliderRange(spec: Spec): [number, number] {
  const width = Math.max(
    10 * spec.step,
    Math.abs(spec.start) * 0.45,
    spec.step,
  );
  let lo = spec.start - width / 2;
  let hi = spec.start + width / 2;
  if (spec.lower !== null) lo = Math.max(lo, spec.lower + 1e-6);
  if (spec.upper !== null) hi = Math.min(hi, spec.upper - 1e-6);
  if (hi <= lo) {
    lo = spec.start - spec.step;
    hi = spec.start + spec.step;
  }
  return [lo, hi];
}

export function formatAxisTick(value: number, domain: number[]): string {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  const span = Math.abs((domain[1] ?? 1) - (domain[0] ?? 0));
  const ref = Math.max(Math.abs(domain[0] ?? 0), Math.abs(domain[1] ?? 0));
  if (span > 0 && ref / span > 200) {
    const extraDigits = Math.min(4, Math.ceil(Math.log10(ref / span)));
    return String(parseFloat(value.toPrecision(3 + extraDigits)));
  }
  const mag = Math.abs(value);
  if (mag < 1e-3 || mag >= 1e5) return value.toExponential(2);
  return String(parseFloat(value.toPrecision(3)));
}
