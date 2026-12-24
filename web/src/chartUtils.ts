import { scaleLinear, scaleLog } from "d3-scale";
import { sig } from "./format.ts";
import type { FitResult, Spec } from "./types.ts";

export function makeScale(log: boolean, domain: number[], range: number[]) {
  const scale = log ? scaleLog() : scaleLinear();
  return scale.domain(domain).range(range);
}

/**
 * Width of the HESSE parabola of one parameter, from the same covariance as
 * the ellipse and the correlations. Near a limit it differs from the HESSE
 * error that the fit reports, `errors`. `hesse_fresh` is only for the comparison
 * with iminuit: it starts from the first fit steps, which can be far wider
 * than the errors.
 */
export function hesseSigma(
  result: Pick<FitResult, "covariance">,
  index: number,
): number | null {
  const variance = result.covariance?.[index]?.[index] ?? null;
  return variance !== null && variance > 0 ? Math.sqrt(variance) : null;
}

/**
 * Chi-squared per degree of freedom if it is above 10, else null. Such a fit
 * is far from the data, for example in a wrong local minimum.
 */
export function poorFit(
  result: Pick<FitResult, "chi2" | "data_points" | "specs">,
): number | null {
  const free = result.specs.filter((spec) => !spec.fixed).length;
  const ratio = result.chi2 / Math.max(1, result.data_points - free);
  return ratio > 10 ? ratio : null;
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
  return sig(value, 3);
}
