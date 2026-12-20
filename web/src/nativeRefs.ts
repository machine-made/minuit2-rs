import blazarRef from "../../examples/data/astro/blazar/reference.json";
import radialVelocityRef from "../../examples/data/astro/radial_velocity/reference.json";
import rotationRef from "../../examples/data/astro/rotation/reference.json";
import supernovaRef from "../../examples/data/astro/supernova/reference.json";
import transitRef from "../../examples/data/astro/transit/reference.json";
import type { FitResult, NativeReference, ParityComparison } from "./types.ts";

export const NATIVE_REFS: Record<string, NativeReference> = {
  blazar: blazarRef as NativeReference,
  transit: transitRef as NativeReference,
  rotation: rotationRef as NativeReference,
  supernova: supernovaRef as NativeReference,
  radial_velocity: radialVelocityRef as NativeReference,
};

function floatBits(value: number): bigint {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const raw = view.getBigUint64(0);
  return raw > 9223372036854775807n
    ? 18446744073709551615n - raw
    : raw | 9223372036854775808n;
}

export function ulpDiff(a: number, b: number): bigint {
  const x = floatBits(a);
  const y = floatBits(b);
  return x > y ? x - y : y - x;
}

export interface FitControlsState {
  starts: number[];
  fixed: boolean[];
}

export function isDefaultFit(
  defaultControls: FitControlsState | undefined,
  currentControls: FitControlsState | undefined,
  strategy: number,
): boolean {
  if (strategy !== 2) return false;
  if (!defaultControls || !currentControls) return true;
  if (
    defaultControls.starts.length !== currentControls.starts.length ||
    defaultControls.fixed.length !== currentControls.fixed.length
  ) {
    return false;
  }
  for (let i = 0; i < defaultControls.starts.length; i += 1) {
    const defStart = defaultControls.starts[i];
    const curStart = currentControls.starts[i];
    if (
      defStart === undefined ||
      curStart === undefined ||
      Math.abs(curStart - defStart) > 1e-12
    ) {
      return false;
    }
    if (currentControls.fixed[i] !== defaultControls.fixed[i]) {
      return false;
    }
  }
  return true;
}

export function compareWithNative(result: FitResult): ParityComparison | null {
  const reference = NATIVE_REFS[result.case];
  if (!reference) return null;

  let maxValueRel = 0;
  let maxSigmaDiff = 0;
  let maxErrRel = 0;
  let maxUlp = 0n;
  let withinTolerance = true;
  let missingError = result.parameters.length !== reference.parameters.length;
  if (missingError) withinTolerance = false;

  const chi2Diff = Math.abs(result.chi2 - reference.chi2);
  const chi2Rel = chi2Diff / Math.max(Math.abs(reference.chi2), 1e-300);
  if (!(chi2Rel <= 1e-6 || chi2Diff <= 0.01)) {
    withinTolerance = false;
  }

  for (let i = 0; i < result.parameters.length; i += 1) {
    const actual = result.parameters[i];
    const expected = reference.parameters[i];
    if (!actual || !expected) {
      withinTolerance = false;
      continue;
    }
    const absDiff = Math.abs(actual.value - expected.value);
    const rel =
      expected.value === 0 ? absDiff : absDiff / Math.abs(expected.value);
    if (rel > maxValueRel) maxValueRel = rel;

    const sigmaDiff =
      expected.hesse_fresh !== null && expected.hesse_fresh > 0
        ? absDiff / expected.hesse_fresh
        : 0;
    if (sigmaDiff > maxSigmaDiff) maxSigmaDiff = sigmaDiff;

    const ulp = ulpDiff(actual.value, expected.value);
    if (ulp > maxUlp) maxUlp = ulp;

    if (!(
      rel <= 1e-6 ||
      (expected.hesse_fresh !== null &&
        expected.hesse_fresh > 0 &&
        sigmaDiff <= 0.01)
    )) {
      withinTolerance = false;
    }

    if (expected.hesse_fresh !== null) {
      if (actual.hesse_fresh === null) {
        withinTolerance = false;
        missingError = true;
      } else {
        const errRel =
          Math.abs(actual.hesse_fresh - expected.hesse_fresh) /
          Math.abs(expected.hesse_fresh);
        if (errRel > maxErrRel) maxErrRel = errRel;
        if (!(errRel <= 5e-3)) withinTolerance = false;
      }
    }
  }

  const bitIdentical =
    !missingError &&
    maxUlp === 0n &&
    chi2Diff === 0 &&
    maxErrRel === 0 &&
    result.nfcn_total === reference.nfcn_total;

  return {
    caseId: result.case,
    chi2Rel,
    chi2Diff,
    maxValueRel,
    maxSigmaDiff,
    maxErrRel,
    maxUlp,
    nfcnWasm: result.nfcn_total,
    nfcnNative: reference.nfcn_total,
    bitIdentical,
    withinTolerance,
  };
}
