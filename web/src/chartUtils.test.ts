import { expect, test } from "bun:test";
import { hesseSigma, poorFit } from "./chartUtils.ts";
import { NATIVE_REFS } from "./nativeRefs.ts";
import type { Spec } from "./types.ts";

test("the HESSE parabola width comes from the covariance diagonal", () => {
  const covariance = [
    [4, 1, null],
    [1, 9, null],
    [null, null, null],
  ];
  // Square roots of exact squares are exact, so no tolerance.
  expect(hesseSigma({ covariance }, 0)).toBe(2);
  expect(hesseSigma({ covariance }, 1)).toBe(3);
  expect(hesseSigma({ covariance }, 2)).toBeNull();
  expect(hesseSigma({ covariance: null }, 0)).toBeNull();
});

test("only a fit far from the data is called poor", () => {
  const specs = (free: number, fixed: number): Spec[] =>
    Array.from({ length: free + fixed }, (_, index) => ({
      name: `p${index}`,
      start: 0,
      step: 1,
      lower: null,
      upper: null,
      fixed: index >= free,
    }));
  for (const reference of Object.values(NATIVE_REFS)) {
    const free = reference.parameters.filter(
      (param) => param.hesse_fresh !== null,
    ).length;
    const fit = {
      chi2: reference.chi2,
      data_points: reference.data_points,
      specs: specs(free, reference.parameters.length - free),
    };
    expect(poorFit(fit)).toBeNull();
  }
  // 27 points and 5 free parameters give 22 degrees of freedom.
  const poor = { chi2: 2200, data_points: 27, specs: specs(5, 2) };
  expect(poorFit(poor)).toBe(100);
  expect(poorFit({ ...poor, chi2: 220 })).toBeNull();
});
