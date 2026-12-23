import { expect, test } from "bun:test";
import { hesseSigma } from "./chartUtils.ts";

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
