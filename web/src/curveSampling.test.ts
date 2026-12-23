import { expect, test } from "bun:test";
import { profileRange, radialVelocityTimeXs } from "./curveSampling.ts";
import reference from "../../examples/data/astro/radial_velocity/reference.json";

test("51 Peg time series resolves every 4.23 day orbit across the data span", () => {
  const xs = radialVelocityTimeXs([9004.12, 10827.97], 4.23);
  expect(xs.length).toBeGreaterThan(13000);
  expect(xs[1]! - xs[0]!).toBeLessThanOrEqual(4.23 / 32);
});

test("APF curve at a 51 Peg observation follows the fitted orbit", () => {
  const p = reference.parameters.map((entry) => entry.value);
  const period = p[0]!;
  const xs = radialVelocityTimeXs([9004.12133, 10827.97072], period);
  const at = 10135.99968;
  const model = (x: number) =>
    p[5]! + p[1]! * Math.cos((2 * Math.PI * x) / period + p[4]!);
  const index = Math.floor(
    ((at - xs[0]!) / (xs.at(-1)! - xs[0]!)) * (xs.length - 1),
  );
  const x1 = xs[index]!;
  const x2 = xs[index + 1]!;
  const plotted = model(x1) + ((model(x2) - model(x1)) * (at - x1)) / (x2 - x1);
  expect(model(at)).toBeCloseTo(-48.73, 1);
  expect(Math.abs(plotted - model(at))).toBeLessThan(0.5);
});

test("the 51 Peg period profile spans 2.7 HESSE errors, not the fit step", () => {
  const period = reference.parameters[0]!;
  const sigma = period.hesse_fresh!;
  const [lo, hi] = profileRange(period.value, sigma, null, null);
  expect((hi - period.value) / sigma).toBeCloseTo(2.7, 6);
  expect((period.value - lo) / sigma).toBeCloseTo(2.7, 6);
  // 19 scan points then lie 0.3 errors apart.
  expect((hi - lo) / 18 / sigma).toBeCloseTo(0.3, 6);
});

test("a profile range stays inside the parameter limits", () => {
  expect(profileRange(0.1, 1, 0, 1)).toEqual([1e-7, 1 - 1e-7]);
});
