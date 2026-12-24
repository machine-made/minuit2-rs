import { expect, test } from "bun:test";
import { profileRange, radialVelocityTimeXs } from "./curveSampling.ts";
import reference from "../../examples/data/astro/radial_velocity/reference.json";

test("51 Peg time series resolves every 4.23 day orbit across the data span", () => {
  const xs = radialVelocityTimeXs([9004.12, 10827.97], 4.23);
  expect(xs.length).toBeGreaterThan(13000);
  expect(xs[1]! - xs[0]!).toBeLessThanOrEqual(4.23 / 32);
  expect(xs[101]! - xs[100]!).toBeCloseTo(4.23 / 32, 9); // Rounding of a day number near 1e4.
});

test("an eccentric orbit gets fine steps where it moves fast", () => {
  const xs = radialVelocityTimeXs([9004, 9040], 4.23, 0.9, 1);
  const steps = xs.slice(1, -1).map((x, i) => x - xs[i]!);
  expect(Math.min(...steps)).toBeGreaterThan(0);
  // At periastron the step is (1 - e) of the even one.
  expect(Math.min(...steps.slice(1))).toBeLessThan((4.23 / 32) * 0.15);
  expect(Math.max(...steps)).toBeLessThan((4.23 / 32) * 1.9);
});

test("the phase curve follows an orbit near the eccentricity limit", () => {
  const period = 4.23;
  const e = 0.9;
  // Radial velocity for an amplitude of 1, from Kepler's equation.
  const velocity = (x: number, start: number, omega: number) => {
    const M = (2 * Math.PI * x) / period + start;
    let lo = M - 1;
    let hi = M + 1;
    for (let i = 0; i < 60; i += 1) {
      const mid = (lo + hi) / 2;
      if (mid - e * Math.sin(mid) < M) lo = mid;
      else hi = mid;
    }
    const d = 1 - e * Math.cos(lo);
    const cos = (Math.cos(lo) - e) / d;
    const sin = (Math.sqrt(1 - e * e) * Math.sin(lo)) / d;
    return (cos + e) * Math.cos(omega) - sin * Math.sin(omega);
  };
  let worst = 0;
  for (const start of [0, 2, 4.93]) {
    const xs = radialVelocityTimeXs([0, period], period, e, start, 180);
    expect(xs[0]).toBe(0);
    expect(xs.at(-1)).toBe(period);
    for (const omega of [0, 1.5]) {
      for (let i = 1; i < xs.length; i += 1) {
        const [a, b] = [xs[i - 1]!, xs[i]!];
        const line =
          (velocity(a, start, omega) + velocity(b, start, omega)) / 2;
        const middle = velocity((a + b) / 2, start, omega);
        worst = Math.max(worst, Math.abs(line - middle));
      }
    }
  }
  // The peak spans almost 2, so the line is within one percent of it.
  expect(worst).toBeLessThan(0.01);
});

test("APF curve at a 51 Peg observation follows the fitted orbit", () => {
  const p = reference.parameters.map((entry) => entry.value);
  const period = p[0]!;
  const xs = radialVelocityTimeXs([9004.12133, 10827.97072], period);
  const at = 10135.99968;
  const model = (x: number) =>
    p[5]! + p[1]! * Math.cos((2 * Math.PI * x) / period + p[4]!);
  const index = xs.findIndex((x) => x > at) - 1;
  const x1 = xs[index]!;
  const x2 = xs[index + 1]!;
  const plotted = model(x1) + ((model(x2) - model(x1)) * (at - x1)) / (x2 - x1);
  // The expected velocity has two decimals.
  expect(model(at)).toBeCloseTo(-48.73, 1);
  // Half a metre per second is below 1 percent of the 55 m/s amplitude.
  expect(Math.abs(plotted - model(at))).toBeLessThan(0.5);
});

test("the 51 Peg period profile spans 2.7 HESSE errors, not the fit step", () => {
  const period = reference.parameters[0]!;
  const sigma = period.hesse_fresh!;
  const [lo, hi] = profileRange(period.value, sigma, null, null);
  // The period is 1e5 times its error, so rounding leaves about 1e-11.
  expect((hi - period.value) / sigma).toBeCloseTo(2.7, 6);
  expect((period.value - lo) / sigma).toBeCloseTo(2.7, 6);
  // 19 scan points then lie 0.3 errors apart.
  expect((hi - lo) / 18 / sigma).toBeCloseTo(0.3, 6);
});

test("a profile range stays inside the parameter limits", () => {
  const [low, high] = profileRange(0.1, 1, 0, 1);
  // One rounding of a number up to 1.
  expect(low).toBeCloseTo(1e-7, 14);
  expect(high).toBeCloseTo(1 - 1e-7, 14);
});
