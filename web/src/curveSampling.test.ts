import { expect, test } from "bun:test";
import { radialVelocityTimeXs } from "./curveSampling.ts";

test("51 Peg time series resolves every 4.23 day orbit across the data span", () => {
  const xs = radialVelocityTimeXs([9004.12, 10827.97], 4.23);
  expect(xs.length).toBeGreaterThan(13000);
  expect(xs[1]! - xs[0]!).toBeLessThanOrEqual(4.23 / 32);
});
