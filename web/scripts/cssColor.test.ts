import { expect, test } from "bun:test";
import { parseCssColor } from "./cssColor.ts";

function near(actual: ReturnType<typeof parseCssColor>, expected: number[]) {
  expect(actual).not.toBeNull();
  if (!actual) return;
  for (let i = 0; i < 3; i += 1) {
    // Chromium may round a channel to the other byte.
    expect(Math.abs(actual[i] - expected[i])).toBeLessThanOrEqual(1);
  }
  // Alpha is copied from the text, so only its decimal form can differ.
  expect(actual[3]).toBeCloseTo(expected[3], 5);
}

test("parseCssColor converts Chromium oklch samples to sRGB", () => {
  expect(parseCssColor("oklch(0.62796 0.25768 29.234)")).toEqual([
    255, 0, 0, 1,
  ]);
  expect(parseCssColor("oklch(62.796% 0.257683 29.234deg)")).toEqual([
    255, 0, 0, 1,
  ]);
  near(parseCssColor("oklch(0.984 0.003 247.858)"), [248, 250, 252, 1]);
  near(parseCssColor("oklch(0.704 0.04 256.788)"), [144, 161, 185, 1]);
  near(parseCssColor("oklch(0.208 0.042 265.755 / 0.7)"), [15, 23, 43, 0.7]);
});

test("parseCssColor converts Chromium oklab samples to sRGB", () => {
  near(parseCssColor("oklab(0.293 -0.0298021 -0.0588883)"), [5, 47, 74, 1]);
  near(
    parseCssColor("oklab(0.208 -0.00310889 -0.0418848 / 0.7)"),
    [15, 23, 43, 0.7],
  );
});

test("parseCssColor keeps rgb and color(srgb) channels", () => {
  expect(parseCssColor("rgb(8, 13, 23)")).toEqual([8, 13, 23, 1]);
  expect(parseCssColor("rgba(200, 210, 220, 0.4)")).toEqual([
    200, 210, 220, 0.4,
  ]);
  expect(parseCssColor("rgb(200 210 220 / 0.4)")).toEqual([200, 210, 220, 0.4]);
  expect(parseCssColor("color(srgb 0.8 0.2 0.1 / 0.5)")).toEqual([
    204, 51, 26, 0.5,
  ]);
  expect(parseCssColor("#080d17")).toEqual([8, 13, 23, 1]);
});

test("parseCssColor rejects a color the audit cannot convert", () => {
  expect(parseCssColor("lab(50 20 10)")).toBeNull();
  expect(parseCssColor("")).toBeNull();
});
