// Compares every line that the page draws with a much finer sampling of the
// same function. The engine is the WebAssembly module of the last build, so run
// the build first; `bun run check` does.

import { beforeAll, expect, test } from "bun:test";
import { join } from "node:path";
import {
  contour_pair,
  fit_case,
  initSync,
  model_curve,
  profile_param,
} from "../engine/pkg/minuit2_astro_engine.js";
import { CASES } from "../src/cases.ts";
import { hesseSigma } from "../src/chartUtils.ts";
import {
  contourPointCount,
  curveXs,
  profileRange,
} from "../src/curveSampling.ts";
import type { ContourResult, FitResult, ProfileResult } from "../src/types.ts";
import { assertCurrentEngine } from "./engineSource.ts";

/**
 * Largest distance between a drawn line and its function, in units of the
 * chart. One unit is one pixel at the design width; the lines are 1.4 to 2.4 wide.
 */
const LARGEST_GAP = 1;

/** Scan points without a value that a profile may have. Each one is a hole in the line. */
const MISSING_POINTS = 0;

type Point = [number, number];

beforeAll(async () => {
  const wasm = join(
    import.meta.dir,
    "../engine/pkg/minuit2_astro_engine_bg.wasm",
  );
  await assertCurrentEngine(wasm);
  initSync({ module: await Bun.file(wasm).arrayBuffer() });
});

function fit(caseId: string, fixedIndex?: number, value?: number): FitResult {
  const first = JSON.parse(
    fit_case(caseId, undefined, undefined, 2),
  ) as FitResult;
  if (fixedIndex === undefined || value === undefined) return first;
  const starts = first.specs.map((spec) => spec.start);
  const fixed = first.specs.map((spec) => Number(spec.fixed));
  starts[fixedIndex] = value;
  fixed[fixedIndex] = 1;
  return JSON.parse(
    fit_case(caseId, new Float64Array(starts), new Uint8Array(fixed), 2),
  ) as FitResult;
}

function distance([px, py]: Point, [ax, ay]: Point, [bx, by]: Point): number {
  const [dx, dy] = [bx - ax, by - ay];
  const length2 = dx * dx + dy * dy;
  const along = length2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / length2 : 0;
  const t = Math.min(1, Math.max(0, along));
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

/** Largest distance of the `fine` points from the segment of `line` at the same x. */
function largestGap(line: Point[], fine: Point[]): number {
  let worst = 0;
  let index = 1;
  for (const point of fine) {
    while (index < line.length - 1 && line[index]![0] < point[0]) index += 1;
    const gap = distance(point, line[index - 1]!, line[index]!);
    // The page draws no line to a scan point without a value.
    worst = Math.max(worst, Number.isNaN(gap) ? Infinity : gap);
  }
  return fine.length > 0 ? worst : Infinity;
}

/** Repeatable numbers from 0 to 1. */
function randomNumbers(): () => number {
  let state = 7;
  return () => (state = (state * 48271) % 2147483647) / 2147483647;
}

// The limits of a parameter, or a wide range where it has none. A user can move
// a slider step by step to every value in it.
const ranges: Record<string, Point[]> = {
  blazar: [
    [0.1, 12],
    [0.5, 5],
    [-0.5, 0.5],
    [-0.5, 0.5],
  ],
  transit: [
    [0.01, 0.2],
    [0, 1],
    [1, 8],
    [-0.01, 0.01],
  ],
  supernova: [
    [0.05, 0.95],
    [-2, -0.2],
    [-20, -18.5],
  ],
  radial_velocity: [
    [3.5, 5],
    [0.5, 200],
    [0, 0.9],
    [-3.2, 3.2],
    [-3.2, 3.2],
    [-40, 40],
    [-40, 40],
  ],
};

/** Largest gap of the model line in the main chart for one set of values. */
function mainChartGap(
  result: FitResult,
  values: number[],
  phaseFolded: boolean,
  instrument: number,
): number {
  const meta = CASES.find((entry) => entry.id === result.case)!;
  const toX = meta.logX ? Math.log : (x: number) => x;
  const fromX = meta.logX ? Math.exp : (x: number) => x;
  const toY = meta.logY ? Math.log : (y: number) => y;
  const dataXs = result.data.map((row) => row[0]!);
  const xs = curveXs(result.case, dataXs, values, phaseFolded)!.map(toX);
  const parts = 8;
  const fineXs = xs
    .slice(1)
    .flatMap((x, i) =>
      Array.from(
        { length: parts },
        (_, k) => xs[i]! + (k / parts) * (x - xs[i]!),
      ),
    );
  fineXs.push(xs.at(-1)!);
  const ys = Array.from(
    model_curve(
      result.case,
      new Float64Array(values),
      new Float64Array(fineXs.map(fromX)),
      instrument,
    ),
    toY,
  );
  let [low, high] = [Infinity, -Infinity];
  for (const y of [...result.data.map((row) => toY(row[1]!)), ...ys]) {
    low = Math.min(low, y);
    high = Math.max(high, y);
  }
  // The plot area of the main chart is 670 by 304.
  const perX = 670 / (xs.at(-1)! - xs[0]!);
  const perY = 304 / (high - low);
  const fine = fineXs.map((x, i): Point => [x * perX, ys[i]! * perY]);
  const line = fine.filter((_, i) => i % parts === 0);
  // The highest and the lowest point show a peak that the line cuts off.
  let [lineLow, lineHigh] = [Infinity, -Infinity];
  for (const [, y] of line) {
    lineLow = Math.min(lineLow, y);
    lineHigh = Math.max(lineHigh, y);
  }
  let [fineLow, fineHigh] = [Infinity, -Infinity];
  for (const [, y] of fine) {
    fineLow = Math.min(fineLow, y);
    fineHigh = Math.max(fineHigh, y);
  }
  return Math.max(
    largestGap(line, fine),
    fineHigh - lineHigh,
    lineLow - fineLow,
  );
}

for (const [caseId, limits] of Object.entries(ranges)) {
  test(`the model line of ${caseId} follows the model for all parameter values`, () => {
    const result = fit(caseId);
    const random = randomNumbers();
    const pick = (atLimits: boolean) =>
      limits.map(([low, high]) => {
        const share = random();
        if (atLimits && share < 0.4) return low;
        if (atLimits && share > 0.6) return high;
        return low + share * (high - low);
      });
    let worst = 0;
    for (let n = 0; n < 600; n += 1) {
      worst = Math.max(worst, mainChartGap(result, pick(n % 2 === 0), true, 0));
    }
    if (caseId === "radial_velocity") {
      for (let n = 0; n < 20; n += 1) {
        const values = pick(n % 2 === 0);
        worst = Math.max(worst, mainChartGap(result, values, false, n % 2));
      }
    }
    expect(worst).toBeLessThan(LARGEST_GAP);
  }, 60_000);
}

/** Largest gaps of the profile, the slice and the HESSE parabola of all free parameters. */
function profileGap(result: FitResult): number {
  const values = result.parameters.map((param) => param.value);
  const fixed = result.specs.map((spec) => Number(spec.fixed));
  const scan = (
    index: number,
    flags: number[],
    low: number,
    high: number,
    count: number,
  ) =>
    JSON.parse(
      profile_param(
        result.case,
        new Float64Array(values),
        new Uint8Array(flags),
        index,
        low,
        high,
        count,
      ),
    ) as ProfileResult;
  let worst = 0;
  for (const [index, spec] of result.specs.entries()) {
    const sigma = hesseSigma(result, index);
    if (spec.fixed || sigma === null) continue;
    const best = values[index]!;
    const [low, high] = profileRange(best, sigma, spec.lower, spec.upper);
    // A value at its limit has no range to show.
    if (!(high > low)) continue;
    const drawn = scan(index, fixed, low, high, 19);
    const ceiling = Math.min(
      9.5,
      Math.max(5, ...drawn.points.map((point) => point.profile ?? 0)),
    );
    // The plot area of the profile chart is 332 by 214. It clips the lines at the ceiling.
    const place = ([x, y]: Point): Point => [
      ((x - low) / (high - low)) * 332,
      (y / ceiling) * 214,
    ];
    const visible = (points: Point[]) =>
      points.map(place).filter(([, y]) => y <= 214);
    const profile = (points: ProfileResult["points"]) =>
      points.map((point): Point => [point.x, point.profile ?? Number.NaN]);
    const fine = scan(
      index,
      fixed,
      low,
      high,
      result.case === "transit" ? 40 : 150,
    );
    for (const { points } of [drawn, fine]) {
      const missing = points.filter((point) => point.profile === null);
      expect(missing.length).toBeLessThanOrEqual(MISSING_POINTS);
    }
    worst = Math.max(
      worst,
      largestGap(
        profile(drawn.points).map(place),
        visible(profile(fine.points)),
      ),
    );
    // With all others fixed the profile is the slice, and a part of the range has more points.
    const others = fixed.map((_, i) => Number(i !== index));
    const slicePoints = (result: ProfileResult) => {
      const missing = result.slice_points.filter(([, y]) => y === null);
      expect(missing.length).toBeLessThanOrEqual(MISSING_POINTS);
      return result.slice_points.map(([x, y]): Point => [x, y ?? Number.NaN]);
    };
    const slice = [0, 1, 2, 3].flatMap((part) =>
      slicePoints(
        scan(
          index,
          others,
          low + (part / 4) * (high - low),
          low + ((part + 1) / 4) * (high - low),
          5,
        ),
      ),
    );
    const drawnSlice = slicePoints(drawn);
    worst = Math.max(worst, largestGap(drawnSlice.map(place), visible(slice)));
    const parabola = ([x]: Point): Point => [x, ((x - best) / sigma) ** 2];
    worst = Math.max(
      worst,
      largestGap(
        drawnSlice.map(parabola).map(place),
        visible(slice.map(parabola)),
      ),
    );
  }
  return worst;
}

/** Points of the contour of two parameters, as the page gets them. */
function trace(
  result: FitResult,
  x: number,
  y: number,
  count: number,
): Point[] {
  const values = result.parameters.map((param) => param.value);
  const fixed = result.specs.map((spec) => Number(spec.fixed));
  const contour = JSON.parse(
    contour_pair(
      result.case,
      new Float64Array(values),
      new Uint8Array(fixed),
      2,
      x,
      y,
      count,
    ),
  ) as ContourResult;
  return contour.points as Point[];
}

/** All pairs of free parameters. */
function freePairs(result: FitResult): Point[] {
  const free = result.specs.flatMap((spec, index) =>
    spec.fixed ? [] : [index],
  );
  return free.flatMap((x) =>
    free.filter((y) => y > x).map((y): Point => [x, y]),
  );
}

/**
 * How often the closed line goes around the point: 1 or -1 for a contour
 * around it, 0 if the point is on the line or outside, or the line goes back
 * on itself.
 */
function turnsAround([px, py]: Point, line: Point[]): number {
  let turns = 0;
  for (const [i, [ax, ay]] of line.entries()) {
    const [bx, by] = line[(i + 1) % line.length]!;
    const [left, right] = [(bx - ax) * (py - ay), (px - ax) * (by - ay)];
    // Rounding changes the difference by less than this, so a smaller one is 0.
    const rounding = 2 * Number.EPSILON * (Math.abs(left) + Math.abs(right));
    const side = Math.abs(left - right) <= rounding ? 0 : left - right;
    const between = (px - ax) * (px - bx) <= 0 && (py - ay) * (py - by) <= 0;
    if (side === 0 && between) return 0;
    if (ay <= py === by <= py) continue;
    if (by > ay && side > 0) turns += 1;
    if (by < ay && side < 0) turns -= 1;
  }
  return turns;
}

/** Largest gap of the contours of all pairs of free parameters. */
function contourGap(result: FitResult): number {
  let worst = 0;
  for (const [x, y] of freePairs(result)) {
    const count = contourPointCount(result.case);
    const drawn = trace(result, x, y, count);
    expect(drawn.length).toBeGreaterThan(count / 2);
    // 256 points is the most that the engine gives. The slow cases draw 80.
    const fineCount = count < 100 ? 120 : 256;
    const fine = trace(result, x, y, fineCount);
    expect(fine.length).toBeGreaterThan(fineCount / 2);
    const [xs, ys] = [fine.map((p) => p[0]), fine.map((p) => p[1])];
    // The plot area of the contour chart is 324 by 252, with a margin of 6 percent.
    const perX = 324 / 1.12 / (Math.max(...xs) - Math.min(...xs));
    const perY = 252 / 1.12 / (Math.max(...ys) - Math.min(...ys));
    const place = ([px, py]: Point): Point => [px * perX, py * perY];
    const line = drawn.map(place);
    for (const point of fine.map(place)) {
      const gaps = line.map((a, i) =>
        distance(point, a, line[(i + 1) % line.length]!),
      );
      worst = Math.max(worst, Math.min(...gaps));
    }
  }
  return worst;
}

test("the count of turns tells a contour from a line that goes back", () => {
  const square: Point[] = [
    [0, 0],
    [2, 0],
    [2, 2],
    [0, 2],
  ];
  expect(turnsAround([1, 1], square)).toBe(1);
  expect(turnsAround([1, 1], [...square].reverse())).toBe(-1);
  expect(turnsAround([3, 1], square)).toBe(0);
  // On the line is not inside: the four sides and the corners.
  const middles: Point[] = [
    [1, 0],
    [2, 1],
    [1, 2],
    [0, 1],
  ];
  for (const point of [...middles, ...square]) {
    expect(turnsAround(point, square)).toBe(0);
  }
  // Exactly on a sloped line, where the rounded side is not 0.
  const scaled = ([x, y]: Point): Point => [x * 2 ** -53, y * 2 ** -53];
  const triangle: Point[] = [
    [6860789286022727, 8742693911124263],
    [435160947812147, -428450871645676],
    [435160947812147, 8742693911124263],
  ];
  const onTheLine = scaled([4718913173285867, 5685645650200950]);
  expect(turnsAround(onTheLine, triangle.map(scaled))).toBe(0);
  // One side of the square twice, there and back.
  const side = square.slice(0, 3);
  expect(turnsAround([1.9, 0.1], [...side, ...[...side].reverse()])).toBe(0);
});

for (const { id } of CASES) {
  test(`the best fit of ${id} is inside all of its contours`, () => {
    const result = fit(id);
    const pairs = freePairs(result);
    expect(pairs.length).toBeGreaterThan(0);
    for (const [x, y] of pairs) {
      const best: Point = [
        result.parameters[x]!.value,
        result.parameters[y]!.value,
      ];
      const line = trace(result, x, y, contourPointCount(id));
      const name = `${result.specs[x]!.name}, ${result.specs[y]!.name}`;
      expect([name, Math.abs(turnsAround(best, line))]).toEqual([name, 1]);
    }
  }, 120_000);
}

// The default fits, and fits with one parameter held far from its best value.
// Fits of the transit and the supernovae are slow, so they have fewer.
const fits: [string, number?, number?][] = [
  ["blazar"],
  ["blazar", 0, 2],
  ["blazar", 0, 5],
  ["blazar", 1, 1.8],
  ["blazar", 1, 2.6],
  ["blazar", 2, 0.3],
  ["blazar", 3, 0.5],
  ["transit"],
  ["transit", 3, 0.0053],
  ["rotation"],
  ["rotation", 0, 0],
  ["rotation", 0, 2],
  ["rotation", 1, 2],
  ["rotation", 2, 3],
  ["supernova"],
  ["supernova", 1, -1.4],
  ["supernova", 2, -18.947572894835645],
  ["radial_velocity"],
  ["radial_velocity", 1, 100],
  ["radial_velocity", 2, 0.3],
  ["radial_velocity", 2, 0.505],
  ["radial_velocity", 4, 2],
  ["radial_velocity", 6, -30],
];

for (const [caseId, index, value] of fits) {
  const name =
    index === undefined ? "" : ` with parameter ${index} at ${value}`;
  test(`the profile and contour lines of ${caseId}${name} are smooth`, () => {
    const result = fit(caseId, index, value);
    expect(profileGap(result)).toBeLessThan(LARGEST_GAP);
    expect(contourGap(result)).toBeLessThan(LARGEST_GAP);
  }, 120_000);
}
