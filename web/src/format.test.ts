import { expect, test } from "bun:test";
import { formatSci, formatUlp, sig, sigSigned } from "./format.ts";
import {
  compareWithNative,
  isDefaultFit,
  NATIVE_REFS,
  ulpDiff,
} from "./nativeRefs.ts";
import type { FitResult } from "./types.ts";

test("sig formats plain and extreme magnitudes", () => {
  expect(sig(0)).toBe("0");
  expect(sig(212.9692)).toBe("213");
  expect(sig(0.09829295)).toBe("0.09829");
  expect(sig(0.000180568)).toBe("1.806e-4");
  expect(sig(0.000180568, 6)).toBe("1.80568e-4");
  expect(sig(99999.6, 5)).toBe("1.0000e+5");
  expect(sig(null)).toBe("—");
  expect(sig(Number.NaN)).toBe("—");
});

test("sigSigned adds a plus to positive values only", () => {
  expect(sigSigned(0.16717)).toBe("+0.167");
  expect(sigSigned(-0.152178)).toBe("-0.152");
  expect(sigSigned(null)).toBe("—");
});

test("formatSci and formatUlp format edge values", () => {
  expect(formatSci(0)).toBe("0");
  expect(formatSci(7.07e-10)).toBe("7.07e-10");
  expect(formatUlp(0n)).toBe("0 ULP");
  expect(formatUlp(3n)).toBe("3 ULP");
});

test("compareWithNative detects exact bit-identity and drift", () => {
  const ref = NATIVE_REFS.transit;
  expect(ref).toBeDefined();
  if (!ref) return;
  const exact: FitResult = {
    ...ref,
    trace: [],
    wider_limit: false,
    errors: [],
    model: [],
    data: [],
    covariance: null,
    specs: [],
  };
  const exactRes = compareWithNative(exact);
  expect(exactRes).not.toBeNull();
  expect(exactRes?.bitIdentical).toBe(true);
  expect(exactRes?.withinTolerance).toBe(true);
  expect(exactRes?.maxUlp).toBe(0n);

  const perturbed: FitResult = {
    ...exact,
    parameters: exact.parameters.map((p, idx) =>
      idx === 0 ? { ...p, value: p.value * 1.05 } : p,
    ),
  };
  const badRes = compareWithNative(perturbed);
  expect(badRes?.bitIdentical).toBe(false);
  expect(badRes?.withinTolerance).toBe(false);

  const droppedError: FitResult = {
    ...exact,
    parameters: exact.parameters.map((param, index) =>
      index === 0 ? { ...param, hesse_fresh: null } : param,
    ),
  };
  const dropped = compareWithNative(droppedError);
  expect(dropped?.bitIdentical).toBe(false);
  expect(dropped?.withinTolerance).toBe(false);
  const short = compareWithNative({
    ...exact,
    parameters: exact.parameters.slice(1),
  });
  expect(short?.bitIdentical).toBe(false);
  expect(short?.withinTolerance).toBe(false);
  expect(ulpDiff(1.0, 1.0)).toBe(0n);
});

test("isDefaultFit compares against initial defaults", () => {
  const defaults = { starts: [0.3, -1.0, -19.3], fixed: [false, false, false] };
  expect(
    isDefaultFit(
      defaults,
      { starts: [0.3, -1.0, -19.3], fixed: [false, false, false] },
      2,
    ),
  ).toBe(true);
  expect(
    isDefaultFit(
      defaults,
      { starts: [0.3, -1.0, -19.3], fixed: [true, false, false] },
      2,
    ),
  ).toBe(false);
  expect(
    isDefaultFit(
      defaults,
      { starts: [0.35, -1.0, -19.3], fixed: [false, false, false] },
      2,
    ),
  ).toBe(false);
  expect(
    isDefaultFit(
      defaults,
      { starts: [0.3, -1.0, -19.3], fixed: [false, false, false] },
      1,
    ),
  ).toBe(false);
});
