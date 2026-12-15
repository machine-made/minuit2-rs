import { expect, test } from "bun:test";
import { sig, sigSigned } from "./format.ts";

test("sig formats plain and extreme magnitudes", () => {
  expect(sig(0)).toBe("0");
  expect(sig(212.9692)).toBe("213");
  expect(sig(0.09829295)).toBe("0.09829");
  expect(sig(0.000180568)).toBe("1.81e-4");
  expect(sig(null)).toBe("—");
  expect(sig(Number.NaN)).toBe("—");
});

test("sigSigned adds a plus to positive values only", () => {
  expect(sigSigned(0.16717)).toBe("+0.167");
  expect(sigSigned(-0.152178)).toBe("-0.152");
  expect(sigSigned(null)).toBe("—");
});
