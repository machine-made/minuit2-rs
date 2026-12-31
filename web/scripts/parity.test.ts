import { expect, test } from "bun:test";
import {
  PARITY_CASES,
  judgeParity,
  parityVerdict,
  readParityEntries,
  type ParityEntry,
  type ReferenceFit,
} from "./parity.ts";

function reference(
  values: number[],
  errors: Array<number | null>,
): ReferenceFit {
  return {
    chi2: 10,
    nfcn_total: 20,
    parameters: values.map((value, index) => ({
      value,
      hesse_fresh: errors[index] ?? null,
    })),
  };
}

function entry(
  caseId: string,
  values: number[],
  errors: Array<number | null>,
): ParityEntry {
  return {
    case: caseId,
    chi2: 10,
    values,
    hesse_fresh: errors,
    nfcn_total: 20,
  };
}

function five(
  values: number[],
  errors: Array<number | null>,
): { entries: ParityEntry[]; references: Map<string, ReferenceFit> } {
  return {
    entries: PARITY_CASES.map((caseId) => entry(caseId, values, errors)),
    references: new Map(
      PARITY_CASES.map((caseId) => [caseId, reference(values, errors)]),
    ),
  };
}

test("an empty browser result is not a 5/5 pass", () => {
  const judged = judgeParity([], new Map());
  expect(judged.failures).toBeGreaterThan(0);
  expect(parityVerdict(judged.failures, false).line).toBe(
    `parity FAILED (${judged.failures})`,
  );
  expect(parityVerdict(judged.failures, false).exitCode).toBe(1);
});

test("a null HESSE error against a number is a mismatch", () => {
  const { entries, references } = five([1], [null]);
  references.forEach((fit) => {
    fit.parameters[0].hesse_fresh = 0.1;
  });
  const judged = judgeParity(entries, references);
  expect(judged.failures).toBe(PARITY_CASES.length);
  expect(judged.notes.some((note) => note.includes("no HESSE error"))).toBe(
    true,
  );
});

test("a short value list is a mismatch", () => {
  const { entries, references } = five([1], [0.1]);
  references.forEach((fit) => {
    fit.parameters.push({ value: 2, hesse_fresh: 0.2 });
  });
  const judged = judgeParity(entries, references);
  expect(judged.failures).toBe(PARITY_CASES.length);
  expect(judged.notes.some((note) => note.includes("values"))).toBe(true);
});

test("five matching cases pass", () => {
  const { entries, references } = five([1, 2], [0.1, null]);
  const judged = judgeParity(entries, references);
  expect(judged.failures).toBe(0);
  expect(parityVerdict(0, false)).toEqual({
    exitCode: 0,
    line: "parity passed 5/5",
  });
});

test("readParityEntries rejects a non-list", () => {
  expect(readParityEntries({ case: "transit" })).toBeNull();
});

test("a 0.1% HESSE error change fails parity", () => {
  const { entries, references } = five([1], [0.1]);
  entries[0].hesse_fresh = [0.1001];
  expect(judgeParity(entries, references).failures).toBe(1);
});
