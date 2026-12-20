// Browser==native parity gate.
//
// Serves web/dist/, loads the page in headless Chromium with ?parity=1
// (the page runs all five default fits through the worker and writes the
// results into a hidden element), then compares every parameter value
// and fresh-seed HESSE error against the native reference JSON in
// examples/data/astro/<case>/reference.json.
//
// A parameter agrees when its value matches to 1e-6 relative, or to
// within 1% of its HESSE error (bounded-parameter transforms use the
// platform sin/cos/asin, which may differ in the last bit between native
// and wasm). HESSE errors must match to 5e-3 relative, chi2 to 1e-6
// relative or 0.01 absolute. The table prints the measured maxima and
// the largest ULP difference. The run fails when a case, a value, or a
// numeric HESSE error is missing. PARITY_REPORT_ONLY=1 prints without
// failing, for measuring a new platform.

import { join, resolve } from "node:path";
import { openPage } from "./cdp.ts";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");
const distDir = join(webDir, "dist");
const port = 18765;

export const PARITY_CASES = [
  "blazar",
  "transit",
  "rotation",
  "supernova",
  "radial_velocity",
] as const;

const requiredCases = new Set<string>(PARITY_CASES);

export interface ParityEntry {
  case: string;
  chi2?: number;
  values?: number[];
  hesse_fresh?: Array<number | null>;
  nfcn_total?: number;
  error?: string;
}

export interface ReferenceFit {
  chi2: number;
  nfcn_total: number;
  parameters: Array<{ value: number; hesse_fresh: number | null }>;
}

export interface ParityJudgement {
  failures: number;
  notes: string[];
  lines: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function readNumberList(value: unknown): number[] | null {
  if (!Array.isArray(value)) return null;
  const numbers: number[] = [];
  for (const item of value) {
    if (typeof item !== "number") return null;
    numbers.push(item);
  }
  return numbers;
}

function readErrorList(value: unknown): Array<number | null> | null {
  if (!Array.isArray(value)) return null;
  const errors: Array<number | null> = [];
  for (const item of value) {
    if (item !== null && typeof item !== "number") return null;
    errors.push(item);
  }
  return errors;
}

export function readParityEntries(value: unknown): ParityEntry[] | null {
  if (!Array.isArray(value)) return null;
  const entries: ParityEntry[] = [];
  for (const item of value) {
    if (!isRecord(item) || typeof item.case !== "string") return null;
    const entry: ParityEntry = { case: item.case };
    if (typeof item.chi2 === "number") entry.chi2 = item.chi2;
    if (typeof item.nfcn_total === "number") entry.nfcn_total = item.nfcn_total;
    if (typeof item.error === "string") entry.error = item.error;
    if ("values" in item) {
      const values = readNumberList(item.values);
      if (!values) return null;
      entry.values = values;
    }
    if ("hesse_fresh" in item) {
      const errors = readErrorList(item.hesse_fresh);
      if (!errors) return null;
      entry.hesse_fresh = errors;
    }
    entries.push(entry);
  }
  return entries;
}

export function readReference(value: unknown): ReferenceFit | null {
  if (!isRecord(value)) return null;
  if (typeof value.chi2 !== "number" || typeof value.nfcn_total !== "number") {
    return null;
  }
  if (!Array.isArray(value.parameters)) return null;
  const parameters: ReferenceFit["parameters"] = [];
  for (const item of value.parameters) {
    if (!isRecord(item) || typeof item.value !== "number") return null;
    if (item.hesse_fresh !== null && typeof item.hesse_fresh !== "number") {
      return null;
    }
    parameters.push({ value: item.value, hesse_fresh: item.hesse_fresh });
  }
  return {
    chi2: value.chi2,
    nfcn_total: value.nfcn_total,
    parameters,
  };
}

function bits(value: number): bigint {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const raw = view.getBigUint64(0);
  return raw > 9223372036854775807n
    ? 18446744073709551615n - raw
    : raw | 9223372036854775808n;
}

function ulpDiff(a: number, b: number): bigint {
  const x = bits(a);
  const y = bits(b);
  return x > y ? x - y : y - x;
}

function judgeCase(
  entry: ParityEntry,
  reference: ReferenceFit | undefined,
): { ok: boolean; line: string; notes: string[] } {
  if (entry.error || !entry.values || entry.chi2 === undefined) {
    const reason = entry.error ?? "no values";
    return {
      ok: false,
      line: `${entry.case.padEnd(20)} FAILED ${reason}`,
      notes: [`${entry.case}: parity run failed: ${reason}`],
    };
  }
  if (!reference) {
    return {
      ok: false,
      line: `${entry.case.padEnd(20)} FAILED reference missing`,
      notes: [`${entry.case}: reference JSON has an unexpected shape`],
    };
  }
  const notes: string[] = [];
  let caseOk = true;
  if (entry.values.length !== reference.parameters.length) {
    caseOk = false;
    notes.push(
      `${entry.case}: ${entry.values.length} values, reference has ${reference.parameters.length}`,
    );
  }
  if (
    !entry.hesse_fresh ||
    entry.hesse_fresh.length !== reference.parameters.length
  ) {
    caseOk = false;
    notes.push(`${entry.case}: HESSE error count does not match the reference`);
  }
  let maxValueRel = 0;
  let maxSigmaDiff = 0;
  let maxErrRel = 0;
  let maxUlp = 0n;
  const chi2Rel =
    Math.abs(entry.chi2 - reference.chi2) /
    Math.max(Math.abs(reference.chi2), 1e-300);
  if (!(chi2Rel <= 1e-6 || Math.abs(entry.chi2 - reference.chi2) <= 0.01)) {
    caseOk = false;
  }
  entry.values.forEach((value, index) => {
    const expected = reference.parameters[index];
    if (!expected) {
      caseOk = false;
      return;
    }
    const absDiff = Math.abs(value - expected.value);
    const rel =
      expected.value === 0 ? absDiff : absDiff / Math.abs(expected.value);
    if (rel > maxValueRel) maxValueRel = rel;
    const sigmaDiff =
      expected.hesse_fresh !== null && expected.hesse_fresh > 0
        ? absDiff / expected.hesse_fresh
        : 0;
    if (sigmaDiff > maxSigmaDiff) maxSigmaDiff = sigmaDiff;
    const ulp = ulpDiff(value, expected.value);
    if (ulp > maxUlp) maxUlp = ulp;
    if (!(
      rel <= 1e-6 ||
      (expected.hesse_fresh !== null &&
        expected.hesse_fresh > 0 &&
        sigmaDiff <= 0.01)
    ))
      caseOk = false;
    if (expected.hesse_fresh === null) return;
    const actualErr = entry.hesse_fresh?.[index] ?? null;
    if (actualErr === null) {
      caseOk = false;
      notes.push(`${entry.case}: parameter ${index} has no HESSE error`);
      return;
    }
    const errRel =
      Math.abs(actualErr - expected.hesse_fresh) /
      Math.abs(expected.hesse_fresh);
    if (errRel > maxErrRel) maxErrRel = errRel;
    if (!(errRel <= 5e-3)) caseOk = false;
  });
  const nfcn = entry.nfcn_total === undefined ? "?" : String(entry.nfcn_total);
  return {
    ok: caseOk,
    line: `${entry.case.padEnd(20)} ${chi2Rel.toExponential(2).padStart(10)} ${maxValueRel.toExponential(2).padStart(13)} ${maxSigmaDiff.toExponential(2).padStart(15)} ${maxErrRel.toExponential(2).padStart(12)} ${String(maxUlp).padStart(14)}  ${nfcn}/${reference.nfcn_total} ${caseOk ? "ok" : "MISMATCH"}`,
    notes,
  };
}

export function judgeParity(
  entries: ParityEntry[],
  references: ReadonlyMap<string, ReferenceFit>,
): ParityJudgement {
  const notes: string[] = [];
  const lines = [
    "case                 chi2 rel     max value rel  max |dv|/sigma  max err rel  max value ULP  nfcn wasm/native",
  ];
  let failures = 0;
  const counts = new Map<string, number>();
  for (const entry of entries) {
    counts.set(entry.case, (counts.get(entry.case) ?? 0) + 1);
  }
  if (entries.length !== PARITY_CASES.length) {
    failures += 1;
    notes.push(`expected 5 parity cases, got ${entries.length}`);
  }
  for (const caseId of PARITY_CASES) {
    const count = counts.get(caseId) ?? 0;
    if (count !== 1) {
      failures += 1;
      notes.push(`${caseId}: expected 1 result, got ${count}`);
    }
  }
  for (const caseId of counts.keys()) {
    if (!requiredCases.has(caseId)) {
      failures += 1;
      notes.push(`${caseId}: not one of the five reference cases`);
    }
  }
  for (const entry of entries) {
    if (!requiredCases.has(entry.case) || counts.get(entry.case) !== 1) {
      continue;
    }
    const judged = judgeCase(entry, references.get(entry.case));
    lines.push(judged.line);
    notes.push(...judged.notes);
    if (!judged.ok) failures += 1;
  }
  return { failures, notes, lines };
}

export function parityVerdict(
  failures: number,
  reportOnly: boolean,
): { exitCode: number; line: string } {
  if (failures > 0 && !reportOnly) {
    return { exitCode: 1, line: `parity FAILED (${failures})` };
  }
  if (reportOnly) {
    return { exitCode: 0, line: "parity report only (not gated)" };
  }
  return { exitCode: 0, line: "parity passed 5/5" };
}

async function main(): Promise<number> {
  const reportOnly = process.env.PARITY_REPORT_ONLY === "1";
  const server = Bun.spawn(
    ["python3", "-m", "http.server", String(port), "--bind", "127.0.0.1"],
    {
      cwd: distDir,
      stdout: "ignore",
      stderr: "pipe",
    },
  );
  let failures = 0;
  try {
    await Bun.sleep(700);
    if (server.exitCode !== null) {
      const errText = await new Response(server.stderr).text();
      throw new Error(
        `static server exited ${server.exitCode}: ${errText.trim()}`,
      );
    }
    const url = `http://127.0.0.1:${port}/?parity=1&anim=0`;
    const page = await openPage(url, port + 1000);
    try {
      let text = "";
      const deadline = Date.now() + 180_000;
      while (Date.now() < deadline) {
        const value = await page.evaluate(
          "document.getElementById('parity-result')?.textContent ?? ''",
        );
        if (typeof value === "string" && value.length > 0) {
          text = value;
          break;
        }
        await Bun.sleep(500);
      }
      if (text.length === 0) {
        const body = await page.evaluate(
          "document.body?.innerText?.slice(0, 1000) ?? ''",
        );
        throw new Error(
          `parity result never appeared; page said:\n${String(body)}`,
        );
      }
      const parsed: unknown = JSON.parse(text);
      const entries = readParityEntries(parsed);
      if (!entries) throw new Error("parity result is not a case list");
      const references = new Map<string, ReferenceFit>();
      for (const caseId of PARITY_CASES) {
        const referenceFile = Bun.file(
          join(repoRoot, "examples", "data", "astro", caseId, "reference.json"),
        );
        if (!(await referenceFile.exists())) continue;
        const reference = readReference(await referenceFile.json());
        if (reference) references.set(caseId, reference);
      }
      const judged = judgeParity(entries, references);
      for (const line of judged.lines) console.log(line);
      for (const note of judged.notes) console.error(note);
      failures += judged.failures;
    } finally {
      await page.close();
    }
  } catch (error) {
    failures += 1;
    console.error(error instanceof Error ? error.message : String(error));
  } finally {
    server.kill();
  }
  const verdict = parityVerdict(failures, reportOnly);
  if (verdict.exitCode === 0) console.log(verdict.line);
  else console.error(verdict.line);
  return verdict.exitCode;
}

if (import.meta.main) {
  process.exit(await main());
}
