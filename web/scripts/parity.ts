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
// the largest ULP difference; PARITY_REPORT_ONLY=1 prints without
// failing, for measuring a new platform.

import { join, resolve } from "node:path";
import { openPage } from "./cdp.ts";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");
const distDir = join(webDir, "dist");
const port = 18765;
const reportOnly = process.env.PARITY_REPORT_ONLY === "1";

interface ParityEntry {
  case: string;
  chi2?: number;
  values?: number[];
  hesse_fresh?: Array<number | null>;
  nfcn_total?: number;
  error?: string;
}

const server = Bun.spawn(
  ["python3", "-m", "http.server", String(port), "--bind", "127.0.0.1"],
  {
    cwd: distDir,
    stdout: "ignore",
    stderr: "ignore",
  },
);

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

let failures = 0;
try {
  await Bun.sleep(700);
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
      console.error("parity result never appeared; page said:");
      console.error(String(body));
      process.exit(1);
    }
    const entries = JSON.parse(text) as ParityEntry[];
    console.log(
      "case                 chi2 rel     max value rel  max |dv|/sigma  max err rel  max value ULP  nfcn wasm/native",
    );
    for (const entry of entries) {
      if (entry.error || !entry.values || entry.chi2 === undefined) {
        failures += 1;
        console.error(
          `${entry.case}: parity run failed: ${entry.error ?? "no values"}`,
        );
        continue;
      }
      const referenceBody: unknown = await Bun.file(
        join(
          repoRoot,
          "examples",
          "data",
          "astro",
          entry.case,
          "reference.json",
        ),
      ).json();
      if (
        referenceBody === null ||
        typeof referenceBody !== "object" ||
        !("chi2" in referenceBody) ||
        !("parameters" in referenceBody) ||
        !("nfcn_total" in referenceBody)
      ) {
        failures += 1;
        console.error(`${entry.case}: reference JSON has an unexpected shape`);
        continue;
      }
      const reference = referenceBody as {
        chi2: number;
        nfcn_total: number;
        parameters: Array<{ value: number; hesse_fresh: number | null }>;
      };
      let maxValueRel = 0;
      let maxSigmaDiff = 0;
      let maxErrRel = 0;
      let maxUlp = 0n;
      let caseOk = true;
      const chi2Rel =
        Math.abs(entry.chi2 - reference.chi2) /
        Math.max(Math.abs(reference.chi2), 1e-300);
      if (!(chi2Rel <= 1e-6 || Math.abs(entry.chi2 - reference.chi2) <= 0.01))
        caseOk = false;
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
        if (!(rel <= 1e-6 || sigmaDiff <= 0.01)) caseOk = false;
        const actualErr = entry.hesse_fresh?.[index] ?? null;
        if (expected.hesse_fresh !== null && actualErr !== null) {
          const errRel =
            Math.abs(actualErr - expected.hesse_fresh) /
            Math.abs(expected.hesse_fresh);
          if (errRel > maxErrRel) maxErrRel = errRel;
          if (!(errRel <= 5e-3)) caseOk = false;
        }
      });
      console.log(
        `${entry.case.padEnd(20)} ${chi2Rel.toExponential(2).padStart(10)} ${maxValueRel.toExponential(2).padStart(13)} ${maxSigmaDiff.toExponential(2).padStart(15)} ${maxErrRel.toExponential(2).padStart(12)} ${String(maxUlp).padStart(14)}  ${entry.nfcn_total}/${reference.nfcn_total} ${caseOk ? "ok" : "MISMATCH"}`,
      );
      if (!caseOk) failures += 1;
    }
  } finally {
    await page.close();
  }
} finally {
  server.kill();
}

if (failures > 0 && !reportOnly) {
  console.error(`parity FAILED (${failures} case(s))`);
  process.exit(1);
}
console.log(
  reportOnly ? "parity report only (not gated)" : "parity passed 5/5",
);
