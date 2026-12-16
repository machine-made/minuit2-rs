import { expect, test } from "bun:test";
import { join, resolve } from "node:path";
import {
  accountFirstLoad,
  allowlistProblems,
  caseIds,
  datasetProblem,
  fileSha256,
  parseSha256Sums,
} from "./check.ts";

const repoRoot = resolve(import.meta.dir, "../..");

test("allowlist rejects an extra runtime dependency", () => {
  const problems = allowlistProblems({ react: "1", leftPad: "1" }, {});
  expect(problems).toEqual([
    "runtime dependency not on the allowlist: leftPad",
  ]);
});

test("allowlist accepts the dashboard manifest", async () => {
  const raw: unknown = await Bun.file(
    join(import.meta.dir, "..", "package.json"),
  ).json();
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("package.json is not an object");
  }
  const dependencies =
    "dependencies" in raw &&
    raw.dependencies !== null &&
    typeof raw.dependencies === "object" &&
    !Array.isArray(raw.dependencies)
      ? Object.fromEntries(
          Object.entries(raw.dependencies).filter(
            (entry): entry is [string, string] => typeof entry[1] === "string",
          ),
        )
      : undefined;
  const devDependencies =
    "devDependencies" in raw &&
    raw.devDependencies !== null &&
    typeof raw.devDependencies === "object" &&
    !Array.isArray(raw.devDependencies)
      ? Object.fromEntries(
          Object.entries(raw.devDependencies).filter(
            (entry): entry is [string, string] => typeof entry[1] === "string",
          ),
        )
      : undefined;
  expect(allowlistProblems(dependencies, devDependencies)).toEqual([]);
});

test("first load counts worker.js and rejects a missing index", () => {
  const missing = accountFirstLoad({
    wasm: 1,
    js: 1,
    css: 1,
    html: -1,
    worker: 10,
  });
  expect(missing.missing).toEqual(["index.html"]);
  expect(missing.firstLoad).toBe(13);
  const present = accountFirstLoad({
    wasm: 1,
    js: 2,
    css: 3,
    html: 4,
    worker: 5,
  });
  expect(present.missing).toEqual([]);
  expect(present.firstLoad).toBe(15);
  expect(present.jsCss).toBe(10);
});

test("a changed or unpinned table fails the dataset gate", () => {
  expect(datasetProblem("transit", 100, "abc", "def")).toBe(
    "dataset transit SHA-256 does not match SHA256SUMS",
  );
  expect(datasetProblem("transit", 100, "abc", undefined)).toBe(
    "dataset transit SHA-256 does not match SHA256SUMS",
  );
  expect(datasetProblem("transit", -1, null, "abc")).toBe(
    "dataset transit missing or over budget",
  );
});

test("vendored astro tables match SHA256SUMS", async () => {
  const text = await Bun.file(
    join(repoRoot, "examples", "data", "SHA256SUMS"),
  ).text();
  const pins = parseSha256Sums(text);
  for (const caseId of caseIds) {
    const rel = `astro/${caseId}/data.csv`;
    const digest = await fileSha256(join(repoRoot, "examples", "data", rel));
    expect(datasetProblem(caseId, 100, digest, pins.get(rel))).toBeNull();
  }
});
