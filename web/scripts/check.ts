// bun run check — the Phase 2 gate.
//
// Stages: runtime dependency allowlist, Bun format check, production
// build, bun check (types), gzip size budgets from the built files, and
// bun test. A missing index or worker fails the run. Each astro table
// must match examples/data/SHA256SUMS. The browser==native parity gate
// is scripts/parity.ts.

import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");

const allowedRuntime: Record<string, true> = {
  "@radix-ui/react-dialog": true,
  "@radix-ui/react-slider": true,
  "@radix-ui/react-switch": true,
  "@radix-ui/react-tabs": true,
  "d3-scale": true,
  motion: true,
  react: true,
  "react-dom": true,
};
const allowedDev: Record<string, true> = {
  "@types/bun": true,
  "@types/d3-scale": true,
  "@types/react": true,
  "@types/react-dom": true,
  "bun-plugin-tailwind": true,
  tailwindcss: true,
};

export const caseIds = [
  "blazar",
  "transit",
  "rotation",
  "supernova",
  "radial_velocity",
];

export function allowlistProblems(
  dependencies: Record<string, string> | undefined,
  devDependencies: Record<string, string> | undefined,
): string[] {
  const problems: string[] = [];
  for (const name of Object.keys(dependencies ?? {})) {
    if (allowedRuntime[name] !== true) {
      problems.push(`runtime dependency not on the allowlist: ${name}`);
    }
  }
  for (const name of Object.keys(devDependencies ?? {})) {
    if (allowedDev[name] !== true) {
      problems.push(`dev dependency not on the allowlist: ${name}`);
    }
  }
  return problems;
}

/** The tables that the engine holds. The transit model has a second one. */
export const datasetFiles = [
  ...caseIds.map((caseId) => `astro/${caseId}/data.csv`),
  "astro/transit/samples.csv",
];

export function parseSha256Sums(text: string): Map<string, string> {
  const pins = new Map<string, string>();
  for (const line of text.split("\n")) {
    const match = /^([0-9a-f]{64})\s+\*?(\S+)\s*$/.exec(line);
    if (match) pins.set(match[2], match[1]);
  }
  return pins;
}

export async function fileSha256(path: string): Promise<string> {
  const hasher = new Bun.CryptoHasher("sha256");
  hasher.update(new Uint8Array(await Bun.file(path).arrayBuffer()));
  return hasher.digest("hex");
}

export function datasetProblem(
  caseId: string,
  gzipBytes: number,
  digest: string | null,
  pin: string | undefined,
): string | null {
  if (gzipBytes < 0 || gzipBytes > 200_000) {
    return `dataset ${caseId} missing or over budget`;
  }
  if (pin === undefined || digest === null || digest !== pin) {
    return `dataset ${caseId} SHA-256 does not match SHA256SUMS`;
  }
  return null;
}

export function accountFirstLoad(parts: {
  wasm: number;
  js: number;
  css: number;
  html: number;
  worker: number;
}): { firstLoad: number; jsCss: number; missing: string[] } {
  const missing: string[] = [];
  let firstLoad = 0;
  const named = [
    ["wasm", parts.wasm],
    ["js", parts.js],
    ["css", parts.css],
    ["index.html", parts.html],
    ["worker.js", parts.worker],
  ] as const;
  for (const [name, size] of named) {
    if (size < 0) missing.push(name);
    else firstLoad += size;
  }
  let jsCss = 0;
  if (parts.js >= 0) jsCss += parts.js;
  if (parts.css >= 0) jsCss += parts.css;
  if (parts.worker >= 0) jsCss += parts.worker;
  return { firstLoad, jsCss, missing };
}

function run(
  label: string,
  command: string[],
  failures: { count: number },
): void {
  console.log(`\n== ${label}: ${command.join(" ")}`);
  const proc = Bun.spawnSync(command, {
    cwd: webDir,
    stdout: "inherit",
    stderr: "inherit",
  });
  if (!proc.success) {
    failures.count += 1;
    console.error(`FAILED (${label}) exit ${proc.exitCode ?? 1}`);
  }
}

async function gzBytes(path: string): Promise<number> {
  if (!existsSync(path)) return -1;
  const raw = await Bun.file(path).arrayBuffer();
  return Bun.gzipSync(new Uint8Array(raw)).byteLength;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function depMap(value: unknown): Record<string, string> | undefined {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  const deps: Record<string, string> = {};
  for (const [key, item] of Object.entries(value)) {
    if (typeof item !== "string") {
      throw new Error(`package.json: the version of ${key} is not a string`);
    }
    deps[key] = item;
  }
  return deps;
}

async function main(): Promise<number> {
  const failures = { count: 0 };
  const raw: unknown = await Bun.file(join(webDir, "package.json")).json();
  const manifest = isRecord(raw) ? raw : {};
  const problems = allowlistProblems(
    depMap(manifest.dependencies),
    depMap(manifest.devDependencies),
  );
  for (const problem of problems) {
    failures.count += 1;
    console.error(problem);
  }
  if (problems.length === 0) {
    console.log(
      "dependency allowlist ok (runtime: react, react-dom, d3-scale, motion, Radix tabs/dialog/slider/switch)",
    );
  }

  run(
    "format",
    [
      "bun",
      "fmt",
      "--check",
      "src",
      "scripts",
      "build.ts",
      "serve.ts",
      "index.html",
      "package.json",
      "tsconfig.json",
    ],
    failures,
  );
  run("build", ["bun", "run", "build.ts"], failures);
  run("types", ["bun", "check", "--no-script"], failures);

  const budgets: Array<{ label: string; path: string; limit: number }> = [
    {
      label: "wasm",
      path: join(webDir, "dist", "minuit2_astro_engine_bg.wasm"),
      limit: 250_000,
    },
    { label: "js", path: join(webDir, "dist", "main.js"), limit: 150_000 },
    { label: "css", path: join(webDir, "dist", "main.css"), limit: 150_000 },
  ];
  console.log("\n== size budgets (gzip -9 equivalent via Bun.gzipSync)");
  const sizes = {
    wasm: await gzBytes(budgets[0].path),
    js: await gzBytes(budgets[1].path),
    css: await gzBytes(budgets[2].path),
    html: await gzBytes(join(webDir, "dist", "index.html")),
    worker: await gzBytes(join(webDir, "dist", "worker.js")),
  };
  for (const budget of budgets) {
    const size =
      budget.label === "wasm"
        ? sizes.wasm
        : budget.label === "js"
          ? sizes.js
          : sizes.css;
    if (size < 0) {
      failures.count += 1;
      console.error(`missing built file: ${budget.path}`);
      continue;
    }
    console.log(`${budget.label}: ${size} bytes gz (budget ${budget.limit})`);
    if (size > budget.limit) {
      failures.count += 1;
      console.error(`${budget.label} over budget: ${size} > ${budget.limit}`);
    }
  }
  const accounted = accountFirstLoad(sizes);
  for (const name of accounted.missing) {
    if (name === "wasm" || name === "js" || name === "css") continue;
    failures.count += 1;
    console.error(`missing built file: ${name}`);
  }
  console.log(`js+css+worker: ${accounted.jsCss} bytes gz (budget 150000)`);
  console.log(
    `first load (html+js+css+wasm+worker): ${accounted.firstLoad} bytes gz (budget 600000)`,
  );
  if (accounted.jsCss > 150_000) {
    failures.count += 1;
    console.error("js+css+worker over budget");
  }
  if (accounted.firstLoad > 600_000) {
    failures.count += 1;
    console.error("first load over budget");
  }

  const sumsText = await Bun.file(
    join(repoRoot, "examples", "data", "SHA256SUMS"),
  ).text();
  const pins = parseSha256Sums(sumsText);
  for (const rel of datasetFiles) {
    const caseId = rel.slice("astro/".length);
    const path = join(repoRoot, "examples", "data", rel);
    const size = await gzBytes(path);
    const digest = size < 0 ? null : await fileSha256(path);
    console.log(`dataset ${caseId}: ${size} bytes gz (budget 200000)`);
    const problem = datasetProblem(caseId, size, digest, pins.get(rel));
    if (problem) {
      failures.count += 1;
      console.error(problem);
    }
  }

  run("unit tests", ["bun", "test"], failures);

  if (failures.count > 0) {
    console.error(`\ncheck FAILED with ${failures.count} failure(s)`);
    return 1;
  }
  console.log("\ncheck passed");
  return 0;
}

if (import.meta.main) {
  process.exit(await main());
}
