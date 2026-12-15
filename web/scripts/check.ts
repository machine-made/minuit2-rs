// bun run check — the Phase 2 gate.
//
// Stages: runtime dependency allowlist, Bun format check, production
// build, bun check (types), gzip size budgets from the built files, and
// bun test. The browser==native parity gate is scripts/parity.ts.

import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");

let failures = 0;

function run(label: string, command: string[]): void {
  console.log(`\n== ${label}: ${command.join(" ")}`);
  const proc = Bun.spawnSync(command, {
    cwd: webDir,
    stdout: "inherit",
    stderr: "inherit",
  });
  if (!proc.success) {
    failures += 1;
    console.error(`FAILED (${label}) exit ${proc.exitCode ?? 1}`);
  }
}

const manifest = (await Bun.file(join(webDir, "package.json")).json()) as {
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
};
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
for (const name of Object.keys(manifest.dependencies ?? {})) {
  if (allowedRuntime[name] !== true) {
    failures += 1;
    console.error(`runtime dependency not on the allowlist: ${name}`);
  }
}
for (const name of Object.keys(manifest.devDependencies ?? {})) {
  if (allowedDev[name] !== true) {
    failures += 1;
    console.error(`dev dependency not on the allowlist: ${name}`);
  }
}
console.log(
  "dependency allowlist ok (runtime: react, react-dom, d3-scale, motion, Radix tabs/dialog/slider/switch)",
);

run("format", [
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
]);
run("build", ["bun", "run", "build.ts"]);
run("types", ["bun", "check", "--no-script"]);

async function gzBytes(path: string): Promise<number> {
  if (!existsSync(path)) return -1;
  const raw = await Bun.file(path).arrayBuffer();
  return Bun.gzipSync(new Uint8Array(raw)).byteLength;
}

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
let jsCss = 0;
let firstLoad = 0;
for (const budget of budgets) {
  const size = await gzBytes(budget.path);
  if (size < 0) {
    failures += 1;
    console.error(`missing built file: ${budget.path}`);
    continue;
  }
  console.log(`${budget.label}: ${size} bytes gz (budget ${budget.limit})`);
  firstLoad += size;
  if (budget.label === "js" || budget.label === "css") jsCss += size;
}
const htmlSize = await gzBytes(join(webDir, "dist", "index.html"));
if (htmlSize >= 0) firstLoad += htmlSize;
console.log(`js+css: ${jsCss} bytes gz (budget 150000)`);
console.log(
  `first load (html+js+css+wasm): ${firstLoad} bytes gz (budget 600000)`,
);
if (jsCss > 150_000) {
  failures += 1;
  console.error("js+css over budget");
}
if (firstLoad > 600_000) {
  failures += 1;
  console.error("first load over budget");
}
for (const budget of budgets) {
  const size = await gzBytes(budget.path);
  if (size > budget.limit) {
    failures += 1;
    console.error(`${budget.label} over budget: ${size} > ${budget.limit}`);
  }
}

const caseIds = [
  "blazar",
  "transit",
  "rotation",
  "supernova",
  "radial_velocity",
];
for (const caseId of caseIds) {
  const path = join(repoRoot, "examples", "data", "astro", caseId, "data.csv");
  const size = await gzBytes(path);
  console.log(`dataset ${caseId}: ${size} bytes gz (budget 200000)`);
  if (size < 0 || size > 200_000) {
    failures += 1;
    console.error(`dataset ${caseId} missing or over budget`);
  }
}

run("unit tests", ["bun", "test"]);

if (failures > 0) {
  console.error(`\ncheck FAILED with ${failures} failure(s)`);
  process.exit(1);
}
console.log("\ncheck passed");
