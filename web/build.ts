// Build the static dashboard into web/dist/:
//   1. the Rust engine to wasm32-unknown-unknown,
//   2. its wasm-bindgen JavaScript package (web/engine/pkg/),
//   3. the React app and the worker as separate Bun browser bundles,
//   4. index.html and the wasm file beside the worker bundle.
//
// The build takes wasm-bindgen and wasm-opt from the PATH. WASM_BINDGEN and
// WASM_OPT name other tools (see toolPath.ts, and the minuit2-wasm README for
// how to install them). Without wasm-opt the wasm is bundled unoptimized.
// CARGO_TARGET_DIR is honoured.
// Cargo uses 2 jobs unless CARGO_BUILD_JOBS says otherwise.

import { copyFile, mkdir, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import tailwind from "bun-plugin-tailwind";
import {
  assertCurrentEngine,
  engineSourceHash,
} from "./scripts/engineSource.ts";
import { toolPath } from "./scripts/toolPath.ts";

const webDir = import.meta.dir;
const repoRoot = resolve(webDir, "..");
const targetDir = process.env.CARGO_TARGET_DIR
  ? resolve(repoRoot, process.env.CARGO_TARGET_DIR)
  : resolve(repoRoot, "target");
const wasmPath = join(
  targetDir,
  "wasm32-unknown-unknown",
  "release",
  "minuit2_astro_engine.wasm",
);
const pkgDir = join(webDir, "engine", "pkg");
const distDir = join(webDir, "dist");

function run(command: string[], env: Record<string, string> = {}): void {
  console.log(`+ ${command.join(" ")}`);
  const proc = Bun.spawnSync(command, {
    cwd: repoRoot,
    env: {
      ...process.env,
      CARGO_BUILD_JOBS: process.env.CARGO_BUILD_JOBS ?? "2",
      ...env,
    },
    stdout: "inherit",
    stderr: "inherit",
  });
  if (!proc.success) {
    process.exit(proc.exitCode ?? 1);
  }
}

// Look for the tools first, so a wrong setting fails before the long build.
const wasmBindgen = toolPath("WASM_BINDGEN", "wasm-bindgen");
if (!wasmBindgen) {
  throw new Error(
    "wasm-bindgen is not on the PATH; install it as in minuit2-wasm/README.md, or set WASM_BINDGEN",
  );
}
const wasmOpt = toolPath("WASM_OPT", "wasm-opt");

// A new hash also makes cargo compile the engine again.
run(
  [
    "cargo",
    "build",
    "-p",
    "minuit2-astro-engine",
    "--target",
    "wasm32-unknown-unknown",
    "--release",
  ],
  { MINUIT2_ENGINE_SOURCE: await engineSourceHash() },
);

await mkdir(pkgDir, { recursive: true });
run([
  wasmBindgen,
  "--target",
  "web",
  "--out-dir",
  pkgDir,
  "--out-name",
  "minuit2_astro_engine",
  wasmPath,
]);

const boundWasm = join(pkgDir, "minuit2_astro_engine_bg.wasm");
if (wasmOpt) {
  const optimized = `${boundWasm}.opt`;
  run([wasmOpt, "-Oz", boundWasm, "-o", optimized]);
  await copyFile(optimized, boundWasm);
} else {
  console.log("wasm-opt not found; bundling the unoptimized wasm");
}

await rm(distDir, { recursive: true, force: true });
await mkdir(distDir, { recursive: true });

const app = await Bun.build({
  entrypoints: [join(webDir, "src", "main.tsx")],
  outdir: distDir,
  target: "browser",
  minify: true,
  plugins: [tailwind],
  define: { "process.env.NODE_ENV": '"production"' },
});
if (!app.success) {
  for (const log of app.logs) console.error(log);
  process.exit(1);
}

const worker = await Bun.build({
  entrypoints: [join(webDir, "src", "worker.ts")],
  outdir: distDir,
  target: "browser",
  minify: true,
  define: { "process.env.NODE_ENV": '"production"' },
  naming: "worker.[ext]",
});
if (!worker.success) {
  for (const log of worker.logs) console.error(log);
  process.exit(1);
}

await copyFile(boundWasm, join(distDir, "minuit2_astro_engine_bg.wasm"));
await assertCurrentEngine();
await copyFile(join(webDir, "index.html"), join(distDir, "index.html"));
console.log(`built ${distDir}`);
