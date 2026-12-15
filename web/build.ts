// Build the static dashboard into web/dist/:
//   1. the Rust engine to wasm32-unknown-unknown,
//   2. its wasm-bindgen JavaScript package (web/engine/pkg/),
//   3. the React app and the worker as separate Bun browser bundles,
//   4. index.html and the wasm file beside the worker bundle.
//
// Environment: WASM_BINDGEN and WASM_OPT point at the tools (see the
// minuit2-wasm README for how to install them); without WASM_OPT the
// wasm is bundled unoptimized. CARGO_TARGET_DIR is honoured.

import { existsSync } from "node:fs";
import { copyFile, mkdir, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import tailwind from "bun-plugin-tailwind";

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

function run(command: string[]): void {
  console.log(`+ ${command.join(" ")}`);
  const proc = Bun.spawnSync(command, {
    cwd: repoRoot,
    env: {
      ...process.env,
      CARGO_BUILD_JOBS: process.env.CARGO_BUILD_JOBS ?? "2",
      RAYON_NUM_THREADS: process.env.RAYON_NUM_THREADS ?? "2",
    },
    stdout: "inherit",
    stderr: "inherit",
  });
  if (!proc.success) {
    process.exit(proc.exitCode ?? 1);
  }
}

run([
  "cargo",
  "build",
  "-p",
  "minuit2-astro-engine",
  "--target",
  "wasm32-unknown-unknown",
  "--release",
]);

await mkdir(pkgDir, { recursive: true });
run([
  process.env.WASM_BINDGEN ?? "wasm-bindgen",
  "--target",
  "web",
  "--out-dir",
  pkgDir,
  "--out-name",
  "minuit2_astro_engine",
  wasmPath,
]);

const wasmOptCandidates = [
  process.env.WASM_OPT,
  join(
    targetDir,
    "tools",
    "npm",
    "node_modules",
    "binaryen",
    "bin",
    "wasm-opt",
  ),
  Bun.which("wasm-opt") ?? undefined,
].filter(
  (candidate): candidate is string =>
    candidate !== undefined && candidate.length > 0,
);
const wasmOpt = wasmOptCandidates.find((candidate) => existsSync(candidate));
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
await copyFile(join(webDir, "index.html"), join(distDir, "index.html"));
console.log(`built ${distDir}`);
