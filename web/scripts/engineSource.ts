// Ties the built engine to its source. The build gives the hash of the sources
// to the compiler, which puts it into the WebAssembly file. The checks look for
// the hash of the present sources there. An engine from an older or another
// source tree does not pass.

import { join, resolve } from "node:path";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");

/** The files that decide what the engine does. */
const sources = [
  "Cargo.lock",
  "Cargo.toml",
  "rust-toolchain.toml",
  "src/**/*.rs",
  "examples/astro_shared/*.rs",
  "examples/data/astro/*/*.csv",
  "web/engine/Cargo.toml",
  "web/engine/src/**/*.rs",
];

/** SHA-256 of the names and the contents of all engine sources. */
export async function engineSourceHash(root = repoRoot): Promise<string> {
  const hasher = new Bun.CryptoHasher("sha256");
  for (const pattern of sources) {
    const files = [...new Bun.Glob(pattern).scanSync(root)].sort();
    if (files.length === 0) throw new Error(`no engine source: ${pattern}`);
    for (const file of files) {
      const bytes = await Bun.file(join(root, file)).bytes();
      hasher.update(`${file}\0${bytes.length}\0`);
      hasher.update(bytes);
    }
  }
  return hasher.digest("hex");
}

/** Throw if a WebAssembly file is not built from the present sources. */
export async function assertCurrentEngine(
  wasmPath = join(webDir, "dist", "minuit2_astro_engine_bg.wasm"),
  root = repoRoot,
): Promise<void> {
  const hash = await engineSourceHash(root);
  const wasm = Buffer.from(await Bun.file(wasmPath).arrayBuffer());
  if (!wasm.includes(hash)) {
    throw new Error(
      `${wasmPath} is not built from the present sources; run \`bun run build\``,
    );
  }
}
