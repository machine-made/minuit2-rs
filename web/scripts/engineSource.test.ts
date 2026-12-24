import { expect, test } from "bun:test";
import { cpSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { assertCurrentEngine, engineSourceHash } from "./engineSource.ts";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");

test("the built engine comes from the present sources", async () => {
  await assertCurrentEngine();
  await assertCurrentEngine(
    join(webDir, "engine", "pkg", "minuit2_astro_engine_bg.wasm"),
  );
});

test("an engine from other sources is refused", async () => {
  const other = mkdtempSync(join(tmpdir(), "engine-source-"));
  try {
    for (const path of [
      "Cargo.lock",
      "Cargo.toml",
      "rust-toolchain.toml",
      "src",
      "examples/astro_shared",
      "examples/data/astro",
      "web/engine/Cargo.toml",
      "web/engine/src",
    ]) {
      cpSync(join(repoRoot, path), join(other, path), { recursive: true });
    }
    expect(await engineSourceHash(other)).toBe(await engineSourceHash());
    const file = join(other, "examples", "astro_shared", "fit.rs");
    await Bun.write(file, `${await Bun.file(file).text()}\n`);
    await expect(assertCurrentEngine(undefined, other)).rejects.toThrow(
      "not built from the present sources",
    );
  } finally {
    rmSync(other, { recursive: true });
  }
});
