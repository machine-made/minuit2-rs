import { afterAll, beforeAll, expect, test } from "bun:test";
import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";
import { toolPath } from "./toolPath.ts";

let dir = "";
let tool = "";

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), "tool-path-"));
  tool = join(dir, "some-tool");
  await writeFile(tool, "#!/bin/sh\n");
  await chmod(tool, 0o755);
});

afterAll(async () => {
  await rm(dir, { recursive: true, force: true });
});

test("a bare name is looked up on the PATH", () => {
  expect(toolPath("TOOL", "other", { PATH: dir, TOOL: "some-tool" })).toBe(
    tool,
  );
  expect(() => toolPath("TOOL", "other", { PATH: dir, TOOL: "none" })).toThrow(
    "TOOL: none is not on the PATH",
  );
});

test("a relative path starts at the current directory", () => {
  const setting = relative(process.cwd(), tool);
  expect(toolPath("TOOL", "other", { PATH: "", TOOL: setting })).toBe(tool);
});

test("a path that does not exist fails", () => {
  const setting = join(dir, "none");
  expect(() => toolPath("TOOL", "other", { PATH: dir, TOOL: setting })).toThrow(
    `TOOL does not exist: ${setting}`,
  );
});

test("a folder and a file without execute permission fail", async () => {
  const plain = join(dir, "plain-file");
  await writeFile(plain, "");
  await chmod(plain, 0o644);
  for (const setting of [dir, plain]) {
    expect(() =>
      toolPath("TOOL", "other", { PATH: dir, TOOL: setting }),
    ).toThrow(`TOOL is not a program: ${setting}`);
  }
});

test("without a setting the default tool comes from the PATH", () => {
  expect(toolPath("TOOL", "some-tool", { PATH: dir })).toBe(tool);
  expect(toolPath("TOOL", "none", { PATH: dir })).toBeNull();
});
