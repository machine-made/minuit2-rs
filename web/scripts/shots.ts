// Capture desktop (1440 px) and phone (390 px) screenshots of all five
// cases into .scratch/astro-dashboard/ for visual review (never shipped).

import { mkdir, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { openPage } from "./cdp.ts";
import { assertCurrentEngine } from "./engineSource.ts";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");
const distDir = join(webDir, "dist");
const outDir = join(repoRoot, ".scratch", "astro-dashboard");
const port = 18766;
const serverStopGraceMs = 2_000;

const caseIds = [
  "blazar",
  "transit",
  "rotation",
  "supernova",
  "radial_velocity",
];

const viewports: Array<{
  label: string;
  width: number;
  height: number;
  deviceScaleFactor: number;
  mobile: boolean;
}> = [
  {
    label: "desktop",
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  },
  {
    label: "phone",
    width: 390,
    height: 844,
    deviceScaleFactor: 2,
    mobile: true,
  },
];

const knownCases = new Set<string>(caseIds);

export function caseReadySource(caseId: string): string {
  if (!knownCases.has(caseId)) {
    throw new Error(`unknown case ${caseId}`);
  }
  const literal = JSON.stringify(caseId);
  return `(() => {
    const params = new URLSearchParams(location.search);
    const fitReady = document.querySelector("main")?.getAttribute("data-fit-ready") === "true";
    return params.get("case") === ${literal} && fitReady;
  })()`;
}

export function reviewPng(
  outDirPath: string,
  caseId: string,
  label: string,
): string {
  return join(outDirPath, `${caseId}-${label}.png`);
}

export function stalePngs(
  outDirPath: string,
  caseId: string,
  labels: readonly string[],
): string[] {
  return [
    join(outDirPath, `${caseId}.png`),
    ...labels.map((label) => reviewPng(outDirPath, caseId, label)),
  ];
}

function errorCode(error: unknown): string | null {
  if (typeof error !== "object" || error === null || !("code" in error)) {
    return null;
  }
  return typeof error.code === "string" ? error.code : null;
}

function isNotListeningYet(error: unknown): boolean {
  if (error instanceof DOMException) {
    return error.name === "TimeoutError" || error.name === "AbortError";
  }
  return error instanceof TypeError && errorCode(error) === "ECONNREFUSED";
}

export async function waitUntilListening(
  listenPort: number,
  server: Bun.Subprocess,
  timeoutMs = 10_000,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  const url = `http://127.0.0.1:${listenPort}/`;
  while (Date.now() < deadline) {
    if (server.exitCode !== null) {
      throw new Error(`static server exited with code ${server.exitCode}`);
    }
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(500) });
      if (response.status < 500) return;
    } catch (error) {
      if (!isNotListeningYet(error)) throw error;
    }
    await Bun.sleep(50);
  }
  if (server.exitCode !== null) {
    throw new Error(`static server exited with code ${server.exitCode}`);
  }
  throw new Error(`static server did not listen on port ${listenPort}`);
}

// Send SIGKILL when the process ignores the first signal for 2 s.
export async function stopServer(server: Bun.Subprocess): Promise<void> {
  if (server.exitCode === null) server.kill();
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      if (server.exitCode === null) server.kill("SIGKILL");
    }, serverStopGraceMs);
    server.exited.then(
      () => {
        clearTimeout(timer);
        resolve();
      },
      (error: unknown) => {
        clearTimeout(timer);
        reject(
          error instanceof Error
            ? error
            : new Error("static server did not exit"),
        );
      },
    );
  });
}

async function capture(): Promise<void> {
  await mkdir(outDir, { recursive: true });
  const labels = viewports.map((viewport) => viewport.label);
  for (const caseId of caseIds) {
    for (const path of stalePngs(outDir, caseId, labels)) {
      await rm(path, { force: true });
    }
  }

  await assertCurrentEngine();
  const server = Bun.spawn(
    ["python3", "-m", "http.server", String(port), "--bind", "127.0.0.1"],
    {
      cwd: distDir,
      stdout: "ignore",
      stderr: "ignore",
    },
  );

  let failures = 0;
  try {
    await waitUntilListening(port, server);
    const page = await openPage("about:blank", port + 1000);
    try {
      for (const viewport of viewports) {
        await page.send("Emulation.setDeviceMetricsOverride", {
          width: viewport.width,
          height: viewport.height,
          deviceScaleFactor: viewport.deviceScaleFactor,
          mobile: viewport.mobile,
        });
        for (const caseId of caseIds) {
          const url = `http://127.0.0.1:${port}/?case=${caseId}&anim=0`;
          await page.send("Page.navigate", { url });
          let ready = false;
          const deadline = Date.now() + 120_000;
          while (Date.now() < deadline) {
            const value = await page
              .evaluate(caseReadySource(caseId))
              // The old document may go away during the call. Ask again.
              .catch(() => false);
            if (value === true) {
              ready = true;
              break;
            }
            await Bun.sleep(300);
          }
          if (!ready) {
            failures += 1;
            console.error(
              `page never became ready for ${caseId} (${viewport.label})`,
            );
            continue;
          }
          await Bun.sleep(350);
          const shot = await page.send("Page.captureScreenshot", {
            format: "png",
            captureBeyondViewport: true,
          });
          const data = shot.data;
          if (typeof data !== "string") {
            failures += 1;
            console.error(
              `screenshot returned no data for ${caseId} (${viewport.label})`,
            );
            continue;
          }
          const out = reviewPng(outDir, caseId, viewport.label);
          await writeFile(out, Buffer.from(data, "base64"));
          const size = Bun.file(out).size;
          console.log(`${out} (${size} bytes)`);
        }
      }
    } finally {
      await page.close();
    }
  } finally {
    await stopServer(server);
  }

  if (failures > 0) process.exit(1);
  console.log(`10 screenshots saved in ${outDir}`);
}

if (import.meta.main) {
  await capture();
}
