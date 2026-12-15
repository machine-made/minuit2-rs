// Capture desktop (1440 px) and phone (390 px) screenshots of all five
// cases into .scratch/astro-dashboard/ for visual review (never shipped).

import { mkdir, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { openPage } from "./cdp.ts";

const webDir = resolve(import.meta.dir, "..");
const repoRoot = resolve(webDir, "..");
const distDir = join(webDir, "dist");
const outDir = join(repoRoot, ".scratch", "astro-dashboard");
const port = 18766;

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

await mkdir(outDir, { recursive: true });
// Clean up old single-viewport PNGs so only current desktop/phone PNGs remain.
for (const caseId of caseIds) {
  await rm(join(outDir, `${caseId}.png`), { force: true });
}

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
  await Bun.sleep(700);
  const page = await openPage("about:blank", port + 1000);
  try {
    for (const vp of viewports) {
      await page.send("Emulation.setDeviceMetricsOverride", {
        width: vp.width,
        height: vp.height,
        deviceScaleFactor: vp.deviceScaleFactor,
        mobile: vp.mobile,
      });
      for (const caseId of caseIds) {
        const url = `http://127.0.0.1:${port}/?case=${caseId}&anim=0`;
        await page.send("Page.navigate", { url });
        let ready = false;
        const deadline = Date.now() + 120_000;
        while (Date.now() < deadline) {
          const value = await page.evaluate(
            "document.querySelector('main')?.getAttribute('data-fit-ready') === 'true'",
          );
          if (value === true) {
            ready = true;
            break;
          }
          await Bun.sleep(300);
        }
        if (!ready) {
          failures += 1;
          console.error(`page never became ready for ${caseId} (${vp.label})`);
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
            `screenshot returned no data for ${caseId} (${vp.label})`,
          );
          continue;
        }
        const out = join(outDir, `${caseId}-${vp.label}.png`);
        await writeFile(out, Buffer.from(data, "base64"));
        const size = Bun.file(out).size;
        console.log(`${out} (${size} bytes)`);
      }
    }
  } finally {
    await page.close();
  }
} finally {
  server.kill();
}

if (failures > 0) process.exit(1);
console.log(`10 screenshots saved in ${outDir}`);
