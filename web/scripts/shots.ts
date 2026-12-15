// Capture one screenshot per case into .scratch/astro-dashboard/ for
// visual review (the review artifacts; nothing here ships).

import { mkdir, writeFile } from "node:fs/promises";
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

await mkdir(outDir, { recursive: true });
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
    await page.send("Emulation.setDeviceMetricsOverride", {
      width: 1280,
      height: 1100,
      deviceScaleFactor: 1,
      mobile: false,
    });
    for (const caseId of caseIds) {
      const url = `http://127.0.0.1:${port}/?case=${caseId}&anim=0`;
      await page.send("Page.navigate", { url });
      let ready = false;
      const deadline = Date.now() + 120_000;
      while (Date.now() < deadline) {
        const value = await page.evaluate(
          "document.querySelector('.fit-meta') !== null",
        );
        if (value === true) {
          ready = true;
          break;
        }
        await Bun.sleep(400);
      }
      if (!ready) {
        failures += 1;
        console.error(`page never became ready for ${caseId}`);
        continue;
      }
      await Bun.sleep(300);
      const shot = await page.send("Page.captureScreenshot", {
        format: "png",
        captureBeyondViewport: true,
      });
      const data = shot.data;
      if (typeof data !== "string") {
        failures += 1;
        console.error(`screenshot returned no data for ${caseId}`);
        continue;
      }
      const out = join(outDir, `${caseId}.png`);
      await writeFile(out, Buffer.from(data, "base64"));
      const size = Bun.file(out).size;
      console.log(`${out} (${size} bytes)`);
    }
  } finally {
    await page.close();
  }
} finally {
  server.kill();
}

if (failures > 0) process.exit(1);
console.log(`screenshots in ${outDir}`);
