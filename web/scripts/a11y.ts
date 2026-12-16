// Automated keyboard, WCAG AA contrast, responsive overflow, CSP/network,
// and interactive refit verification in headless Chromium via CDP.

import { join, resolve } from "node:path";
import { openPage } from "./cdp.ts";
import { cssColorFns } from "./cssColor.ts";

const webDir = resolve(import.meta.dir, "..");
const distDir = join(webDir, "dist");
const port = 18767;

const caseIds = [
  "blazar",
  "transit",
  "rotation",
  "supernova",
  "radial_velocity",
];

const server = Bun.spawn(
  ["python3", "-m", "http.server", String(port), "--bind", "127.0.0.1"],
  {
    cwd: distDir,
    stdout: "ignore",
    stderr: "ignore",
  },
);

const contrastAuditScript = `(() => {
  ${cssColorFns}
  function blend(fg, bg) {
    const a = fg[3];
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  }
  function relLum(rgb) {
    const lin = [rgb[0], rgb[1], rgb[2]].map((c) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
  }
  function effectiveBg(el) {
    const chain = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const raw = getComputedStyle(cur).backgroundColor;
      const c = parseCssColor(raw);
      if (!c) return null;
      if (c[3] > 0) chain.push(c);
      cur = cur.parentElement;
    }
    let acc = [8, 13, 23, 1];
    for (let i = chain.length - 1; i >= 0; i--) {
      acc = blend(chain[i], acc);
    }
    return acc;
  }
  const issues = [];
  const all = Array.from(document.querySelectorAll("body *"));
  for (const el of all) {
    if (el.closest("[hidden]") || el.offsetParent === null) continue;
    const hasDirectText = Array.from(el.childNodes).some(
      (n) => n.nodeType === 3 && n.textContent && n.textContent.trim().length > 0,
    );
    if (!hasDirectText) continue;
    const style = getComputedStyle(el);
    if (style.visibility === "hidden" || Number(style.opacity) === 0) continue;
    const fg = parseCssColor(style.color);
    if (!fg) {
      issues.push({
        tag: el.tagName,
        text: el.textContent.trim().slice(0, 40),
        ratio: null,
        minRatio: null,
        fg: style.color,
        bg: null,
        reason: "unparsed-color",
      });
      continue;
    }
    let opacity = 1;
    let node = el;
    while (node && node.nodeType === 1) {
      const painted = Number(getComputedStyle(node).opacity);
      if (Number.isFinite(painted)) opacity *= painted;
      node = node.parentElement;
    }
    if (opacity === 0) continue;
    fg[3] *= opacity;
    const bg = effectiveBg(el);
    if (!bg) {
      issues.push({
        tag: el.tagName,
        text: el.textContent.trim().slice(0, 40),
        ratio: null,
        minRatio: null,
        fg: style.color,
        bg: null,
        reason: "unparsed-background",
      });
      continue;
    }
    const fgOpaque = blend(fg, bg);
    const l1 = relLum(fgOpaque);
    const l2 = relLum(bg);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    const fontSize = parseFloat(style.fontSize);
    const bold = Number(style.fontWeight) >= 700;
    const isLarge = fontSize >= 24 || (fontSize >= 18.66 && bold);
    const minRatio = isLarge ? 3.0 : 4.5;
    if (ratio < minRatio) {
      issues.push({
        tag: el.tagName,
        text: el.textContent.trim().slice(0, 40),
        ratio: Number(ratio.toFixed(2)),
        minRatio,
        fg: style.color,
        bg: bg.slice(0, 3).map((x) => Math.round(x)),
      });
    }
  }
  return {
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    issues,
  };
})()`;

let failures = 0;

const fitReadyExpr =
  "document.querySelector('main')?.getAttribute('data-fit-ready') === 'true'";

async function waitFitReady(
  page: { evaluate(expression: string): Promise<unknown> },
  label: string,
): Promise<boolean> {
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    if ((await page.evaluate(fitReadyExpr)) === true) return true;
    await Bun.sleep(200);
  }
  failures += 1;
  console.error(`FAIL ${label}: did not become ready`);
  return false;
}

try {
  await Bun.sleep(700);
  const page = await openPage("about:blank", port + 1000);
  try {
    // Monitor same-origin / console / runtime errors via injected script per navigation
    for (const vp of [
      { label: "desktop", width: 1440, height: 900, mobile: false },
      { label: "phone", width: 390, height: 844, mobile: true },
    ]) {
      await page.send("Emulation.setDeviceMetricsOverride", {
        width: vp.width,
        height: vp.height,
        deviceScaleFactor: 1,
        mobile: vp.mobile,
      });

      for (const caseId of caseIds) {
        const url = `http://127.0.0.1:${port}/?case=${caseId}&anim=0`;
        await page.send("Page.navigate", { url });
        await page.evaluate(`(() => {
          window.__a11yErrors = [];
          window.__cspViolations = 0;
          window.__longTasks = [];
          window.addEventListener('error', (e) => window.__a11yErrors.push(e.message || 'error'));
          window.addEventListener('unhandledrejection', (e) => window.__a11yErrors.push(String(e.reason)));
          document.addEventListener('securitypolicyviolation', () => { window.__cspViolations += 1; });
          if (typeof PerformanceObserver !== 'undefined') {
            try {
              const obs = new PerformanceObserver((list) => {
                for (const entry of list.getEntries()) {
                  if (entry.duration > 50) window.__longTasks.push(Math.round(entry.duration));
                }
              });
              obs.observe({ type: 'longtask', buffered: true });
            } catch {}
          }
        })()`);

        const ready = await waitFitReady(page, `${caseId} (${vp.label})`);
        if (!ready) continue;

        const audit = (await page.evaluate(contrastAuditScript)) as {
          scrollWidth: number;
          innerWidth: number;
          issues: Array<{
            tag: string;
            text: string;
            ratio: number;
            minRatio: number;
          }>;
        };
        const errInfo = (await page.evaluate(
          "({ errors: window.__a11yErrors ?? [], csp: window.__cspViolations ?? 0, originOnly: performance.getEntriesByType('resource').every(e => e.name.startsWith(location.origin)), longTasks: window.__longTasks ?? [], workerMs: (document.querySelector('.fit-meta')?.textContent?.match(/([\\d.]+)\\s*ms/) ?? [])[1] ?? '?' })",
        )) as {
          errors: string[];
          csp: number;
          originOnly: boolean;
          longTasks: number[];
          workerMs: string;
        };

        const overflow = audit.scrollWidth > audit.innerWidth;
        if (overflow) {
          failures += 1;
          console.error(
            `FAIL ${caseId} (${vp.label}): horizontal overflow ${audit.scrollWidth} > ${audit.innerWidth}`,
          );
        }
        if (audit.issues.length > 0) {
          failures += 1;
          console.error(
            `FAIL ${caseId} (${vp.label}): contrast issues:`,
            audit.issues,
          );
        }
        if (
          errInfo.errors.length > 0 ||
          errInfo.csp > 0 ||
          !errInfo.originOnly
        ) {
          failures += 1;
          console.error(`FAIL ${caseId} (${vp.label}): runtime/CSP:`, errInfo);
        }
        if (
          !overflow &&
          audit.issues.length === 0 &&
          errInfo.errors.length === 0 &&
          errInfo.csp === 0 &&
          errInfo.originOnly
        ) {
          console.log(
            `PASS ${caseId.padEnd(16)} ${vp.label.padEnd(8)} overflow=0 contrast=AA-ok csp=0 same-origin=true worker=${errInfo.workerMs}ms longTasks(>50ms)=${errInfo.longTasks.length}`,
          );
        }
      }
    }

    // Keyboard & interactive refit check on desktop
    await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
    await page.send("Emulation.setDeviceMetricsOverride", {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=rotation&anim=0`,
    });
    await waitFitReady(page, "keyboard rotation");

    // 1. Focus active tab and press ArrowRight to switch to supernova
    await page.evaluate(
      'document.querySelector(\'[role="tab"][data-state="active"]\')?.focus()',
    );
    await page.send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "ArrowRight",
      code: "ArrowRight",
      windowsVirtualKeyCode: 39,
    });
    await page.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "ArrowRight",
      code: "ArrowRight",
      windowsVirtualKeyCode: 39,
    });
    await Bun.sleep(400);
    await waitFitReady(page, "keyboard tab ArrowRight");
    const afterTabHeading = await page.evaluate(
      "document.querySelector('main h2')?.textContent ?? ''",
    );
    if (!String(afterTabHeading).includes("Pantheon+")) {
      failures += 1;
      console.error(
        `FAIL keyboard tab ArrowRight: expected Pantheon+, got ${String(afterTabHeading)}`,
      );
    } else {
      console.log("PASS keyboard tab ArrowRight -> switched to Pantheon+");
    }

    // 2. Open "Show Rust code" dialog via keyboard Enter, then close with Escape
    await page.evaluate(
      "Array.from(document.querySelectorAll('button')).find(b => b.textContent?.includes('Show Rust code'))?.focus()",
    );
    await page.send("Input.dispatchKeyEvent", {
      type: "rawKeyDown",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
    });
    await page.send("Input.dispatchKeyEvent", {
      type: "char",
      text: "\r",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
    });
    await page.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
    });
    await Bun.sleep(250);
    const dialogOpen = await page.evaluate(
      "document.querySelector('[role=\"dialog\"]') !== null",
    );
    await page.send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
    });
    await page.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
    });
    await Bun.sleep(250);
    const dialogClosed = await page.evaluate(
      "document.querySelector('[role=\"dialog\"]') === null",
    );
    if (dialogOpen !== true || dialogClosed !== true) {
      failures += 1;
      console.error("FAIL keyboard dialog open/Escape close", {
        dialogOpen,
        dialogClosed,
      });
    } else {
      console.log("PASS keyboard dialog open (Enter) & close (Escape)");
    }

    // 3. Toggle Fix switch via keyboard Space on omega_m and confirm live refit
    const beforeMeta = await page.evaluate(
      "document.querySelector('.fit-meta')?.textContent ?? ''",
    );
    await page.evaluate(
      'document.querySelector(\'[role="switch"][aria-label="Fix omega_m"]\')?.focus()',
    );
    await page.send("Input.dispatchKeyEvent", {
      type: "rawKeyDown",
      key: " ",
      code: "Space",
      windowsVirtualKeyCode: 32,
    });
    await page.send("Input.dispatchKeyEvent", {
      type: "char",
      text: " ",
      key: " ",
      code: "Space",
      windowsVirtualKeyCode: 32,
    });
    await page.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: " ",
      code: "Space",
      windowsVirtualKeyCode: 32,
    });
    await Bun.sleep(500);
    await waitFitReady(page, "keyboard switch Space");
    const customBadge = await page.evaluate(
      "document.body.innerText.includes('Custom fit')",
    );
    const afterMeta = await page.evaluate(
      "document.querySelector('.fit-meta')?.textContent ?? ''",
    );
    if (customBadge !== true || beforeMeta === afterMeta) {
      failures += 1;
      console.error("FAIL keyboard switch Space live refit", {
        customBadge,
        beforeMeta,
        afterMeta,
      });
    } else {
      console.log("PASS keyboard switch Space -> live refit + custom badge");
    }
  } finally {
    await page.close();
  }
} finally {
  server.kill();
}

if (failures > 0) {
  console.error(`a11y FAILED with ${failures} failure(s)`);
  process.exit(1);
}
console.log("a11y & keyboard & contrast passed");
