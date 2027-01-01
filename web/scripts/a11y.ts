// Automated keyboard, WCAG AA contrast, responsive overflow, CSP/network,
// and interactive refit verification in headless Chromium via CDP.

import { join, resolve } from "node:path";
import { openPage } from "./cdp.ts";
import { assertCurrentEngine } from "./engineSource.ts";
import { cssColorFns } from "./cssColor.ts";
import { caseReadySource, waitUntilListening } from "./shots.ts";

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

function isAllowedRequest(url: string, origin: string): boolean {
  const parsed = new URL(url);
  return (
    parsed.origin === origin || ["data:", "blob:"].includes(parsed.protocol)
  );
}

const monitorScript = `(() => {
  window.__a11yErrors = [];
  window.__cspViolations = 0;
  window.__longTasks = [];
  // The page stops the worker of the fine contour when its answer is there.
  window.__stoppedWorkers = 0;
  const stop = Worker.prototype.terminate;
  Worker.prototype.terminate = function() {
    window.__stoppedWorkers += 1;
    stop.call(this);
  };
  window.addEventListener("error", (event) => {
    window.__a11yErrors.push(event.message || "error");
  });
  window.addEventListener("unhandledrejection", (event) => {
    window.__a11yErrors.push(String(event.reason));
  });
  document.addEventListener("securitypolicyviolation", (event) => {
    window.__cspViolations += 1;
    window.__cspBlocked?.push(event.effectiveDirective + " " + event.blockedURI);
  });
  const types =
    typeof PerformanceObserver !== "undefined"
      ? PerformanceObserver.supportedEntryTypes
      : [];
  if (types && types.indexOf("longtask") !== -1) {
    const observer = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        if (entry.duration > 50) window.__longTasks.push(Math.round(entry.duration));
      }
    });
    observer.observe({ type: "longtask", buffered: true });
  } else {
    window.__a11yErrors.push("this browser cannot measure long tasks");
  }
})()`;

await assertCurrentEngine();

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
  let svgTextCount = 0;
  let svgTextMinRatio = Infinity;
  const all = Array.from(document.querySelectorAll("body *"));
  for (const el of all) {
    const svgText = el instanceof SVGTextContentElement;
    if (el.closest("[hidden]") || (!svgText && el.offsetParent === null)) continue;
    if (svgText && el.getClientRects().length === 0) continue;
    const hasDirectText = Array.from(el.childNodes).some(
      (n) => n.nodeType === 3 && n.textContent && n.textContent.trim().length > 0,
    );
    if (!hasDirectText) continue;
    const style = getComputedStyle(el);
    if (style.visibility === "hidden" || Number(style.opacity) === 0) continue;
    if (svgText && style.stroke !== "none") {
      issues.push({
        tag: el.tagName,
        text: el.textContent.trim().slice(0, 40),
        ratio: null,
        minRatio: null,
        fg: style.fill,
        bg: null,
        reason: "svg-text-stroke: " + style.stroke + " " + style.strokeWidth,
      });
    }
    const paint = svgText ? style.fill : style.color;
    const fg = parseCssColor(paint);
    if (!fg) {
      issues.push({
        tag: el.tagName,
        text: el.textContent.trim().slice(0, 40),
        ratio: null,
        minRatio: null,
        fg: paint,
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
    fg[3] *= opacity * (svgText ? Number(style.fillOpacity) : 1);
    const bg = effectiveBg(el);
    if (!bg) {
      issues.push({
        tag: el.tagName,
        text: el.textContent.trim().slice(0, 40),
        ratio: null,
        minRatio: null,
        fg: paint,
        bg: null,
        reason: "unparsed-background",
      });
      continue;
    }
    const fgOpaque = blend(fg, bg);
    const l1 = relLum(fgOpaque);
    const l2 = relLum(bg);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    if (svgText) {
      svgTextCount += 1;
      svgTextMinRatio = Math.min(svgTextMinRatio, ratio);
    }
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
        fg: paint,
        bg: bg.slice(0, 3).map((x) => Math.round(x)),
      });
    }
  }
  return {
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    issues,
    svgTextCount,
    svgTextMinRatio,
  };
})()`;

// Exercise the browser audit with a colour that is too dark for the card.
// This catches regressions where SVG text is silently skipped again.
const svgNegativeControlScript = `(() => {
  const rule = Array.from(document.styleSheets)
    .flatMap((sheet) => Array.from(sheet.cssRules))
    .find((entry) => entry instanceof CSSStyleRule && entry.selectorText === ".tick");
  if (!rule) throw new Error("tick CSS rule missing from SVG contrast negative control");
  const original = rule.style.getPropertyValue("fill");
  const priority = rule.style.getPropertyPriority("fill");
  rule.style.setProperty("fill", "#475569", "important");
  try { return ${contrastAuditScript}; }
  finally { rule.style.setProperty("fill", original, priority); }
})()`;

let failures = 0;

const fitReadyExpr =
  "document.querySelector('main')?.getAttribute('data-fit-ready') === 'true'";

interface ErrInfo {
  errors: string[];
  csp: number;
  resourceCount: number;
  originOnly: boolean;
  longTasks: number[];
  workerMs: string;
}

function readErrInfo(value: unknown): ErrInfo | null {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  if (
    !("errors" in value) ||
    !Array.isArray(value.errors) ||
    !value.errors.every((item) => typeof item === "string")
  ) {
    return null;
  }
  if (!("csp" in value) || typeof value.csp !== "number") return null;
  if (!("resourceCount" in value) || typeof value.resourceCount !== "number") {
    return null;
  }
  if (!("originOnly" in value) || typeof value.originOnly !== "boolean") {
    return null;
  }
  if (
    !("longTasks" in value) ||
    !Array.isArray(value.longTasks) ||
    !value.longTasks.every((item) => typeof item === "number")
  ) {
    return null;
  }
  if (!("workerMs" in value) || typeof value.workerMs !== "string") return null;
  return {
    errors: value.errors,
    csp: value.csp,
    resourceCount: value.resourceCount,
    originOnly: value.originOnly,
    longTasks: value.longTasks,
    workerMs: value.workerMs,
  };
}

async function waitFitReady(
  page: { evaluate(expression: string): Promise<unknown> },
  label: string,
  readyExpr = fitReadyExpr,
): Promise<boolean> {
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    // The old document may go away during the call. Ask again.
    const ready = await page.evaluate(readyExpr).catch(() => false);
    if (ready === true) return true;
    await Bun.sleep(200);
  }
  failures += 1;
  console.error(`FAIL ${label}: did not become ready`);
  return false;
}

try {
  await waitUntilListening(port, server);
  const page = await openPage("about:blank", port + 1000);
  try {
    const origin = `http://127.0.0.1:${port}`;
    const workerSessions = new Set<string>();
    const endedSessions = new Set<string>();
    const attaching = new Set<Promise<void>>();
    // `requests` counts the workers of one case. The other two also count the page
    // itself, and they stay for all steps.
    const net = { requests: 0, foreign: [] as string[], csp: 0 };
    page.onEvent((method, params, sessionId) => {
      if (method === "Target.detachedFromTarget") {
        if (typeof params.sessionId === "string") {
          endedSessions.add(params.sessionId);
        }
        return;
      }
      if (method === "Target.attachedToTarget") {
        const child =
          typeof params.sessionId === "string" ? params.sessionId : sessionId;
        if (!child) return;
        const info = params.targetInfo;
        const type =
          info !== null &&
          typeof info === "object" &&
          !Array.isArray(info) &&
          "type" in info &&
          typeof info.type === "string"
            ? info.type
            : "";
        if (type === "worker") workerSessions.add(child);
        const attached = page
          .send("Network.enable", {}, child)
          .then(() =>
            page.send(
              "Network.setCacheDisabled",
              { cacheDisabled: true },
              child,
            ),
          )
          .then(
            () => page.send("Runtime.runIfWaitingForDebugger", {}, child),
            (error: unknown) => {
              if (!endedSessions.has(child)) {
                failures += 1;
                console.error(`FAIL CDP attach ${type}: ${String(error)}`);
              }
              return page.send("Runtime.runIfWaitingForDebugger", {}, child);
            },
          )
          .catch((error: unknown) => {
            // The page stops an outdated worker at any time, also while this
            // script attaches to it. Only a worker that still runs is a fault.
            if (endedSessions.has(child)) return;
            failures += 1;
            console.error(`FAIL CDP resume ${type}: ${String(error)}`);
          })
          .then(() => {
            attaching.delete(attached);
          });
        attaching.add(attached);
        return;
      }
      const fromWorker =
        sessionId !== undefined && workerSessions.has(sessionId);
      if (method === "Network.requestWillBeSent") {
        const request = params.request;
        if (
          request !== null &&
          typeof request === "object" &&
          !Array.isArray(request) &&
          "url" in request &&
          typeof request.url === "string"
        ) {
          if (fromWorker) net.requests += 1;
          if (!isAllowedRequest(request.url, origin)) {
            net.foreign.push(request.url);
          }
        }
      }
      if (
        method === "Network.loadingFailed" &&
        params.blockedReason === "csp"
      ) {
        net.csp += 1;
      }
      // The network events leave out a `fetch` of the page that the policy blocks.
      if (method === "Audits.issueAdded") {
        const issue = JSON.stringify(params);
        if (issue.includes('"kURLViolation"')) {
          net.csp += 1;
          net.foreign.push(issue);
        }
      }
    });
    await page.send("Page.addScriptToEvaluateOnNewDocument", {
      source: monitorScript,
    });
    await page.send("Network.enable");
    await page.send("Audits.enable");
    await page.send("Network.setCacheDisabled", { cacheDisabled: true });
    await page.send("Target.setAutoAttach", {
      autoAttach: true,
      waitForDebuggerOnStart: true,
      flatten: true,
    });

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
        net.requests = 0;
        const url = `http://127.0.0.1:${port}/?case=${caseId}&anim=0`;
        await page.send("Page.navigate", { url });

        const ready = await waitFitReady(
          page,
          `${caseId} (${vp.label})`,
          caseReadySource(caseId),
        );
        if (!ready) continue;
        // The fine contour comes later. Its drawing counts for the long tasks too.
        const drawn = await waitFitReady(
          page,
          `fine contour of ${caseId} (${vp.label})`,
          "window.__stoppedWorkers > 0",
        );
        if (!drawn) continue;
        await page.evaluate(
          "new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 200))))",
        );

        const audit = (await page.evaluate(contrastAuditScript)) as {
          scrollWidth: number;
          innerWidth: number;
          svgTextCount: number;
          svgTextMinRatio: number;
          issues: Array<{
            tag: string;
            text: string;
            ratio: number;
            minRatio: number;
          }>;
        };
        const errInfo = readErrInfo(
          await page.evaluate(
            "(() => { const resources = performance.getEntriesByType('resource'); return { errors: window.__a11yErrors, csp: window.__cspViolations, resourceCount: resources.length, originOnly: resources.length > 0 && resources.every((entry) => new URL(entry.name).origin === location.origin), longTasks: window.__longTasks, workerMs: (document.querySelector('.fit-meta')?.textContent?.match(/([\\d.]+)\\s*ms/) ?? [])[1] ?? '?' }; })()",
          ),
        );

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
        if (audit.svgTextCount < 20) {
          failures += 1;
          console.error(
            `FAIL ${caseId} (${vp.label}): only ${audit.svgTextCount} SVG text labels audited`,
          );
        }
        console.log(
          `SVG ${caseId} (${vp.label}): ${audit.svgTextCount} text labels, minimum contrast ${audit.svgTextMinRatio.toFixed(2)}:1`,
        );
        if (caseId === "blazar" && vp.label === "desktop") {
          const negative = (await page.evaluate(
            svgNegativeControlScript,
          )) as typeof audit;
          const caught = negative.issues.filter(
            (issue) => issue.tag.toLowerCase() === "text",
          );
          if (caught.length === 0) {
            failures += 1;
            console.error(
              "FAIL SVG contrast negative control: dark ticks went undetected",
              negative.svgTextMinRatio,
              negative.issues.slice(0, 3),
            );
          } else {
            console.log(
              `PASS SVG contrast negative control: ${caught.length} dark ticks rejected at ${caught[0].ratio}:1`,
            );
          }
        }
        if (!errInfo) {
          failures += 1;
          console.error(`FAIL ${caseId} (${vp.label}): page report missing`);
        } else if (
          errInfo.errors.length > 0 ||
          errInfo.csp > 0 ||
          errInfo.resourceCount === 0 ||
          !errInfo.originOnly ||
          errInfo.longTasks.length > 0
        ) {
          failures += 1;
          console.error(`FAIL ${caseId} (${vp.label}): runtime/CSP:`, errInfo);
        }
        if (net.requests === 0 || net.foreign.length > 0 || net.csp > 0) {
          failures += 1;
          console.error(
            `FAIL ${caseId} (${vp.label}): worker network requests=${net.requests} csp=${net.csp}`,
            net.foreign,
          );
        }
        if (
          errInfo &&
          !overflow &&
          audit.issues.length === 0 &&
          errInfo.errors.length === 0 &&
          errInfo.csp === 0 &&
          errInfo.resourceCount > 0 &&
          errInfo.originOnly &&
          errInfo.longTasks.length === 0 &&
          net.requests > 0 &&
          net.foreign.length === 0 &&
          net.csp === 0
        ) {
          console.log(
            `PASS ${caseId.padEnd(16)} ${vp.label.padEnd(8)} overflow=0 contrast=AA-ok document-csp=0 worker-csp=0 document-same-origin=true worker-same-origin=true worker-requests=${net.requests} worker=${errInfo.workerMs}ms longTasks(>50ms)=0`,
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
    await waitFitReady(page, "keyboard rotation", caseReadySource("rotation"));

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
    await page.evaluate("window.__cspBlocked = []");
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
    const blocked = await page.evaluate("window.__cspBlocked.join(', ')");
    // The dialog brings its own <style>. styles.css has these rules, so nothing is missing.
    if (blocked !== "style-src-elem inline") {
      failures += 1;
      console.error(
        `FAIL dialog: the content policy blocked: ${String(blocked)}`,
      );
    }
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

    // A superseded contour request must not leave the loading label visible.
    await page.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        const send = Worker.prototype.postMessage;
        window.__workerMessages = [];
        Worker.prototype.postMessage = function(message, ...args) {
          window.__workerMessages.push(message?.type);
          if (message?.type === "contour") {
            setTimeout(() => send.call(this, message, ...args), 1000);
          } else if (message?.type === "fit") {
            setTimeout(() => send.call(this, message, ...args), 1000);
          } else {
            send.call(this, message, ...args);
          }
        };
      })()`,
    });
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=transit&anim=0`,
    });
    await waitFitReady(
      page,
      "contour loading transit",
      caseReadySource("transit"),
    );
    const contourChanged = await page.evaluate(`(() => {
      const x = document.querySelector('[aria-label="Contour X parameter"]');
      const y = document.querySelector('[aria-label="Contour Y parameter"]');
      if (!(x instanceof HTMLSelectElement) || !(y instanceof HTMLSelectElement)) return false;
      const alternative = Array.from(x.options).find(option => option.value !== x.value && option.value !== y.value);
      if (!alternative) return false;
      window.__defaultContourX = x.value;
      x.value = alternative.value;
      x.dispatchEvent(new Event('change', { bubbles: true }));
      return true;
    })()`);
    await Bun.sleep(80);
    const contourWasUpdating = await page.evaluate(
      "document.body.innerText.includes('updating…')",
    );
    await page.evaluate(`(() => {
      const x = document.querySelector('[aria-label="Contour X parameter"]');
      x.value = window.__defaultContourX;
      x.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await Bun.sleep(1500);
    const contourUpdating = await page.evaluate(
      "document.body.innerText.includes('updating…')",
    );
    if (
      contourChanged !== true ||
      contourWasUpdating !== true ||
      contourUpdating !== false
    ) {
      failures += 1;
      console.error("FAIL superseded contour loading state", {
        contourChanged,
        contourWasUpdating,
        contourUpdating,
      });
    } else {
      console.log("PASS superseded contour clears loading state");
    }
    await page.evaluate(`(() => {
      const x = document.querySelector('[aria-label="Contour X parameter"]');
      const y = document.querySelector('[aria-label="Contour Y parameter"]');
      const alternative = Array.from(x.options).find(option => option.value !== x.value && option.value !== y.value);
      x.value = alternative.value;
      x.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await Bun.sleep(80);
    const fitContourWasUpdating = await page.evaluate(
      "document.body.innerText.includes('updating…')",
    );
    await page.evaluate("document.querySelector('[role=\"switch\"]')?.click()");
    await waitFitReady(page, "refit clears contour loading");
    const fitContourUpdating = await page.evaluate(
      "document.body.innerText.includes('updating…')",
    );
    if (fitContourWasUpdating !== true || fitContourUpdating !== false) {
      failures += 1;
      console.error("FAIL refit clears contour loading state", {
        fitContourWasUpdating,
        fitContourUpdating,
      });
    } else {
      console.log("PASS refit clears contour loading state");
    }
    await page.evaluate("window.__workerMessages = []");
    await page.evaluate("document.querySelector('[role=\"switch\"]')?.click()");
    await Bun.sleep(80);
    const axisDuringFit = await page.evaluate(`(() => {
      const x = document.querySelector('[aria-label="Contour X parameter"]');
      const y = document.querySelector('[aria-label="Contour Y parameter"]');
      const alternative = Array.from(x.options).find(option => option.value !== x.value && option.value !== y.value);
      x.value = alternative.value;
      x.dispatchEvent(new Event('change', { bubbles: true }));
      return window.__workerMessages;
    })()`);
    await Bun.sleep(80);
    const requestsDuringFit = await page.evaluate("window.__workerMessages");
    if (
      !Array.isArray(requestsDuringFit) ||
      requestsDuringFit.filter((kind) => kind === "fit").length !== 1 ||
      requestsDuringFit.includes("contour")
    ) {
      failures += 1;
      console.error("FAIL contour axis during fit used stale values", {
        axisDuringFit,
        requestsDuringFit,
      });
    } else {
      console.log(
        "PASS contour axis during fit sends no stale contour request",
      );
    }
    // A superseded scan must clear its spinner when selection becomes fixed.
    await page.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        const send = Worker.prototype.postMessage;
        let profileRequests = 0;
        Worker.prototype.postMessage = function(message, ...args) {
          if (message?.type === "profile" && ++profileRequests >= 2) {
            setTimeout(() => send.call(this, message, ...args), 10000);
          } else {
            send.call(this, message, ...args);
          }
        };
      })()`,
    });
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=radial_velocity&anim=0`,
    });
    await waitFitReady(
      page,
      "profile loading radial velocity",
      caseReadySource("radial_velocity"),
    );
    const changedProfile = await page.evaluate(`(() => {
      const panel = Array.from(document.querySelectorAll('section.panel')).find(
        item => item.querySelector('h3')?.textContent?.includes('Likelihood Profile')
      );
      const button = panel?.querySelector('button[aria-pressed="false"]');
      if (!button) return false;
      button.click();
      return true;
    })()`);
    let scanStarted = false;
    for (let attempt = 0; attempt < 100 && !scanStarted; attempt += 1) {
      scanStarted =
        (await page.evaluate(
          "document.body.innerText.includes('scanning…')",
        )) === true;
      if (!scanStarted) await Bun.sleep(50);
    }
    const selectedFixed = await page.evaluate(`(() => {
      const panel = Array.from(document.querySelectorAll('section.panel')).find(
        item => item.querySelector('h3')?.textContent?.includes('Likelihood Profile')
      );
      const selected = panel?.querySelector('button[aria-pressed="true"]');
      const name = selected?.textContent?.trim();
      const toggle = name && document.querySelector('button[aria-label="Fix ' + name + '"]');
      if (!toggle || toggle.disabled) return null;
      toggle.click();
      return name;
    })()`);
    await Bun.sleep(150);
    const staleScan = await page.evaluate(
      "document.body.innerText.includes('scanning…')",
    );
    await waitFitReady(page, "profile refit after fixing selected parameter");
    const fixedAfterRefit =
      typeof selectedFixed === "string" &&
      (await page.evaluate(
        `document.querySelector('button[aria-label="Fix ${selectedFixed}"]')?.getAttribute('aria-checked') === 'true'`,
      ));
    if (
      !changedProfile ||
      !scanStarted ||
      !selectedFixed ||
      !fixedAfterRefit ||
      staleScan
    ) {
      failures += 1;
      console.error("FAIL fixed profile selection clears loading", {
        changedProfile,
        scanStarted,
        selectedFixed,
        fixedAfterRefit,
        staleScan,
      });
    } else {
      console.log("PASS fixed profile selection clears loading");
    }

    // A failed refit keeps the plots of the shown fit and the focus.
    await page.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        const send = Worker.prototype.postMessage;
        Worker.prototype.postMessage = function(message, ...args) {
          const bad = message?.type === "fit" && window.__failFits === true;
          send.call(this, bad ? { ...message, caseId: "none" } : message, ...args);
        };
      })()`,
    });
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=radial_velocity&anim=0&failed-refit=1`,
    });
    await waitFitReady(
      page,
      "failed refit radial velocity",
      `new URLSearchParams(location.search).has("failed-refit") && ${caseReadySource("radial_velocity")}`,
    );
    const plotLines =
      "JSON.stringify(['.model-line', '.contour-line', '.ellipse'].map(name => Array.from(document.querySelectorAll(name), line => line.getAttribute('d'))))";
    // The fine contour comes after the first picture, and its worker stops then.
    await waitFitReady(
      page,
      "fine contour before the failed refit",
      "window.__stoppedWorkers > 0",
    );
    // Wait until the plots stay the same.
    let linesBefore = await page.evaluate(plotLines);
    for (let same = 0; same < 5;) {
      await Bun.sleep(300);
      const next = await page.evaluate(plotLines);
      same = next === linesBefore ? same + 1 : 0;
      linesBefore = next;
    }
    await page.evaluate(
      "window.__failFits = true; document.querySelector('.slider-thumb')?.focus()",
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
    await waitFitReady(
      page,
      "alert of the failed refit",
      "document.querySelector('[role=\"alert\"]') !== null",
    );
    let linesAfter = await page.evaluate(plotLines);
    for (let n = 0; n < 100 && linesAfter !== linesBefore; n += 1) {
      await Bun.sleep(100);
      linesAfter = await page.evaluate(plotLines);
    }
    const focusKept = await page.evaluate(
      "document.activeElement?.classList.contains('slider-thumb')",
    );
    if (linesAfter !== linesBefore || focusKept !== true) {
      failures += 1;
      console.error("FAIL failed refit keeps the plots and the focus", {
        samePlots: linesAfter === linesBefore,
        focusKept,
      });
    } else {
      console.log("PASS failed refit keeps the plots and the focus");
    }
    // Another case that fails has no older fit. Its message has a reset button.
    await page.evaluate(
      "document.querySelector('[role=\"tab\"]')?.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }))",
    );
    const resetButton = "document.querySelector('[role=\"alert\"] button')";
    await waitFitReady(
      page,
      "reset button of a failed first fit",
      `${resetButton} !== null`,
    );
    await page.evaluate(`window.__failFits = false; ${resetButton}?.click()`);
    if (await waitFitReady(page, "reset after a failed first fit")) {
      console.log("PASS reset after a failed first fit");
    }

    // A valid fit in a wrong local minimum gets a note, and the reset removes it.
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=radial_velocity&anim=0&wrong-minimum=1`,
    });
    await waitFitReady(
      page,
      "wrong minimum radial velocity",
      `new URLSearchParams(location.search).has("wrong-minimum") && ${caseReadySource("radial_velocity")}`,
    );
    const poorNote =
      "document.querySelector('[role=\"status\"]')?.textContent?.includes('does not describe the data') === true";
    const noteAtStart = await page.evaluate(poorNote);
    await page.evaluate("document.querySelector('.slider-thumb')?.focus()");
    for (const type of ["keyDown", "keyUp"]) {
      await page.send("Input.dispatchKeyEvent", {
        type,
        key: "End",
        code: "End",
        windowsVirtualKeyCode: 35,
      });
    }
    await waitFitReady(page, "note of a poor fit", poorNote);
    await page.evaluate(
      "Array.from(document.querySelectorAll('button')).find(item => item.textContent === 'Reset defaults')?.click()",
    );
    // The old plots stay until the new fit is there, so the note goes away
    // before the workers of the new plots start. Wait for the plots too.
    await waitFitReady(
      page,
      "reset of a poor fit",
      `!(${poorNote}) && ${caseReadySource("radial_velocity")}`,
    );
    if (noteAtStart === true) {
      failures += 1;
      console.error("FAIL the default fit has the note of a poor fit");
    } else {
      console.log("PASS note of a poor fit appears and goes away");
    }

    // A fine contour without points leaves the coarse one on the page.
    await page.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        if (!new URLSearchParams(location.search).has("change-replies")) return;
        const handler = Object.getOwnPropertyDescriptor(Worker.prototype, "onmessage");
        window.__emptyContour = true;
        window.__emptyContours = 0;
        window.__failReplies = false;
        window.__failedContours = 0;
        Object.defineProperty(Worker.prototype, "onmessage", {
          set(listener) {
            handler.set.call(this, (event) => {
              const reply = event.data;
              if (window.__failReplies && (reply?.contour || reply?.result)) {
                if (reply.contour) window.__failedContours += 1;
                return listener({ data: { id: reply.id, ok: false, error: "test" } });
              }
              if (!reply?.contour || !window.__emptyContour) return listener(event);
              window.__emptyContours += 1;
              listener({ data: { ...reply, contour: { ...reply.contour, points: [] } } });
            });
          },
        });
      })()`,
    });
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=blazar&anim=0&change-replies=1`,
    });
    const emptied = await waitFitReady(
      page,
      "empty fine contour",
      `window.__emptyContours > 0 && window.__stoppedWorkers > 0 && ${caseReadySource("blazar")}`,
    );
    await Bun.sleep(300);
    const contourShown = await page.evaluate(
      "document.querySelector('path.contour-line[d$=\"Z\"]') !== null",
    );
    // A contour of other axes stays if a refit and the next contour fail.
    const shownSource =
      "document.querySelector('path.contour-line[d$=\"Z\"]') !== null";
    await page.evaluate(`(() => {
      window.__emptyContour = false;
      const axis = document.querySelector('[aria-label="Contour Y parameter"]');
      const other = Array.from(axis.options).find((option) => !option.selected && !option.disabled);
      axis.value = other.value;
      axis.dispatchEvent(new Event("change", { bubbles: true }));
    })()`);
    await Bun.sleep(100);
    const otherAxes = await waitFitReady(
      page,
      "contour of other axes",
      shownSource,
    );
    await page.evaluate(`(() => {
      window.__failReplies = true;
      Array.from(document.querySelectorAll("button"))
        .find((button) => button.textContent.startsWith("Refit MIGRAD")).click();
    })()`);
    const refused = await waitFitReady(
      page,
      "failed contour",
      "window.__failedContours > 0",
    );
    await Bun.sleep(300);
    const contourKept = await page.evaluate(shownSource);
    // The selected tab names the panel of its case.
    const tabPanel = await page.evaluate(`(() => {
      const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
      const panel = document.querySelector('[role="tabpanel"]');
      return tabs.length === 5 && panel?.querySelector("h2") !== null && tabs.every((tab) =>
        tab.getAttribute("aria-controls") === (tab.getAttribute("aria-selected") === "true" ? panel?.id : null));
    })()`);
    if (
      !emptied ||
      contourShown !== true ||
      !otherAxes ||
      !refused ||
      contourKept !== true ||
      tabPanel !== true
    ) {
      failures += 1;
      console.error("FAIL coarse contour and tab panel", {
        emptied,
        contourShown,
        otherAxes,
        refused,
        contourKept,
        tabPanel,
      });
    } else {
      console.log("PASS an empty fine contour keeps the coarse one");
      console.log("PASS a contour stays after a failed refit");
      console.log("PASS the selected tab controls the panel");
    }

    // The page starts a new worker if its worker can't load, and if it crashes
    // during a fit while another fit waits.
    await page.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        const RealWorker = Worker;
        let loads = 0;
        window.Worker = function(url, options) {
          loads += 1;
          return new RealWorker(loads === 1 ? "/missing-worker.js" : url, options);
        };
        const send = RealWorker.prototype.postMessage;
        RealWorker.prototype.postMessage = function(message, ...args) {
          if (message?.type === "fit" && window.__crash === true) {
            window.__crash = false;
            setTimeout(() => this.dispatchEvent(new ErrorEvent("error", { message: "crash of the check" })), 500);
          } else {
            send.call(this, message, ...args);
          }
        };
      })()`,
    });
    await page.send("Page.navigate", {
      url: `http://127.0.0.1:${port}/?case=transit&anim=0&no-worker=1`,
    });
    await waitFitReady(
      page,
      "alert without a worker",
      `new URLSearchParams(location.search).has("no-worker") && ${resetButton} !== null`,
    );
    await page.evaluate(`${resetButton}?.click()`);
    const loadedAgain = await waitFitReady(
      page,
      "new worker after a failed load",
      caseReadySource("transit"),
    );
    const switchOf = (index: number) =>
      `document.querySelectorAll('[role="switch"]')[${index}]`;
    await page.evaluate(`window.__crash = true; ${switchOf(0)}?.click()`);
    await Bun.sleep(100);
    await page.evaluate(`${switchOf(1)}?.click()`);
    const crashed = await waitFitReady(
      page,
      "new worker after a crash",
      `window.__crash === false && ${switchOf(1)}?.getAttribute("aria-checked") === "true" && ${fitReadyExpr}`,
    );
    const alertLeft = await page.evaluate(`${resetButton} !== null`);
    if (!loadedAgain || !crashed || alertLeft !== false) {
      failures += 1;
      console.error("FAIL the page starts a new worker", {
        loadedAgain,
        crashed,
        alertLeft,
      });
    } else {
      console.log("PASS the page starts a new worker after a failure");
    }

    // The page starts the worker of the fine contour a moment after the plots
    // are there. Leave the page, so that no new worker can start, and let the
    // script finish with the last one before the connection closes.
    await page.send("Page.navigate", { url: "about:blank" });
    await waitFitReady(
      page,
      "leave the page",
      "location.href === 'about:blank'",
    );
    await Promise.all(attaching);
    if (net.foreign.length > 0 || net.csp > 0) {
      failures += 1;
      console.error(`FAIL requests of all steps: csp=${net.csp}`, net.foreign);
    } else {
      console.log("PASS no request to another host in any step");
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
