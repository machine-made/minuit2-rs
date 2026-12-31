// Minimal Chrome DevTools Protocol driver for the parity and screenshot
// scripts: launches headless Chromium, opens one page target, and offers
// send/evaluate so callers can wait for real worker results instead of
// racing a virtual-time budget.

import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

export type CdpListener = (
  method: string,
  params: Record<string, unknown>,
  sessionId: string | undefined,
) => void;

export interface CdpPage {
  send: (
    method: string,
    params?: Record<string, unknown>,
    sessionId?: string,
  ) => Promise<Record<string, unknown>>;
  evaluate: (expression: string) => Promise<unknown>;
  onEvent: (listener: CdpListener) => void;
  close: () => Promise<void>;
}

const DEFAULT_COMMAND_TIMEOUT_MS = 30_000;

interface CdpWaiter {
  resolve: (value: Record<string, unknown>) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export interface CdpSession {
  send: CdpPage["send"];
  evaluate: CdpPage["evaluate"];
  onEvent: CdpPage["onEvent"];
  close: () => void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function exceptionDescription(details: unknown): string {
  if (!isRecord(details)) return "exception";
  const exception = details.exception;
  if (isRecord(exception)) {
    if (
      typeof exception.description === "string" &&
      exception.description.length > 0
    ) {
      return exception.description;
    }
    if (typeof exception.value === "string" && exception.value.length > 0) {
      return exception.value;
    }
    if (
      typeof exception.value === "number" ||
      typeof exception.value === "boolean"
    ) {
      return String(exception.value);
    }
  }
  if (typeof details.text === "string" && details.text.length > 0) {
    return details.text;
  }
  return "exception";
}

export function readEvaluateResult(reply: Record<string, unknown>): unknown {
  if ("exceptionDetails" in reply && reply.exceptionDetails !== undefined) {
    throw new Error(
      `evaluate failed: ${exceptionDescription(reply.exceptionDetails)}`,
    );
  }
  const raw: unknown = reply.result;
  if (isRecord(raw) && raw.subtype === "error") {
    const description =
      typeof raw.description === "string" ? raw.description : "error";
    throw new Error(`evaluate failed: ${description}`);
  }
  if (isRecord(raw) && "value" in raw) return raw.value;
  return undefined;
}

function failWaiters(pending: Map<number, CdpWaiter>, error: Error): void {
  for (const waiter of pending.values()) {
    clearTimeout(waiter.timer);
    waiter.reject(error);
  }
  pending.clear();
}

export function bindCdpSocket(
  socket: WebSocket,
  commandTimeoutMs = DEFAULT_COMMAND_TIMEOUT_MS,
): CdpSession {
  let nextId = 1;
  const pending = new Map<number, CdpWaiter>();
  const listeners: CdpListener[] = [];
  const closed = new Error("CDP websocket closed");
  socket.onclose = () => {
    failWaiters(pending, closed);
  };
  socket.onmessage = (event: MessageEvent) => {
    let parsed: unknown;
    try {
      parsed = JSON.parse(String(event.data));
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      return;
    }
    if (!isRecord(parsed)) return;
    const sessionId =
      typeof parsed.sessionId === "string" ? parsed.sessionId : undefined;
    if (typeof parsed.id === "number") {
      const waiter = pending.get(parsed.id);
      if (!waiter) return;
      clearTimeout(waiter.timer);
      pending.delete(parsed.id);
      if (isRecord(parsed.error) && typeof parsed.error.message === "string") {
        waiter.reject(new Error(parsed.error.message));
      } else {
        waiter.resolve(isRecord(parsed.result) ? parsed.result : {});
      }
      return;
    }
    if (typeof parsed.method !== "string") return;
    const params = isRecord(parsed.params) ? parsed.params : {};
    for (const listener of listeners) {
      listener(parsed.method, params, sessionId);
    }
  };
  const send = (
    method: string,
    params?: Record<string, unknown>,
    sessionId?: string,
  ): Promise<Record<string, unknown>> => {
    if (socket.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("CDP websocket is not open"));
    }
    const id = nextId;
    nextId += 1;
    let rejectWaiter: (error: Error) => void = () => {};
    const timer = setTimeout(() => {
      const waiter = pending.get(id);
      if (!waiter) return;
      pending.delete(id);
      waiter.reject(new Error(`CDP command timed out: ${method}`));
    }, commandTimeoutMs);
    const promise = new Promise<Record<string, unknown>>((resolve, reject) => {
      rejectWaiter = reject;
      pending.set(id, { resolve, reject, timer });
    });
    const payload: Record<string, unknown> = {
      id,
      method,
      params: params ?? {},
    };
    if (sessionId) payload.sessionId = sessionId;
    try {
      socket.send(JSON.stringify(payload));
    } catch (error) {
      clearTimeout(timer);
      pending.delete(id);
      const message =
        error instanceof Error ? error.message : "CDP send failed";
      rejectWaiter(new Error(message));
    }
    return promise;
  };
  return {
    send,
    evaluate: async (expression: string) => {
      const reply = await send("Runtime.evaluate", {
        expression,
        returnByValue: true,
        awaitPromise: true,
      });
      return readEvaluateResult(reply);
    },
    onEvent: (listener: CdpListener) => {
      listeners.push(listener);
    },
    close: () => {
      failWaiters(pending, closed);
      if (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      ) {
        socket.close();
      }
    },
  };
}

function browserExited(proc: ReturnType<typeof Bun.spawn>): boolean {
  return proc.exitCode !== null || proc.signalCode !== null;
}

async function stopBrowser(
  proc: ReturnType<typeof Bun.spawn>,
  profile: string,
): Promise<void> {
  if (!browserExited(proc)) proc.kill();
  await proc.exited;
  await rm(profile, { recursive: true, force: true });
}

async function waitForOpen(socket: WebSocket): Promise<void> {
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error("CDP websocket did not open"));
    }, 10_000);
    socket.addEventListener(
      "open",
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
    socket.addEventListener(
      "error",
      () => {
        clearTimeout(timer);
        reject(new Error("CDP websocket failed"));
      },
      { once: true },
    );
  });
}

export async function openPage(url: string, port: number): Promise<CdpPage> {
  const chromium =
    process.env.CHROMIUM ?? Bun.which("chromium") ?? "/usr/bin/chromium";
  const profile = await mkdtemp(join(tmpdir(), "astro-web-cdp-"));
  let proc: ReturnType<typeof Bun.spawn> | undefined;
  let socket: WebSocket | undefined;
  let session: CdpSession | undefined;
  let handedOff = false;
  try {
    proc = Bun.spawn(
      [
        chromium,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        `--remote-debugging-port=${port}`,
        `--user-data-dir=${profile}`,
        "about:blank",
      ],
      { stdout: "ignore", stderr: "ignore" },
    );
    const browser = proc;
    const base = `http://127.0.0.1:${port}`;
    let ready = false;
    for (let attempt = 0; attempt < 100; attempt += 1) {
      if (browserExited(browser)) {
        throw new Error("Chromium exited before the CDP endpoint answered");
      }
      try {
        const response = await fetch(`${base}/json/version`, {
          signal: AbortSignal.timeout(2_000),
        });
        if (response.ok) {
          ready = true;
          break;
        }
      } catch {
        // The endpoint is not listening yet.
      }
      await Bun.sleep(100);
    }
    if (!ready) throw new Error("CDP endpoint did not answer");
    const created = await fetch(`${base}/json/new?${encodeURIComponent(url)}`, {
      method: "PUT",
      signal: AbortSignal.timeout(10_000),
    });
    if (!created.ok) {
      throw new Error(`cannot create a CDP target: ${created.status}`);
    }
    const createdBody: unknown = await created.json();
    if (
      createdBody === null ||
      typeof createdBody !== "object" ||
      !("webSocketDebuggerUrl" in createdBody)
    ) {
      throw new Error("CDP target response has no webSocketDebuggerUrl");
    }
    socket = new WebSocket(String(createdBody.webSocketDebuggerUrl));
    await waitForOpen(socket);
    session = bindCdpSocket(socket);
    const bound = session;
    await bound.send("Page.enable");
    await bound.send("Runtime.enable");
    handedOff = true;
    return {
      send: bound.send,
      evaluate: bound.evaluate,
      onEvent: bound.onEvent,
      close: async () => {
        bound.close();
        await stopBrowser(browser, profile);
      },
    };
  } finally {
    if (!handedOff) {
      session?.close();
      if (
        !session &&
        socket &&
        (socket.readyState === WebSocket.OPEN ||
          socket.readyState === WebSocket.CONNECTING)
      ) {
        socket.close();
      }
      if (proc) await stopBrowser(proc, profile);
      else await rm(profile, { recursive: true, force: true });
    }
  }
}
