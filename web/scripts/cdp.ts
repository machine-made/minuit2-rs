// Minimal Chrome DevTools Protocol driver for the parity and screenshot
// scripts: launches headless Chromium, opens one page target, and offers
// send/evaluate so callers can wait for real worker results instead of
// racing a virtual-time budget.

import { mkdtemp } from "node:fs/promises";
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export async function openPage(url: string, port: number): Promise<CdpPage> {
  const chromium =
    process.env.CHROMIUM ?? Bun.which("chromium") ?? "/usr/bin/chromium";
  const profile = await mkdtemp(join(tmpdir(), "astro-web-cdp-"));
  const proc = Bun.spawn(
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
  const base = `http://127.0.0.1:${port}`;
  let wsUrl = "";
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try {
      const response = await fetch(`${base}/json/version`);
      if (response.ok) break;
    } catch {
      // not up yet
    }
    await Bun.sleep(100);
  }
  const created = await fetch(`${base}/json/new?${encodeURIComponent(url)}`, {
    method: "PUT",
  });
  if (!created.ok) {
    proc.kill();
    throw new Error(`cannot create a CDP target: ${created.status}`);
  }
  const createdBody: unknown = await created.json();
  if (
    createdBody === null ||
    typeof createdBody !== "object" ||
    !("webSocketDebuggerUrl" in createdBody)
  ) {
    proc.kill();
    throw new Error("CDP target response has no webSocketDebuggerUrl");
  }
  wsUrl = String(createdBody.webSocketDebuggerUrl);
  const socket = new WebSocket(wsUrl);
  await new Promise<void>((resolve, reject) => {
    socket.onopen = () => resolve();
    socket.onerror = () => reject(new Error("CDP websocket failed"));
  });
  let nextId = 1;
  const pending = new Map<
    number,
    {
      resolve: (value: Record<string, unknown>) => void;
      reject: (error: Error) => void;
    }
  >();
  const listeners: CdpListener[] = [];
  socket.onmessage = (event: MessageEvent) => {
    const parsed: unknown = JSON.parse(String(event.data));
    if (!isRecord(parsed)) return;
    const sessionId =
      typeof parsed.sessionId === "string" ? parsed.sessionId : undefined;
    if (typeof parsed.id === "number") {
      const waiter = pending.get(parsed.id);
      if (!waiter) return;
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
    for (const listener of listeners)
      listener(parsed.method, params, sessionId);
  };
  const send = (
    method: string,
    params?: Record<string, unknown>,
    sessionId?: string,
  ): Promise<Record<string, unknown>> => {
    const id = nextId;
    nextId += 1;
    const promise = new Promise<Record<string, unknown>>((resolve, reject) => {
      pending.set(id, { resolve, reject });
    });
    const payload: Record<string, unknown> = {
      id,
      method,
      params: params ?? {},
    };
    if (sessionId) payload.sessionId = sessionId;
    socket.send(JSON.stringify(payload));
    return promise;
  };
  await send("Page.enable");
  await send("Runtime.enable");
  return {
    send,
    evaluate: async (expression: string) => {
      const reply = await send("Runtime.evaluate", {
        expression,
        returnByValue: true,
      });
      const raw: unknown = reply.result;
      if (
        raw !== null &&
        typeof raw === "object" &&
        "subtype" in raw &&
        raw.subtype === "error"
      ) {
        throw new Error(`evaluate failed: ${expression}`);
      }
      if (raw !== null && typeof raw === "object" && "value" in raw) {
        return raw.value;
      }
      return undefined;
    },
    onEvent: (listener: CdpListener) => {
      listeners.push(listener);
    },
    close: async () => {
      socket.close();
      proc.kill();
      await proc.exited;
    },
  };
}
