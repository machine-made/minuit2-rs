import { expect, test } from "bun:test";
import { readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { bindCdpSocket, openPage, readEvaluateResult } from "./cdp.ts";

test("exceptionDetails fails an evaluation that also carries a value", () => {
  expect(() =>
    readEvaluateResult({
      result: { type: "string", value: "nope" },
      exceptionDetails: {
        text: "Uncaught",
        exception: { type: "string", value: "nope" },
      },
    }),
  ).toThrow("evaluate failed: nope");
  expect(() =>
    readEvaluateResult({
      result: { type: "object", subtype: "error" },
      exceptionDetails: {
        text: "Uncaught",
        exception: { description: "Error: boom" },
      },
    }),
  ).toThrow("evaluate failed: Error: boom");
});

test("a numeric evaluation result is returned", () => {
  expect(readEvaluateResult({ result: { type: "number", value: 3 } })).toBe(3);
});

test("a closed socket rejects a pending command and a later send", async () => {
  let client: { close: () => void } | undefined;
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(request, server) {
      if (server.upgrade(request)) return undefined;
      return new Response("no", { status: 400 });
    },
    websocket: {
      open(ws) {
        client = ws;
      },
      message() {},
    },
  });
  const socket = new WebSocket(`ws://127.0.0.1:${server.port}`);
  await new Promise<void>((resolve, reject) => {
    socket.onopen = () => resolve();
    socket.onerror = () => reject(new Error("test socket failed"));
  });
  if (!client) throw new Error("test server accepted no socket");
  const page = bindCdpSocket(socket);
  const pending = page.send("Page.enable");
  client.close();
  await expect(pending).rejects.toThrow("CDP websocket closed");
  await expect(page.send("Runtime.enable")).rejects.toThrow(
    "CDP websocket is not open",
  );
  page.close();
  await server.stop(true);
});

test("an unanswered command times out", async () => {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(request, server) {
      if (server.upgrade(request)) return undefined;
      return new Response("no", { status: 400 });
    },
    websocket: {
      message() {},
    },
  });
  const socket = new WebSocket(`ws://127.0.0.1:${server.port}`);
  await new Promise<void>((resolve, reject) => {
    socket.onopen = () => resolve();
    socket.onerror = () => reject(new Error("test socket failed"));
  });
  const page = bindCdpSocket(socket, 50);
  await expect(page.send("Page.enable")).rejects.toThrow(
    "CDP command timed out: Page.enable",
  );
  page.close();
  await server.stop(true);
});

test("a chromium that exits does not leave a profile", async () => {
  const previous = process.env.CHROMIUM;
  // Bun itself exists on each system. It has no script of this name, so it exits.
  process.env.CHROMIUM = process.execPath;
  const before = new Set(await readdir(tmpdir()));
  try {
    await expect(openPage("about:blank", 39123)).rejects.toThrow(
      "Chromium exited before the CDP endpoint answered",
    );
  } finally {
    if (previous === undefined) delete process.env.CHROMIUM;
    else process.env.CHROMIUM = previous;
  }
  const leaked = (await readdir(tmpdir())).filter(
    (name) => name.startsWith("astro-web-cdp-") && !before.has(name),
  );
  expect(leaked).toEqual([]);
});
