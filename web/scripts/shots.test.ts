import { expect, test } from "bun:test";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  caseReadySource,
  reviewPng,
  stalePngs,
  stopServer,
  waitUntilListening,
} from "./shots.ts";

function evalReady(caseId: string, search: string, fitReady: boolean): boolean {
  const document = {
    querySelector(selector: string) {
      if (selector !== "main") return null;
      return { getAttribute: () => (fitReady ? "true" : null) };
    },
  };
  const location = { search };
  const value: unknown = new Function(
    "document",
    "location",
    `return ${caseReadySource(caseId)}`,
  )(document, location);
  if (typeof value !== "boolean") {
    throw new Error("ready script did not return a boolean");
  }
  return value;
}

test("a fit-ready previous case is not the requested document", () => {
  expect(evalReady("transit", "?case=blazar&anim=0", true)).toBe(false);
  expect(evalReady("radial_velocity", "?case=radial&anim=0", true)).toBe(false);
  expect(evalReady("transit", "?case=transit&anim=0", false)).toBe(false);
  expect(evalReady("transit", "?anim=0&case=transit", true)).toBe(true);
});

test("stale review names include the legacy file and both viewports", () => {
  const names = stalePngs("/tmp/shots", "transit", ["desktop", "phone"]);
  expect(names).toEqual([
    join("/tmp/shots", "transit.png"),
    reviewPng("/tmp/shots", "transit", "desktop"),
    reviewPng("/tmp/shots", "transit", "phone"),
  ]);
});

test("waitUntilListening fails when the server has already exited", async () => {
  const server = Bun.spawn(["python3", "-c", "raise SystemExit(3)"], {
    stdout: "ignore",
    stderr: "ignore",
  });
  await server.exited;
  await expect(waitUntilListening(9, server, 200)).rejects.toThrow(
    "exited with code 3",
  );
});

test("stopServer frees the port for the next bind", async () => {
  const probe = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch() {
      return new Response("probe");
    },
  });
  const listenPort = probe.port;
  if (typeof listenPort !== "number") {
    probe.stop(true);
    throw new Error("probe server has no port");
  }
  probe.stop(true);
  const server = Bun.spawn(
    ["python3", "-m", "http.server", String(listenPort), "--bind", "127.0.0.1"],
    {
      cwd: tmpdir(),
      stdout: "ignore",
      stderr: "ignore",
    },
  );
  try {
    await waitUntilListening(listenPort, server);
    await stopServer(server);
    const again = Bun.serve({
      port: listenPort,
      hostname: "127.0.0.1",
      fetch() {
        return new Response("again");
      },
    });
    try {
      const response = await fetch(`http://127.0.0.1:${listenPort}/`);
      expect(response.status).toBe(200);
      expect(await response.text()).toBe("again");
    } finally {
      again.stop(true);
    }
  } finally {
    if (server.exitCode === null) {
      server.kill("SIGKILL");
      await server.exited;
    }
  }
});
