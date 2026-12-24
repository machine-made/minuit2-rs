// Preview the built dashboard: bun run serve.ts (after bun run build).
// Serves web/dist/ on PORT (default 8000) for local inspection.

import { join, resolve } from "node:path";

const distDir = join(import.meta.dir, "dist");
const port = Number(process.env.PORT ?? "8000");

const types: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
};

Bun.serve({
  port,
  hostname: "127.0.0.1",
  fetch(request) {
    const url = new URL(request.url);
    const pathname = url.pathname === "/" ? "/index.html" : url.pathname;
    const path = resolve(distDir, `.${pathname}`);
    if (!path.startsWith(distDir)) {
      return new Response("forbidden", { status: 403 });
    }
    const dot = pathname.lastIndexOf(".");
    const type =
      types[dot >= 0 ? pathname.slice(dot) : ""] ?? "application/octet-stream";
    return new Response(Bun.file(path), { headers: { "content-type": type } });
  },
});

console.log(`serving ${distDir} on http://127.0.0.1:${port}`);
