// Web Worker entry: owns the WebAssembly engine so fits never block the
// page. The worker is built as its own bundle entry and loaded by name
// (`/worker.js`); the wasm file sits beside it in the output folder.

import init, {
  case_names,
  fit_case,
} from "../engine/pkg/minuit2_astro_engine.js";

interface FitRequest {
  id: number;
  type: "fit";
  caseId: string;
  starts: number[] | null;
  fixed: boolean[] | null;
  strategy: number;
}

interface CasesRequest {
  id: number;
  type: "cases";
}

type Request = FitRequest | CasesRequest;

interface WorkerScope {
  location: { href: string };
  onmessage: ((event: { data: Request }) => void) | null;
  postMessage: (message: unknown) => void;
}

const scope = globalThis as unknown as WorkerScope;

let ready: Promise<unknown> | null = null;

function ensureReady(): Promise<unknown> {
  ready ??= init(new URL("minuit2_astro_engine_bg.wasm", scope.location.href));
  return ready;
}

scope.onmessage = (event) => {
  const request = event.data;
  void (async () => {
    try {
      await ensureReady();
      if (request.type === "cases") {
        scope.postMessage({
          id: request.id,
          ok: true,
          names: JSON.parse(case_names()),
        });
        return;
      }
      const started = performance.now();
      const json = fit_case(
        request.caseId,
        request.starts === null ? undefined : new Float64Array(request.starts),
        request.fixed === null
          ? undefined
          : new Uint8Array(request.fixed.map((flag) => (flag ? 1 : 0))),
        request.strategy,
      );
      scope.postMessage({
        id: request.id,
        ok: true,
        result: JSON.parse(json),
        ms: performance.now() - started,
      });
    } catch (error) {
      scope.postMessage({
        id: request.id,
        ok: false,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  })();
};
