// Web Worker entry: owns the WebAssembly engine so fits never block the
// page. The worker is built as its own bundle entry and loaded by name
// (`/worker.js`); the wasm file sits beside it in the output folder.

import init, {
  case_names,
  contour_pair,
  fit_case,
  model_curve,
  profile_param,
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

interface ProfileRequest {
  id: number;
  type: "profile";
  caseId: string;
  values: number[];
  fixed: boolean[];
  paramIndex: number;
  lo: number;
  hi: number;
  nPoints: number;
}

interface ContourRequest {
  id: number;
  type: "contour";
  caseId: string;
  values: number[];
  fixed: boolean[];
  strategy: number;
  axisX: number;
  axisY: number;
  nPoints: number;
}

interface CurveRequest {
  id: number;
  type: "curve";
  caseId: string;
  values: number[];
  xs: number[];
  instrument: number;
}

type Request =
  FitRequest | CasesRequest | ProfileRequest | ContourRequest | CurveRequest;

interface WorkerScope {
  location: { href: string };
  onmessage: ((event: { data: Request }) => void) | null;
  postMessage: (message: unknown) => void;
}

const scope = globalThis as unknown as WorkerScope;

let ready: Promise<unknown> | null = null;

function ensureReady(): Promise<unknown> {
  ready ??= init({
    module_or_path: new URL(
      "minuit2_astro_engine_bg.wasm",
      scope.location.href,
    ),
  }).catch((error: unknown) => {
    ready = null;
    throw error;
  });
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
          names: JSON.parse(case_names()) as unknown,
        });
        return;
      }
      if (request.type === "profile") {
        const started = performance.now();
        const json = profile_param(
          request.caseId,
          new Float64Array(request.values),
          new Uint8Array(request.fixed.map((flag) => (flag ? 1 : 0))),
          request.paramIndex,
          request.lo,
          request.hi,
          request.nPoints,
        );
        scope.postMessage({
          id: request.id,
          ok: true,
          profile: JSON.parse(json) as unknown,
          ms: performance.now() - started,
        });
        return;
      }
      if (request.type === "contour") {
        const started = performance.now();
        const json = contour_pair(
          request.caseId,
          new Float64Array(request.values),
          new Uint8Array(request.fixed.map((flag) => (flag ? 1 : 0))),
          request.strategy,
          request.axisX,
          request.axisY,
          request.nPoints,
        );
        scope.postMessage({
          id: request.id,
          ok: true,
          contour: JSON.parse(json) as unknown,
          ms: performance.now() - started,
        });
        return;
      }
      if (request.type === "curve") {
        const ys = model_curve(
          request.caseId,
          new Float64Array(request.values),
          new Float64Array(request.xs),
          request.instrument,
        );
        scope.postMessage({
          id: request.id,
          ok: true,
          ys: Array.from(ys),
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
        result: JSON.parse(json) as unknown,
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
