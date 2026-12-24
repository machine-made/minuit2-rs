// Shapes returned by the WebAssembly engine (web/engine/src/lib.rs).
// The first fields mirror the native reference JSON exactly; the rest are
// the browser extras the engine adds.

export interface ParamResult {
  name: string;
  value: number;
  hesse_fresh: number | null;
  minos_lower: number | null;
  minos_upper: number | null;
  minos_valid: boolean;
}

export interface Spec {
  name: string;
  start: number;
  step: number;
  lower: number | null;
  upper: number | null;
  fixed: boolean;
}

export interface FitResult {
  case: string;
  data_points: number;
  chi2: number;
  edm: number;
  valid: boolean;
  nfcn_migrad_hesse: number;
  nfcn_total: number;
  parameters: ParamResult[];
  contour_axes: [number, number];
  contour: number[][];
  trace: number[][];
  model: number[];
  data: number[][];
  covariance: (number | null)[][] | null;
  errors: (number | null)[];
  specs: Spec[];
  /** MIGRAD needed a second run with tolerance 1e-5. */
  wider_limit: boolean;
}

export interface ProfilePoint {
  x: number;
  profile: number | null;
  slice: number | null;
}

export interface ProfileResult {
  param_index: number;
  name: string;
  best: number;
  lower_bound: number | null;
  upper_bound: number | null;
  points: ProfilePoint[];
  slice_points: [number, number | null][];
}

export interface ContourResult {
  axis_x: number;
  axis_y: number;
  points: number[][];
}

export interface NativeReference {
  case: string;
  data_points: number;
  chi2: number;
  edm: number;
  valid: boolean;
  nfcn_migrad_hesse: number;
  nfcn_total: number;
  parameters: ParamResult[];
  contour_axes: [number, number];
  contour: number[][];
}

export interface ParityComparison {
  caseId: string;
  chi2Rel: number;
  chi2Diff: number;
  maxValueRel: number;
  maxSigmaDiff: number;
  maxErrRel: number;
  maxUlp: bigint;
  nfcnWasm: number;
  nfcnNative: number;
  bitIdentical: boolean;
  withinTolerance: boolean;
}
