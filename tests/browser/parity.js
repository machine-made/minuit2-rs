import init, { Fit } from "/__wasm_pkg__/minuit2_wasm.js";

const quadratic2 = (p) => {
  const dx = p[0] - 1.0;
  const dy = p[1] + 2.0;
  return dx * dx + 4.0 * dy * dy + 0.3 * p[0] * p[1];
};
const rosenbrock = (p) => {
  const t1 = p[1] - p[0] * p[0];
  const t2 = 1.0 - p[0];
  return 100.0 * t1 * t1 + t2 * t2;
};
const quadratic3 = (p) => {
  const [x, y, z] = p;
  return (
    x * x +
    10.0 * y * y +
    100.0 * z * z +
    2.0 * x * y +
    4.0 * x * z +
    8.0 * y * z
  );
};
const q3Gradient = (p) => {
  const [x, y, z] = p;
  return [
    2.0 * x + 2.0 * y + 4.0 * z,
    2.0 * x + 20.0 * y + 8.0 * z,
    4.0 * x + 8.0 * y + 200.0 * z,
  ];
};
const q2NoG2 = (p) => {
  const dx = p[0] - 1.0;
  const dy = p[1] + 2.0;
  return dx * dx + dy * dy;
};
const noG2Gradient = (p) => [2.0 * (p[0] - 1.0), 2.0 * (p[1] + 2.0)];

function run(name) {
  let fit;
  const q2 = () => {
    fit = new Fit(quadratic2, 1.0);
    fit.add("x", 0.4, 0.1);
    fit.add("y", -1.0, 0.1);
  };
  if (name.startsWith("quadratic3_")) {
    fit = new Fit(quadratic3, 1.0, q3Gradient);
    fit.add("x", 1.0, 0.1);
    fit.add("y", 2.0, 0.1);
    fit.add("z", 3.0, 0.1);
    fit.fix(0);
  } else if (name.startsWith("rosenbrock2_")) {
    fit = new Fit(rosenbrock, 1.0);
    fit.add("x", 0.0, 0.1);
    fit.add("y", 0.0, 0.1);
    if (name.endsWith("strategy2")) fit.set_strategy(2);
  } else if (name === "quadratic2_no_g2_migrad") {
    fit = new Fit(q2NoG2, 1.0, noG2Gradient);
    fit.set_hessian(() => [2.0, 0.0, 2.0]);
    fit.add("x", 0.4, 0.1);
    fit.add("y", -1.0, 0.1);
  } else if (
    name === "quadratic2_limited_migrad" ||
    name === "quadratic2_scan_p1_limited"
  ) {
    fit = new Fit(quadratic2, 1.0);
    fit.add("x", 0.4, 0.1, 0.0, 2.0);
    fit.add("y", -1.0, 0.1, -3.0, -1.0);
  } else if (name === "quadratic2_lower_limited_migrad") {
    fit = new Fit(quadratic2, 1.0);
    fit.add("x", 0.4, 0.1, 0.0);
    fit.add("y", -1.0, 0.1, -2.5);
  } else if (name === "quadratic2_upper_limited_migrad") {
    fit = new Fit(quadratic2, 1.0);
    fit.add("x", 0.4, 0.1, undefined, 1.8);
    fit.add("y", -1.0, 0.1, undefined, -1.5);
  } else q2();

  let result;
  if (name === "quadratic2_simplex") result = fit.simplex();
  else if (name === "rosenbrock2_minimize") result = fit.minimize();
  else result = fit.migrad();
  if (
    name === "quadratic3_fixx_hesse" ||
    name.startsWith("quadratic2_minos_") ||
    name === "quadratic2_contours_01"
  )
    result = fit.hesse();
  let minos = null;
  let points = null;
  let contour = null;
  if (name === "quadratic2_minos_p0") minos = fit.minos(0);
  if (name === "quadratic2_minos_p1") minos = fit.minos(1);
  if (name === "quadratic2_contours_01") contour = fit.contours(0, 1, 12);
  if (name === "quadratic2_scan_p0") points = fit.scan(0, 60, 0.0, 0.0);
  if (name === "quadratic2_scan_p1_limited") points = fit.scan(1, 60, 0.0, 0.0);
  const plain = {
    valid: result.valid,
    fval: result.fval,
    edm: result.edm,
    nfcn: result.nfcn,
    params: Array.from(result.params),
    errors: Array.from(result.errors),
    covariance: result.covariance?.map((row) => Array.from(row)) ?? null,
    minos: minos && {
      valid: minos.valid,
      parameter: minos.parameter,
      lower: minos.lower,
      upper: minos.upper,
      nfcn: minos.nfcn,
    },
    points: points?.map((point) => Array.from(point)) ?? null,
    contour: contour && {
      points: contour.points.map((point) => Array.from(point)),
      xMinosValid: contour.xMinosValid,
      yMinosValid: contour.yMinosValid,
    },
  };
  fit.free();
  return plain;
}

const names = [
  "quadratic3_fixx_migrad",
  "quadratic3_fixx_hesse",
  "rosenbrock2_migrad",
  "quadratic2_minos_p0",
  "quadratic2_minos_p1",
  "quadratic2_simplex",
  "rosenbrock2_minimize",
  "quadratic2_limited_migrad",
  "quadratic2_lower_limited_migrad",
  "quadratic2_upper_limited_migrad",
  "rosenbrock2_migrad_strategy2",
  "quadratic2_scan_p0",
  "quadratic2_scan_p1_limited",
  "quadratic2_contours_01",
  "quadratic2_no_g2_migrad",
];
function expectError(label, action, expected) {
  try {
    action();
  } catch (error) {
    if (String(error).includes(expected)) return;
    throw new Error(`${label}: expected ${expected}, got ${error}`, {
      cause: error,
    });
  }
  throw new Error(`${label}: no error`);
}
function checkCallbacks() {
  const cost = (p) => p[0] * p[0] + p[1] * p[1];
  const gradient = new Fit(cost, 1, () => [0]);
  gradient.add("x", 1, 0.1);
  gradient.add("y", 1, 0.1);
  expectError(
    "short gradient",
    () => gradient.migrad(),
    "gradient must return 2 numbers; got 1",
  );
  expectError(
    "reused fit",
    () => gradient.migrad(),
    "gradient must return 2 numbers; got 1",
  );
  gradient.free();

  const hessian = new Fit(cost, 1, () => [0, 0]);
  hessian.set_hessian(() => [1]);
  hessian.add("x", 1, 0.1);
  hessian.add("y", 1, 0.1);
  expectError(
    "short Hessian",
    () => hessian.migrad(),
    "hessian must return 3 numbers; got 1",
  );
  hessian.free();

  let calls = 0;
  const throwing = new Fit(() => {
    throw new Error(`boom ${++calls}`);
  }, 1);
  throwing.add("x", 1, 0.1);
  expectError("throwing cost", () => throwing.migrad(), "boom 1");
  throwing.free();
  if (calls !== 1) throw new Error(`throwing cost was called ${calls} times`);

  // A scan ends at the first error. This grid is too long to walk to its end.
  let broken = false;
  calls = 0;
  const scan = new Fit((p) => {
    calls++;
    if (broken) throw new Error("scan boom");
    return p[0] * p[0];
  }, 1);
  scan.add("x", 1, 0.1);
  scan.migrad();
  broken = true;
  calls = 0;
  expectError(
    "throwing scan",
    () => scan.scan(0, 4_000_000_000, -1, 1),
    "scan boom",
  );
  if (calls !== 1) throw new Error(`throwing scan was called ${calls} times`);
  broken = false;
  if (scan.scan(0, 10, -1, 1).length !== 11)
    throw new Error("Fit not usable after a failed scan");
  scan.free();

  // An exception while a derivative result is converted reaches the caller,
  // and the Fit stays usable.
  let badGradient = true;
  const bigint = new Fit(cost, 1, (p) =>
    badGradient ? [1n, 2n] : [2 * p[0], 2 * p[1]],
  );
  bigint.add("x", 1, 0.1);
  bigint.add("y", 1, 0.1);
  expectError("BigInt gradient", () => bigint.migrad(), "BigInt");
  badGradient = false;
  if (!bigint.migrad().valid)
    throw new Error("Fit not usable after a BigInt gradient");
  bigint.free();

  let badHessian = true;
  const bigintHessian = new Fit(cost, 1, (p) => [2 * p[0], 2 * p[1]]);
  bigintHessian.set_hessian(() => (badHessian ? [1n, 2n, 3n] : [2, 0, 2]));
  bigintHessian.add("x", 1, 0.1);
  bigintHessian.add("y", 1, 0.1);
  expectError("BigInt Hessian", () => bigintHessian.migrad(), "BigInt");
  badHessian = false;
  if (!bigintHessian.migrad().valid)
    throw new Error("Fit not usable after a BigInt Hessian");
  bigintHessian.free();

  // A cost function that returns a non-number is an error. A returned NaN is a number.
  let answer = "1";
  const text = new Fit(
    (p) => (typeof answer === "function" ? answer(p) : answer),
    1,
  );
  text.add("x", 1, 0.1);
  expectError(
    "string cost",
    () => text.migrad(),
    "cost function must return a number",
  );
  answer = undefined;
  expectError(
    "undefined cost",
    () => text.migrad(),
    "cost function must return a number",
  );
  // A fit that has thrown can be used again once the callback returns a number.
  answer = (p) => (p[0] - 2) ** 2;
  if (!text.migrad().valid)
    throw new Error("Fit not usable after an undefined cost");
  text.free();
  const nan = new Fit(() => NaN, 1);
  nan.add("x", 1, 0.1);
  if (nan.migrad().valid) throw new Error("a NaN cost gave a valid minimum");
  nan.free();
  return 9;
}
try {
  await init();
  const results = Object.fromEntries(names.map((name) => [name, run(name)]));
  const callbackChecks = checkCallbacks();
  document.querySelector("#result").textContent = JSON.stringify(
    { results, callbackChecks },
    (k, v) => (Object.is(v, -0) ? "NEGZERO" : v),
  );
} catch (error) {
  document.querySelector("#result").textContent = JSON.stringify({
    error: String(error),
    stack: error?.stack,
  });
}
