import init, { Fit } from '../../target/wasm-pkg/minuit2_wasm.js';

const quadratic2 = p => {
  const dx = p[0] - 1.0;
  const dy = p[1] + 2.0;
  return dx * dx + 4.0 * dy * dy + 0.3 * p[0] * p[1];
};
const rosenbrock = p => {
  const t1 = p[1] - p[0] * p[0];
  const t2 = 1.0 - p[0];
  return 100.0 * t1 * t1 + t2 * t2;
};
const quadratic3 = p => {
  const [x, y, z] = p;
  return x*x + 10.0*y*y + 100.0*z*z + 2.0*x*y + 4.0*x*z + 8.0*y*z;
};
const q3Gradient = p => {
  const [x, y, z] = p;
  return [2.0*x + 2.0*y + 4.0*z, 2.0*x + 20.0*y + 8.0*z, 4.0*x + 8.0*y + 200.0*z];
};
const q2NoG2 = p => {
  const dx = p[0] - 1.0;
  const dy = p[1] + 2.0;
  return dx*dx + dy*dy;
};
const noG2Gradient = p => [2.0*(p[0]-1.0), 2.0*(p[1]+2.0)];

function run(name) {
  let fit;
  const q2 = () => {
    fit = new Fit(quadratic2, 1.0);
    fit.add('x', 0.4, 0.1);
    fit.add('y', -1.0, 0.1);
  };
  if (name.startsWith('quadratic3_')) {
    fit = new Fit(quadratic3, 1.0, q3Gradient);
    fit.add('x', 1.0, 0.1); fit.add('y', 2.0, 0.1); fit.add('z', 3.0, 0.1);
    fit.fix(0);
  } else if (name.startsWith('rosenbrock2_')) {
    fit = new Fit(rosenbrock, 1.0);
    fit.add('x', 0.0, 0.1); fit.add('y', 0.0, 0.1);
    if (name.endsWith('strategy2')) fit.set_strategy(2);
  } else if (name === 'quadratic2_no_g2_migrad') {
    fit = new Fit(q2NoG2, 1.0, noG2Gradient);
    fit.set_hessian(() => [2.0, 0.0, 2.0]);
    fit.add('x', 0.4, 0.1); fit.add('y', -1.0, 0.1);
  } else if (name === 'quadratic2_limited_migrad' || name === 'quadratic2_scan_p1_limited') {
    fit = new Fit(quadratic2, 1.0);
    fit.add('x', 0.4, 0.1, 0.0, 2.0); fit.add('y', -1.0, 0.1, -3.0, -1.0);
  } else if (name === 'quadratic2_lower_limited_migrad') {
    fit = new Fit(quadratic2, 1.0);
    fit.add('x', 0.4, 0.1, 0.0); fit.add('y', -1.0, 0.1, -2.5);
  } else if (name === 'quadratic2_upper_limited_migrad') {
    fit = new Fit(quadratic2, 1.0);
    fit.add('x', 0.4, 0.1, undefined, 1.8); fit.add('y', -1.0, 0.1, undefined, -1.5);
  } else q2();

  let result;
  if (name === 'quadratic2_simplex') result = fit.simplex();
  else if (name === 'rosenbrock2_minimize') result = fit.minimize();
  else result = fit.migrad();
  if (name === 'quadratic3_fixx_hesse' || name.startsWith('quadratic2_minos_') || name === 'quadratic2_contours_01') result = fit.hesse();
  if (name === 'quadratic2_minos_p0') fit.minos(0);
  if (name === 'quadratic2_minos_p1') fit.minos(1);
  if (name === 'quadratic2_contours_01') fit.contours(0, 1, 12);
  if (name === 'quadratic2_scan_p0') fit.scan(0, 61, 0.0, 0.0);
  if (name === 'quadratic2_scan_p1_limited') fit.scan(1, 61, 0.0, 0.0);
  const plain = { valid: result.valid, fval: result.fval, edm: result.edm,
    nfcn: result.nfcn, params: Array.from(result.params), errors: Array.from(result.errors),
    covariance: result.covariance?.map(row => Array.from(row)) ?? null };
  fit.free();
  return plain;
}

const names = [
  'quadratic3_fixx_migrad', 'quadratic3_fixx_hesse', 'rosenbrock2_migrad',
  'quadratic2_minos_p0', 'quadratic2_minos_p1', 'quadratic2_simplex',
  'rosenbrock2_minimize', 'quadratic2_limited_migrad',
  'quadratic2_lower_limited_migrad', 'quadratic2_upper_limited_migrad',
  'rosenbrock2_migrad_strategy2', 'quadratic2_scan_p0',
  'quadratic2_scan_p1_limited', 'quadratic2_contours_01',
  'quadratic2_no_g2_migrad',
];
try {
  await init();
  const results = Object.fromEntries(names.map(name => [name, run(name)]));
  document.querySelector('#result').textContent = JSON.stringify({results});
} catch (error) {
  document.querySelector('#result').textContent = JSON.stringify({error: String(error), stack: error?.stack});
}
