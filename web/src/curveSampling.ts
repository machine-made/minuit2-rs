/** Points of a transit curve: ingress and egress need a fine grid. */
export const TRANSIT_CURVE_POINTS = 640;

/**
 * Points of a contour, enough for a line without visible corners. A refit costs far more for the
 * transit and the supernovae.
 */
export function contourPointCount(caseId: string): number {
  return caseId === "transit" || caseId === "supernova" ? 80 : 200;
}

/** Range of a profile scan: 2.7 HESSE errors to each side, inside the limits. */
export function profileRange(
  value: number,
  sigma: number,
  lower: number | null,
  upper: number | null,
): [number, number] {
  const halfSpan = sigma * 2.7;
  return [
    lower !== null
      ? Math.max(lower + 1e-7, value - halfSpan)
      : value - halfSpan,
    upper !== null
      ? Math.min(upper - 1e-7, value + halfSpan)
      : value + halfSpan,
  ];
}

/**
 * Times with `perOrbit` points on every orbit. No step of the eccentric or
 * of the true anomaly is larger than one part of the orbit. The velocity is a
 * sine of the true anomaly, so the line reaches the peaks of an eccentric orbit.
 */
export function radialVelocityTimeXs(
  xs: number[],
  period: number,
  eccentricity = 0,
  meanAnomaly = 0,
  perOrbit = 32,
): number[] {
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const e = Math.max(-0.95, Math.min(0.95, eccentricity));
  const perRadian = period / (2 * Math.PI);
  const step = (2 * Math.PI) / perOrbit;
  const times = [minX];
  // The two anomalies differ by less than one radian.
  const end = maxX / perRadian + meanAnomaly + 1;
  for (let E = minX / perRadian + meanAnomaly - 1; E <= end;) {
    const time = (E - e * Math.sin(E) - meanAnomaly) * perRadian;
    if (time > minX && time < maxX) times.push(time);
    E += step * Math.min(1, (1 - e * Math.cos(E)) / Math.sqrt(1 - e * e));
  }
  times.push(maxX);
  return times;
}

/**
 * Where to evaluate the model for the line of the main chart. The rotation
 * curve has none: its gas and disk speeds exist only at the data points.
 */
export function curveXs(
  caseId: string,
  dataXs: number[],
  values: number[],
  phaseFolded: boolean,
): number[] | null {
  if (caseId === "rotation") return null;
  if (caseId === "radial_velocity") {
    const period = values[0] ?? 4.23;
    return radialVelocityTimeXs(
      phaseFolded ? [0, period] : dataXs,
      period,
      values[2],
      values[4],
      phaseFolded ? 180 : undefined,
    );
  }
  const xs = dataXs.filter((x) => Number.isFinite(x));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const count = caseId === "transit" ? TRANSIT_CURVE_POINTS : 160;
  if (caseId === "blazar" || caseId === "supernova") {
    const logLo = Math.log(minX);
    const logHi = Math.log(maxX);
    return Array.from({ length: count }, (_, idx) =>
      Math.exp(logLo + (idx / (count - 1)) * (logHi - logLo)),
    );
  }
  return Array.from(
    { length: count },
    (_, idx) => minX + (idx / (count - 1)) * (maxX - minX),
  );
}
