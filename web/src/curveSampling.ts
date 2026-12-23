/** Points of a transit curve: ingress and egress need a fine grid. */
export const TRANSIT_CURVE_POINTS = 640;

/**
 * Points of a contour, enough for a line without visible corners. A refit costs far more for the
 * transit and the supernovae.
 */
export function contourPointCount(caseId: string): number {
  return caseId === "transit" || caseId === "supernova" ? 64 : 200;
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
 * Times with 32 points on every orbit. Equal steps in the eccentric anomaly
 * put more points where an eccentric orbit moves fast.
 */
export function radialVelocityTimeXs(
  xs: number[],
  period: number,
  eccentricity = 0,
  meanAnomaly = 0,
): number[] {
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const e = Math.max(-0.95, Math.min(0.95, eccentricity));
  const perRadian = period / (2 * Math.PI);
  const step = (2 * Math.PI) / 32;
  const times = [minX];
  // The two anomalies differ by less than one radian.
  const end = maxX / perRadian + meanAnomaly + 1;
  for (let E = minX / perRadian + meanAnomaly - 1; E <= end; E += step) {
    const time = (E - e * Math.sin(E) - meanAnomaly) * perRadian;
    if (time > minX && time < maxX) times.push(time);
  }
  times.push(maxX);
  return times;
}
