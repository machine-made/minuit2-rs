/** Points of a transit curve: ingress and egress need a fine grid. */
export const TRANSIT_CURVE_POINTS = 640;

/**
 * Points of a contour. The drawn line then stays within about one pixel of
 * the exact one, or two at a sharp tip. A refit costs far more for the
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

/** Sample a time-series orbit densely enough to resolve every cycle. */
export function radialVelocityTimeXs(xs: number[], period: number): number[] {
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const count = Math.max(2, Math.ceil(((maxX - minX) / period) * 32) + 1);
  return Array.from(
    { length: count },
    (_, idx) => minX + (idx / (count - 1)) * (maxX - minX),
  );
}
