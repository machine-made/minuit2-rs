/** Sample a time-series orbit densely enough to resolve every cycle. */
export function radialVelocityTimeXs(xs: number[], period: number): number[] {
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const count = Math.max(2, Math.ceil(((maxX - minX) / period) * 16) + 1);
  return Array.from(
    { length: count },
    (_, idx) => minX + (idx / (count - 1)) * (maxX - minX),
  );
}
