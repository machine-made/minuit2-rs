// Number formatting for tickers, tables and axes.

export function sig(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  if (value === 0) {
    return "0";
  }
  const magnitude = Math.abs(value);
  if (magnitude < 1e-3 || magnitude >= 1e5) {
    return value.toExponential(2);
  }
  return String(parseFloat(value.toPrecision(digits)));
}

export function sigSigned(
  value: number | null | undefined,
  digits = 3,
): string {
  const text = sig(value, digits);
  if (text === "—" || text.startsWith("-")) {
    return text;
  }
  return `+${text}`;
}

export function formatSci(value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  return value.toExponential(2);
}

export function formatUlp(ulp: bigint): string {
  return ulp === 0n ? "0 ULP" : `${ulp.toString()} ULP`;
}
