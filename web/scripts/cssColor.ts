// Convert a computed CSS color to sRGB bytes for the contrast audit.

export const cssColorFns = `
function parseCssColor(raw) {
  if (typeof raw !== "string") return null;
  const s = raw.trim();
  let body = s.match(/^rgba?\\((.*)\\)$/i);
  if (body) return parseRgbBody(body[1]);
  body = s.match(/^oklch\\((.*)\\)$/i);
  if (body) return parseOklchBody(body[1]);
  body = s.match(/^oklab\\((.*)\\)$/i);
  if (body) return parseOklabBody(body[1]);
  body = s.match(/^color\\(\\s*srgb\\s+(.*)\\)$/i);
  if (body) return parseSrgbBody(body[1]);
  body = s.match(/^#([0-9a-f]{3,8})$/i);
  if (body) return parseHexBody(body[1]);
  return null;
}

function splitAlpha(body) {
  const parts = body.split("/");
  if (parts.length > 2) return null;
  const alpha = parts.length === 2 ? readAlpha(parts[1].trim()) : 1;
  if (alpha === null) return null;
  return { main: parts[0].trim(), alpha };
}

function readAlpha(token) {
  if (token === "none") return 0;
  if (token.endsWith("%")) {
    const n = Number(token.slice(0, -1));
    if (!Number.isFinite(n)) return null;
    return Math.min(1, Math.max(0, n / 100));
  }
  const n = Number(token);
  if (!Number.isFinite(n)) return null;
  return Math.min(1, Math.max(0, n));
}

function finite(token) {
  const n = Number(token);
  return Number.isFinite(n) ? n : null;
}

function parseRgbBody(body) {
  const slash = body.split("/");
  if (slash.length > 2) return null;
  let alpha = 1;
  let main = body.trim();
  if (slash.length === 2) {
    alpha = readAlpha(slash[1].trim());
    if (alpha === null) return null;
    main = slash[0].trim();
  }
  const tokens = main.includes(",")
    ? main.split(",").map((part) => part.trim()).filter(Boolean)
    : main.split(/\\s+/).filter(Boolean);
  if (tokens.length === 4) {
    if (slash.length === 2) return null;
    alpha = readAlpha(tokens[3]);
    if (alpha === null) return null;
  } else if (tokens.length !== 3) {
    return null;
  }
  const channels = tokens.slice(0, 3).map(readRgbChannel);
  if (channels.some((channel) => channel === null)) return null;
  return [channels[0], channels[1], channels[2], alpha];
}

function readRgbChannel(token) {
  if (token === "none") return 0;
  if (token.endsWith("%")) {
    const n = finite(token.slice(0, -1));
    return n === null ? null : (n / 100) * 255;
  }
  return finite(token);
}

function parseSrgbBody(body) {
  const split = splitAlpha(body);
  if (!split) return null;
  const tokens = split.main.split(/\\s+/).filter(Boolean);
  if (tokens.length !== 3) return null;
  const channels = tokens.map(readUnitChannel);
  if (channels.some((channel) => channel === null)) return null;
  return [
    encodedByte(channels[0]),
    encodedByte(channels[1]),
    encodedByte(channels[2]),
    split.alpha,
  ];
}

function readUnitChannel(token) {
  if (token === "none") return 0;
  if (token.endsWith("%")) {
    const n = finite(token.slice(0, -1));
    return n === null ? null : n / 100;
  }
  return finite(token);
}

function encodedByte(channel) {
  return Math.round(Math.min(1, Math.max(0, channel)) * 255);
}

function parseOklabBody(body) {
  const split = splitAlpha(body);
  if (!split) return null;
  const tokens = split.main.split(/\\s+/).filter(Boolean);
  if (tokens.length !== 3) return null;
  const L = readLightness(tokens[0]);
  const a = readAb(tokens[1]);
  const b = readAb(tokens[2]);
  if (L === null || a === null || b === null) return null;
  const rgb = oklabToSrgb(L, a, b);
  return [rgb[0], rgb[1], rgb[2], split.alpha];
}

function readAb(token) {
  if (token === "none") return 0;
  if (token.endsWith("%")) {
    const n = finite(token.slice(0, -1));
    return n === null ? null : (n / 100) * 0.4;
  }
  return finite(token);
}

function parseOklchBody(body) {
  const split = splitAlpha(body);
  if (!split) return null;
  const tokens = split.main.split(/[\\s,]+/).filter(Boolean);
  if (tokens.length !== 3) return null;
  const L = readLightness(tokens[0]);
  const C = readChroma(tokens[1]);
  const H = readHue(tokens[2]);
  if (L === null || C === null || H === null) return null;
  const rgb = oklchToSrgb(L, C, H);
  return [rgb[0], rgb[1], rgb[2], split.alpha];
}

function readLightness(token) {
  if (token === "none") return 0;
  if (token.endsWith("%")) {
    const n = finite(token.slice(0, -1));
    return n === null ? null : n / 100;
  }
  return finite(token);
}

function readChroma(token) {
  if (token === "none") return 0;
  if (token.endsWith("%")) {
    const n = finite(token.slice(0, -1));
    return n === null ? null : (n / 100) * 0.4;
  }
  return finite(token);
}

function readHue(token) {
  if (token === "none") return 0;
  const match = token.match(
    /^(-?(?:\\d+\\.?\\d*|\\.\\d+)(?:e[+-]?\\d+)?)(deg|rad|grad|turn)?$/i,
  );
  if (!match) return null;
  const n = Number(match[1]);
  const unit = (match[2] || "deg").toLowerCase();
  if (unit === "deg") return n;
  if (unit === "rad") return (n * 180) / Math.PI;
  if (unit === "turn") return n * 360;
  return n * 0.9;
}

function oklchToSrgb(L, C, H) {
  const hue = (H * Math.PI) / 180;
  return oklabToSrgb(L, C * Math.cos(hue), C * Math.sin(hue));
}

function oklabToSrgb(L, a, b) {
  let l = L + 0.3963377774 * a + 0.2158037573 * b;
  let m = L - 0.1055613458 * a - 0.0638541728 * b;
  let s = L - 0.0894841775 * a - 1.291485548 * b;
  l = l * l * l;
  m = m * m * m;
  s = s * s * s;
  return [
    linearByte(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    linearByte(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    linearByte(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}

function linearByte(channel) {
  const clipped = Math.min(1, Math.max(0, channel));
  const encoded =
    clipped <= 0.0031308
      ? 12.92 * clipped
      : 1.055 * Math.pow(clipped, 1 / 2.4) - 0.055;
  return Math.round(Math.min(1, Math.max(0, encoded)) * 255);
}

function parseHexBody(hex) {
  const full =
    hex.length === 3 || hex.length === 4
      ? hex
          .split("")
          .map((digit) => digit + digit)
          .join("")
      : hex;
  if (full.length !== 6 && full.length !== 8) return null;
  const r = Number.parseInt(full.slice(0, 2), 16);
  const g = Number.parseInt(full.slice(2, 4), 16);
  const b = Number.parseInt(full.slice(4, 6), 16);
  const a = full.length === 8 ? Number.parseInt(full.slice(6, 8), 16) / 255 : 1;
  if ([r, g, b, a].some((channel) => !Number.isFinite(channel))) return null;
  return [r, g, b, a];
}
`;

export type Rgba = [number, number, number, number];

type ParseCssColor = (raw: string) => Rgba | null;

function isRgba(value: unknown): value is Rgba {
  if (!Array.isArray(value) || value.length !== 4) return false;
  return value.every(
    (channel) => typeof channel === "number" && Number.isFinite(channel),
  );
}

let compiled: ParseCssColor | undefined;

function loadParser(): ParseCssColor {
  const value: unknown = new Function(
    `${cssColorFns}\nreturn parseCssColor;`,
  )();
  if (typeof value !== "function") {
    throw new Error("CSS color parser did not load.");
  }
  return (raw: string) => {
    const parsed: unknown = value(raw);
    if (parsed === null) return null;
    if (!isRgba(parsed)) {
      throw new Error("CSS color parser returned a non-RGBA value.");
    }
    return parsed;
  };
}

export function parseCssColor(raw: string): Rgba | null {
  if (!compiled) compiled = loadParser();
  return compiled(raw);
}
