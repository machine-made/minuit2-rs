import { useState } from "react";
import { sig } from "../format.ts";
import type { FitResult } from "../types.ts";

function correlation(result: FitResult, i: number, j: number): number | null {
  const cov = result.covariance;
  if (cov === null) return null;
  const cij = cov[i]?.[j] ?? null;
  const cii = cov[i]?.[i] ?? null;
  const cjj = cov[j]?.[j] ?? null;
  if (cij === null || cii === null || cjj === null || cii <= 0 || cjj <= 0) {
    return null;
  }
  return cij / Math.sqrt(cii * cjj);
}

function shortParam(name: string): string {
  const map: Record<string, string> = {
    amplitude: "amp",
    index: "idx",
    curvature: "curv",
    inverse_cutoff: "1/Ec",
    radius_ratio: "Rp/R★",
    impact_parameter: "b",
    a_over_r: "a/R★",
    baseline: "base",
    mass_to_light: "Y★",
    halo_density_1e7: "ρ₀",
    halo_scale_kpc: "r₀",
    omega_m: "Ωm",
    w: "w",
    absolute_magnitude: "M",
    period_days: "P",
    amplitude_m_s: "K",
    eccentricity: "e",
    omega_rad: "ω",
    mean_anomaly_rad: "M₀",
    zero_point_m_s: "γ",
    hires_offset_m_s: "Δ_H",
  };
  return map[name] ?? name.slice(0, 5);
}

export function CorrelationMatrix({ result }: { result: FitResult }) {
  const [hovered, setHovered] = useState<[number, number] | null>(null);
  const names = result.parameters.map((param) => param.name);
  const compact = names.length > 4;
  const labelOf = (i: number, j: number) => {
    const value = correlation(result, i, j);
    return `${names[i]} vs ${names[j]}: ${value === null ? "fixed" : value.toFixed(4)}`;
  };

  return (
    <div>
      <div className="overflow-x-auto">
        <table
          className={`heatmap w-full border-separate font-mono tabular-nums ${
            compact
              ? "border-spacing-0.5 text-[11px]"
              : "border-spacing-1 text-xs"
          }`}
          aria-label="HESSE correlation matrix"
        >
          <thead>
            <tr>
              <th className="p-0.5" />
              {names.map((name) => (
                <th
                  key={name}
                  title={name}
                  className={`${compact ? "px-1 py-0.5" : "px-1.5 py-1"} text-center font-medium text-slate-300`}
                >
                  {shortParam(name)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {names.map((name, i) => (
              <tr key={name}>
                <th
                  title={name}
                  className={`${compact ? "px-1 py-0.5" : "px-1.5 py-1"} text-left font-medium text-slate-300 whitespace-nowrap`}
                >
                  {shortParam(name)}
                </th>
                {names.map((other, j) => {
                  const value = correlation(result, i, j);
                  const magnitude = value === null ? 0 : Math.abs(value);
                  const background =
                    value === null
                      ? "rgba(15, 23, 42, 0.9)"
                      : value >= 0
                        ? `rgba(14, 116, 144, ${(0.14 + magnitude * 0.52).toFixed(3)})`
                        : `rgba(190, 18, 60, ${(0.14 + magnitude * 0.52).toFixed(3)})`;
                  return (
                    <td
                      key={other}
                      style={{ backgroundColor: background }}
                      title={labelOf(i, j)}
                      tabIndex={0}
                      onMouseEnter={() => setHovered([i, j])}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered([i, j])}
                      onBlur={() => setHovered(null)}
                      className={`rounded border border-slate-800/80 text-center text-slate-50 ${
                        compact ? "px-1 py-1" : "min-w-[38px] px-1.5 py-1.5"
                      }`}
                    >
                      {value === null ? "—" : sig(value, 2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-2 min-h-[18px] font-mono text-xs text-slate-300">
        {hovered ? (
          labelOf(...hovered)
        ) : (
          <span className="text-slate-400">
            Hover or focus a cell to inspect exact HESSE correlation ρ(i, j).
          </span>
        )}
      </div>
    </div>
  );
}
