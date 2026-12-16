// SPDX-License-Identifier: LGPL-2.1-or-later
//! Model functions shared by the native examples and the future browser engine.

use libm::{acos, atan, cos, exp, log, pow, sin, sqrt};

pub struct Datum {
    pub x: f64,
    pub y: f64,
    pub sigma: f64,
    pub extra: [f64; 2],
}

#[allow(dead_code)] // Each native binary selects one case; the browser uses all five.
#[derive(Clone, Copy)]
pub enum Case {
    Blazar,
    Transit,
    Rotation,
    Supernova,
    RadialVelocity,
}

impl Case {
    pub fn name(self) -> &'static str {
        match self {
            Self::Blazar => "blazar",
            Self::Transit => "transit",
            Self::Rotation => "rotation",
            Self::Supernova => "supernova",
            Self::RadialVelocity => "radial_velocity",
        }
    }

    /// Read the vendored table for this case.
    ///
    /// # Errors
    ///
    /// Returns an error when a row is empty, short, or not numeric.
    pub fn data(self) -> Result<Vec<Datum>, String> {
        let csv = match self {
            Self::Blazar => include_str!("../data/astro/blazar/data.csv"),
            Self::Transit => include_str!("../data/astro/transit/data.csv"),
            Self::Rotation => include_str!("../data/astro/rotation/data.csv"),
            Self::Supernova => include_str!("../data/astro/supernova/data.csv"),
            Self::RadialVelocity => include_str!("../data/astro/radial_velocity/data.csv"),
        };
        let mut rows = Vec::new();
        for (offset, line) in csv.lines().skip(1).enumerate() {
            if line.is_empty() {
                continue;
            }
            let row = offset + 2;
            let mut values = Vec::new();
            for field in line.split(',') {
                let value = field
                    .parse::<f64>()
                    .map_err(|_| format!("{} row {row} has a non-numeric field", self.name()))?;
                values.push(value);
            }
            if values.len() < 3 {
                return Err(format!("{} row {row} needs x, y and sigma", self.name()));
            }
            rows.push(Datum {
                x: values[0],
                y: values[1],
                sigma: values[2],
                extra: [
                    values.get(3).copied().unwrap_or(0.0),
                    values.get(4).copied().unwrap_or(0.0),
                ],
            });
        }
        if rows.is_empty() {
            return Err(format!("{} table has no rows", self.name()));
        }
        Ok(rows)
    }

    pub fn predict(self, p: &[f64], datum: &Datum) -> f64 {
        match self {
            Self::Blazar => blazar(p, datum.x),
            Self::Transit => transit(p, datum.x),
            Self::Rotation => rotation(p, datum),
            Self::Supernova => supernova(p, datum.x),
            Self::RadialVelocity => radial_velocity(p, datum),
        }
    }
}

/// Gamma-ray differential flux in 1e-6 ph cm^-2 s^-1 GeV^-1, as a function
/// of energy in `GeV`. The parameters are the normalization before the
/// exponential cutoff (not the flux at 1 `GeV`, which also carries the
/// cutoff factor), the `index`, the log-parabola curvature and the inverse
/// cutoff energy.
pub fn blazar(p: &[f64], energy_gev: f64) -> f64 {
    let log_energy = log(energy_gev);
    p[0] * exp(-p[1] * log_energy - p[2] * log_energy * log_energy - p[3] * energy_gev)
}

// Circle overlap with quadratic limb darkening evaluated at the planet
// center. This small-planet approximation is smooth for numerical HESSE.
fn blocked_light(separation: f64, radius_ratio: f64) -> f64 {
    const U1: f64 = 0.30;
    const U2: f64 = 0.20;
    let area = if separation >= 1.0 + radius_ratio {
        0.0
    } else if separation <= 1.0 - radius_ratio {
        std::f64::consts::PI * radius_ratio * radius_ratio
    } else {
        let planet_angle = acos(
            ((separation * separation + radius_ratio * radius_ratio - 1.0)
                / (2.0 * separation * radius_ratio))
                .clamp(-1.0, 1.0),
        );
        let star_angle = acos(
            ((separation * separation + 1.0 - radius_ratio * radius_ratio) / (2.0 * separation))
                .clamp(-1.0, 1.0),
        );
        let triangle = sqrt(
            ((1.0 + radius_ratio - separation)
                * (separation + radius_ratio - 1.0)
                * (separation + 1.0 - radius_ratio)
                * (separation + 1.0 + radius_ratio))
                .max(0.0),
        );
        radius_ratio * radius_ratio * planet_angle + star_angle - 0.5 * triangle
    };
    let mu = sqrt((1.0 - separation * separation).max(0.0));
    let intensity = 1.0 - U1 * (1.0 - mu) - U2 * (1.0 - mu) * (1.0 - mu);
    area / std::f64::consts::PI * intensity / (1.0 - U1 / 3.0 - U2 / 6.0)
}

/// Phase-folded quadratic limb-darkened transit: radius ratio, impact
/// parameter, scaled semimajor axis, and additive baseline.
pub fn transit(p: &[f64], phase: f64) -> f64 {
    let angle = 2.0 * std::f64::consts::PI * phase;
    let separation = sqrt(pow(p[2] * sin(angle), 2.0) + pow(p[1] * cos(angle), 2.0));
    p[3] - blocked_light(separation, p[0])
}

/// DDO154 baryonic disk plus Burkert halo. Halo density is in 1e7 solar masses per cubic kpc
/// and scale radius is in kpc (Burkert 1995).
pub fn rotation(p: &[f64], datum: &Datum) -> f64 {
    const G: f64 = 4.30091e-6; // kpc (km/s)^2 M_sun^-1
    let radius = datum.x;
    let x = radius / p[2];
    let halo_squared = std::f64::consts::PI * G * p[1] * 1e7 * pow(p[2], 3.0) / radius
        * (log((1.0 + x) * (1.0 + x) * (1.0 + x * x)) - 2.0 * atan(x));
    sqrt(
        (datum.extra[0] * datum.extra[0] + p[0] * datum.extra[1] * datum.extra[1] + halo_squared)
            .max(0.0),
    )
}

/// Flat wCDM apparent magnitude with H0 fixed at 70 km/s/Mpc.
pub fn supernova(p: &[f64], z: f64) -> f64 {
    const C_OVER_H0: f64 = 299_792.458 / 70.0;
    let inv_e = |zz: f64| {
        let zp1 = 1.0 + zz;
        1.0 / sqrt(p[0] * pow(zp1, 3.0) + (1.0 - p[0]) * pow(zp1, 3.0 * (1.0 + p[1])))
    };
    let step = z / 64.0;
    let mut sum = inv_e(0.0) + inv_e(z);
    for i in 1u16..64 {
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * inv_e(f64::from(i) * step);
    }
    let distance_mpc = C_OVER_H0 * (1.0 + z) * step * sum / 3.0;
    5.0 * log(distance_mpc) / log(10.0) + 25.0 + p[2]
}

/// Keplerian velocity: period (days), semi-amplitude (m/s), eccentricity,
/// argument of periastron (rad), mean anomaly at BJD 2450000, zero point
/// for the reference instrument, and a zero-point offset for HIRES
/// measurements (`datum.extra[0]` is 1 for HIRES, 0 otherwise).
pub fn radial_velocity(p: &[f64], datum: &Datum) -> f64 {
    let mean = 2.0 * std::f64::consts::PI * datum.x / p[0] + p[4];
    let mut eccentric_anomaly = mean;
    for _ in 0..12 {
        eccentric_anomaly -= (eccentric_anomaly - p[2] * sin(eccentric_anomaly) - mean)
            / (1.0 - p[2] * cos(eccentric_anomaly));
    }
    let denominator = 1.0 - p[2] * cos(eccentric_anomaly);
    let cos_true = (cos(eccentric_anomaly) - p[2]) / denominator;
    let sin_true = sqrt(1.0 - p[2] * p[2]) * sin(eccentric_anomaly) / denominator;
    p[5] + p[6] * datum.extra[0]
        + p[1] * (cos_true * cos(p[3]) - sin_true * sin(p[3]) + p[2] * cos(p[3]))
}
