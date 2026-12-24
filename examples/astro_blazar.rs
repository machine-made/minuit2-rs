// SPDX-License-Identifier: LGPL-2.1-or-later
//! Native reference fit for the 3C 454.3 gamma-ray spectrum.
#[path = "astro_shared/mod.rs"]
mod astro_shared;
#[path = "astro_shared/fit.rs"]
mod fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    fit::run(astro_shared::Case::Blazar)
}
