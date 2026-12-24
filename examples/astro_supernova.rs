// SPDX-License-Identifier: LGPL-2.1-or-later
//! Native reference fit for the Pantheon+ Hubble diagram.
#[path = "astro_shared/mod.rs"]
mod astro_shared;
#[path = "astro_shared/fit.rs"]
mod fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    fit::run(astro_shared::Case::Supernova)
}
