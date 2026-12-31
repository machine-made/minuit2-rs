// SPDX-License-Identifier: LGPL-2.1-or-later
//! Runs the tests of the source that the five astronomy examples share.
//!
//! Cargo does not run tests inside examples, so this file includes that source.

#[path = "../examples/astro_shared/mod.rs"]
mod astro_shared;
#[path = "../examples/astro_shared/fit.rs"]
#[expect(dead_code, reason = "`run` writes the reference files")]
mod fit;
