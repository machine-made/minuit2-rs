// SPDX-License-Identifier: LGPL-2.1-or-later
//! Runs the tests of the source that the five astronomy examples share.
//!
//! Cargo does not run tests inside examples, so this package includes that source.

#[cfg(test)]
#[path = "mod.rs"]
mod astro_shared;
#[cfg(test)]
#[expect(dead_code, reason = "`run` writes the reference files")]
mod fit;
