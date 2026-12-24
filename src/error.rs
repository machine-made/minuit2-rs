// SPDX-License-Identifier: LGPL-2.1-or-later
//! Errors for requests that cannot be answered.

use std::error::Error;
use std::fmt;

use crate::minimum::FunctionMinimum;

/// Reason why a parameter of a fit cannot be analysed.
///
/// The `try_` methods of [`MnMinos`](crate::MnMinos), [`MnContours`](crate::MnContours)
/// and [`MnScan`](crate::MnScan) return it.
/// # Examples
///
/// ```
/// use minuit2::{MnMigrad, MnMinos, ParameterError};
/// let f = |p: &[f64]| p[0] * p[0];
/// let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize(&f);
/// let error = MnMinos::new(&f, &minimum).try_minos_error(3).unwrap_err();
/// assert_eq!(error, ParameterError::Unknown { index: 3, count: 1 });
/// assert_eq!(
///     error.to_string(),
///     "parameter index 3 is out of range: the fit has 1 parameter(s), use an index below 1"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParameterError {
    /// No parameter has this index.
    Unknown {
        /// Requested external index.
        index: usize,
        /// Number of parameters of the fit.
        count: usize,
    },
    /// The parameter is fixed or constant, so the fit gives it no uncertainty.
    Fixed {
        /// External index of the parameter.
        index: usize,
    },
    /// A contour needs two different parameters.
    Repeated {
        /// External index given for both axes.
        index: usize,
    },
}

impl fmt::Display for ParameterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown { index, count: 0 } => write!(
                f,
                "parameter index {index} is out of range: the fit has no parameters, add one and fit again"
            ),
            Self::Unknown { index, count } => write!(
                f,
                "parameter index {index} is out of range: the fit has {count} parameter(s), use an index below {count}"
            ),
            Self::Fixed { index } => write!(
                f,
                "parameter {index} is fixed and has no uncertainty: release it and fit again, or add a constant as a variable in a new fit"
            ),
            Self::Repeated { index } => write!(
                f,
                "parameter {index} is on both axes: a contour needs two different parameters"
            ),
        }
    }
}

impl Error for ParameterError {}

/// Check that the parameter exists.
pub(crate) fn check_known(minimum: &FunctionMinimum, index: usize) -> Result<(), ParameterError> {
    let count = minimum.user_state().len();
    if index < count {
        Ok(())
    } else {
        Err(ParameterError::Unknown { index, count })
    }
}

/// Check that the parameter exists and that the fit could move it.
pub(crate) fn check_free(minimum: &FunctionMinimum, index: usize) -> Result<(), ParameterError> {
    check_known(minimum, index)?;
    if minimum.user_state().parameter(index).is_fixed() {
        return Err(ParameterError::Fixed { index });
    }
    Ok(())
}
