//! Checks shared by the `validate` methods of the configuration types.
//!
//! Every check is written so that NaN fails it.

use std::ops::RangeInclusive;

use super::error::{RadSymError, Result};
use super::scalar::Scalar;

fn check(ok: bool, reason: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(RadSymError::InvalidConfig { reason })
    }
}

/// `value` is finite and greater than 0.
pub(crate) fn positive(value: Scalar, reason: &'static str) -> Result<()> {
    check(value.is_finite() && value > 0.0, reason)
}

/// `value` is finite and at least 0.
pub(crate) fn non_negative(value: Scalar, reason: &'static str) -> Result<()> {
    check(value.is_finite() && value >= 0.0, reason)
}

/// `value` lies in `range`.
pub(crate) fn in_range(
    value: Scalar,
    range: RangeInclusive<Scalar>,
    reason: &'static str,
) -> Result<()> {
    check(range.contains(&value), reason)
}

/// `value` lies in `range`.
pub(crate) fn count_in(
    value: usize,
    range: RangeInclusive<usize>,
    reason: &'static str,
) -> Result<()> {
    check(range.contains(&value), reason)
}
