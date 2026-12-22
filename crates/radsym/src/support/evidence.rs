//! Support evidence types.
//!
//! [`SupportEvidence`] holds the summary statistics extracted from an annular
//! region around a hypothesis.

use crate::core::scalar::Scalar;

/// Extracted local evidence around a hypothesis.
///
/// Produced by annulus sampling functions and consumed by scoring functions.
#[derive(Debug, Clone)]
pub(crate) struct SupportEvidence {
    /// Number of valid samples (with non-negligible gradient).
    pub sample_count: usize,
    /// Mean absolute radial alignment across all samples. Range `[0, 1]`.
    pub mean_gradient_alignment: Scalar,
}
