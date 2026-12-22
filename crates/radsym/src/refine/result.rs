//! Refinement result types.
//!
//! [`RefinementResult`] wraps a refined hypothesis with convergence status
//! and residual information.

use nalgebra::Matrix2;

use crate::core::scalar::Scalar;

/// Status of a refinement procedure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RefinementStatus {
    /// Converged within the requested tolerance.
    Converged,
    /// Hit the maximum iteration count without converging.
    MaxIterations,
    /// The problem is degenerate (e.g., insufficient gradient evidence).
    Degenerate,
    /// The refined hypothesis moved outside the valid image region.
    OutOfBounds,
}

/// How well the image determines a refined circle or ellipse.
///
/// Estimated from the scatter of the gradient along the contour, so it covers
/// image noise and irregular edges. It does not cover errors common to the whole
/// contour, such as lens distortion. On synthetic discs in white noise the sigmas
/// are within about 20% of the actual errors.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Uncertainty {
    /// Covariance of the center `(x, y)`, in pixels squared.
    pub center_covariance: Matrix2<Scalar>,
    /// Standard deviation of the radius (the mean radius of an ellipse), in pixels.
    pub radius_sigma: Scalar,
}

impl Uncertainty {
    /// Standard deviation of the center along one axis, averaged over directions.
    #[inline]
    pub fn center_sigma(&self) -> Scalar {
        (0.5 * self.center_covariance.trace()).sqrt()
    }

    pub(super) fn new(center: Matrix2<f64>, radius_variance: f64) -> Self {
        Self {
            center_covariance: center.cast(),
            radius_sigma: radius_variance.max(0.0).sqrt() as Scalar,
        }
    }
}

/// Result of a local refinement procedure.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "H: serde::Serialize",
        deserialize = "H: serde::de::DeserializeOwned"
    ))
)]
#[non_exhaustive]
pub struct RefinementResult<H> {
    /// The refined hypothesis.
    pub hypothesis: H,
    /// Convergence status.
    pub status: RefinementStatus,
    /// RMS residual of the final fit (meaning depends on the algorithm).
    pub residual: Scalar,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Uncertainty of the hypothesis. `None` if the final fit to the edge failed
    /// or the algorithm has none (radial center).
    #[cfg_attr(feature = "serde", serde(default))]
    pub uncertainty: Option<Uncertainty>,
}

impl<H> RefinementResult<H> {
    /// Whether refinement converged successfully.
    #[inline]
    pub fn converged(&self) -> bool {
        self.status == RefinementStatus::Converged
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::coords::PixelCoord;

    #[test]
    fn converged_result() {
        let result = RefinementResult {
            hypothesis: PixelCoord::new(10.5, 20.3),
            status: RefinementStatus::Converged,
            residual: 0.01,
            iterations: 3,
            uncertainty: None,
        };
        assert!(result.converged());
    }

    #[test]
    fn degenerate_result() {
        let result = RefinementResult {
            hypothesis: PixelCoord::new(0.0, 0.0),
            status: RefinementStatus::Degenerate,
            residual: 0.0,
            iterations: 0,
            uncertainty: None,
        };
        assert!(!result.converged());
    }
}
