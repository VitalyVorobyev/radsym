//! Iterative circle refinement.
//!
//! Refines a circle hypothesis (center + radius) using gradient evidence
//! from an annular region. Each iteration updates the center via the
//! radial-center method and re-estimates the radius from the peak of the mean
//! radial gradient.

use nalgebra::Vector3;

use crate::core::coords::PixelCoord;
use crate::core::error::Result;
use crate::core::geometry::Circle;
use crate::core::gradient::GradientField;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;
use crate::support::radial_profile::peak_radius;

use super::contour::fit_contour;
use super::radial_center::radial_center_in_annulus;
use super::result::{RefinementResult, RefinementStatus, Uncertainty};

/// Smallest half-width of the annulus used by the center fit, in pixels: room
/// for the edge itself (about 3 px after the gradient operator) plus an initial
/// center error, for circles too small for the fractional margin.
const MIN_ANNULUS_HALF_WIDTH: Scalar = 3.0;

/// Configuration for iterative circle refinement.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct CircleRefineConfig {
    /// Maximum number of refinement iterations; must be at least 1.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_iterations: usize,
    /// Convergence tolerance: stop when both the center and the radius
    /// move by less than this (pixels); must be greater than 0.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub convergence_tol: Scalar,
    /// Maximum allowed total center drift as a fraction of the initial radius;
    /// must be greater than 0.
    ///
    /// If the refined center moves farther than `max_center_drift * radius`
    /// from the initial center, refinement stops with [`RefinementStatus::OutOfBounds`].
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    pub max_center_drift: Scalar,
    /// Advanced acquisition and sampling knobs.
    pub advanced: CircleRefineAdvanced,
}

/// Advanced tuning knobs for [`CircleRefineConfig`].
///
/// These fields control the radius measurement and the radial-center sub-step. Most
/// callers should leave them at their defaults; they are split out of the
/// stable [`CircleRefineConfig`] surface so the common config reads as user
/// intent rather than algorithm internals.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct CircleRefineAdvanced {
    /// Fractional annulus margin around the hypothesized radius; must be
    /// greater than 0. E.g., 0.3 searches the radius from `0.7*r` to `1.3*r` of
    /// the initial `r`. The center is first fitted to that same band, then to one
    /// half as wide around the current `r`.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    pub annulus_margin: Scalar,
    /// Minimum gradient magnitude in the center fit; must be at least 0.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub gradient_threshold: Scalar,
    /// Number of angles at which the radius is measured; 4 to 4096.
    #[cfg_attr(feature = "schemars", schemars(range(min = 4, max = 4096)))]
    pub num_angular_samples: usize,
}

impl CircleRefineAdvanced {
    /// Validate advanced configuration parameters.
    pub fn validate(&self) -> crate::core::error::Result<()> {
        use crate::core::validate::{count_in, non_negative, positive};
        positive(self.annulus_margin, "annulus_margin must be finite and > 0")?;
        non_negative(
            self.gradient_threshold,
            "gradient_threshold must be finite and >= 0",
        )?;
        count_in(
            self.num_angular_samples,
            4..=4096,
            "num_angular_samples must be in 4..=4096",
        )
    }
}

impl Default for CircleRefineAdvanced {
    fn default() -> Self {
        Self {
            annulus_margin: 0.3,
            gradient_threshold: 1e-4,
            num_angular_samples: 64,
        }
    }
}

impl CircleRefineConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> crate::core::error::Result<()> {
        use crate::core::validate::{count_in, positive};
        count_in(
            self.max_iterations,
            1..=1000,
            "max_iterations must be in 1..=1000",
        )?;
        positive(
            self.convergence_tol,
            "convergence_tol must be finite and > 0",
        )?;
        positive(
            self.max_center_drift,
            "max_center_drift must be finite and > 0",
        )?;
        self.advanced.validate()
    }
}

impl Default for CircleRefineConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            convergence_tol: 0.1,
            max_center_drift: 0.5,
            advanced: CircleRefineAdvanced::default(),
        }
    }
}

/// Iteratively refine a circle hypothesis.
///
/// Each iteration:
/// 1. Refines the center by a radial-center fit
///    ([Parthasarathy 2012](super::radial_center)) over the annulus around the
///    current circle, half as wide from the second iteration on.
/// 2. Moves the radius to the peak of the mean signed radial gradient within
///    `annulus_margin` of the initial radius.
///
/// If several concentric edges lie within that margin the strongest one wins.
/// The status is [`RefinementStatus::Converged`] once both the center and the
/// radius move by less than `convergence_tol`, and
/// [`RefinementStatus::Degenerate`] if the annulus holds no circular edge.
///
/// # Example
///
/// ```rust
/// use radsym::{ImageView, Circle, PixelCoord, sobel_gradient, refine_circle};
/// use radsym::refine::circle::CircleRefineConfig;
///
/// let size = 64usize;
/// let mut data = vec![0u8; size * size];
/// for y in 0..size {
///     for x in 0..size {
///         let dx = x as f32 - 32.0;
///         let dy = y as f32 - 32.0;
///         if (dx * dx + dy * dy).sqrt() <= 10.0 { data[y * size + x] = 255; }
///     }
/// }
/// let image = ImageView::from_slice(&data, size, size).unwrap();
/// let grad = sobel_gradient(&image).unwrap();
/// let circle = Circle::new(PixelCoord::new(33.0, 33.0), 10.0);
/// let result = refine_circle(&grad, &circle, &CircleRefineConfig::default()).unwrap();
/// let dx = result.hypothesis.center.x - 32.0;
/// let dy = result.hypothesis.center.y - 32.0;
/// assert!((dx * dx + dy * dy).sqrt() < 0.1, "refined center should be near (32, 32)");
/// ```
pub fn refine_circle(
    gradient: &GradientField,
    initial: &Circle,
    config: &CircleRefineConfig,
) -> Result<RefinementResult<Circle>> {
    refine_circle_with_polarity(gradient, initial, Polarity::Both, config)
}

/// [`refine_circle`] restricted to edges of the given polarity.
pub(crate) fn refine_circle_with_polarity(
    gradient: &GradientField,
    initial: &Circle,
    polarity: Polarity,
    config: &CircleRefineConfig,
) -> Result<RefinementResult<Circle>> {
    config.validate()?;
    let advanced = &config.advanced;
    let max_drift = config.max_center_drift * initial.radius;
    let radius_range = (
        (initial.radius * (1.0 - advanced.annulus_margin)).max(1.0),
        initial.radius * (1.0 + advanced.annulus_margin),
    );
    let Circle {
        mut center,
        mut radius,
    } = *initial;
    let mut residual = 0.0;
    let stopped = |center, radius, status, residual, iterations| {
        Ok(RefinementResult {
            hypothesis: Circle::new(center, radius),
            status,
            residual,
            iterations,
            uncertainty: None,
        })
    };

    for iter in 0..config.max_iterations {
        // Step 1: Refine center
        // The first band has to reach the edge from the initial radius; once the
        // radius is known a narrower one leaves out neighboring structure.
        let margin = if iter == 0 { 1.0 } else { 0.5 } * advanced.annulus_margin;
        let half_width = (radius * margin).max(MIN_ANNULUS_HALF_WIDTH);
        let fit = radial_center_in_annulus(
            gradient,
            center,
            ((radius - half_width).max(0.0), radius + half_width),
            advanced.gradient_threshold,
        );
        if fit.status != RefinementStatus::Converged {
            return stopped(center, radius, fit.status, fit.residual, iter);
        }
        let new_center = fit.hypothesis;

        // Guard: total drift from the initial center must stay bounded.
        let total_drift = ((new_center.x - initial.center.x).powi(2)
            + (new_center.y - initial.center.y).powi(2))
        .sqrt();
        if total_drift > max_drift {
            let status = RefinementStatus::OutOfBounds;
            return stopped(center, radius, status, total_drift, iter);
        }

        // Step 2: Re-estimate radius from gradient evidence
        let Some(new_radius) = peak_radius(
            gradient,
            new_center,
            radius_range,
            polarity,
            advanced.num_angular_samples,
        ) else {
            let status = RefinementStatus::Degenerate;
            return stopped(center, radius, status, fit.residual, iter);
        };

        // Check convergence
        residual = fit.residual;
        let radius_shift = (new_radius - radius).abs();
        center = new_center;
        radius = new_radius;
        if residual < config.convergence_tol && radius_shift < config.convergence_tol {
            let Some((circle, uncertainty)) =
                fit_circle_contour(gradient, &Circle::new(center, radius))
            else {
                let status = RefinementStatus::Degenerate;
                return stopped(center, radius, status, residual, iter + 1);
            };
            return Ok(RefinementResult {
                hypothesis: circle,
                status: RefinementStatus::Converged,
                residual,
                iterations: iter + 1,
                uncertainty: Some(uncertainty),
            });
        }
    }

    let status = RefinementStatus::MaxIterations;
    stopped(center, radius, status, residual, config.max_iterations)
}

/// Fit the circle to its whole edge.
fn fit_circle_contour(gradient: &GradientField, circle: &Circle) -> Option<(Circle, Uncertainty)> {
    let start = Vector3::new(circle.center.x, circle.center.y, circle.radius).cast::<f64>();
    let fit = fit_contour(gradient, start, Vector3::repeat(1.0), |p, [cos, sin]| {
        Some([p[0] + p[2] * cos, p[1] + p[2] * sin])
    })?;
    let p = fit.params.cast::<Scalar>();
    let c = &fit.covariance;
    Some((
        Circle::new(PixelCoord::new(p[0], p[1]), p[2]),
        Uncertainty::new(c.fixed_view::<2, 2>(0, 0).into_owned(), c[(2, 2)]),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;
    use crate::core::image_view::ImageView;

    fn make_ring(size: usize, cx: f32, cy: f32, r_inner: f32, r_outer: f32) -> Vec<u8> {
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let r = (dx * dx + dy * dy).sqrt();
                if r >= r_inner && r <= r_outer {
                    data[y * size + x] = 255;
                }
            }
        }
        data
    }

    #[test]
    fn refine_from_offset_initial() {
        let (cx, cy) = (50.0, 50.0);
        let data = make_ring(100, cx, cy, 18.0, 22.0);
        let image = ImageView::from_slice(&data, 100, 100).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let initial = Circle::new(PixelCoord::new(52.0, 48.0), 19.0);
        for (polarity, true_r) in [(Polarity::Dark, 18.0), (Polarity::Bright, 22.0)] {
            let result = refine_circle_with_polarity(
                &grad,
                &initial,
                polarity,
                &CircleRefineConfig::default(),
            )
            .unwrap();
            assert!(result.converged(), "{:?}", result.status);
            let c = &result.hypothesis;
            let center_err = (c.center.x - cx).hypot(c.center.y - cy);
            assert!(center_err < 0.1, "center error {center_err}");
            assert!(
                (c.radius - true_r).abs() < 0.5,
                "{polarity:?}: {}",
                c.radius
            );
        }
    }

    #[test]
    fn default_config_passes_validation() {
        CircleRefineConfig::default().validate().unwrap();
    }

    #[test]
    fn zero_max_iterations_fails_validation() {
        let config = CircleRefineConfig {
            max_iterations: 0,
            ..CircleRefineConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn zero_convergence_tol_fails_validation() {
        let config = CircleRefineConfig {
            convergence_tol: 0.0,
            ..CircleRefineConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn degenerate_on_empty() {
        let data = vec![0u8; 100 * 100];
        let image = ImageView::from_slice(&data, 100, 100).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let initial = Circle::new(PixelCoord::new(50.0, 50.0), 15.0);
        let result = refine_circle(&grad, &initial, &CircleRefineConfig::default()).unwrap();
        assert_eq!(result.status, RefinementStatus::Degenerate);
    }
}
