//! Support scoring for circle and ellipse hypotheses.
//!
//! The scoring functions quantify how strongly local image evidence supports a
//! given geometric hypothesis. They return a compact [`SupportScore`] carrying
//! only the headline `total`; their `_detailed` variants return a
//! [`SupportScoreBreakdown`] that exposes the individual evidence components.
//!
//! The score measures gradient *direction* only, not edge strength or polarity.
//! Random directions already align by `2/π` on average, so circles in pure noise
//! score 0.58 to 0.76 where a clean disc scores about 0.99.

use crate::core::coords::PixelCoord;
use crate::core::geometry::{Circle, Ellipse};
use crate::core::gradient::GradientField;
use crate::core::homography::Homography;
use crate::core::scalar::Scalar;
use nalgebra::Vector2;

use super::annulus::{AnnulusSamplingConfig, sample_annulus, sample_elliptical_annulus};
use super::coverage::{angular_coverage, ellipse_angular_coverage};

/// Compact support score carrying only the headline `total`.
///
/// This is the minimal result-tier score: it answers "how well does the
/// evidence support this hypothesis?" with a single number in `[0, 1]`. The
/// scoring functions ([`score_circle_support`], [`score_ellipse_support`],
/// [`score_rectified_circle_support`]) return it; their `_detailed` variants
/// return the [`SupportScoreBreakdown`], which exposes the individual evidence
/// components and converts into this type via `From`. The pipeline stores a
/// `SupportScore` on each result and carries the full breakdown in its
/// diagnostics channel.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SupportScore {
    /// Combined total score in `[0, 1]`.
    pub total: Scalar,
}

/// Detailed component breakdown of a support score.
///
/// This is the evidence-rich counterpart of [`SupportScore`]: it exposes the
/// individual evidence components that combine into the headline `total`. The
/// scoring functions ([`score_circle_support`], [`score_ellipse_support`],
/// [`score_rectified_circle_support`]) return this type; the compact
/// [`SupportScore`] is obtained via [`SupportScoreBreakdown::score`] or the
/// `From` impl.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SupportScoreBreakdown {
    /// Combined total score in `[0, 1]`.
    pub total: Scalar,
    /// Ring-like support strength (gradient alignment).
    pub ringness: Scalar,
    /// Angular coverage fraction in `[0, 1]`.
    pub angular_coverage: Scalar,
    /// True if the evidence is degenerate (insufficient samples).
    pub is_degenerate: bool,
}

impl SupportScoreBreakdown {
    /// Reduce this breakdown to the compact headline [`SupportScore`].
    pub fn score(&self) -> SupportScore {
        SupportScore { total: self.total }
    }
}

impl From<SupportScoreBreakdown> for SupportScore {
    fn from(breakdown: SupportScoreBreakdown) -> Self {
        SupportScore {
            total: breakdown.total,
        }
    }
}

/// Configuration for support scoring.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ScoringConfig {
    /// Annulus sampling configuration.
    pub sampling: AnnulusSamplingConfig,
    /// How much wider than the hypothesized radius to sample (as a fraction);
    /// must be greater than 0.
    /// E.g., 0.3 means sample from `0.7*r` to `1.3*r`.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    pub annulus_margin: Scalar,
    /// Minimum number of valid gradient samples; a candidate with fewer is
    /// flagged degenerate and rejected. Must be at least 1.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub min_samples: usize,
    /// Weight of the ringness (gradient alignment) component in the total
    /// score; must be at least 0. The total is clamped to `[0, 1]`.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub weight_ringness: Scalar,
    /// Weight of the angular coverage component in the total score; must be
    /// at least 0. The total is clamped to `[0, 1]`.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub weight_coverage: Scalar,
}

impl ScoringConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> crate::core::error::Result<()> {
        use crate::core::error::RadSymError;
        if self.annulus_margin <= 0.0 {
            return Err(RadSymError::InvalidConfig {
                reason: "annulus_margin must be > 0.0",
            });
        }
        if self.min_samples == 0 {
            return Err(RadSymError::InvalidConfig {
                reason: "min_samples must be > 0",
            });
        }
        if self.weight_ringness < 0.0 {
            return Err(RadSymError::InvalidConfig {
                reason: "weight_ringness must be >= 0.0",
            });
        }
        if self.weight_coverage < 0.0 {
            return Err(RadSymError::InvalidConfig {
                reason: "weight_coverage must be >= 0.0",
            });
        }
        Ok(())
    }
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            sampling: AnnulusSamplingConfig::default(),
            annulus_margin: 0.3,
            min_samples: 8,
            weight_ringness: 0.6,
            weight_coverage: 0.4,
        }
    }
}

/// Score how strongly the local image evidence supports a circle hypothesis.
///
/// Returns the compact [`SupportScore`] (the headline `total`), nameable from
/// the crate root. For the full evidence breakdown — ringness, angular
/// coverage, and the degeneracy flag — use [`score_circle_support_detailed`].
///
/// # Example
///
/// ```rust
/// use radsym::{ImageView, Circle, ScoringConfig, sobel_gradient};
/// use radsym::support::score::score_circle_support;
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
/// let circle = Circle::new(radsym::PixelCoord::new(32.0, 32.0), 10.0);
/// let score = score_circle_support(&grad, &circle, &ScoringConfig::default());
/// assert!(score.total > 0.0);
/// ```
pub fn score_circle_support(
    gradient: &GradientField,
    circle: &Circle,
    config: &ScoringConfig,
) -> SupportScore {
    score_circle_support_detailed(gradient, circle, config).score()
}

/// Score a circle hypothesis, returning the full evidence
/// [`SupportScoreBreakdown`] (Diagnostic tier).
///
/// The evidence-rich counterpart of [`score_circle_support`]: exposes
/// `ringness`, `angular_coverage`, and the `is_degenerate` flag alongside the
/// headline `total`.
pub fn score_circle_support_detailed(
    gradient: &GradientField,
    circle: &Circle,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    let inner_r = circle.radius * (1.0 - config.annulus_margin);
    let outer_r = circle.radius * (1.0 + config.annulus_margin);

    let evidence = sample_annulus(
        gradient,
        circle.center,
        inner_r.max(1.0),
        outer_r,
        &config.sampling,
    );

    let is_degenerate = evidence.sample_count < config.min_samples;
    let ringness = evidence.mean_gradient_alignment;

    let cov = angular_coverage(
        gradient,
        circle.center,
        circle.radius,
        0.5,
        config.sampling.num_angular_samples,
    );

    let total = if is_degenerate {
        0.0
    } else {
        (config.weight_ringness * ringness + config.weight_coverage * cov).clamp(0.0, 1.0)
    };

    SupportScoreBreakdown {
        total,
        ringness,

        angular_coverage: cov,
        is_degenerate,
    }
}

/// Score how strongly the local image evidence supports an ellipse hypothesis.
///
/// Returns the compact [`SupportScore`]. For the full evidence breakdown use
/// [`score_ellipse_support_detailed`].
pub fn score_ellipse_support(
    gradient: &GradientField,
    ellipse: &Ellipse,
    config: &ScoringConfig,
) -> SupportScore {
    score_ellipse_support_detailed(gradient, ellipse, config).score()
}

/// Score an ellipse hypothesis, returning the full evidence
/// [`SupportScoreBreakdown`] (Diagnostic tier).
pub fn score_ellipse_support_detailed(
    gradient: &GradientField,
    ellipse: &Ellipse,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    let inner_scale = 1.0 - config.annulus_margin;
    let outer_scale = 1.0 + config.annulus_margin;

    let evidence = sample_elliptical_annulus(
        gradient,
        ellipse,
        inner_scale.max(0.1),
        outer_scale,
        &config.sampling,
    );

    let is_degenerate = evidence.sample_count < config.min_samples;
    let ringness = evidence.mean_gradient_alignment;

    let cov = ellipse_angular_coverage(gradient, ellipse, 0.5, config.sampling.num_angular_samples);

    let total = if is_degenerate {
        0.0
    } else {
        (config.weight_ringness * ringness + config.weight_coverage * cov).clamp(0.0, 1.0)
    };

    SupportScoreBreakdown {
        total,
        ringness,

        angular_coverage: cov,
        is_degenerate,
    }
}

/// Score support for a rectified-frame circle by sampling in rectified angle
/// and evaluating the pulled-back normal alignment in image space.
///
/// Returns the compact [`SupportScore`]. For the full evidence breakdown use
/// [`score_rectified_circle_support_detailed`].
pub fn score_rectified_circle_support(
    gradient: &GradientField,
    rectified_circle: &Circle,
    homography: &Homography,
    config: &ScoringConfig,
) -> SupportScore {
    score_rectified_circle_support_detailed(gradient, rectified_circle, homography, config).score()
}

/// Score a rectified-frame circle, returning the full evidence
/// [`SupportScoreBreakdown`] (Diagnostic tier).
pub fn score_rectified_circle_support_detailed(
    gradient: &GradientField,
    rectified_circle: &Circle,
    homography: &Homography,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    if rectified_circle.radius <= 1e-6 {
        return SupportScoreBreakdown {
            total: 0.0,
            ringness: 0.0,

            angular_coverage: 0.0,
            is_degenerate: true,
        };
    }

    let gx_view = gradient.gx();
    let gy_view = gradient.gy();
    let inner_radius = rectified_circle.radius * (1.0 - config.annulus_margin);
    let outer_radius = rectified_circle.radius * (1.0 + config.annulus_margin);
    let n_ang = config.sampling.num_angular_samples.max(1);
    let n_rad = config.sampling.num_radial_samples.max(1);
    let mut sample_count = 0usize;
    let mut alignment_sum = 0.0;
    let mut bins = vec![false; n_ang];

    for (ai, bin) in bins.iter_mut().enumerate() {
        let theta = 2.0 * std::f32::consts::PI * ai as Scalar / n_ang as Scalar;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let rectified_normal = Vector2::new(cos_t, sin_t);

        for ri in 0..n_rad {
            let t = if n_rad <= 1 {
                0.5
            } else {
                ri as Scalar / (n_rad - 1) as Scalar
            };
            let radius = inner_radius + t * (outer_radius - inner_radius);
            let rectified_point = PixelCoord::new(
                rectified_circle.center.x + radius * cos_t,
                rectified_circle.center.y + radius * sin_t,
            );
            let Some(image_point) = homography.map_rectified_to_image(rectified_point) else {
                continue;
            };
            let Some(gx) = gx_view.sample(image_point.x, image_point.y) else {
                continue;
            };
            let Some(gy) = gy_view.sample(image_point.x, image_point.y) else {
                continue;
            };
            let gradient_mag = (gx * gx + gy * gy).sqrt();
            if gradient_mag <= 1e-8 {
                continue;
            }
            let Some(image_normal) =
                homography.pullback_rectified_normal_to_image(rectified_point, rectified_normal)
            else {
                continue;
            };
            let normal_mag = image_normal.norm();
            if normal_mag <= 1e-8 {
                continue;
            }

            let alignment =
                ((gx * image_normal[0] + gy * image_normal[1]) / (gradient_mag * normal_mag)).abs();
            alignment_sum += alignment;
            sample_count += 1;
            if alignment > 0.5 {
                *bin = true;
            }
        }
    }

    let is_degenerate = sample_count < config.min_samples;
    let ringness = if sample_count > 0 {
        alignment_sum / sample_count as Scalar
    } else {
        0.0
    };
    let coverage = bins.iter().filter(|&&filled| filled).count() as Scalar / n_ang as Scalar;
    let total = if is_degenerate {
        0.0
    } else {
        (config.weight_ringness * ringness + config.weight_coverage * coverage).clamp(0.0, 1.0)
    };

    SupportScoreBreakdown {
        total,
        ringness,

        angular_coverage: coverage,
        is_degenerate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;
    use crate::core::homography::{Homography, rectified_circle_to_image_ellipse};
    use crate::core::image_view::ImageView;

    fn make_ring_u8(size: usize, cx: f32, cy: f32, r_inner: f32, r_outer: f32) -> Vec<u8> {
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
    fn high_score_for_centered_circle() {
        let size = 80;
        let cx = 40.0;
        let cy = 40.0;
        let data = make_ring_u8(size, cx, cy, 14.0, 18.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let circle = Circle::new(PixelCoord::new(cx, cy), 16.0);
        let score = score_circle_support_detailed(&grad, &circle, &ScoringConfig::default());

        assert!(!score.is_degenerate, "should not be degenerate");
        assert!(
            score.ringness > 0.3,
            "ringness should be high for centered circle, got {}",
            score.ringness
        );
        assert!(
            score.total > 0.2,
            "total should be positive, got {}",
            score.total
        );
    }

    #[test]
    fn low_score_for_offset_circle() {
        let size = 80;
        let data = make_ring_u8(size, 40.0, 40.0, 14.0, 18.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let centered = Circle::new(PixelCoord::new(40.0, 40.0), 16.0);
        let offset = Circle::new(PixelCoord::new(20.0, 20.0), 16.0);

        let score_centered = score_circle_support(&grad, &centered, &ScoringConfig::default());
        let score_offset = score_circle_support(&grad, &offset, &ScoringConfig::default());

        assert!(
            score_centered.total > score_offset.total,
            "centered ({}) should score higher than offset ({})",
            score_centered.total,
            score_offset.total
        );
    }

    #[test]
    fn degenerate_on_empty_image() {
        let data = vec![0u8; 64 * 64];
        let image = ImageView::from_slice(&data, 64, 64).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let circle = Circle::new(PixelCoord::new(32.0, 32.0), 10.0);
        let score = score_circle_support_detailed(&grad, &circle, &ScoringConfig::default());

        assert!(score.is_degenerate, "empty image should be degenerate");
        assert_eq!(score.total, 0.0);
    }

    #[test]
    fn ellipse_score_on_circle() {
        let size = 80;
        let cx = 40.0;
        let cy = 40.0;
        let data = make_ring_u8(size, cx, cy, 14.0, 18.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let ellipse = Ellipse::new(PixelCoord::new(cx, cy), 16.0, 16.0, 0.0);
        let score = score_ellipse_support_detailed(&grad, &ellipse, &ScoringConfig::default());

        assert!(!score.is_degenerate);
        assert!(
            score.total > 0.2,
            "ellipse on circle should score well, got {}",
            score.total
        );
    }

    #[test]
    fn high_score_for_rectified_circle_under_homography() {
        let homography = Homography::new([
            [1.1, 0.06, 16.0],
            [0.03, 0.98, 12.0],
            [0.0011, -0.0007, 1.0],
        ])
        .unwrap();
        let rectified_circle = Circle::new(PixelCoord::new(64.0, 60.0), 16.0);
        let ellipse = rectified_circle_to_image_ellipse(&homography, &rectified_circle).unwrap();
        let size = 128;
        let cos_a = ellipse.angle.cos();
        let sin_a = ellipse.angle.sin();
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - ellipse.center.x;
                let dy = y as f32 - ellipse.center.y;
                let lx = dx * cos_a + dy * sin_a;
                let ly = -dx * sin_a + dy * cos_a;
                if (lx / ellipse.semi_major).powi(2) + (ly / ellipse.semi_minor).powi(2) <= 1.0 {
                    data[y * size + x] = 255;
                }
            }
        }
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let gradient = sobel_gradient(&image).unwrap();
        let score = score_rectified_circle_support_detailed(
            &gradient,
            &rectified_circle,
            &homography,
            &ScoringConfig::default(),
        );
        assert!(!score.is_degenerate);
        assert!(
            score.total > 0.2,
            "expected positive homography-aware score, got {}",
            score.total
        );
        assert!(
            score.angular_coverage > 0.5,
            "expected usable rectified coverage, got {}",
            score.angular_coverage
        );
    }
}
