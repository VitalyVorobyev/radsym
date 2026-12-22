//! Support scoring for circle and ellipse hypotheses.
//!
//! The scoring functions quantify how strongly local image evidence supports a
//! given geometric hypothesis. They return a compact [`SupportScore`] carrying
//! only the headline `total`; their `_detailed` variants return a
//! [`SupportScoreBreakdown`] that exposes the individual evidence components.
//!
//! ## Definition
//!
//! The gradient is sampled at evenly spaced points of the contour, in a band
//! three samples (at most 3 px) wide across it. With `s` the gradient component
//! along the contour normal and `|g|` its magnitude,
//!
//! - `ringness` is `|Σ s| / Σ |g|`: 1 if every gradient in the band is normal to
//!   the contour and points the same way, near 0 for unrelated directions, which
//!   cancel;
//! - `angular_coverage` is the fraction of contour points that carry the edge;
//! - `total` is their product, roughly the visible fraction of the contour.
//!
//! The score does not depend on contrast, only on contrast relative to noise.

use crate::core::coords::PixelCoord;
use crate::core::error::Result;
use crate::core::geometry::{Circle, Ellipse};
use crate::core::gradient::GradientField;
use crate::core::homography::Homography;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;
use crate::core::validate::{count_in, positive};
use nalgebra::Vector2;

/// Compact support score carrying only the headline `total`.
///
/// The detection pipeline stores it on each result and carries the full
/// [`SupportScoreBreakdown`] in its diagnostics channel.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SupportScore {
    /// Combined total score in `[0, 1]`.
    pub total: Scalar,
}

/// Component breakdown of a support score; see the [module docs](self) for the
/// definitions.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SupportScoreBreakdown {
    /// Combined total score in `[0, 1]`: `ringness * angular_coverage`.
    pub total: Scalar,
    /// Coherent share of the gradient along the contour, in `[0, 1]`.
    pub ringness: Scalar,
    /// Fraction of the contour that carries the edge, in `[0, 1]`.
    pub angular_coverage: Scalar,
    /// True if there is too little evidence to score; `total` is then 0.
    pub is_degenerate: bool,
}

impl SupportScoreBreakdown {
    const DEGENERATE: Self = Self {
        total: 0.0,
        ringness: 0.0,
        angular_coverage: 0.0,
        is_degenerate: true,
    };

    /// Reduce this breakdown to the compact headline [`SupportScore`].
    pub fn score(&self) -> SupportScore {
        SupportScore { total: self.total }
    }
}

impl From<SupportScoreBreakdown> for SupportScore {
    fn from(breakdown: SupportScoreBreakdown) -> Self {
        breakdown.score()
    }
}

/// Configuration for support scoring.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ScoringConfig {
    /// Number of points sampled along the contour; 4 to 4096.
    #[cfg_attr(feature = "schemars", schemars(range(min = 4, max = 4096)))]
    pub num_angular_samples: usize,
    /// How far from the hypothesized contour its edge may lie, as a fraction of
    /// the radius; must be greater than 0 and at most 1. The strongest edge
    /// within the margin is scored.
    #[cfg_attr(
        feature = "schemars",
        schemars(range(max = 1.0), extend("exclusiveMinimum" = 0.0))
    )]
    pub annulus_margin: Scalar,
    /// Minimum number of contour points with a gradient; a hypothesis with fewer
    /// is flagged degenerate. Must be at least 1.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = 4096)))]
    pub min_samples: usize,
}

impl ScoringConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<()> {
        count_in(
            self.num_angular_samples,
            4..=4096,
            "num_angular_samples must be in 4..=4096",
        )?;
        positive(self.annulus_margin, "annulus_margin must be in (0, 1]")?;
        if self.annulus_margin > 1.0 {
            return Err(crate::core::error::RadSymError::InvalidConfig {
                reason: "annulus_margin must be in (0, 1]",
            });
        }
        count_in(
            self.min_samples,
            1..=4096,
            "min_samples must be in 1..=4096",
        )
    }
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            num_angular_samples: 64,
            annulus_margin: 0.3,
            min_samples: 8,
        }
    }
}

/// Score the edge along a contour given as points with outward unit normals. The
/// edge may lie `annulus_margin` off the contour, but at most `max_offset` pixels.
fn score_contour(
    gradient: &GradientField,
    center: PixelCoord,
    contour: impl Iterator<Item = Option<(PixelCoord, Vector2<Scalar>)>>,
    polarity: Polarity,
    max_offset: Scalar,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    let contour: Vec<_> = contour.collect();
    let min_radius = contour
        .iter()
        .flatten()
        .map(|(p, _)| (p - center).norm())
        .fold(Scalar::INFINITY, Scalar::min);
    let margin = (config.annulus_margin * min_radius).min(max_offset);
    if !margin.is_finite() || margin <= 0.0 {
        return SupportScoreBreakdown::DEGENERATE;
    }

    let (gx, gy) = (gradient.gx(), gradient.gy());
    // Signed normal component and magnitude of the gradient at `offset`.
    let sample = |(p, n): &(PixelCoord, Vector2<Scalar>), offset: Scalar| {
        let (x, y) = (p.x + offset * n.x, p.y + offset * n.y);
        match (gx.sample(x, y), gy.sample(x, y)) {
            (Some(dx), Some(dy)) => (dx * n.x + dy * n.y, dx.hypot(dy)),
            _ => (0.0, 0.0),
        }
    };

    // Coherent sum over the contour per normal offset, at most 1 px apart. One
    // more sample on either side completes the band of the outermost offsets.
    let half = margin.ceil() as isize;
    let step = margin / half as Scalar;
    let at = |k: isize| k as Scalar * step;
    let coherent: Vec<Scalar> = (-half - 1..=half + 1)
        .map(|k| contour.iter().flatten().map(|c| sample(c, at(k)).0).sum())
        .collect();

    // Outward gradients are dark targets, inward ones bright targets.
    let orient = |s: Scalar| match polarity {
        Polarity::Bright => -s,
        Polarity::Dark => s,
        Polarity::Both => s.abs(),
    };
    let mut best = (0.0, 0.0, 0);
    for (band, k) in coherent.windows(3).zip(-half..=half) {
        let sum: Scalar = band.iter().sum();
        if orient(sum) > best.0 {
            best = (orient(sum), sum.signum(), k);
        }
    }
    let (strength, sign, k) = best;

    // Per-point evidence in the band around the best offset.
    let mut magnitude = 0.0;
    let mut evident = 0usize;
    let mut covered = 0usize;
    let min_edge = 0.25 * strength / contour.len() as Scalar;
    for c in contour.iter().flatten() {
        let (mut s, mut m) = (0.0, 0.0);
        for offset in [k - 1, k, k + 1] {
            let (si, mi) = sample(c, at(offset));
            s += sign * si;
            m += mi;
        }
        magnitude += m;
        evident += usize::from(m > 0.0);
        covered += usize::from(s > 0.5 * m && s > min_edge);
    }
    if strength <= 0.0 || evident < config.min_samples {
        return SupportScoreBreakdown::DEGENERATE;
    }

    let ringness = (strength / magnitude).min(1.0);
    let angular_coverage = covered as Scalar / contour.len() as Scalar;
    SupportScoreBreakdown {
        total: ringness * angular_coverage,
        ringness,
        angular_coverage,
        is_degenerate: false,
    }
}

/// `(cos, sin)` of `count` evenly spaced angles.
fn directions(count: usize) -> impl Iterator<Item = (Scalar, Scalar)> {
    (0..count).map(move |i| {
        let (sin, cos) = (std::f32::consts::TAU * i as Scalar / count as Scalar).sin_cos();
        (cos, sin)
    })
}

/// Score how strongly the local image evidence supports a circle hypothesis.
///
/// Accepts either polarity, as long as it is the same along the contour. For the
/// evidence components use [`score_circle_support_detailed`].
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
/// assert!(score.total > 0.9);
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
pub fn score_circle_support_detailed(
    gradient: &GradientField,
    circle: &Circle,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    score_circle_with_polarity(gradient, circle, Polarity::Both, Scalar::INFINITY, config)
}

/// [`score_circle_support_detailed`] restricted to edges of one polarity that are
/// at most `max_offset` pixels off the contour.
pub(crate) fn score_circle_with_polarity(
    gradient: &GradientField,
    circle: &Circle,
    polarity: Polarity,
    max_offset: Scalar,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    let contour = directions(config.num_angular_samples).map(|(cos, sin)| {
        let normal = Vector2::new(cos, sin);
        Some((circle.center + circle.radius * normal, normal))
    });
    score_contour(
        gradient,
        circle.center,
        contour,
        polarity,
        max_offset,
        config,
    )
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
    score_ellipse_with_polarity(gradient, ellipse, Polarity::Both, Scalar::INFINITY, config)
}

/// [`score_ellipse_support_detailed`] restricted to edges of one polarity that are
/// at most `max_offset` pixels off the contour.
pub(crate) fn score_ellipse_with_polarity(
    gradient: &GradientField,
    ellipse: &Ellipse,
    polarity: Polarity,
    max_offset: Scalar,
    config: &ScoringConfig,
) -> SupportScoreBreakdown {
    let (sin_a, cos_a) = ellipse.angle.sin_cos();
    let (a, b) = (ellipse.semi_major, ellipse.semi_minor);
    let rotate = |x: Scalar, y: Scalar| Vector2::new(x * cos_a - y * sin_a, x * sin_a + y * cos_a);
    let contour = directions(config.num_angular_samples).map(|(cos, sin)| {
        let normal = rotate(b * cos, a * sin).try_normalize(1e-8)?;
        Some((ellipse.center + rotate(a * cos, b * sin), normal))
    });
    score_contour(
        gradient,
        ellipse.center,
        contour,
        polarity,
        max_offset,
        config,
    )
}

/// Score support for a circle of the rectified frame, on its contour mapped to
/// the image.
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
    let Some(center) = homography.map_rectified_to_image(rectified_circle.center) else {
        return SupportScoreBreakdown::DEGENERATE;
    };
    let contour = directions(config.num_angular_samples).map(|(cos, sin)| {
        let normal = Vector2::new(cos, sin);
        let point = rectified_circle.center + rectified_circle.radius * normal;
        let image_point = homography.map_rectified_to_image(point)?;
        let image_normal = homography
            .pullback_rectified_normal_to_image(point, normal)?
            .try_normalize(1e-8)?;
        Some((image_point, image_normal))
    });
    score_contour(
        gradient,
        center,
        contour,
        Polarity::Both,
        Scalar::INFINITY,
        config,
    )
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

    /// A wrong circle must not get the score of a strong edge farther away.
    #[test]
    fn max_offset_excludes_other_edges() {
        let size = 200;
        let data = make_ring_u8(size, 100.0, 100.0, 0.0, 80.0);
        let gradient = sobel_gradient(&ImageView::from_slice(&data, size, size).unwrap()).unwrap();
        let score = |radius, max_offset| {
            let circle = Circle::new(PixelCoord::new(100.0, 100.0), radius);
            let config = ScoringConfig::default();
            score_circle_with_polarity(&gradient, &circle, Polarity::Bright, max_offset, &config)
                .total
        };
        assert!(score(68.0, Scalar::INFINITY) > 0.8);
        assert_eq!(score(68.0, 2.0), 0.0);
        assert!(score(80.0, 2.0) > 0.8);
    }
}
