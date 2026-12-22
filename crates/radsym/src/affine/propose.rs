//! GFRS-style affine-aware proposal generation.
//!
//! Extends FRST voting by warping gradient offset directions through a set
//! of affine maps, enabling detection of elliptical symmetry under
//! perspective distortion.
//!
//! Literature: Ni, K., Singh, M., Bahlmann, C. (2012). *Fast Radial Symmetry
//! Detection Under Affine Transformations.* CVPR 2012.
//!
//! ## Algorithm summary
//!
//! An affine map `G` turns a circle of radius `n` into an ellipse. For a boundary
//! pixel of that ellipse with gradient `g`, the center lies at
//!
//! ```text
//! V = n * G G^T g / |G^T g|
//! ```
//!
//! along or against the gradient, depending on polarity. For each `G` of a
//! sampled set, every pixel votes at that offset, and the accumulator is
//! smoothed. The map with the strongest peak gives the center and the ellipse
//! ([`AffineMap::ellipse`]).
//!
//! The direction of `V` is that of eq. 9 of the paper. The paper votes at the
//! fixed distance `n`; the exact distance used here lets all votes meet.

use crate::core::error::Result;
use crate::core::gradient::GradientField;
use crate::core::image_view::OwnedImage;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;

use super::transform::AffineMap;

/// Configuration for affine-aware FRST response.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct AffineFrstConfig {
    /// Radius of the circle that the affine maps deform, in pixels. With
    /// [`sample_affine_maps`](super::transform::sample_affine_maps) it is the
    /// semi-major axis of the ellipse.
    pub radius: u32,
    /// Target polarity.
    pub polarity: Polarity,
    /// Minimum gradient magnitude to vote.
    pub gradient_threshold: Scalar,
    /// Gaussian smoothing factor (sigma = factor * radius).
    pub smoothing_factor: Scalar,
    /// Affine maps to sample.
    pub affine_maps: Vec<AffineMap>,
}

impl Default for AffineFrstConfig {
    fn default() -> Self {
        Self {
            radius: 8,
            polarity: Polarity::Both,
            gradient_threshold: 0.0,
            smoothing_factor: 0.5,
            affine_maps: super::transform::sample_affine_maps(6, 3),
        }
    }
}

impl AffineFrstConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<()> {
        use crate::core::error::RadSymError;
        use crate::core::validate::{count_in, non_negative, positive};
        count_in(
            self.radius as usize,
            1..=65535,
            "radius must be in 1..=65535",
        )?;
        non_negative(
            self.gradient_threshold,
            "gradient_threshold must be finite and >= 0",
        )?;
        positive(
            self.smoothing_factor,
            "smoothing_factor must be finite and > 0",
        )?;
        if self.affine_maps.is_empty() {
            return Err(RadSymError::InvalidConfig {
                reason: "affine_maps must be non-empty",
            });
        }
        if self.affine_maps.iter().any(|m| m.inverse().is_none()) {
            return Err(RadSymError::InvalidConfig {
                reason: "affine_maps must be invertible",
            });
        }
        Ok(())
    }
}

/// Result of affine-aware voting for a single affine map.
///
/// Not `serde`-serializable: it carries a full [`OwnedImage`] response buffer
/// (like [`ResponseMap`](crate::ResponseMap) and [`GradientField`], which are
/// also not serde-gated).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AffineResponse {
    /// The response map for this affine map.
    pub response: OwnedImage<Scalar>,
    /// The affine map that produced this response.
    pub affine_map: AffineMap,
    /// Peak response value in this map.
    pub peak_value: Scalar,
}

/// Compute the smoothed magnitude votes for a single affine map.
///
/// `config.affine_maps` is ignored.
fn affine_frst_response_single(
    gradient: &GradientField,
    affine: &AffineMap,
    config: &AffineFrstConfig,
) -> Result<OwnedImage<Scalar>> {
    let (w, h) = (gradient.width(), gradient.height());
    let n = config.radius as Scalar;
    let AffineMap { a, b, c, d } = *affine;

    let mut acc = OwnedImage::<Scalar>::zeros(w, h)?;
    let votes = acc.data_mut();
    let gx_data = gradient.gx.data();
    let gy_data = gradient.gy.data();
    let thresh_sq = config.gradient_threshold * config.gradient_threshold;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let (gx, gy) = (gx_data[idx], gy_data[idx]);
            let mag_sq = gx * gx + gy * gy;
            if mag_sq < thresh_sq || mag_sq == 0.0 {
                continue;
            }

            // u = G^T g is the normal of the undeformed circle.
            let (ux, uy) = (a * gx + c * gy, b * gx + d * gy);
            let scale = n / ux.hypot(uy);
            let vx = (scale * (a * ux + b * uy)).round();
            let vy = (scale * (c * ux + d * uy)).round();

            let mut vote = |px: Scalar, py: Scalar| {
                if px >= 0.0 && py >= 0.0 && px < w as Scalar && py < h as Scalar {
                    votes[py as usize * w + px as usize] += mag_sq.sqrt();
                }
            };
            let (px, py) = (x as Scalar, y as Scalar);
            if config.polarity.votes_positive() {
                vote(px + vx, py + vy);
            }
            if config.polarity.votes_negative() {
                vote(px - vx, py - vy);
            }
        }
    }

    crate::core::blur::gaussian_blur_inplace(&mut acc, config.smoothing_factor * n);
    Ok(acc)
}

/// Compute affine FRST responses for all configured affine maps.
///
/// Returns a vector of [`AffineResponse`], one per affine map, sorted
/// by descending peak value.
///
/// # Errors
///
/// Returns an error if `config` is invalid.
pub fn affine_frst_responses(
    gradient: &GradientField,
    config: &AffineFrstConfig,
) -> Result<Vec<AffineResponse>> {
    config.validate()?;
    let mut responses = Vec::with_capacity(config.affine_maps.len());
    for affine in &config.affine_maps {
        let response = affine_frst_response_single(gradient, affine, config)?;
        let peak_value = response.data().iter().copied().fold(0.0, Scalar::max);
        responses.push(AffineResponse {
            response,
            affine_map: *affine,
            peak_value,
        });
    }
    responses.sort_by(|a, b| b.peak_value.total_cmp(&a.peak_value));
    Ok(responses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::transform::sample_affine_maps;
    use crate::core::coords::PixelCoord;
    use crate::core::gradient::sobel_gradient;
    use crate::core::image_view::ImageView;
    use crate::core::nms::{NmsConfig, non_maximum_suppression};

    const SIZE: usize = 128;

    fn ellipse_gradient(center: (f32, f32), a: f32, b: f32, angle: f32) -> GradientField {
        let (sin, cos) = angle.sin_cos();
        let data: Vec<u8> = (0..SIZE * SIZE)
            .map(|i| {
                let (dx, dy) = ((i % SIZE) as f32 - center.0, (i / SIZE) as f32 - center.1);
                let (lx, ly) = (dx * cos + dy * sin, dy * cos - dx * sin);
                if (lx / a).hypot(ly / b) <= 1.0 {
                    220
                } else {
                    30
                }
            })
            .collect();
        sobel_gradient(&ImageView::from_slice(&data, SIZE, SIZE).unwrap()).unwrap()
    }

    #[test]
    fn recovers_a_known_ellipse() {
        let center = (61.0, 66.0);
        for step in 0..6 {
            let angle = std::f32::consts::PI * step as f32 / 6.0;
            let gradient = ellipse_gradient(center, 24.0, 12.0, angle);
            let config = AffineFrstConfig {
                radius: 24,
                polarity: Polarity::Bright,
                smoothing_factor: 0.1,
                ..AffineFrstConfig::default()
            };
            let responses = affine_frst_responses(&gradient, &config).unwrap();
            assert!(
                responses
                    .windows(2)
                    .all(|r| r[0].peak_value >= r[1].peak_value)
            );

            let best = &responses[0];
            let peak = non_maximum_suppression(&best.response.view(), &NmsConfig::default())[0];
            let (dx, dy) = (peak.position.x - center.0, peak.position.y - center.1);
            assert!(dx.hypot(dy) <= 1.0, "angle {angle}: off by ({dx}, {dy})");

            let found = best.affine_map.ellipse(PixelCoord::new(0.0, 0.0), 24.0);
            let turn = (found.angle - angle).rem_euclid(std::f32::consts::PI);
            assert!((found.semi_minor - 12.0).abs() < 0.01, "{found:?}");
            assert!(
                turn.min(std::f32::consts::PI - turn) < 0.01,
                "angle {angle}: {found:?}"
            );
        }
    }

    #[test]
    fn polarity_selects_the_target() {
        let gradient = ellipse_gradient((61.0, 66.0), 24.0, 12.0, 0.0);
        let peak = |polarity| {
            let config = AffineFrstConfig {
                radius: 24,
                polarity,
                smoothing_factor: 0.1,
                affine_maps: sample_affine_maps(1, 2),
                ..AffineFrstConfig::default()
            };
            affine_frst_responses(&gradient, &config).unwrap()[0].peak_value
        };
        assert!(peak(Polarity::Bright) > 3.0 * peak(Polarity::Dark));
    }
}
