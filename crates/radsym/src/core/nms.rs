//! Non-maximum suppression for response maps.

use std::cmp::Ordering;
use std::ops::Range;

use super::coords::PixelCoord;
use super::image_view::ImageView;
use super::parallel::map_indices;
use super::scalar::Scalar;

/// Configuration for non-maximum suppression.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct NmsConfig {
    /// Suppression radius in pixels (half-window size); must be at least 1.
    ///
    /// A peak must be the largest value within this distance.
    /// The window `2 * radius + 1` must fit inside the image, otherwise no
    /// proposals are returned.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub radius: usize,
    /// Minimum response value for a pixel to be considered a candidate.
    ///
    /// Units are those of the voting response map, not pixels.
    pub threshold: Scalar,
    /// Maximum number of proposals kept after suppression (budget cap); must be at least 1.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_detections: usize,
}

impl NmsConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> crate::core::error::Result<()> {
        use crate::core::validate::{count_in, non_negative};
        count_in(self.radius, 1..=65535, "radius must be in 1..=65535")?;
        non_negative(self.threshold, "threshold must be finite and >= 0")?;
        count_in(
            self.max_detections,
            1..=usize::MAX,
            "max_detections must be > 0",
        )
    }
}

impl Default for NmsConfig {
    fn default() -> Self {
        Self {
            radius: 5,
            threshold: 0.0,
            max_detections: 1000,
        }
    }
}

/// A detected peak with position and score.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Peak {
    /// Peak position in pixel coordinates.
    pub position: PixelCoord,
    /// Peak response value.
    pub score: Scalar,
}

/// Position and value of the largest pixel of a block, the first in raster order if
/// several are equal.
fn block_maximum(
    response: &ImageView<'_, Scalar>,
    xs: Range<usize>,
    ys: Range<usize>,
) -> (usize, usize, Scalar) {
    let mut best = (xs.start, ys.start, Scalar::NEG_INFINITY);
    for y in ys {
        let row = &response.row(y).unwrap()[xs.clone()];
        let max = row.iter().fold(Scalar::NEG_INFINITY, |m, &v| m.max(v));
        if max > best.2 {
            let x = row.iter().position(|&v| v == max).unwrap();
            best = (xs.start + x, y, max);
        }
    }
    best
}

/// Whether no pixel within the suppression window is larger than the one at
/// `(x, y)`, and none that is equal wins the tie.
fn is_peak(response: &ImageView<'_, Scalar>, x: usize, y: usize, config: &NmsConfig) -> bool {
    let r = config.radius;
    let val = response.row(y).unwrap()[x];
    // Among equal pixels the first in raster order wins, but none at the threshold.
    let ties_lose = val > config.threshold;
    (y - r..=y + r).all(|ty| {
        let row = &response.row(ty).unwrap()[x - r..=x + r];
        let split = match ty.cmp(&y) {
            Ordering::Less => row.len(),
            Ordering::Equal => r,
            Ordering::Greater => 0,
        };
        let (before, after) = row.split_at(split);
        // The pixel itself is the first one of `after` in its own row.
        let after = &after[usize::from(ty == y)..];
        !before.iter().any(|&v| v >= val)
            && !after.iter().any(|&v| v > val || (v == val && !ties_lose))
    })
}

/// Extract local maxima from a response map via non-maximum suppression.
///
/// Returns peaks sorted by descending score, up to `config.max_detections`.
/// A pixel is a local maximum if no pixel within the suppression radius is
/// greater and it is at least `config.threshold`. Of several equal maxima within
/// reach of each other (e.g. the flat top left by a target centered between
/// pixels) the first in raster order is kept, provided it is strictly above the
/// threshold; flat background at the threshold yields no peaks.
///
/// Uses the block algorithm of Neubeck and Van Gool, "Efficient Non-Maximum
/// Suppression", ICPR 2006: two pixels of a block of `radius + 1` pixels are within
/// reach of each other, so only the largest one of each block can be a peak.
pub fn non_maximum_suppression(response: &ImageView<'_, Scalar>, config: &NmsConfig) -> Vec<Peak> {
    let w = response.width();
    let h = response.height();
    let r = config.radius;
    // Peaks closer than `r` to the border have no complete window.
    let block = r.saturating_add(1);
    let (y_end, x_end) = (h.saturating_sub(r), w.saturating_sub(r));
    let block_rows = y_end.saturating_sub(r).div_ceil(block);
    let mut peaks = map_indices(block_rows, |i| {
        let y = r + i * block;
        let mut row = Vec::new();
        for x in (r..x_end).step_by(block) {
            let (xs, ys) = (x..(x + block).min(x_end), y..(y + block).min(y_end));
            let (px, py, score) = block_maximum(response, xs, ys);
            if score >= config.threshold && is_peak(response, px, py, config) {
                row.push(Peak {
                    position: PixelCoord::new(px as Scalar, py as Scalar),
                    score,
                });
            }
        }
        row
    })
    .concat();

    // Sort by descending score (deterministic: break ties by y then x)
    peaks.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                a.position
                    .y
                    .partial_cmp(&b.position.y)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                a.position
                    .x
                    .partial_cmp(&b.position.x)
                    .unwrap_or(Ordering::Equal)
            })
    });

    peaks.truncate(config.max_detections);
    peaks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image_view::OwnedImage;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn make_response_with_peaks(
        width: usize,
        height: usize,
        peaks: &[(usize, usize, f32)],
    ) -> OwnedImage<Scalar> {
        let mut img = OwnedImage::<Scalar>::zeros(width, height).unwrap();
        for &(x, y, val) in peaks {
            *img.get_mut(x, y).unwrap() = val;
        }
        img
    }

    fn non_maximum_suppression_reference(
        response: &ImageView<'_, Scalar>,
        config: &NmsConfig,
    ) -> Vec<Peak> {
        let w = response.width();
        let h = response.height();
        let r = config.radius;
        let mut peaks = Vec::new();

        for y in r..h.saturating_sub(r) {
            for x in r..w.saturating_sub(r) {
                let val = *response.get(x, y).unwrap();
                if val < config.threshold {
                    continue;
                }

                let mut is_max = true;
                'outer: for ny in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for nx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        if nx == x && ny == y {
                            continue;
                        }
                        if let Some(&neighbor) = response.get(nx, ny)
                            && (neighbor > val
                                || (neighbor == val
                                    && (val <= config.threshold || (ny, nx) < (y, x))))
                        {
                            is_max = false;
                            break 'outer;
                        }
                    }
                }

                if is_max {
                    peaks.push(Peak {
                        position: PixelCoord::new(x as Scalar, y as Scalar),
                        score: val,
                    });
                }
            }
        }

        peaks.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    a.position
                        .y
                        .partial_cmp(&b.position.y)
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| {
                    a.position
                        .x
                        .partial_cmp(&b.position.x)
                        .unwrap_or(Ordering::Equal)
                })
        });

        peaks.truncate(config.max_detections);
        peaks
    }

    #[test]
    fn single_peak() {
        let img = make_response_with_peaks(20, 20, &[(10, 10, 5.0)]);
        let config = NmsConfig {
            radius: 3,
            threshold: 1.0,
            max_detections: 10,
        };
        let peaks = non_maximum_suppression(&img.view(), &config);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].position.x, 10.0);
        assert_eq!(peaks[0].position.y, 10.0);
        assert_eq!(peaks[0].score, 5.0);
    }

    #[test]
    fn two_peaks_sorted_by_score() {
        let img = make_response_with_peaks(30, 30, &[(8, 8, 3.0), (20, 20, 7.0)]);
        let config = NmsConfig {
            radius: 3,
            threshold: 1.0,
            max_detections: 10,
        };
        let peaks = non_maximum_suppression(&img.view(), &config);
        assert_eq!(peaks.len(), 2);
        assert_eq!(peaks[0].score, 7.0); // higher score first
        assert_eq!(peaks[1].score, 3.0);
    }

    #[test]
    fn budget_cap() {
        let img = make_response_with_peaks(30, 30, &[(5, 5, 1.0), (10, 10, 2.0), (20, 20, 3.0)]);
        let config = NmsConfig {
            radius: 2,
            threshold: 0.5,
            max_detections: 2,
        };
        let peaks = non_maximum_suppression(&img.view(), &config);
        assert_eq!(peaks.len(), 2);
    }

    #[test]
    fn threshold_filter() {
        let img = make_response_with_peaks(20, 20, &[(10, 10, 0.5)]);
        let config = NmsConfig {
            radius: 3,
            threshold: 1.0,
            max_detections: 10,
        };
        let peaks = non_maximum_suppression(&img.view(), &config);
        assert!(peaks.is_empty());
    }

    #[test]
    fn suppression_of_neighbors() {
        // Two adjacent peaks within suppression radius — only the stronger survives
        let img = make_response_with_peaks(20, 20, &[(10, 10, 5.0), (11, 10, 3.0)]);
        let config = NmsConfig {
            radius: 3,
            threshold: 1.0,
            max_detections: 10,
        };
        let peaks = non_maximum_suppression(&img.view(), &config);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].score, 5.0);
    }

    #[test]
    fn equal_maxima_keep_the_first_in_raster_order() {
        let img = make_response_with_peaks(20, 20, &[(10, 10, 5.0), (12, 10, 5.0)]);
        let config = NmsConfig {
            radius: 3,
            threshold: 1.0,
            max_detections: 10,
        };

        let peaks = non_maximum_suppression(&img.view(), &config);
        assert_eq!(peaks.len(), 1);
        assert_eq!((peaks[0].position.x, peaks[0].position.y), (10.0, 10.0));
    }

    #[test]
    fn flat_background_at_the_threshold_has_no_peaks() {
        let img = make_response_with_peaks(20, 20, &[]);
        let config = NmsConfig {
            radius: 3,
            threshold: 0.0,
            max_detections: 10,
        };
        assert!(non_maximum_suppression(&img.view(), &config).is_empty());
    }

    #[test]
    fn default_config_passes_validation() {
        NmsConfig::default().validate().unwrap();
    }

    #[test]
    fn zero_radius_fails_validation() {
        let config = NmsConfig {
            radius: 0,
            ..NmsConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn zero_max_detections_fails_validation() {
        let config = NmsConfig {
            max_detections: 0,
            ..NmsConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn optimized_nms_matches_reference_on_seeded_random_maps() {
        let mut rng = StdRng::seed_from_u64(0x5eed_cafe);

        for _case in 0..200 {
            let width = rng.random_range(1..=8);
            let height = rng.random_range(1..=8);
            let values = (0..width * height)
                .map(|_| rng.random_range(0..=12) as f32 * 0.25)
                .collect::<Vec<_>>();
            let image = OwnedImage::from_vec(values, width, height).unwrap();

            let max_radius = ((width.min(height)).saturating_sub(1) / 2).min(3);
            let config = NmsConfig {
                radius: rng.random_range(0..=max_radius),
                threshold: rng.random_range(0..=12) as f32 * 0.25,
                max_detections: rng.random_range(1..=width * height),
            };

            let optimized = non_maximum_suppression(&image.view(), &config);
            let reference = non_maximum_suppression_reference(&image.view(), &config);

            assert_eq!(optimized.len(), reference.len(), "config={config:?}");
            for (lhs, rhs) in optimized.iter().zip(reference.iter()) {
                assert_eq!(lhs.position.x, rhs.position.x, "config={config:?}");
                assert_eq!(lhs.position.y, rhs.position.y, "config={config:?}");
                assert_eq!(lhs.score, rhs.score, "config={config:?}");
            }
        }
    }
}
