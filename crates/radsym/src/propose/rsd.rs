//! Radial Symmetry Detector (RSD): magnitude votes at all radii into one map.
//!
//! Every pixel votes its gradient magnitude at every radius along its gradient. There
//! is no orientation accumulator as in FRST, and all radii share one accumulator and
//! one Gaussian blur, which makes this several times faster than FRST. Inspired by:
//!
//! - Barnes, N., Zelinsky, A., Fletcher, L.S. (2008). *Real-time speed sign
//!   detection using the radial symmetry detector.* IEEE T-ITS 9(2).
//!
//! [`rsd_response_fused_tilted`] votes for the centers of ellipses, after:
//!
//! - Ni, K., Singh, M., Bahlmann, C. (2012). *Fast radial symmetry detection under
//!   affine transformations.* CVPR.

use crate::core::error::Result;
use crate::core::gradient::GradientField;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;

use super::tilt::Tilt;

/// Configuration for RSD response computation.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[non_exhaustive]
pub struct RsdConfig {
    /// Set of discrete radii to test (in pixels).
    pub radii: Vec<u32>,
    /// Minimum gradient magnitude to participate in voting.
    pub gradient_threshold: Scalar,
    /// Which polarity to detect.
    pub polarity: Polarity,
    /// Standard deviation of Gaussian smoothing, relative to radius.
    pub smoothing_factor: Scalar,
}

impl RsdConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> crate::core::error::Result<()> {
        use crate::core::error::RadSymError;
        use crate::core::validate::{non_negative, positive};
        if self.radii.is_empty() {
            return Err(RadSymError::InvalidConfig {
                reason: "radii must be non-empty",
            });
        }
        if self.radii.contains(&0) {
            return Err(RadSymError::InvalidConfig {
                reason: "all radii must be > 0",
            });
        }
        non_negative(
            self.gradient_threshold,
            "gradient_threshold must be finite and >= 0",
        )?;
        positive(
            self.smoothing_factor,
            "smoothing_factor must be finite and > 0",
        )
    }
}

impl Default for RsdConfig {
    fn default() -> Self {
        Self {
            radii: vec![3, 5, 7, 9, 11],
            gradient_threshold: 0.0,
            polarity: Polarity::Both,
            smoothing_factor: 0.5,
        }
    }
}

/// Compute a fused multi-radius RSD response map in a single pixel pass.
///
/// All radii share one pixel traversal, one accumulator and one final Gaussian blur
/// with `sigma = smoothing_factor * median(radii)`, where
/// [`frst_response`](super::frst::frst_response) needs one of each per radius.
///
/// # Example
///
/// ```rust
/// use radsym::{ImageView, RsdConfig, sobel_gradient};
/// use radsym::propose::rsd::rsd_response_fused;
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
/// let mut config = RsdConfig::default();
/// config.radii = vec![9, 10, 11];
/// let response = rsd_response_fused(&grad, &config).unwrap();
/// assert_eq!(response.response().width(), size);
/// assert!(response.response().data().iter().any(|&v| v > 0.0));
/// ```
pub fn rsd_response_fused(
    gradient: &GradientField,
    config: &RsdConfig,
) -> Result<super::extract::ResponseMap> {
    rsd_response_fused_tilted(gradient, config, &[Tilt::NONE])
}

/// [`rsd_response_fused`] for circles on tilted planes, which are ellipses in the
/// image.
///
/// Votes once per tilt and returns the largest response of every pixel, at the price
/// of one [`rsd_response_fused`] per tilt. [`RsdConfig::radii`] are the mean radii of
/// the ellipses. Add [`Tilt::NONE`] to find circles too, as
/// [`Tilt::all_directions`] does.
///
/// Separate targets do not need this down to an axis ratio of about 0.4: blurred, the
/// votes of an ellipse still have their peak in its center. In a dense pattern the
/// stray votes of the neighbors drown it.
///
/// Reference: Ni, K., Singh, M., Bahlmann, C. *Fast radial symmetry detection under
/// affine transformations.* CVPR 2012.
///
/// # Example
///
/// ```rust
/// use radsym::{ImageView, RsdConfig, Tilt, rsd_response_fused_tilted, sobel_gradient};
///
/// let (w, h) = (96, 64);
/// let data: Vec<u8> = (0..w * h)
///     .map(|i| {
///         let (x, y) = ((i % w) as f32 - 48.0, (i / w) as f32 - 32.0);
///         if (x / 20.0).powi(2) + (y / 8.0).powi(2) <= 1.0 { 200 } else { 50 }
///     })
///     .collect();
/// let gradient = sobel_gradient(&ImageView::from_slice(&data, w, h).unwrap()).unwrap();
/// let mut config = RsdConfig::default();
/// config.radii = vec![14];
/// config.smoothing_factor = 0.1;
/// let tilted = rsd_response_fused_tilted(&gradient, &config, &[Tilt::new(0.4, 0.0)]).unwrap();
/// let response = tilted.response().data();
/// let best = (0..w * h).max_by(|&a, &b| response[a].total_cmp(&response[b])).unwrap();
/// assert!((best % w).abs_diff(48) <= 1 && (best / w).abs_diff(32) <= 1);
/// ```
pub fn rsd_response_fused_tilted(
    gradient: &GradientField,
    config: &RsdConfig,
    tilts: &[Tilt],
) -> Result<super::extract::ResponseMap> {
    config.validate()?;
    tilts.iter().try_for_each(Tilt::validate)?;
    let Some((first, others)) = tilts.split_first() else {
        return Err(crate::core::error::RadSymError::InvalidConfig {
            reason: "tilts must be non-empty",
        });
    };
    let vote = |tilt: &Tilt| {
        super::fused::fused_voting_pass(
            gradient,
            &config.radii,
            config.gradient_threshold,
            config.polarity,
            config.smoothing_factor,
            tilt,
        )
    };
    let mut response = vote(first)?;
    for tilt in others {
        let other = vote(tilt)?;
        for (r, &o) in response.data_mut().iter_mut().zip(other.data()) {
            *r = r.max(o);
        }
    }
    Ok(super::extract::ResponseMap::new(
        response,
        super::seed::ProposalSource::Rsd,
    ))
}

/// One radius band of a multi-band fused RSD pass ([`rsd_response_fused_bands`]).
///
/// A band is what one [`RsdConfig`] passed to [`rsd_response_fused`] would
/// describe, minus the gradient threshold and polarity, which all bands of a
/// pass share.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RsdBand {
    /// Radii to vote at, in pixels: non-empty, strictly increasing, all > 0.
    /// An inclusive range `lo..=hi` is `(lo..=hi).collect()`.
    pub radii: Vec<u32>,
    /// Standard deviation of the band's Gaussian smoothing relative to its
    /// median radius, as [`RsdConfig::smoothing_factor`].
    pub smoothing_factor: Scalar,
}

impl RsdBand {
    /// A band voting at `radii` (strictly increasing) and smoothed with
    /// `sigma = smoothing_factor * median(radii)`.
    pub fn new(radii: Vec<u32>, smoothing_factor: Scalar) -> Self {
        Self {
            radii,
            smoothing_factor,
        }
    }
}

/// Configuration of a multi-band fused RSD pass ([`rsd_response_fused_bands`]).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RsdBandsConfig {
    /// The bands; one response map is returned per band, in this order. Bands
    /// may overlap, nest or repeat.
    pub bands: Vec<RsdBand>,
    /// Minimum gradient magnitude to participate in voting (all bands).
    pub gradient_threshold: Scalar,
    /// Which polarity to detect (all bands).
    pub polarity: Polarity,
    /// Soft cap, in bytes, on the scratch accumulators: up to six `f32`
    /// images per radius segment in flight, one per band being blurred. They
    /// come on top of the returned maps (one image per band) and a list of the
    /// voting pixels (20 bytes each). Past the cap the segments are voted in
    /// groups; at least one segment is always in flight.
    /// The output does not depend on it. Default:
    /// [`Self::DEFAULT_SCRATCH_BUDGET_BYTES`].
    pub scratch_budget_bytes: usize,
}

impl RsdBandsConfig {
    /// Default [`Self::scratch_budget_bytes`]: 256 MiB, e.g. 28 segments in
    /// flight at 720×540 or one at 4000×3000.
    pub const DEFAULT_SCRATCH_BUDGET_BYTES: usize = 256 << 20;

    /// A configuration with the default scratch budget.
    pub fn new(bands: Vec<RsdBand>, gradient_threshold: Scalar, polarity: Polarity) -> Self {
        Self {
            bands,
            gradient_threshold,
            polarity,
            scratch_budget_bytes: Self::DEFAULT_SCRATCH_BUDGET_BYTES,
        }
    }

    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<()> {
        use crate::core::error::RadSymError;
        use crate::core::validate::{non_negative, positive};
        if self.bands.is_empty() {
            return Err(RadSymError::InvalidConfig {
                reason: "bands must be non-empty",
            });
        }
        for band in &self.bands {
            if band.radii.is_empty() {
                return Err(RadSymError::InvalidConfig {
                    reason: "every band's radii must be non-empty",
                });
            }
            if band.radii[0] == 0 {
                return Err(RadSymError::InvalidConfig {
                    reason: "all radii must be > 0",
                });
            }
            if band.radii.windows(2).any(|p| p[0] >= p[1]) {
                return Err(RadSymError::InvalidConfig {
                    reason: "every band's radii must be strictly increasing",
                });
            }
            positive(
                band.smoothing_factor,
                "smoothing_factor must be finite and > 0",
            )?;
        }
        non_negative(
            self.gradient_threshold,
            "gradient_threshold must be finite and >= 0",
        )
    }
}

/// Fused RSD responses of several radius bands over one gradient, voting each
/// distinct radius once.
///
/// Returns one [`ResponseMap`](super::extract::ResponseMap) per band, in band
/// order; band `i` is, up to `f32` rounding, the response
/// [`rsd_response_fused`] gives for `radii = bands[i].radii`,
/// `smoothing_factor = bands[i].smoothing_factor` and the shared threshold and
/// polarity. Where bands overlap — e.g. the tiers of a multi-scale or adaptive
/// search — the shared radii are voted once instead of once per band.
///
/// # How
///
/// The union of the radii is cut at the band boundaries into segments (maximal
/// runs of radii that belong to the same bands, at most 16 radii each). Every
/// segment is voted into its own accumulator; band `i` is the sum of
/// its segments' accumulators, in ascending radius order, then blurred with
/// `sigma = smoothing_factor * median(radii)` like [`rsd_response_fused`].
/// See [`RsdBandsConfig::scratch_budget_bytes`] for the memory bound.
///
/// # Relation to `rsd_response_fused`
///
/// The sums differ from one [`rsd_response_fused`] per band by `f32` rounding
/// only (in practice ~1e-6 of the band's peak): this function sums a pixel's
/// votes per segment first and then across segments. A band of one segment
/// gives the same bits.
///
/// The output does not depend on the scratch budget, on `rayon`, or on the
/// thread count.
///
/// # Example
///
/// ```rust
/// use radsym::{ImageView, Polarity, RsdBand, RsdBandsConfig, sobel_gradient};
/// use radsym::propose::rsd::rsd_response_fused_bands;
///
/// let size = 64usize;
/// let mut data = vec![0u8; size * size];
/// for y in 0..size {
///     for x in 0..size {
///         let (dx, dy) = (x as f32 - 32.0, y as f32 - 32.0);
///         if (dx * dx + dy * dy).sqrt() <= 10.0 { data[y * size + x] = 255; }
///     }
/// }
/// let image = ImageView::from_slice(&data, size, size).unwrap();
/// let grad = sobel_gradient(&image).unwrap();
/// let config = RsdBandsConfig::new(
///     vec![
///         RsdBand::new((4..=12).collect(), 0.5),
///         RsdBand::new((8..=20).collect(), 0.5),
///     ],
///     1.0,
///     Polarity::Bright,
/// );
/// let responses = rsd_response_fused_bands(&grad, &config).unwrap();
/// assert_eq!(responses.len(), 2);
/// ```
pub fn rsd_response_fused_bands(
    gradient: &GradientField,
    config: &RsdBandsConfig,
) -> Result<Vec<super::extract::ResponseMap>> {
    config.validate()?;
    let bands: Vec<(&[u32], Scalar)> = config
        .bands
        .iter()
        .map(|b| (b.radii.as_slice(), b.smoothing_factor))
        .collect();
    let maps = super::bands::fused_bands_pass(
        gradient,
        &bands,
        config.gradient_threshold,
        config.polarity,
        config.scratch_budget_bytes,
    )?;
    Ok(maps
        .into_iter()
        .map(|m| super::extract::ResponseMap::new(m, super::seed::ProposalSource::Rsd))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::{sobel_gradient, thin_gradient};
    use crate::core::image_view::ImageView;
    use crate::core::nms::{NmsConfig, non_maximum_suppression};

    fn make_disk(size: usize, cx: f32, cy: f32, radius: f32) -> Vec<u8> {
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if (dx * dx + dy * dy).sqrt() <= radius {
                    data[y * size + x] = 255;
                }
            }
        }
        data
    }

    #[test]
    fn rsd_detects_bright_disk() {
        let size = 64;
        let cx = 32.0;
        let cy = 32.0;
        let data = make_disk(size, cx, cy, 8.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let config = RsdConfig {
            radii: vec![7, 8, 9],
            polarity: Polarity::Bright,
            ..RsdConfig::default()
        };
        let response = rsd_response_fused(&grad, &config).unwrap();

        let peaks = non_maximum_suppression(
            &response.view(),
            &NmsConfig {
                radius: 5,
                threshold: 0.0,
                max_detections: 5,
            },
        );

        assert!(!peaks.is_empty(), "should detect at least one peak");
        let best = &peaks[0];
        let err = ((best.position.x - cx).powi(2) + (best.position.y - cy).powi(2)).sqrt();
        assert!(
            err < 5.0,
            "peak at ({}, {}) too far from center ({cx}, {cy}), error={err}",
            best.position.x,
            best.position.y
        );
    }

    #[test]
    fn thin_then_rsd_still_detects_center() {
        // Accuracy-preserving acceptance: thinning the gradient before voting
        // must still localize the disk center (within the same 5px tolerance).
        let size = 64;
        let cx = 32.0;
        let cy = 32.0;
        let data = make_disk(size, cx, cy, 8.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let thin = thin_gradient(&grad).unwrap();

        let config = RsdConfig {
            radii: vec![7, 8, 9],
            polarity: Polarity::Bright,
            gradient_threshold: 1.0, // positive: where the voting-cost win lives
            ..RsdConfig::default()
        };
        let response = rsd_response_fused(&thin, &config).unwrap();

        let peaks = non_maximum_suppression(
            &response.view(),
            &NmsConfig {
                radius: 5,
                threshold: 0.0,
                max_detections: 5,
            },
        );

        assert!(!peaks.is_empty(), "should detect at least one peak");
        let best = &peaks[0];
        let err = ((best.position.x - cx).powi(2) + (best.position.y - cy).powi(2)).sqrt();
        assert!(
            err < 5.0,
            "thinned peak at ({}, {}) too far from center ({cx}, {cy}), error={err}",
            best.position.x,
            best.position.y
        );
    }

    #[test]
    fn thin_reduces_voting_pixel_count() {
        // The mechanism behind the perf win: thinning cuts the number of pixels
        // whose magnitude clears a positive threshold.
        let size = 96;
        let data = make_disk(size, 48.0, 48.0, 16.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let thin = thin_gradient(&grad).unwrap();

        let threshold = 1.0f32;
        let count = |g: &crate::core::gradient::GradientField| -> usize {
            (0..g.height())
                .flat_map(|y| (0..g.width()).map(move |x| (x, y)))
                .filter(|&(x, y)| g.magnitude(x, y).unwrap() > threshold)
                .count()
        };
        let before = count(&grad);
        let after = count(&thin);
        assert!(before > 0);
        assert!(
            after < before,
            "thinning should reduce strong-edge count: before={before}, after={after}"
        );
    }

    #[test]
    fn rsd_response_dimensions() {
        let size = 48;
        let data = vec![128u8; size * size];
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let response = rsd_response_fused(&grad, &RsdConfig::default()).unwrap();
        assert_eq!(response.response().width(), size);
        assert_eq!(response.response().height(), size);
    }

    #[test]
    fn rsd_multiple_targets() {
        let size = 100;
        let mut data = vec![0u8; size * size];

        // Two disks
        let centers = [(30.0f32, 30.0f32), (70.0f32, 70.0f32)];
        for &(cx, cy) in &centers {
            for y in 0..size {
                for x in 0..size {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    if (dx * dx + dy * dy).sqrt() <= 8.0 {
                        data[y * size + x] = 255;
                    }
                }
            }
        }

        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let config = RsdConfig {
            radii: vec![7, 8, 9],
            polarity: Polarity::Bright,
            ..RsdConfig::default()
        };
        let response = rsd_response_fused(&grad, &config).unwrap();

        let peaks = non_maximum_suppression(
            &response.view(),
            &NmsConfig {
                radius: 10,
                threshold: 0.0,
                max_detections: 10,
            },
        );

        assert!(
            peaks.len() >= 2,
            "should detect at least 2 targets, got {}",
            peaks.len()
        );

        // Verify both centers are found
        for &(cx, cy) in &centers {
            let found = peaks.iter().any(|p| {
                let err = ((p.position.x - cx).powi(2) + (p.position.y - cy).powi(2)).sqrt();
                err < 8.0
            });
            assert!(found, "did not find center near ({cx}, {cy})");
        }
    }

    #[test]
    fn default_config_passes_validation() {
        RsdConfig::default().validate().unwrap();
    }

    #[test]
    fn empty_radii_fails_validation() {
        let config = RsdConfig {
            radii: vec![],
            ..RsdConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn zero_smoothing_factor_fails_validation() {
        let config = RsdConfig {
            smoothing_factor: 0.0,
            ..RsdConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn rsd_gradient_threshold_reduces_noise() {
        let size = 64;
        let data = make_disk(size, 32.0, 32.0, 8.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let no_thresh = rsd_response_fused(
            &grad,
            &RsdConfig {
                radii: vec![8],
                gradient_threshold: 0.0,
                ..RsdConfig::default()
            },
        )
        .unwrap();

        let with_thresh = rsd_response_fused(
            &grad,
            &RsdConfig {
                radii: vec![8],
                gradient_threshold: 5.0,
                ..RsdConfig::default()
            },
        )
        .unwrap();

        // Peak should still be present but background should be lower
        let nms = NmsConfig {
            radius: 5,
            threshold: 0.0,
            max_detections: 1,
        };
        let peaks_no = non_maximum_suppression(&no_thresh.view(), &nms);
        let peaks_th = non_maximum_suppression(&with_thresh.view(), &nms);

        assert!(!peaks_no.is_empty());
        assert!(!peaks_th.is_empty());

        // Both should find the center
        let err_no = ((peaks_no[0].position.x - 32.0).powi(2)
            + (peaks_no[0].position.y - 32.0).powi(2))
        .sqrt();
        let err_th = ((peaks_th[0].position.x - 32.0).powi(2)
            + (peaks_th[0].position.y - 32.0).powi(2))
        .sqrt();
        assert!(err_no < 5.0);
        assert!(err_th < 5.0);
    }

    #[test]
    fn rsd_fused_detects_bright_disk() {
        let size = 80;
        let data = make_disk(size, 40.0, 40.0, 12.0);
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let config = RsdConfig {
            radii: vec![11, 12, 13],
            gradient_threshold: 1.0,
            polarity: Polarity::Bright,
            ..RsdConfig::default()
        };

        let response = rsd_response_fused(&grad, &config).unwrap();
        let resp_data = response.response().data();
        let (max_idx, _) = resp_data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap();
        let peak_x = max_idx % size;
        let peak_y = max_idx / size;
        let dx = peak_x as f32 - 40.0;
        let dy = peak_y as f32 - 40.0;
        assert!(
            (dx * dx + dy * dy).sqrt() < 5.0,
            "fused RSD peak at ({peak_x}, {peak_y}) too far from center (40, 40)"
        );
    }

    #[test]
    fn rsd_fused_dimensions_match() {
        let data = vec![128u8; 40 * 30];
        let image = ImageView::from_slice(&data, 40, 30).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let response = rsd_response_fused(&grad, &RsdConfig::default()).unwrap();
        assert_eq!(response.response().width(), 40);
        assert_eq!(response.response().height(), 30);
    }
}
