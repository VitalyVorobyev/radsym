//! High-level detection pipeline.
//!
//! Provides a single-call entry point for the common propose-refine-score
//! workflow. Power users can still compose the individual stages manually.

use crate::core::coords::PixelCoord;
use crate::core::error::Result;
use crate::core::geometry::{Circle, Ellipse, Rect};
use crate::core::gradient::{GradientField, GradientOperator, SourcePixel, compute_gradient};
use crate::core::image_view::ImageView;
use crate::core::nms::NmsConfig;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;
use crate::diagnostics::detection::{DetectionDiagnostics, RejectedProposal, RejectionReason};
use crate::propose::extract::extract_proposals;
use crate::propose::frst::{FrstConfig, FrstTuning, frst_response};
use crate::propose::rsd::{RsdConfig, rsd_response_fused_tilted};
use crate::propose::seed::Proposal;
use crate::propose::tilt::Tilt;
use crate::refine::circle::{CircleRefineConfig, refine_circle_with_polarity};
use crate::refine::ellipse::{EllipseRefineConfig, find_ellipse};
use crate::refine::result::{RefinementResult, RefinementStatus, Uncertainty};
use crate::support::radial_profile::peak_radius;
use crate::support::score::{
    ScoringConfig, SupportScore, SupportScoreBreakdown, score_circle_with_polarity,
    score_ellipse_with_polarity,
};

/// Voting algorithm that [`detect_circles`] uses to propose centers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub enum Proposer {
    /// [`frst_response`]: the most selective, and the default.
    #[default]
    Frst,
    /// [`rsd_response_fused`](crate::rsd_response_fused): several times faster, and as
    /// good when the sizes are known within a factor of about three. Ignores
    /// [`alpha`](FrstTuning::alpha).
    RsdFused,
}

/// Aggregated configuration for [`detect_circles`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct DetectCirclesConfig {
    /// Candidate FRST voting radii, in pixels; at least one, each at least 1.
    ///
    /// For separate targets of unknown size, radii about 15% apart cover a wide
    /// range. A dense pattern needs a narrow one.
    ///
    /// The single source of truth for the radii the pipeline votes over:
    /// `advanced.frst` carries no radii of its own ([`detect_circles`] combines
    /// the two to build the working FRST config).
    #[cfg_attr(
        feature = "schemars",
        schemars(length(min = 1), inner(range(min = 1)), extend("x-unit" = "px"))
    )]
    pub radii: Vec<u32>,
    /// Which polarity to detect.
    ///
    /// The single source of truth for voting and extraction polarity:
    /// `advanced.frst` carries no polarity of its own.
    pub polarity: Polarity,
    /// Approximate expected radius used as the initial circle hypothesis,
    /// in pixels; must be greater than 0.
    ///
    /// Fallback for scoring and refinement when no circular edge is found around
    /// a proposal within the range of `radii`.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0.0)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub radius_hint: Scalar,
    /// Voting algorithm.
    pub proposer: Proposer,
    /// Minimum support score to keep a detection (in `[0, 1]`).
    ///
    /// The score is roughly the visible fraction of the circle; see
    /// [`score`](crate::support::score) for its definition.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub min_score: Scalar,
    /// Gradient operator to use (default: Sobel).
    pub gradient_operator: GradientOperator,
    /// Optional rectangular region of interest.
    ///
    /// When set, the whole pipeline (gradient, voting, scoring, refinement) runs
    /// only inside this rectangle, and the returned detection centers are
    /// translated back to full-frame image coordinates. `None` / `null` (the
    /// default) searches the entire image. An out-of-bounds rectangle is a hard
    /// error.
    pub roi: Option<Rect>,
    /// Advanced per-stage configuration.
    pub advanced: DetectCirclesAdvanced,
}

/// Advanced per-stage configuration for [`DetectCirclesConfig`].
///
/// These are the individual stage configs assembled by the one-call
/// [`detect_circles`] pipeline. Most callers should leave them at their
/// defaults and drive detection through the stable [`DetectCirclesConfig`]
/// fields; the stage configs are split out here for power users who need to
/// tune FRST voting, NMS, scoring, or refinement directly.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct DetectCirclesAdvanced {
    /// FRST voting tuning (alpha, gradient threshold, smoothing).
    ///
    /// `radii` and `polarity` are *not* part of this tuning: the pipeline takes
    /// them from the top-level `radii` and `polarity` fields (see
    /// [`FrstTuning::to_frst_config`]).
    pub frst: FrstTuning,
    /// Non-maximum suppression for proposal extraction.
    pub nms: NmsConfig,
    /// Support scoring configuration.
    pub scoring: ScoringConfig,
    /// Iterative circle refinement configuration.
    pub refinement: CircleRefineConfig,
}

/// Default of [`DetectCirclesConfig::min_score`]: above what refined proposals
/// score in pure noise (`noise_gives_no_detections` in `tests/accuracy.rs`).
const DEFAULT_MIN_SCORE: Scalar = 0.5;

/// A refined shape has to lie on its edge, up to this many pixels. Otherwise a
/// wrong shape gets the score of a strong edge nearby.
const MAX_EDGE_OFFSET: Scalar = 2.0;

impl DetectCirclesConfig {
    /// Validate this configuration and those of all stages.
    pub fn validate(&self) -> Result<()> {
        use crate::core::validate::{in_range, positive};
        positive(self.radius_hint, "radius_hint must be finite and > 0")?;
        in_range(self.min_score, 0.0..=1.0, "min_score must be in 0..=1")?;
        self.frst_config().validate()?;
        self.advanced.nms.validate()?;
        self.advanced.scoring.validate()?;
        self.advanced.refinement.validate()
    }

    fn frst_config(&self) -> FrstConfig {
        self.advanced
            .frst
            .to_frst_config(self.radii.clone(), self.polarity)
    }

    fn rsd_config(&self) -> RsdConfig {
        RsdConfig {
            radii: self.radii.clone(),
            gradient_threshold: self.advanced.frst.gradient_threshold,
            polarity: self.polarity,
            smoothing_factor: self.advanced.frst.smoothing_factor,
        }
    }
}

impl Default for DetectCirclesConfig {
    fn default() -> Self {
        Self {
            radii: FrstConfig::default().radii,
            polarity: Polarity::Both,
            radius_hint: 10.0,
            proposer: Proposer::default(),
            min_score: DEFAULT_MIN_SCORE,
            gradient_operator: GradientOperator::default(),
            roi: None,
            advanced: DetectCirclesAdvanced::default(),
        }
    }
}

impl DetectCirclesConfig {
    /// Build a configuration for the given candidate FRST radii.
    ///
    /// This is the builder entry point: it starts from
    /// [`DetectCirclesConfig::default()`] and overrides only the top-level
    /// voting [`radii`](DetectCirclesConfig::radii) with the collected
    /// iterator. Chain the setter methods to override further fields, e.g.:
    ///
    /// ```rust
    /// use radsym::pipeline::DetectCirclesConfig;
    /// use radsym::Polarity;
    ///
    /// let config = DetectCirclesConfig::for_radii([9, 10, 11])
    ///     .polarity(Polarity::Bright)
    ///     .radius_hint(10.0)
    ///     .min_score(0.6);
    /// ```
    pub fn for_radii(radii: impl IntoIterator<Item = u32>) -> Self {
        Self {
            radii: radii.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Set the detection polarity (chainable).
    ///
    /// This is the single source of truth for polarity: [`detect_circles`] drives
    /// FRST voting and proposal extraction from it (combining it with
    /// [`DetectCirclesAdvanced::frst`] to build the working FRST config).
    pub fn polarity(mut self, polarity: Polarity) -> Self {
        self.polarity = polarity;
        self
    }

    /// Set the expected radius used as the initial circle hypothesis (chainable).
    pub fn radius_hint(mut self, radius_hint: Scalar) -> Self {
        self.radius_hint = radius_hint;
        self
    }

    /// Set the voting algorithm (chainable).
    pub fn proposer(mut self, proposer: Proposer) -> Self {
        self.proposer = proposer;
        self
    }

    /// Set the minimum support score required to keep a detection (chainable).
    pub fn min_score(mut self, min_score: Scalar) -> Self {
        self.min_score = min_score;
        self
    }

    /// Set the gradient operator used for the pipeline (chainable).
    pub fn gradient_operator(mut self, gradient_operator: GradientOperator) -> Self {
        self.gradient_operator = gradient_operator;
        self
    }

    /// Restrict detection to a rectangular region of interest (chainable).
    ///
    /// The whole pipeline runs only inside `rect`; returned detection centers are
    /// translated back to full-frame image coordinates. An out-of-bounds
    /// rectangle makes [`detect_circles`] return an
    /// [`InvalidDimensions`](crate::RadSymError::InvalidDimensions) error.
    pub fn roi(mut self, rect: Rect) -> Self {
        self.roi = Some(rect);
        self
    }
}

/// A detected circle with its support score and refinement status.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::de::DeserializeOwned"
    ))
)]
#[non_exhaustive]
pub struct Detection<T> {
    /// Refined geometric hypothesis.
    pub hypothesis: T,
    /// Support score from gradient evidence.
    pub score: SupportScore,
    /// Refinement convergence status.
    pub status: RefinementStatus,
    /// Uncertainty of the hypothesis, if the final fit to the edge succeeded.
    #[cfg_attr(feature = "serde", serde(default))]
    pub uncertainty: Option<Uncertainty>,
}

/// The concrete result type produced by [`detect_circles`].
///
/// An alias for [`Detection<Circle>`](Detection).
pub type CircleDetection = Detection<Circle>;

/// The concrete result type produced by [`detect_ellipses`].
///
/// An alias for [`Detection<Ellipse>`](Detection).
pub type EllipseDetection = Detection<Ellipse>;

/// Configuration for [`detect_ellipses`].
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct DetectEllipsesConfig {
    /// How to find and accept candidates. `radii` and `radius_hint` are mean radii
    /// of the ellipses; `advanced.refinement` is not used.
    ///
    /// Without `tilts`, let the radii start at the smallest semi-minor axis:
    /// larger votes from the flat sides of an ellipse miss its center.
    pub search: DetectCirclesConfig,
    /// Ellipse refinement, including the largest accepted axis ratio.
    pub refinement: EllipseRefineConfig,
    /// Tilts to vote for, each at the price of one vote. Needs
    /// [`Proposer::RsdFused`]. Empty (the default) votes for circles, which also finds
    /// separate ellipses; see [`rsd_response_fused_tilted`] for when that is not
    /// enough.
    pub tilts: Vec<Tilt>,
}

impl DetectEllipsesConfig {
    /// Validate this configuration.
    pub fn validate(&self) -> Result<()> {
        self.search.validate()?;
        self.refinement.validate()?;
        self.tilts.iter().try_for_each(Tilt::validate)?;
        if !self.tilts.is_empty() && self.search.proposer != Proposer::RsdFused {
            return Err(crate::core::error::RadSymError::InvalidConfig {
                reason: "tilts need the rsd_fused proposer",
            });
        }
        Ok(())
    }
}

impl From<DetectCirclesConfig> for DetectEllipsesConfig {
    fn from(search: DetectCirclesConfig) -> Self {
        Self {
            search,
            refinement: EllipseRefineConfig::default(),
            tilts: Vec::new(),
        }
    }
}

/// Detect circles in a grayscale image using the full propose-refine-score pipeline.
///
/// This is a convenience wrapper around the composable stages:
/// 1. Gradient computation (Sobel by default; set via
///    [`gradient_operator`](DetectCirclesConfig::gradient_operator))
/// 2. Center voting ([`proposer`](DetectCirclesConfig::proposer)) and NMS
/// 3. Iterative circle refinement; proposals without a circular edge are dropped
/// 4. Support scoring of the refined circle, filtering by
///    [`min_score`](DetectCirclesConfig::min_score), and removal of duplicates
///
/// Returns detections sorted by descending support score.
///
/// # Example
///
/// ```rust
/// use radsym::pipeline::{detect_circles, DetectCirclesConfig};
/// use radsym::{ImageView, Polarity};
///
/// let size = 64;
/// let mut data = vec![0u8; size * size];
/// for y in 0..size {
///     for x in 0..size {
///         let dx = x as f32 - 32.0;
///         let dy = y as f32 - 32.0;
///         if (dx * dx + dy * dy).sqrt() <= 10.0 {
///             data[y * size + x] = 255;
///         }
///     }
/// }
/// let image = ImageView::from_slice(&data, size, size).unwrap();
///
/// let config = DetectCirclesConfig::for_radii([9, 10, 11])
///     .polarity(Polarity::Bright)
///     .radius_hint(10.0);
///
/// let detections = detect_circles(&image, &config).unwrap();
/// assert!(!detections.is_empty());
/// ```
pub fn detect_circles<P: SourcePixel>(
    image: &ImageView<'_, P>,
    config: &DetectCirclesConfig,
) -> Result<Vec<CircleDetection>> {
    detect_circles_with_diagnostics(image, config).map(|(detections, _)| detections)
}

/// Detect circles and also return diagnostic evidence about the run.
///
/// This is the diagnostics-channel companion to [`detect_circles`]: it returns
/// the same `Vec<CircleDetection>` result plus a [`DetectionDiagnostics`]
/// carrying the response map, the raw proposals, the rejected candidates with
/// their [`RejectionReason`], and a per-detection [`SupportScoreBreakdown`].
/// Use [`detect_circles`] when only the result is needed.
///
/// The diagnostics' `score_breakdowns` vec is index-aligned with the returned
/// detections.
///
/// # Example
///
/// ```rust
/// use radsym::pipeline::{detect_circles_with_diagnostics, DetectCirclesConfig};
/// use radsym::{ImageView, Polarity};
///
/// let size = 64;
/// let mut data = vec![0u8; size * size];
/// for y in 0..size {
///     for x in 0..size {
///         let dx = x as f32 - 32.0;
///         let dy = y as f32 - 32.0;
///         if (dx * dx + dy * dy).sqrt() <= 10.0 {
///             data[y * size + x] = 255;
///         }
///     }
/// }
/// let image = ImageView::from_slice(&data, size, size).unwrap();
/// let config = DetectCirclesConfig::for_radii([9, 10, 11]).polarity(Polarity::Bright);
///
/// let (detections, diagnostics) = detect_circles_with_diagnostics(&image, &config).unwrap();
/// assert_eq!(detections.len(), diagnostics.score_breakdowns.len());
/// ```
pub fn detect_circles_with_diagnostics<P: SourcePixel>(
    image: &ImageView<'_, P>,
    config: &DetectCirclesConfig,
) -> Result<(Vec<CircleDetection>, DetectionDiagnostics)> {
    config.validate()?;
    run_detection(
        image,
        config,
        &[],
        |gradient, circle| {
            let refinement = &config.advanced.refinement;
            refine_circle_with_polarity(gradient, circle, config.polarity, refinement)
        },
        |gradient, circle, max_offset| {
            let scoring = &config.advanced.scoring;
            score_circle_with_polarity(gradient, circle, config.polarity, max_offset, scoring)
        },
    )
}

/// Detect ellipses, such as circles seen at an angle.
///
/// The same pipeline as [`detect_circles`], but an ellipse is fitted to the gradient
/// around every proposal, and then to its edge. The center of the ellipse is not
/// quite the image of the circle's center, unless the camera is far away.
///
/// # Example
///
/// ```rust
/// use radsym::{DetectCirclesConfig, ImageView, Polarity, detect_ellipses};
///
/// let size = 96;
/// let data: Vec<u8> = (0..size * size)
///     .map(|i| {
///         let (x, y) = ((i % size) as f32 - 48.0, (i / size) as f32 - 48.0);
///         if (x / 20.0).powi(2) + (y / 14.0).powi(2) <= 1.0 { 200 } else { 50 }
///     })
///     .collect();
/// let image = ImageView::from_slice(&data, size, size).unwrap();
///
/// let search = DetectCirclesConfig::for_radii(14..=20).polarity(Polarity::Bright);
/// let found = detect_ellipses(&image, &search.into()).unwrap();
/// assert_eq!(found.len(), 1);
/// assert!((found[0].hypothesis.semi_major - 20.0).abs() < 0.2);
/// assert!((found[0].hypothesis.semi_minor - 14.0).abs() < 0.2);
/// ```
pub fn detect_ellipses<P: SourcePixel>(
    image: &ImageView<'_, P>,
    config: &DetectEllipsesConfig,
) -> Result<Vec<EllipseDetection>> {
    detect_ellipses_with_diagnostics(image, config).map(|(detections, _)| detections)
}

/// [`detect_ellipses`] with the evidence of the run; see
/// [`detect_circles_with_diagnostics`].
pub fn detect_ellipses_with_diagnostics<P: SourcePixel>(
    image: &ImageView<'_, P>,
    config: &DetectEllipsesConfig,
) -> Result<(Vec<EllipseDetection>, DetectionDiagnostics)> {
    config.validate()?;
    let DetectEllipsesConfig {
        search,
        refinement,
        tilts,
    } = config;
    // The radii are not empty.
    let radii = (
        search.radii.iter().min().map_or(0.0, |&r| r as Scalar),
        search.radii.iter().max().map_or(0.0, |&r| r as Scalar),
    );
    run_detection(
        image,
        search,
        tilts,
        |gradient, circle| {
            let scoring = &search.advanced.scoring;
            find_ellipse(
                gradient,
                circle,
                radii,
                search.polarity,
                refinement,
                scoring,
            )
        },
        |gradient, ellipse, max_offset| {
            let scoring = &search.advanced.scoring;
            score_ellipse_with_polarity(gradient, ellipse, search.polarity, max_offset, scoring)
        },
    )
}

/// A shape the pipeline can detect.
trait Shape: Send + Copy + From<Circle> {
    fn center_mut(&mut self) -> &mut PixelCoord;
    /// The circle of the same center and mean radius.
    fn mean_circle(&self) -> Circle;
}

impl Shape for Circle {
    fn center_mut(&mut self) -> &mut PixelCoord {
        &mut self.center
    }
    fn mean_circle(&self) -> Circle {
        *self
    }
}

impl Shape for Ellipse {
    fn center_mut(&mut self) -> &mut PixelCoord {
        &mut self.center
    }
    fn mean_circle(&self) -> Circle {
        Circle::new(self.center, self.mean_radius())
    }
}

/// Apply `f` to every item, in parallel with the `rayon` feature. The results are
/// in the order of the items either way.
fn map_in_order<I: Sync, O: Send>(items: &[I], f: impl Fn(&I) -> O + Sync + Send) -> Vec<O> {
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        items.par_iter().map(f).collect()
    }
    #[cfg(not(feature = "rayon"))]
    items.iter().map(f).collect()
}

/// The pipeline behind [`detect_circles`] and [`detect_ellipses`], which differ in
/// how they refine and score a proposal. `config` must be valid.
///
/// The diagnostic evidence is always built; its cost is negligible next to the
/// gradient field and the response map.
fn run_detection<P: SourcePixel, T: Shape>(
    image: &ImageView<'_, P>,
    config: &DetectCirclesConfig,
    tilts: &[Tilt],
    refine: impl Fn(&GradientField, &Circle) -> Result<RefinementResult<T>> + Sync,
    score: impl Fn(&GradientField, &T, Scalar) -> SupportScoreBreakdown + Sync,
) -> Result<(Vec<Detection<T>>, DetectionDiagnostics)> {
    // Crop to the region of interest (the full frame when `roi` is None). The
    // returned view is a zero-copy, stride-preserving window, so the gradient
    // and every downstream stage operate only on the ROI.
    let roi = config
        .roi
        .unwrap_or_else(|| Rect::new(0, 0, image.width(), image.height()));
    let work = image.roi(roi.x, roi.y, roi.width, roi.height)?;

    let gradient = compute_gradient(&work, config.gradient_operator)?;

    let response = match config.proposer {
        Proposer::Frst => frst_response(&gradient, &config.frst_config())?,
        Proposer::RsdFused => {
            let tilts = if tilts.is_empty() {
                &[Tilt::NONE]
            } else {
                tilts
            };
            rsd_response_fused_tilted(&gradient, &config.rsd_config(), tilts)?
        }
    };

    let mut proposals = extract_proposals(&response, &config.advanced.nms, config.polarity);

    // Give each proposal its own radius: the strongest circular edge around it
    // within the voted range. The per-radius FRST responses cannot tell, because
    // each is normalized by its own maximum.
    let radius_range = (
        config
            .radii
            .iter()
            .min()
            .map_or(0.0, |&r| r as Scalar - 1.0),
        config
            .radii
            .iter()
            .max()
            .map_or(0.0, |&r| r as Scalar + 1.0),
    );
    let radii = map_in_order(&proposals, |proposal| {
        peak_radius(
            &gradient,
            proposal.seed.position,
            radius_range,
            config.polarity,
            config.advanced.scoring.num_angular_samples,
        )
    });
    for (proposal, radius) in proposals.iter_mut().zip(radii) {
        proposal.scale_hint = radius;
    }

    let mut rejected: Vec<RejectedProposal> = Vec::new();
    let mut reject = |proposal: &Proposal, reason, score| {
        rejected.push(RejectedProposal {
            proposal: proposal.clone(),
            reason,
            score,
        });
    };

    // `None` stands for a failed refinement; the score is then the proposal's.
    let evaluated = map_in_order(&proposals, |proposal| -> Result<_> {
        // Use the proposal's own radius when available, else the global hint.
        let radius = proposal.scale_hint.unwrap_or(config.radius_hint);
        let circle = Circle::new(proposal.seed.position, radius);
        let refined = refine(&gradient, &circle)?;
        Ok(match refined.status {
            RefinementStatus::Degenerate | RefinementStatus::OutOfBounds => {
                (None, score(&gradient, &circle.into(), Scalar::INFINITY))
            }
            _ => {
                let breakdown = score(&gradient, &refined.hypothesis, MAX_EDGE_OFFSET);
                (Some(refined), breakdown)
            }
        })
    });

    let mut candidates: Vec<(&Proposal, Detection<T>, SupportScoreBreakdown)> = Vec::new();
    for (proposal, evaluated) in proposals.iter().zip(evaluated) {
        let (refined, breakdown) = evaluated?;
        let Some(refined) = refined else {
            reject(proposal, RejectionReason::RefinementFailed, breakdown);
            continue;
        };
        if breakdown.is_degenerate {
            reject(proposal, RejectionReason::Degenerate, breakdown);
        } else if breakdown.total < config.min_score {
            reject(proposal, RejectionReason::LowScore, breakdown);
        } else {
            let detection = Detection {
                hypothesis: refined.hypothesis,
                score: breakdown.score(),
                status: refined.status,
                uncertainty: refined.uncertainty,
            };
            candidates.push((proposal, detection, breakdown));
        }
    }

    // Best first; the sort is stable, so equal scores keep the proposal order.
    candidates.sort_by(|a, b| b.2.total.total_cmp(&a.2.total));

    // Several proposals can converge to one circle: keep the best.
    let mut accepted: Vec<(Detection<T>, SupportScoreBreakdown)> = Vec::new();
    for (proposal, detection, breakdown) in candidates {
        let circle = detection.hypothesis.mean_circle();
        if accepted
            .iter()
            .any(|(kept, _)| same_circle(&kept.hypothesis.mean_circle(), &circle))
        {
            reject(proposal, RejectionReason::Duplicate, breakdown);
        } else {
            accepted.push((detection, breakdown));
        }
    }

    let (mut detections, score_breakdowns): (Vec<Detection<T>>, Vec<SupportScoreBreakdown>) =
        accepted.into_iter().unzip();

    // Translate ROI-local detection centers back to full-frame coordinates.
    // Diagnostics (response map, proposals) stay in ROI-local space, consistent
    // with the ROI-sized response map.
    if roi.x != 0 || roi.y != 0 {
        let (dx, dy) = (roi.x as Scalar, roi.y as Scalar);
        for det in &mut detections {
            let center = det.hypothesis.center_mut();
            center.x += dx;
            center.y += dy;
        }
    }

    let diagnostics = DetectionDiagnostics {
        response,
        proposals,
        rejected,
        score_breakdowns,
    };

    Ok((detections, diagnostics))
}

/// Whether two circles describe the same target: nowhere farther apart than half
/// the smaller radius. Concentric circles of clearly different radii differ.
fn same_circle(a: &Circle, b: &Circle) -> bool {
    (a.center - b.center).norm() + (a.radius - b.radius).abs() < 0.5 * a.radius.min(b.radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_circles_finds_synthetic_disk() {
        let size = 128;
        let cx = 64.0f32;
        let cy = 64.0f32;
        let radius = 18.0f32;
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
        let image = ImageView::from_slice(&data, size, size).unwrap();

        let config = DetectCirclesConfig {
            radii: vec![17, 18, 19],
            polarity: Polarity::Bright,
            radius_hint: radius,
            advanced: DetectCirclesAdvanced {
                frst: FrstTuning {
                    gradient_threshold: 1.0,
                    ..FrstTuning::default()
                },
                ..DetectCirclesAdvanced::default()
            },
            ..DetectCirclesConfig::default()
        };

        let detections = detect_circles(&image, &config).unwrap();
        assert!(!detections.is_empty(), "should detect the synthetic disk");

        let best = &detections[0];
        let dx = best.hypothesis.center.x - cx;
        let dy = best.hypothesis.center.y - cy;
        assert!(
            (dx * dx + dy * dy).sqrt() < 3.0,
            "center should be near ({cx}, {cy}), got ({}, {})",
            best.hypothesis.center.x,
            best.hypothesis.center.y,
        );
    }

    #[test]
    fn builder_chain_sets_expected_fields() {
        let config = DetectCirclesConfig::for_radii([9, 10, 11])
            .polarity(Polarity::Bright)
            .radius_hint(12.5)
            .min_score(0.2)
            .gradient_operator(GradientOperator::Scharr);

        // for_radii sets the top-level voting radii.
        assert_eq!(config.radii, vec![9, 10, 11]);
        // polarity sets the top-level field — the single source of truth.
        assert_eq!(config.polarity, Polarity::Bright);
        // remaining chainable setters.
        assert_eq!(config.radius_hint, 12.5);
        assert_eq!(config.min_score, 0.2);
        assert_eq!(config.gradient_operator, GradientOperator::Scharr);

        // Untouched fields fall back to the defaults.
        let defaults = DetectCirclesConfig::default();
        assert_eq!(config.advanced.nms.radius, defaults.advanced.nms.radius);
        assert_eq!(
            config.advanced.refinement.max_iterations,
            defaults.advanced.refinement.max_iterations
        );
    }

    #[test]
    fn invalid_refinement_config_returns_error() {
        let size = 64;
        let data = vec![128u8; size * size];
        let image = ImageView::from_slice(&data, size, size).unwrap();

        let config = DetectCirclesConfig {
            advanced: DetectCirclesAdvanced {
                refinement: CircleRefineConfig {
                    max_iterations: 0,
                    ..CircleRefineConfig::default()
                },
                ..DetectCirclesAdvanced::default()
            },
            ..DetectCirclesConfig::default()
        };

        let result = detect_circles(&image, &config);
        assert!(
            matches!(
                result,
                Err(crate::core::error::RadSymError::InvalidConfig { .. })
            ),
            "expected InvalidConfig error, got {result:?}"
        );
    }

    #[test]
    fn detect_circles_with_diagnostics_matches_detect_circles() {
        let size = 128;
        let cx = 64.0f32;
        let cy = 64.0f32;
        let radius = 18.0f32;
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
        let image = ImageView::from_slice(&data, size, size).unwrap();

        let config = DetectCirclesConfig {
            radii: vec![17, 18, 19],
            polarity: Polarity::Bright,
            radius_hint: radius,
            advanced: DetectCirclesAdvanced {
                frst: FrstTuning {
                    gradient_threshold: 1.0,
                    ..FrstTuning::default()
                },
                ..DetectCirclesAdvanced::default()
            },
            ..DetectCirclesConfig::default()
        };

        let plain = detect_circles(&image, &config).unwrap();
        let (detailed, diagnostics) = detect_circles_with_diagnostics(&image, &config).unwrap();

        // detect_circles and the diagnostics variant agree on the detections.
        assert_eq!(plain.len(), detailed.len());
        for (a, b) in plain.iter().zip(&detailed) {
            assert_eq!(a.hypothesis.center.x, b.hypothesis.center.x);
            assert_eq!(a.hypothesis.center.y, b.hypothesis.center.y);
            assert_eq!(a.hypothesis.radius, b.hypothesis.radius);
            assert_eq!(a.score.total, b.score.total);
        }

        // Score breakdowns are index-aligned with the detections.
        assert_eq!(detailed.len(), diagnostics.score_breakdowns.len());
        for (det, breakdown) in detailed.iter().zip(&diagnostics.score_breakdowns) {
            assert_eq!(det.score.total, breakdown.total);
        }

        // The diagnostics expose the proposals that fed the pipeline.
        assert!(!diagnostics.proposals.is_empty());
    }
}
