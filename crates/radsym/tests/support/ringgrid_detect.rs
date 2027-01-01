#![allow(dead_code)]

//! Ring-grid detection: locate each ring's outer (and inner) ellipse via an RSD
//! center vote followed by local ellipse refinement.
//!
//! Shared single source of truth for `ringgrid_regression.rs` (synthetic raster)
//! and `examples/perf_export.rs` (the real `testdata/ringgrid.png` overlay), so
//! the tested pipeline and the published overlay never drift.

use std::hint::black_box;
use std::time::{Duration, Instant};

use radsym::core::gradient::{GradientField, sobel_gradient};
use radsym::core::nms::NmsConfig;
use radsym::propose::rsd::RsdConfig;
use radsym::{
    Ellipse, EllipseRefineAdvanced, EllipseRefineConfig, OwnedImage, PixelCoord, Polarity,
    Proposal, RefinementResult, RefinementStatus, ResponseMap, ScoringConfig, extract_proposals,
    refine_ellipse, rsd_response_fused, score_ellipse_support, suppress_proposals_by_distance,
};

/// Rings whose outer ellipse scores less are dropped, as in `detect_ellipses`.
const MIN_SCORE: f32 = 0.5;

/// A detected ring belongs to a label if their centers are at most this far apart.
pub const MAX_LABEL_DISTANCE: f32 = 6.0;

/// One detected ring: the outer annulus ellipse and, when recoverable, the
/// inner ellipse (both in image coordinates).
#[derive(Clone, Copy, Debug)]
pub struct RingDetection {
    pub outer: Ellipse,
    pub inner: Option<Ellipse>,
    pub seed: PixelCoord,
    pub outer_residual: f32,
}

/// A labelled marker of `testdata/ringgrid_features.json`.
pub struct Label {
    pub center: PixelCoord,
    pub outer_a: f32,
    pub outer_b: f32,
}

impl Label {
    pub fn distance(&self, ring: &RingDetection) -> f32 {
        (ring.outer.center - self.center).norm()
    }
}

/// The labels of `testdata/ringgrid.png`. They cover its lower half only; the rings
/// further up are out of focus.
pub fn labels() -> Vec<Label> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/ringgrid_features.json"
    );
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let number = |v: &serde_json::Value| v.as_f64().unwrap() as f32;
    json["detected_markers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| Label {
            center: PixelCoord::new(number(&m["center"][0]), number(&m["center"][1])),
            outer_a: number(&m["ellipse_outer"]["a"]),
            outer_b: number(&m["ellipse_outer"]["b"]),
        })
        .collect()
}

/// Wall-clock cost of each stage of [`detect_rings`], for the performance page.
#[derive(Clone, Copy, Debug, Default)]
pub struct RingStageDurations {
    pub gradient: Duration,
    pub voting: Duration,
    pub extract: Duration,
    pub score: Duration,
    pub refine: Duration,
}

/// Geometric mean-radius band for the RSD voting pass.
pub fn build_radius_band(
    base_radius: f32,
    start_scale: f32,
    stop_scale: f32,
    steps: usize,
) -> Vec<u32> {
    let start = (base_radius * start_scale).round().max(4.0) as u32;
    let stop = (base_radius * stop_scale).round().max(start as f32 + 1.0) as u32;
    if steps <= 1 || start == stop {
        return vec![start];
    }
    let mut radii = (0..steps)
        .map(|index| {
            let t = index as f32 / (steps - 1) as f32;
            (start as f32 + t * (stop - start) as f32).round() as u32
        })
        .collect::<Vec<_>>();
    radii.sort_unstable();
    radii.dedup();
    radii
}

fn outer_rsd_config(outer_hint: f32) -> RsdConfig {
    let mut rsd_config = RsdConfig::default();
    rsd_config.radii = build_radius_band(outer_hint, 0.8, 1.16, 5);
    rsd_config.gradient_threshold = 2.0;
    rsd_config.polarity = Polarity::Dark;
    rsd_config.smoothing_factor = 0.5;
    rsd_config
}

pub fn outer_ellipse_config() -> EllipseRefineConfig {
    let mut advanced = EllipseRefineAdvanced::default();
    advanced.ray_count = 96;
    advanced.radial_search_inner = 0.60;
    advanced.radial_search_outer = 1.45;
    advanced.normal_search_half_width = 6.0;
    advanced.min_inlier_coverage = 0.60;
    let mut config = EllipseRefineConfig::default();
    config.max_iterations = 5;
    config.convergence_tol = 0.05;
    config.max_center_shift_fraction = 0.40;
    config.max_axis_ratio = 1.80;
    config.advanced = advanced;
    config
}

pub fn inner_ellipse_config() -> EllipseRefineConfig {
    let mut advanced = EllipseRefineAdvanced::default();
    advanced.ray_count = 96;
    advanced.radial_search_inner = 0.75;
    advanced.radial_search_outer = 1.20;
    advanced.normal_search_half_width = 4.0;
    advanced.min_inlier_coverage = 0.55;
    let mut config = EllipseRefineConfig::default();
    config.max_iterations = 5;
    config.convergence_tol = 0.05;
    config.max_center_shift_fraction = 0.25;
    config.max_axis_ratio = 1.80;
    config.advanced = advanced;
    config
}

/// RSD center-vote proposals for the ring outer annuli, one per ring.
pub fn detect_outer_candidates(
    gradient: &GradientField,
    outer_hint: f32,
    max_candidates: usize,
) -> Vec<Proposal> {
    let response = rsd_response_fused(gradient, &outer_rsd_config(outer_hint)).unwrap();
    outer_candidates(&response, outer_hint, max_candidates)
}

fn outer_candidates(
    response: &ResponseMap,
    outer_hint: f32,
    max_candidates: usize,
) -> Vec<Proposal> {
    let mut nms_config = NmsConfig::default();
    nms_config.radius = (0.55 * outer_hint).round().max(6.0) as usize;
    nms_config.threshold = 0.01;
    nms_config.max_detections = 256;
    let proposals = extract_proposals(response, &nms_config, Polarity::Dark);
    suppress_proposals_by_distance(&proposals, 1.25 * outer_hint, max_candidates)
}

fn plausible_outer(outer: &Ellipse, outer_hint: f32) -> bool {
    let mean_radius = 0.5 * (outer.semi_major + outer.semi_minor);
    (0.6 * outer_hint..=1.6 * outer_hint).contains(&mean_radius)
}

fn plausible_inner(inner: &Ellipse, outer: &Ellipse, outer_hint: f32) -> bool {
    let mean_radius = 0.5 * (inner.semi_major + inner.semi_minor);
    let outer_mean = 0.5 * (outer.semi_major + outer.semi_minor);
    mean_radius > 0.2 * outer_hint && mean_radius < 0.9 * outer_mean
}

/// The shape of a refinement that ended on an edge.
fn accepted(
    refined: radsym::Result<RefinementResult<Ellipse>>,
) -> Option<RefinementResult<Ellipse>> {
    refined.ok().filter(|r| {
        !matches!(
            r.status,
            RefinementStatus::Degenerate | RefinementStatus::OutOfBounds
        )
    })
}

/// Add the time `f` takes to `total`.
fn timed<T>(total: &mut Duration, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let result = black_box(f());
    *total += t.elapsed();
    result
}

/// Detect ring outer (+inner) ellipses, and time the stages.
///
/// `outer_hint` is the expected outer mean radius; `inner_ratio` the expected
/// inner/outer radius ratio. Rings without an outer edge of plausible size, or with
/// too little support for it, are dropped.
pub fn detect_rings(
    image: &OwnedImage<u8>,
    outer_hint: f32,
    inner_ratio: f32,
    max_rings: usize,
) -> (Vec<RingDetection>, RingStageDurations) {
    let mut cost = RingStageDurations::default();
    let gradient = timed(&mut cost.gradient, || {
        sobel_gradient(&image.view()).unwrap()
    });
    let response = timed(&mut cost.voting, || {
        rsd_response_fused(&gradient, &outer_rsd_config(outer_hint)).unwrap()
    });
    let proposals = timed(&mut cost.extract, || {
        outer_candidates(&response, outer_hint, max_rings)
    });

    let (outer_config, inner_config) = (outer_ellipse_config(), inner_ellipse_config());
    let scoring = ScoringConfig::default();
    let mut rings = Vec::new();
    for proposal in &proposals {
        let seed = Ellipse::new(proposal.seed.position, outer_hint, outer_hint, 0.0);
        let refined = timed(&mut cost.refine, || {
            refine_ellipse(&gradient, &seed, &outer_config)
        });
        let Some(refined) = accepted(refined) else {
            continue;
        };
        let outer = refined.hypothesis;
        let score = timed(&mut cost.score, || {
            score_ellipse_support(&gradient, &outer, &scoring)
        });
        if !plausible_outer(&outer, outer_hint) || score.total < MIN_SCORE {
            continue;
        }
        let inner_seed = Ellipse::new(
            outer.center,
            outer.semi_major * inner_ratio,
            outer.semi_minor * inner_ratio,
            outer.angle,
        );
        let inner = timed(&mut cost.refine, || {
            refine_ellipse(&gradient, &inner_seed, &inner_config)
        });
        rings.push(RingDetection {
            outer,
            inner: accepted(inner)
                .map(|r| r.hypothesis)
                .filter(|inner| plausible_inner(inner, &outer, outer_hint)),
            seed: proposal.seed.position,
            outer_residual: refined.residual,
        });
    }
    (rings, cost)
}
