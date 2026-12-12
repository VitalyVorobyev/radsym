//! Multi-band fused voting: several radius bands over one gradient, each
//! distinct radius voted once.
//!
//! The union of the bands' radii is cut into *segments*: maximal runs of
//! consecutive union radii that belong to exactly the same set of bands, split
//! further every [`MAX_SEGMENT_RADII`] radii. Every band is then the disjoint
//! union of its segments. Every segment is voted into its own accumulator
//! plane, one raster pass of its radii (see [`super::fused`]: sequentially all
//! planes share one gradient pass, with `rayon` each plane is its own task —
//! the planes are identical either way); each band's response is the sum of
//! its segments' planes, added in ascending segment order into a zeroed image,
//! followed by the band's own blur. The plan depends on the bands only, so the
//! output does not depend on `rayon` or the thread count.
//!
//! ## Memory
//!
//! A segment plane costs one `f32` image. When all planes do not fit in the
//! caller's scratch budget, the segments are processed in consecutive groups of
//! `max(1, budget / plane_bytes)`; each group re-scans the gradient but still
//! votes each radius once. A segment's plane does not depend on which other
//! segments share its pass, and every band adds its segments in the same
//! ascending order either way, so the output is bit-identical for every
//! budget.

use crate::core::error::Result;
use crate::core::gradient::GradientField;
use crate::core::image_view::OwnedImage;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;

use super::fused::{Planes, Voter, compute_median_radius};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Most radii in one segment. Longer runs are split so that the per-segment
/// tasks of the parallel pass stay balanced (one wide band would otherwise be
/// one long task). Fixed, so the plan — and the output — does not depend on
/// the thread count.
pub(crate) const MAX_SEGMENT_RADII: usize = 16;

/// The segments of a set of bands.
#[derive(Debug, PartialEq)]
pub(crate) struct SegmentPlan {
    /// Union of the bands' radii, ascending, distinct.
    pub(crate) radii: Vec<u32>,
    /// Segment `s` is `radii[bounds[s]..bounds[s + 1]]`.
    pub(crate) bounds: Vec<usize>,
    /// For every band, the indices of its segments, ascending.
    pub(crate) band_segments: Vec<Vec<usize>>,
}

impl SegmentPlan {
    /// Build the plan. Every band must be strictly increasing.
    pub(crate) fn new(bands: &[&[u32]]) -> Self {
        let mut radii: Vec<u32> = bands.iter().flat_map(|b| b.iter().copied()).collect();
        radii.sort_unstable();
        radii.dedup();

        let membership =
            |r: u32| -> Vec<bool> { bands.iter().map(|b| b.binary_search(&r).is_ok()).collect() };

        let mut bounds = vec![0];
        let mut band_segments = vec![Vec::new(); bands.len()];
        let mut current: Option<Vec<bool>> = None;
        for (i, &r) in radii.iter().enumerate() {
            let m = membership(r);
            let full = i - bounds[bounds.len() - 1] >= MAX_SEGMENT_RADII;
            if current.as_ref() != Some(&m) || full {
                if i > 0 {
                    bounds.push(i);
                }
                let s = bounds.len() - 1;
                for (segs, &member) in band_segments.iter_mut().zip(&m) {
                    if member {
                        segs.push(s);
                    }
                }
                current = Some(m);
            }
        }
        bounds.push(radii.len());
        Self {
            radii,
            bounds,
            band_segments,
        }
    }

    /// Number of segments.
    pub(crate) fn segment_count(&self) -> usize {
        self.bounds.len() - 1
    }
}

/// Vote all bands sharing one gradient; returns one blurred accumulator per
/// band, in band order. `bands[i]` = (strictly increasing radii, smoothing
/// factor); validation is the caller's.
pub(crate) fn fused_bands_pass(
    gradient: &GradientField,
    bands: &[(&[u32], Scalar)],
    gradient_threshold: Scalar,
    polarity: Polarity,
    scratch_budget_bytes: usize,
) -> Result<Vec<OwnedImage<Scalar>>> {
    let (w, h) = (gradient.width(), gradient.height());
    let radii_of: Vec<&[u32]> = bands.iter().map(|&(r, _)| r).collect();
    let plan = SegmentPlan::new(&radii_of);
    let segments = plan.segment_count();

    let mut outs = bands
        .iter()
        .map(|_| OwnedImage::<Scalar>::zeros(w, h))
        .collect::<Result<Vec<_>>>()?;

    let radii_f: Vec<Scalar> = plan.radii.iter().map(|&r| r as Scalar).collect();
    let plane_bytes = w * h * core::mem::size_of::<Scalar>();
    let group = (scratch_budget_bytes / plane_bytes).clamp(1, segments);
    let voter = Voter::new(gradient, gradient_threshold, polarity);
    let mut scratch: Vec<Scalar> = Vec::new();

    for g0 in (0..segments).step_by(group) {
        let g1 = (g0 + group).min(segments);
        let planes = g1 - g0;
        let base = plan.bounds[g0];
        let bounds: Vec<usize> = plan.bounds[g0..=g1].iter().map(|b| b - base).collect();
        scratch.clear();
        scratch.resize(planes * w * h, 0.0);
        voter.vote_planes(
            Planes {
                radii: &radii_f[base..plan.bounds[g1]],
                bounds: &bounds,
            },
            &mut scratch,
        );

        let fold = |(out, segs): (&mut OwnedImage<Scalar>, &Vec<usize>)| {
            let out = out.data_mut();
            for &s in segs.iter().filter(|&&s| (g0..g1).contains(&s)) {
                let plane = &scratch[(s - g0) * w * h..][..w * h];
                for (d, &v) in out.iter_mut().zip(plane) {
                    *d += v;
                }
            }
        };
        #[cfg(feature = "rayon")]
        outs.par_iter_mut()
            .zip(plan.band_segments.par_iter())
            .for_each(fold);
        #[cfg(not(feature = "rayon"))]
        outs.iter_mut()
            .zip(plan.band_segments.iter())
            .for_each(fold);
    }
    drop(scratch);

    let blur = |(out, &(radii, smoothing_factor)): (&mut OwnedImage<Scalar>, &(&[u32], Scalar))| {
        let sigma = smoothing_factor * compute_median_radius(radii);
        if sigma > 0.5 {
            crate::core::blur::gaussian_blur_inplace(out, sigma);
        }
    };
    #[cfg(feature = "rayon")]
    outs.par_iter_mut().zip(bands.par_iter()).for_each(blur);
    #[cfg(not(feature = "rayon"))]
    outs.iter_mut().zip(bands.iter()).for_each(blur);

    Ok(outs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;
    use crate::core::image_view::ImageView;
    use crate::propose::rsd::rsd_response_fused_bands;
    use crate::propose::rsd::{RsdBand, RsdBandsConfig, RsdConfig, rsd_response_fused};
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    /// Dark rings of several radii on a bright, noisy background.
    fn scene(w: usize, h: usize) -> GradientField {
        let mut rng = StdRng::seed_from_u64(7);
        let rings: Vec<(f32, f32, f32)> = (0..14)
            .map(|_| {
                (
                    rng.random_range(10.0..w as f32 - 10.0),
                    rng.random_range(10.0..h as f32 - 10.0),
                    rng.random_range(4.0..30.0),
                )
            })
            .collect();
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let on_ring = rings.iter().any(|&(cx, cy, r)| {
                    (((x - cx).powi(2) + (y - cy).powi(2)).sqrt() - r).abs() < 1.5
                });
                let base = if on_ring { 50.0 } else { 190.0 };
                (base + rng.random_range(-12.0..12.0f32)) as u8
            })
            .collect();
        sobel_gradient(&ImageView::from_slice(&data, w, h).unwrap()).unwrap()
    }

    fn bits(data: &[Scalar]) -> Vec<u32> {
        data.iter().map(|v| v.to_bits()).collect()
    }

    fn per_band(
        gradient: &GradientField,
        band: &RsdBand,
        threshold: Scalar,
        polarity: Polarity,
    ) -> Vec<Scalar> {
        let cfg = RsdConfig {
            radii: band.radii.clone(),
            gradient_threshold: threshold,
            polarity,
            smoothing_factor: band.smoothing_factor,
        };
        rsd_response_fused(gradient, &cfg)
            .unwrap()
            .into_response()
            .into_data()
    }

    fn banded(gradient: &GradientField, config: &RsdBandsConfig) -> Vec<Vec<Scalar>> {
        rsd_response_fused_bands(gradient, config)
            .unwrap()
            .into_iter()
            .map(|m| m.into_response().into_data())
            .collect()
    }

    fn range(lo: u32, hi: u32) -> Vec<u32> {
        (lo..=hi).collect()
    }

    // ---- segment construction -------------------------------------------

    /// Invariants every plan must satisfy, checked against the band radii.
    fn check_plan(bands: &[Vec<u32>]) -> SegmentPlan {
        let refs: Vec<&[u32]> = bands.iter().map(Vec::as_slice).collect();
        let plan = SegmentPlan::new(&refs);

        let mut union: Vec<u32> = bands.iter().flatten().copied().collect();
        union.sort_unstable();
        union.dedup();
        assert_eq!(plan.radii, union, "union");

        let b = &plan.bounds;
        assert_eq!(b[0], 0);
        assert_eq!(*b.last().unwrap(), union.len());
        assert!(b.windows(2).all(|p| p[0] < p[1]), "non-empty segments");

        // Every band is exactly the concatenation of its segments.
        for (band, segs) in bands.iter().zip(&plan.band_segments) {
            assert!(segs.windows(2).all(|p| p[0] < p[1]));
            let rebuilt: Vec<u32> = segs
                .iter()
                .flat_map(|&s| plan.radii[b[s]..b[s + 1]].iter().copied())
                .collect();
            assert_eq!(&rebuilt, band, "band rebuilt from segments");
        }
        // Each segment has one membership and at most MAX_SEGMENT_RADII radii;
        // neighbours differ unless the earlier one is full (maximal runs).
        let member = |s: usize| -> Vec<bool> {
            plan.band_segments
                .iter()
                .map(|segs| segs.contains(&s))
                .collect()
        };
        for s in 0..plan.segment_count() {
            for &r in &plan.radii[b[s]..b[s + 1]] {
                let m: Vec<bool> = bands.iter().map(|band| band.contains(&r)).collect();
                assert_eq!(m, member(s), "segment {s} membership");
            }
            assert!(b[s + 1] - b[s] <= MAX_SEGMENT_RADII, "segment {s} too long");
            if s > 0 && b[s] - b[s - 1] < MAX_SEGMENT_RADII {
                assert_ne!(member(s - 1), member(s), "segments {s}-1,{s} not maximal");
            }
        }
        plan
    }

    #[test]
    fn segments_of_nested_overlapping_disjoint_and_duplicate_bands() {
        // nested
        let p = check_plan(&[range(1, 10), range(3, 5)]);
        assert_eq!(p.bounds, vec![0, 2, 5, 10]);
        assert_eq!(p.band_segments, vec![vec![0, 1, 2], vec![1]]);
        // overlapping
        let p = check_plan(&[range(2, 8), range(5, 12)]);
        assert_eq!(p.bounds, vec![0, 3, 7, 11]);
        assert_eq!(p.band_segments, vec![vec![0, 1], vec![1, 2]]);
        // disjoint (and listed out of order)
        let p = check_plan(&[range(20, 30), range(2, 5)]);
        assert_eq!(p.segment_count(), 2);
        assert_eq!(p.band_segments, vec![vec![1], vec![0]]);
        // duplicate bands share one segment
        let p = check_plan(&[range(4, 9), range(4, 9), range(4, 9)]);
        assert_eq!(p.segment_count(), 1);
        assert_eq!(p.band_segments, vec![vec![0]; 3]);
        // single radius, single band
        let p = check_plan(&[vec![7]]);
        assert_eq!(p.bounds, vec![0, 1]);
        // interleaved sparse radii: each radius its own segment
        let p = check_plan(&[vec![2, 4, 6, 8], vec![3, 5, 7]]);
        assert_eq!(p.segment_count(), 7);
        // equal-membership radii separated by a gap in the union stay one run
        let p = check_plan(&[vec![2, 10, 40]]);
        assert_eq!(p.segment_count(), 1);
        // long runs are split every MAX_SEGMENT_RADII radii
        let p = check_plan(&[range(1, 40)]);
        assert_eq!(p.bounds, vec![0, 16, 32, 40]);
        assert_eq!(p.band_segments, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn segments_property_random_bands() {
        let mut rng = StdRng::seed_from_u64(0x5e9);
        for _ in 0..500 {
            let n_bands = rng.random_range(1..8usize);
            let bands: Vec<Vec<u32>> = (0..n_bands)
                .map(|_| {
                    if rng.random_bool(0.6) {
                        let lo = rng.random_range(1..60u32);
                        range(lo, lo + rng.random_range(0..40u32))
                    } else {
                        // sparse: random strictly increasing subset
                        let mut v: Vec<u32> = (0..rng.random_range(1..12))
                            .map(|_| rng.random_range(1..80))
                            .collect();
                        v.sort_unstable();
                        v.dedup();
                        v
                    }
                })
                .collect();
            let plan = check_plan(&bands);
            // Contiguous ranges cut the union at most at 2 points per band,
            // plus one cut per MAX_SEGMENT_RADII radii.
            if bands.iter().all(|b| b.windows(2).all(|p| p[1] == p[0] + 1)) {
                let splits = plan.radii.len() / MAX_SEGMENT_RADII;
                assert!(plan.segment_count() <= 2 * bands.len() + splits);
            }
        }
    }

    // ---- voting ---------------------------------------------------------

    /// Voting all planes in one pass equals voting each plane on its own.
    #[test]
    fn planes_do_not_depend_on_grouping() {
        let (w, h) = (97, 83);
        let grad = scene(w, h);
        let radii: Vec<Scalar> = [2u32, 3, 5, 6, 9, 14, 20, 33, 60, 120]
            .iter()
            .map(|&r| r as Scalar)
            .collect();
        let bounds = [0, 2, 3, 3, 7, radii.len()];
        let planes = Planes {
            radii: &radii,
            bounds: &bounds,
        };
        for polarity in [Polarity::Bright, Polarity::Dark, Polarity::Both] {
            let voter = Voter::new(&grad, 3.0, polarity);
            let mut together = vec![0.0; planes.count() * w * h];
            voter.vote_planes(planes, &mut together);
            assert!(together.iter().any(|&v| v > 0.0));
            for (p, run) in bounds.windows(2).enumerate() {
                let one = Planes {
                    radii: &radii[run[0]..run[1]],
                    bounds: &[0, run[1] - run[0]],
                };
                let mut alone = vec![0.0; w * h];
                voter.vote_rows(one, 0..h, 0..h, &mut alone);
                assert_eq!(
                    bits(&alone),
                    bits(&together[p * w * h..][..w * h]),
                    "plane {p} {polarity:?}"
                );
            }
        }
    }

    // ---- bands vs per-band fused ----------------------------------------

    /// Bands — nested and overlapping (the adaptive-detection shape),
    /// disjoint, duplicate, alone — match one `rsd_response_fused` per band up
    /// to f32 summation order: within 1e-5 of the band's peak response
    /// (observed ≤ 2e-6 on 720×540 captures).
    #[test]
    fn bands_match_per_band_fused() {
        let grad = scene(160, 120);
        let nested_overlapping = vec![
            RsdBand::new(range(2, 40), 0.5),
            RsdBand::new(range(5, 18), 0.5),
            RsdBand::new(range(4, 22), 0.4),
            RsdBand::new(range(12, 40), 0.5),
            RsdBand::new(vec![3, 6, 9, 12, 15], 0.7),
        ];
        let disjoint = vec![
            RsdBand::new(range(3, 9), 0.5),
            RsdBand::new(range(14, 30), 0.3),
            RsdBand::new(vec![40, 44], 0.5),
        ];
        let duplicate = vec![RsdBand::new(range(5, 15), 0.5); 3];
        let single = vec![RsdBand::new(range(3, 25), 0.5)];
        let cases = [nested_overlapping, disjoint, duplicate, single];
        for (bands, polarity) in cases
            .iter()
            .flat_map(|b| [Polarity::Bright, Polarity::Dark, Polarity::Both].map(|p| (b, p)))
        {
            let config = RsdBandsConfig::new(bands.clone(), 4.0, polarity);
            for (band, got) in bands.iter().zip(banded(&grad, &config)) {
                let want = per_band(&grad, band, 4.0, polarity);
                let peak = want.iter().copied().fold(0.0f32, f32::max);
                assert!(peak > 0.0);
                let max_abs = want
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= 1e-5 * peak,
                    "{polarity:?} {:?}: max|d| {max_abs} vs peak {peak}",
                    band.radii
                );
            }
        }
    }

    /// Voting the segments in groups (scratch budget below one plane, a few
    /// planes, unbounded) gives bit-identical bands.
    #[test]
    fn scratch_budget_does_not_change_output() {
        let (w, h) = (120, 90);
        let grad = scene(w, h);
        let bands = vec![
            RsdBand::new(range(2, 30), 0.5),
            RsdBand::new(range(6, 14), 0.5),
            RsdBand::new(range(10, 24), 0.5),
            RsdBand::new(range(20, 36), 0.5),
        ];
        let mut config = RsdBandsConfig::new(bands, 3.0, Polarity::Both);
        let reference = banded(&grad, &config);
        let plane = w * h * core::mem::size_of::<Scalar>();
        for budget in [0, 1, plane, 2 * plane + 1, 3 * plane, usize::MAX] {
            config.scratch_budget_bytes = budget;
            let got = banded(&grad, &config);
            for (g, r) in got.iter().zip(&reference) {
                assert_eq!(bits(g), bits(r), "budget {budget}");
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn output_is_identical_for_any_thread_count() {
        let grad = scene(150, 130);
        let bands = vec![
            RsdBand::new(range(2, 45), 0.5),
            RsdBand::new(range(5, 20), 0.5),
            RsdBand::new(range(15, 45), 0.5),
        ];
        let config = RsdBandsConfig::new(bands.clone(), 3.0, Polarity::Both);
        let fused_cfg = RsdConfig {
            radii: range(2, 45),
            gradient_threshold: 3.0,
            polarity: Polarity::Both,
            ..RsdConfig::default()
        };
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let fused = rsd_response_fused(&grad, &fused_cfg)
                    .unwrap()
                    .into_response()
                    .into_data();
                (
                    bits(&fused),
                    banded(&grad, &config)
                        .iter()
                        .map(|b| bits(b))
                        .collect::<Vec<_>>(),
                )
            })
        };
        let reference = run(1);
        for threads in [2, 4, 12] {
            assert_eq!(run(threads), reference, "{threads} threads");
        }
    }

    #[test]
    fn invalid_band_configs_are_rejected() {
        let grad = scene(40, 40);
        let bad = [
            RsdBandsConfig::new(vec![], 1.0, Polarity::Both),
            RsdBandsConfig::new(vec![RsdBand::new(vec![], 0.5)], 1.0, Polarity::Both),
            RsdBandsConfig::new(vec![RsdBand::new(vec![0, 3], 0.5)], 1.0, Polarity::Both),
            RsdBandsConfig::new(vec![RsdBand::new(vec![3, 3], 0.5)], 1.0, Polarity::Both),
            RsdBandsConfig::new(vec![RsdBand::new(vec![5, 3], 0.5)], 1.0, Polarity::Both),
            RsdBandsConfig::new(vec![RsdBand::new(vec![3], 0.0)], 1.0, Polarity::Both),
            RsdBandsConfig::new(vec![RsdBand::new(vec![3], f32::NAN)], 1.0, Polarity::Both),
        ];
        for config in bad {
            assert!(
                matches!(
                    rsd_response_fused_bands(&grad, &config),
                    Err(crate::core::error::RadSymError::InvalidConfig { .. })
                ),
                "{config:?}"
            );
        }
    }
}
