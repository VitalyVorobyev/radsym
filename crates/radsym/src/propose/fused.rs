//! Shared fused multi-radius voting used by the fused FRST/RSD passes and by
//! the multi-band RSD pass.
//!
//! Every pixel with a non-zero gradient that clears the threshold votes its
//! magnitude at `round(±(gx, gy) / |g| * r)` for every radius `r`. The kernel
//! ([`Voter::vote_rows`]) visits source pixels in raster order and, per pixel,
//! radii in ascending order with the vote along the gradient before the one
//! against it.
//!
//! ## Determinism of the single-band pass
//!
//! [`fused_voting_pass`] splits the *source* rows into fixed partitions of
//! [`partition_rows`] rows (a function of the largest radius only, never of the
//! thread count). Each partition votes into its own accumulator covering just
//! the rows its votes can reach (its rows ± the largest radius); the partition
//! accumulators are then added into the response in ascending partition order.
//! The sequential build (no `rayon`, or one thread) walks the same partitions
//! in the same order, so the result is bit-identical with `rayon` on or off and
//! for any thread count. Compared with one raster pass (radsym ≤ 0.4) only the
//! `f32` summation order changes.
//!
//! ## Multi-plane voting
//!
//! The multi-band pass votes into several *planes* (one `w × h` image per run
//! of radii, stored one after the other). A plane is always one raster pass of
//! its own radii, so it does not matter whether the planes are filled together
//! in one gradient pass (sequential) or each by its own task (`rayon`, over a
//! precomputed list of the voting pixels): the planes are bit-identical.

use core::ops::Range;

use crate::core::error::Result;
use crate::core::gradient::GradientField;
use crate::core::image_view::OwnedImage;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;

use crate::core::unchecked::{add_at, ld};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Smallest source-row partition of the single-band pass.
const MIN_PARTITION_ROWS: usize = 32;

/// Compute the median of a non-empty slice of radii.
pub(crate) fn compute_median_radius(radii: &[u32]) -> Scalar {
    let mut sorted = radii.to_vec();
    sorted.sort_unstable();
    let len = sorted.len();
    if len % 2 == 1 {
        sorted[len / 2] as Scalar
    } else {
        (sorted[len / 2 - 1] as Scalar + sorted[len / 2] as Scalar) * 0.5
    }
}

/// Rows a vote can travel: `|round(d * r)| ≤ r_max + 1` for a unit direction
/// (`|d|` may exceed 1 by an ulp). Only bounds which rows are scanned or
/// buffered; every vote is still range-checked.
fn reach(r_max: Scalar, h: usize) -> usize {
    if r_max.is_finite() && r_max < h as Scalar {
        r_max.ceil() as usize + 1
    } else {
        h
    }
}

/// Source rows per partition of the single-band pass for votes travelling up
/// to `reach` rows: at least [`MIN_PARTITION_ROWS`] and at least `reach / 2`,
/// so the partition accumulators (rows ± `reach`) total at most ~5 images.
pub(crate) fn partition_rows(reach: usize) -> usize {
    MIN_PARTITION_ROWS.max(reach.div_ceil(2))
}

/// The radius-independent inputs of a voting pass.
pub(crate) struct Voter<'a> {
    gx: &'a [Scalar],
    gy: &'a [Scalar],
    w: usize,
    h: usize,
    thresh_sq: Scalar,
    vote_pos: bool,
    vote_neg: bool,
}

/// The radii of a voting pass split into planes: plane `p` holds
/// `radii[bounds[p]..bounds[p + 1]]` (radii ascending; `bounds` starts at 0,
/// ends at `radii.len()`, non-decreasing).
#[derive(Clone, Copy)]
pub(crate) struct Planes<'a> {
    pub(crate) radii: &'a [Scalar],
    pub(crate) bounds: &'a [usize],
}

impl Planes<'_> {
    pub(crate) fn count(&self) -> usize {
        self.bounds.len() - 1
    }

    fn check(&self) {
        let b = self.bounds;
        assert!(b.len() >= 2 && b[0] == 0 && b[b.len() - 1] == self.radii.len());
        assert!(b.windows(2).all(|p| p[0] <= p[1]));
        assert!(
            self.radii.windows(2).all(|p| p[0] <= p[1]),
            "radii must ascend"
        );
    }
}

/// A voting pixel of the precomputed list used by per-plane tasks.
#[cfg(feature = "rayon")]
#[derive(Clone, Copy)]
struct Source {
    x: u32,
    y: u32,
    dx: Scalar,
    dy: Scalar,
    mag: Scalar,
}

/// Where the votes of a call to [`Voter::vote_rows`] go: `out` holds the target
/// rows `rows` of `planes` planes, the vote of plane `p` for `(x, y)` at
/// `p * plane_len + (y - rows.start) * w + x` with
/// `plane_len = rows.len() * w`.
struct Target {
    t0: isize,
    t1: isize,
    w: usize,
    plane_len: usize,
}

impl Target {
    /// `out[(plane, py, px)] += mag` if `(px, py)` is inside the target rows;
    /// `plane` is the plane index times `plane_len`.
    #[inline(always)]
    fn add(&self, px: isize, py: isize, plane: usize, mag: Scalar, out: &mut [Scalar]) {
        if px >= 0 && (px as usize) < self.w && py >= self.t0 && py < self.t1 {
            // `0 ≤ px < w`, `t0 ≤ py < t1` and `plane ≤ (planes - 1)·plane_len`
            // with `plane_len = (t1 - t0)·w` ⇒ the index is
            // `< planes·plane_len = out.len()` (asserted by the callers).
            let at = plane + (py - self.t0) as usize * self.w + px as usize;
            add_at(out, at, mag);
        }
    }

    /// Vote one source pixel at every radius of every plane.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scatter<const POS: bool, const NEG: bool>(
        &self,
        x: isize,
        y: isize,
        dx: Scalar,
        dy: Scalar,
        mag: Scalar,
        planes: Planes<'_>,
        out: &mut [Scalar],
    ) {
        let mut plane = 0;
        for run in planes.bounds.windows(2) {
            for &n in &planes.radii[run[0]..run[1]] {
                let ox = (dx * n).round() as isize;
                let oy = (dy * n).round() as isize;
                if POS {
                    self.add(x + ox, y + oy, plane, mag, out);
                }
                if NEG {
                    self.add(x - ox, y - oy, plane, mag, out);
                }
            }
            plane += self.plane_len;
        }
    }
}

impl<'a> Voter<'a> {
    pub(crate) fn new(
        gradient: &'a GradientField,
        gradient_threshold: Scalar,
        polarity: Polarity,
    ) -> Self {
        Self {
            gx: gradient.gx.data(),
            gy: gradient.gy.data(),
            w: gradient.width(),
            h: gradient.height(),
            thresh_sq: gradient_threshold * gradient_threshold,
            vote_pos: polarity.votes_positive(),
            vote_neg: polarity.votes_negative(),
        }
    }

    /// Rows a vote at radius `r_max` can travel in this image.
    pub(crate) fn reach(&self, r_max: Scalar) -> usize {
        reach(r_max, self.h)
    }

    /// Vote the source rows `src` into the target rows `rows` of every plane
    /// of `out` (layout in [`Target`]; `out` zeroed or holding earlier sums).
    pub(crate) fn vote_rows(
        &self,
        planes: Planes<'_>,
        src: Range<usize>,
        rows: Range<usize>,
        out: &mut [Scalar],
    ) {
        planes.check();
        let (w, h) = (self.w, self.h);
        assert!(src.end <= h && rows.start <= rows.end && rows.end <= h);
        let target = Target {
            t0: rows.start as isize,
            t1: rows.end as isize,
            w,
            plane_len: rows.len() * w,
        };
        assert_eq!(out.len(), planes.count() * target.plane_len);
        if planes.radii.is_empty() || rows.is_empty() {
            return;
        }
        match (self.vote_pos, self.vote_neg) {
            (true, true) => self.vote_rows_with::<true, true>(planes, src, &target, out),
            (true, false) => self.vote_rows_with::<true, false>(planes, src, &target, out),
            (false, true) => self.vote_rows_with::<false, true>(planes, src, &target, out),
            (false, false) => {}
        }
    }

    fn vote_rows_with<const POS: bool, const NEG: bool>(
        &self,
        planes: Planes<'_>,
        src: Range<usize>,
        target: &Target,
        out: &mut [Scalar],
    ) {
        let w = self.w;
        for y in src {
            for x in 0..w {
                let idx = y * w + x;
                // `idx = y*w + x` with `y < h`, `x < w` ⇒ `idx < w*h`, in bounds.
                let gx = ld(self.gx, idx);
                let gy = ld(self.gy, idx);
                let mag_sq = gx * gx + gy * gy;
                if mag_sq < self.thresh_sq || mag_sq == 0.0 {
                    continue;
                }
                let mag = mag_sq.sqrt();
                let inv_mag = mag.recip();
                target.scatter::<POS, NEG>(
                    x as isize,
                    y as isize,
                    gx * inv_mag,
                    gy * inv_mag,
                    mag,
                    planes,
                    out,
                );
            }
        }
    }

    /// The voting pixels in raster order, with the direction and magnitude
    /// [`Self::vote_rows`] computes for them.
    #[cfg(feature = "rayon")]
    fn sources(&self) -> Vec<Source> {
        let w = self.w;
        let rows: Vec<Vec<Source>> = (0..self.h)
            .into_par_iter()
            .map(|y| {
                let mut row = Vec::new();
                for x in 0..w {
                    let idx = y * w + x;
                    let (gx, gy) = (self.gx[idx], self.gy[idx]);
                    let mag_sq = gx * gx + gy * gy;
                    if mag_sq < self.thresh_sq || mag_sq == 0.0 {
                        continue;
                    }
                    let mag = mag_sq.sqrt();
                    let inv_mag = mag.recip();
                    row.push(Source {
                        x: x as u32,
                        y: y as u32,
                        dx: gx * inv_mag,
                        dy: gy * inv_mag,
                        mag,
                    });
                }
                row
            })
            .collect();
        rows.concat()
    }

    /// Fill every plane (`w × h` each, stored one after the other in `out`,
    /// zeroed). Each plane is one raster pass of its own radii, so the result
    /// does not depend on whether planes are voted together or apart.
    pub(crate) fn vote_planes(&self, planes: Planes<'_>, out: &mut [Scalar]) {
        let h = self.h;
        #[cfg(feature = "rayon")]
        if planes.count() > 1 && rayon::current_num_threads() > 1 {
            let w = self.w;
            planes.check();
            assert_eq!(out.len(), planes.count() * w * h);
            let sources = self.sources();
            let target = Target {
                t0: 0,
                t1: h as isize,
                w,
                plane_len: w * h,
            };
            out.par_chunks_mut(w * h)
                .zip(planes.bounds.par_windows(2))
                .for_each(|(plane, run)| {
                    let one = Planes {
                        radii: &planes.radii[run[0]..run[1]],
                        bounds: &[0, run[1] - run[0]],
                    };
                    match (self.vote_pos, self.vote_neg) {
                        (true, true) => vote_sources::<true, true>(&sources, one, &target, plane),
                        (true, false) => vote_sources::<true, false>(&sources, one, &target, plane),
                        (false, true) => vote_sources::<false, true>(&sources, one, &target, plane),
                        (false, false) => {}
                    }
                });
            return;
        }
        self.vote_rows(planes, 0..h, 0..h, out);
    }
}

#[cfg(feature = "rayon")]
fn vote_sources<const POS: bool, const NEG: bool>(
    sources: &[Source],
    planes: Planes<'_>,
    target: &Target,
    out: &mut [Scalar],
) {
    if planes.radii.is_empty() {
        return;
    }
    for s in sources {
        target.scatter::<POS, NEG>(s.x as isize, s.y as isize, s.dx, s.dy, s.mag, planes, out);
    }
}

/// Add the accumulator of one source partition, covering target rows
/// `rows`, into rows `dst_rows` of a `w`-wide response slice `dst`.
fn add_partition(
    dst: &mut [Scalar],
    dst_rows: Range<usize>,
    part: &[Scalar],
    rows: Range<usize>,
    w: usize,
) {
    let (lo, hi) = (dst_rows.start.max(rows.start), dst_rows.end.min(rows.end));
    if lo >= hi {
        return;
    }
    let dst = &mut dst[(lo - dst_rows.start) * w..(hi - dst_rows.start) * w];
    let src = &part[(lo - rows.start) * w..(hi - rows.start) * w];
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// Single-plane voting into `acc` (`w × h`, zeroed) through the fixed source
/// partitions described in the module docs.
fn vote_partitioned(voter: &Voter<'_>, radii: &[Scalar], acc: &mut [Scalar]) {
    let (w, h) = (voter.w, voter.h);
    let reach = voter.reach(radii[radii.len() - 1]);
    let part_rows = partition_rows(reach);
    let planes = Planes {
        radii,
        bounds: &[0, radii.len()],
    };
    let partition = |s0: usize| {
        let src = s0..(s0 + part_rows).min(h);
        let rows = s0.saturating_sub(reach)..(src.end + reach).min(h);
        (src, rows)
    };
    if part_rows >= h {
        // One partition: its accumulator is the response.
        voter.vote_rows(planes, 0..h, 0..h, acc);
        return;
    }

    #[cfg(feature = "rayon")]
    if rayon::current_num_threads() > 1 {
        let parts: Vec<(Range<usize>, Vec<Scalar>)> = (0..h)
            .step_by(part_rows)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|s0| {
                let (src, rows) = partition(s0);
                let mut buf = vec![0.0; rows.len() * w];
                voter.vote_rows(planes, src, rows.clone(), &mut buf);
                (rows, buf)
            })
            .collect();
        const CHUNK_ROWS: usize = 16;
        acc.par_chunks_mut(CHUNK_ROWS * w)
            .enumerate()
            .for_each(|(i, dst)| {
                let dst_rows = i * CHUNK_ROWS..i * CHUNK_ROWS + dst.len() / w;
                for (rows, buf) in &parts {
                    add_partition(dst, dst_rows.clone(), buf, rows.clone(), w);
                }
            });
        return;
    }

    let mut buf = Vec::new();
    for s0 in (0..h).step_by(part_rows) {
        let (src, rows) = partition(s0);
        buf.clear();
        buf.resize(rows.len() * w, 0.0);
        voter.vote_rows(planes, src, rows.clone(), &mut buf);
        add_partition(acc, 0..h, &buf, rows, w);
    }
}

/// Fused multi-radius magnitude-only voting pass.
///
/// Votes at every configured radius into one shared accumulator (through the
/// fixed source partitions of the module docs), then applies one Gaussian
/// blur with `sigma = smoothing_factor * median(radii)`.
///
/// The radii are voted in ascending order. All votes of one source pixel add
/// the same magnitude, so the order of the radii does not change the sums.
pub(crate) fn fused_voting_pass(
    gradient: &GradientField,
    radii: &[u32],
    gradient_threshold: Scalar,
    polarity: Polarity,
    smoothing_factor: Scalar,
) -> Result<OwnedImage<Scalar>> {
    let mut accumulator = OwnedImage::<Scalar>::zeros(gradient.width(), gradient.height())?;

    let mut sorted = radii.to_vec();
    sorted.sort_unstable();
    let radii_f: Vec<Scalar> = sorted.iter().map(|&r| r as Scalar).collect();
    let voter = Voter::new(gradient, gradient_threshold, polarity);
    vote_partitioned(&voter, &radii_f, accumulator.data_mut());

    let median_radius = compute_median_radius(radii);
    let sigma = smoothing_factor * median_radius;
    if sigma > 0.5 {
        crate::core::blur::gaussian_blur_inplace(&mut accumulator, sigma);
    }

    Ok(accumulator)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;
    use crate::core::image_view::ImageView;

    fn gradient(w: usize, h: usize) -> GradientField {
        let mut state = 0x9e37_79b9_u32;
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let ring = (((x - 40.0).powi(2) + (y - 50.0).powi(2)).sqrt() - 18.0).abs() < 2.0;
                (if ring { 40 } else { 200 }) + (state % 16) as u8
            })
            .collect();
        sobel_gradient(&ImageView::from_slice(&data, w, h).unwrap()).unwrap()
    }

    fn bits(v: &[Scalar]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The single-band pass is exactly "vote each fixed source partition
    /// into a full-size zeroed image, add them up in partition order" —
    /// whatever the thread count — and within f32 rounding of one raster pass.
    #[test]
    fn partitioned_pass_is_the_ordered_sum_of_partitions() {
        let (w, h) = (90, 260);
        let grad = gradient(w, h);
        for (radii, polarity) in [
            (vec![3u32, 4, 5, 9, 17], Polarity::Both),
            ((2..=40).collect::<Vec<_>>(), Polarity::Dark),
            (vec![70, 150], Polarity::Bright),
        ] {
            let voter = Voter::new(&grad, 2.0, polarity);
            let radii: Vec<Scalar> = radii.iter().map(|&r| r as Scalar).collect();
            let planes = Planes {
                radii: &radii,
                bounds: &[0, radii.len()],
            };
            let part_rows = partition_rows(voter.reach(radii[radii.len() - 1]));
            assert!(part_rows < h, "the test must cover several partitions");

            let mut reference = vec![0.0; w * h];
            for s0 in (0..h).step_by(part_rows) {
                let mut full = vec![0.0; w * h];
                voter.vote_rows(planes, s0..(s0 + part_rows).min(h), 0..h, &mut full);
                for (r, v) in reference.iter_mut().zip(&full) {
                    *r += v;
                }
            }
            let mut got = vec![0.0; w * h];
            vote_partitioned(&voter, &radii, &mut got);
            assert_eq!(bits(&got), bits(&reference), "{radii:?}");

            let mut raster = vec![0.0; w * h];
            voter.vote_rows(planes, 0..h, 0..h, &mut raster);
            let peak = raster.iter().copied().fold(0.0f32, f32::max);
            let max_abs = raster
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(peak > 0.0 && max_abs <= 1e-5 * peak, "{max_abs} vs {peak}");
        }
    }

    /// An image no taller than one partition is a single raster pass.
    #[test]
    fn short_image_is_one_raster_pass() {
        let (w, h) = (120, 30);
        let grad = gradient(w, h);
        let radii: Vec<Scalar> = (3..=12).map(|r| r as Scalar).collect();
        let voter = Voter::new(&grad, 1.0, Polarity::Both);
        let mut raster = vec![0.0; w * h];
        let planes = Planes {
            radii: &radii,
            bounds: &[0, radii.len()],
        };
        voter.vote_rows(planes, 0..h, 0..h, &mut raster);
        let mut got = vec![0.0; w * h];
        vote_partitioned(&voter, &radii, &mut got);
        assert_eq!(bits(&got), bits(&raster));
    }
}
