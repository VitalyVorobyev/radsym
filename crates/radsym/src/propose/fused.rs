//! Shared fused multi-radius voting used by the fused RSD pass and by the
//! multi-band RSD pass.
//!
//! Every pixel with a non-zero gradient that clears the threshold votes its
//! magnitude at `round(±(gx, gy) / |g| * r)` for every radius `r`
//! ([`Voter::vote`]). With a [`Tilt`] the vote goes to the center of the ellipse
//! that has the gradient as its normal there, which is at most `r` away as well.
//!
//! ## Order of the votes
//!
//! The votes of neighbouring pixels scatter over a disc of the largest radius.
//! Voting in raster order over a wide image therefore leaves the processor
//! caches at almost every vote. Instead the source pixels are taken in *cells*
//! of [`CELL_ROWS`] × [`CELL_COLS`] pixels. A *strip* is a few rows of cells;
//! each column of cells in it votes into its own small window (the cells ± the
//! largest radius), and the windows are added into the strip's accumulator
//! from left to right. The strips' accumulators are added into the output from
//! top to bottom.
//!
//! ## Determinism
//!
//! Cells and strips depend on the image size and the largest radius only.
//! With `rayon` the strips are tasks, but the order of every sum stays the one
//! above, so the output is bit-identical with `rayon` on or off and for any
//! thread count.

use core::ops::Range;

use crate::core::error::Result;
use crate::core::gradient::GradientField;
use crate::core::image_view::OwnedImage;
use crate::core::parallel::{for_each_chunk, map_indices};
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;

use crate::core::unchecked::add_at;

use super::tilt::Tilt;

/// Rows and columns of a source cell. Fixed, so the summation order (and with
/// it the output) does not depend on the thread count.
const CELL_ROWS: usize = 32;
const CELL_COLS: usize = 128;

/// Output rows that one task sums over the strips.
const SUM_ROWS: usize = 32;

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

/// Pixels a vote can travel along an image side of `len` pixels:
/// `|round(d * r)| ≤ r_max + 1` for a unit direction (`|d|` may exceed 1 by an
/// ulp). Only sizes the accumulators; every vote is still range-checked.
fn reach(r_max: Scalar, len: usize) -> usize {
    if r_max.is_finite() && r_max < len as Scalar {
        r_max.ceil() as usize + 1
    } else {
        len
    }
}

/// Most images the strip accumulators of one vote amount to (see
/// [`strip_cells`]).
pub(crate) const MAX_STRIP_IMAGES: usize = 5;

/// Cell rows per strip for votes travelling up to `reach` rows: a strip is at
/// least half as tall as `reach`, so the strips' accumulators (their rows ±
/// `reach`) total at most ~5 images.
fn strip_cells(reach: usize) -> usize {
    reach.div_ceil(2 * CELL_ROWS).max(1)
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
    /// [`Tilt::matrix`].
    tilt: Option<[Scalar; 3]>,
}

/// A voting pixel: position, direction of its votes per pixel of radius (the unit
/// gradient, unless tilted), gradient magnitude.
#[derive(Clone, Copy)]
struct Source {
    x: u32,
    y: u32,
    dx: Scalar,
    dy: Scalar,
    mag: Scalar,
}

/// The voting pixels of [`CELL_ROWS`] image rows, cell by cell from left to
/// right, in raster order within a cell.
pub(crate) struct CellRow {
    sources: Vec<Source>,
    /// Cell `c` is `sources[ends[c - 1]..ends[c]]` (from 0 for the first).
    ends: Vec<usize>,
}

impl CellRow {
    fn cell(&self, c: usize) -> &[Source] {
        let start = if c == 0 { 0 } else { self.ends[c - 1] };
        &self.sources[start..self.ends[c]]
    }
}

/// An accumulator over the image pixels `cols × rows`.
struct Window<'a> {
    rows: Range<usize>,
    cols: Range<usize>,
    data: &'a mut [Scalar],
}

impl Window<'_> {
    /// Add `mag` at image pixel `(px, py)` if it is inside the window.
    #[inline(always)]
    fn add(&mut self, px: isize, py: isize, mag: Scalar) {
        // A negative coordinate wraps to a huge one and fails the comparison.
        let x = (px as usize).wrapping_sub(self.cols.start);
        let y = (py as usize).wrapping_sub(self.rows.start);
        let width = self.cols.len();
        if x < width && y < self.rows.len() {
            // `x < width` and `y < rows.len()` ⇒ the index is
            // `< rows.len() * width = data.len()` (asserted by `vote`).
            add_at(self.data, y * width + x, mag);
        }
    }

    /// Vote `sources` in order, each at every radius.
    fn vote<const POS: bool, const NEG: bool>(&mut self, sources: &[Source], radii: &[Scalar]) {
        assert_eq!(self.data.len(), self.rows.len() * self.cols.len());
        for s in sources {
            let (x, y) = (s.x as isize, s.y as isize);
            for &r in radii {
                let ox = (s.dx * r).round() as isize;
                let oy = (s.dy * r).round() as isize;
                if POS {
                    self.add(x + ox, y + oy, s.mag);
                }
                if NEG {
                    self.add(x - ox, y - oy, s.mag);
                }
            }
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
            tilt: None,
        }
    }

    /// Vote for the centers of ellipses; the radii are then semi-major axes.
    pub(crate) fn tilted(mut self, tilt: &Tilt) -> Self {
        self.tilt = tilt.matrix();
        self
    }

    fn cell_row(&self, index: usize) -> CellRow {
        let w = self.w;
        let rows = index * CELL_ROWS..((index + 1) * CELL_ROWS).min(self.h);
        let mut out = CellRow {
            sources: Vec::new(),
            ends: Vec::with_capacity(w.div_ceil(CELL_COLS)),
        };
        for x0 in (0..w).step_by(CELL_COLS) {
            let cols = x0..(x0 + CELL_COLS).min(w);
            for y in rows.clone() {
                let line = y * w + cols.start..y * w + cols.end;
                let gradient = self.gx[line.clone()].iter().zip(&self.gy[line]);
                for (x, (&gx, &gy)) in cols.clone().zip(gradient) {
                    let mag_sq = gx * gx + gy * gy;
                    if mag_sq < self.thresh_sq || mag_sq == 0.0 {
                        continue;
                    }
                    let mag = mag_sq.sqrt();
                    let inv_mag = mag.recip();
                    let (mut dx, mut dy) = (gx * inv_mag, gy * inv_mag);
                    if let Some([xx, xy, yy]) = self.tilt {
                        let (mx, my) = (xx * dx + xy * dy, xy * dx + yy * dy);
                        let scale = (mx * dx + my * dy).sqrt().recip();
                        (dx, dy) = (mx * scale, my * scale);
                    }
                    out.sources.push(Source {
                        x: x as u32,
                        y: y as u32,
                        dx,
                        dy,
                        mag,
                    });
                }
            }
            out.ends.push(out.sources.len());
        }
        out
    }

    /// The voting pixels of the whole image, for passes that vote them more
    /// than once.
    pub(crate) fn cell_rows(&self) -> Vec<CellRow> {
        map_indices(self.h.div_ceil(CELL_ROWS), |i| self.cell_row(i))
    }

    /// Vote at `radii` (ascending) into `acc` (`w × h`, zeroed), through the
    /// strips and cells of the module docs. `cells` are [`Self::cell_rows`];
    /// without them every strip collects its own.
    pub(crate) fn vote(&self, radii: &[Scalar], cells: Option<&[CellRow]>, acc: &mut [Scalar]) {
        let (w, h) = (self.w, self.h);
        assert_eq!(acc.len(), w * h);
        let Some(&r_max) = radii.last() else { return };
        let reach_rows = reach(r_max, h);
        let per_strip = strip_cells(reach_rows);
        let n_cells = h.div_ceil(CELL_ROWS);
        let strips = map_indices(n_cells.div_ceil(per_strip), |s| {
            let range = s * per_strip..((s + 1) * per_strip).min(n_cells);
            let rows = (range.start * CELL_ROWS).saturating_sub(reach_rows)
                ..(range.end * CELL_ROWS + reach_rows).min(h);
            let sum = match cells {
                Some(cells) => self.vote_strip(radii, &cells[range], rows.clone()),
                None => {
                    let own: Vec<CellRow> = range.map(|i| self.cell_row(i)).collect();
                    self.vote_strip(radii, &own, rows.clone())
                }
            };
            (rows, sum)
        });
        for_each_chunk(acc, SUM_ROWS * w, |i, dst| {
            let dst_rows = i * SUM_ROWS..i * SUM_ROWS + dst.len() / w;
            for (rows, sum) in &strips {
                add_overlap(dst, dst_rows.clone(), sum, rows.clone(), w);
            }
        });
    }

    /// The votes of one strip over the target `rows` (all its votes reach):
    /// every cell column votes into a window small enough to stay cached, and
    /// the windows are added from left to right.
    fn vote_strip(&self, radii: &[Scalar], strip: &[CellRow], rows: Range<usize>) -> Vec<Scalar> {
        let w = self.w;
        let reach_cols = reach(radii[radii.len() - 1], w);
        let mut sum = vec![0.0; rows.len() * w];
        let mut buf = Vec::new();
        for (c, x0) in (0..w).step_by(CELL_COLS).enumerate() {
            let cols = x0.saturating_sub(reach_cols)..(x0 + CELL_COLS + reach_cols).min(w);
            buf.clear();
            buf.resize(rows.len() * cols.len(), 0.0);
            let mut window = Window {
                rows: rows.clone(),
                cols: cols.clone(),
                data: &mut buf,
            };
            for cells in strip {
                let sources = cells.cell(c);
                match (self.vote_pos, self.vote_neg) {
                    (true, true) => window.vote::<true, true>(sources, radii),
                    (true, false) => window.vote::<true, false>(sources, radii),
                    (false, true) => window.vote::<false, true>(sources, radii),
                    (false, false) => {}
                }
            }
            for (dst, src) in sum.chunks_mut(w).zip(buf.chunks(cols.len())) {
                add_assign(&mut dst[cols.clone()], src);
            }
        }
        sum
    }
}

/// `dst += src`, element by element.
pub(crate) fn add_assign(dst: &mut [Scalar], src: &[Scalar]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// Add the image rows `dst_rows` and `src_rows` have in common from `src` to
/// `dst`; both are `w` wide.
fn add_overlap(
    dst: &mut [Scalar],
    dst_rows: Range<usize>,
    src: &[Scalar],
    src_rows: Range<usize>,
    w: usize,
) {
    let (lo, hi) = (
        dst_rows.start.max(src_rows.start),
        dst_rows.end.min(src_rows.end),
    );
    if lo < hi {
        add_assign(
            &mut dst[(lo - dst_rows.start) * w..(hi - dst_rows.start) * w],
            &src[(lo - src_rows.start) * w..(hi - src_rows.start) * w],
        );
    }
}

/// Fused multi-radius magnitude-only voting pass.
///
/// Votes at every configured radius into one shared accumulator (through the
/// cells of the module docs), then applies one Gaussian
/// blur with `sigma = smoothing_factor * median(radii)`.
///
/// With a `tilt` the radii are the mean radii of the ellipses.
///
/// The radii are voted in ascending order. All votes of one source pixel add
/// the same magnitude, so the order of the radii does not change the sums.
pub(crate) fn fused_voting_pass(
    gradient: &GradientField,
    radii: &[u32],
    gradient_threshold: Scalar,
    polarity: Polarity,
    smoothing_factor: Scalar,
    tilt: &Tilt,
) -> Result<OwnedImage<Scalar>> {
    let mut accumulator = OwnedImage::<Scalar>::zeros(gradient.width(), gradient.height())?;

    let mut sorted = radii.to_vec();
    sorted.sort_unstable();
    // Exactly 1 without a tilt.
    let scale = tilt.major_per_mean_radius();
    let radii_f: Vec<Scalar> = sorted.iter().map(|&r| scale * r as Scalar).collect();
    let voter = Voter::new(gradient, gradient_threshold, polarity).tilted(tilt);
    voter.vote(&radii_f, None, accumulator.data_mut());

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

    /// Every vote on its own, summed in `f64`.
    fn reference(
        grad: &GradientField,
        radii: &[Scalar],
        threshold: Scalar,
        polarity: Polarity,
    ) -> Vec<f64> {
        let (w, h) = (grad.width() as i64, grad.height() as i64);
        let mut out = vec![0.0; (w * h) as usize];
        let signs = [
            (polarity.votes_positive(), 1),
            (polarity.votes_negative(), -1),
        ];
        for y in 0..h {
            for x in 0..w {
                let (gx, gy) = grad.get(x as usize, y as usize).unwrap();
                let mag = (gx * gx + gy * gy).sqrt();
                if mag < threshold || mag == 0.0 {
                    continue;
                }
                let inv = mag.recip();
                for &r in radii {
                    let ox = (gx * inv * r).round() as i64;
                    let oy = (gy * inv * r).round() as i64;
                    for (_, sign) in signs.iter().filter(|(votes, _)| *votes) {
                        let (px, py) = (x + sign * ox, y + sign * oy);
                        if (0..w).contains(&px) && (0..h).contains(&py) {
                            out[(py * w + px) as usize] += f64::from(mag);
                        }
                    }
                }
            }
        }
        out
    }

    fn vote(
        grad: &GradientField,
        radii: &[Scalar],
        threshold: Scalar,
        polarity: Polarity,
    ) -> Vec<Scalar> {
        let voter = Voter::new(grad, threshold, polarity);
        let mut out = vec![0.0; grad.width() * grad.height()];
        voter.vote(radii, None, &mut out);
        let mut from_cells = vec![0.0; out.len()];
        voter.vote(radii, Some(&voter.cell_rows()), &mut from_cells);
        assert_eq!(bits(&out), bits(&from_cells), "shared cells");
        out
    }

    /// Images smaller than a cell up to several strips and cell columns, and
    /// radii from 1 px to far beyond the image: every vote is counted once, at
    /// its place.
    #[test]
    fn every_vote_lands_once() {
        for (w, h) in [(90, 260), (300, 70), (128, 64), (129, 33), (40, 9)] {
            let grad = gradient(w, h);
            for (radii, polarity) in [
                (vec![1u32, 3, 4, 5, 9, 17], Polarity::Both),
                ((2..=40).collect::<Vec<_>>(), Polarity::Dark),
                (vec![70, 150, 4000], Polarity::Bright),
            ] {
                let radii: Vec<Scalar> = radii.iter().map(|&r| r as Scalar).collect();
                let want = reference(&grad, &radii, 2.0, polarity);
                let got = vote(&grad, &radii, 2.0, polarity);
                let peak = want.iter().copied().fold(0.0, f64::max);
                let error = want
                    .iter()
                    .zip(&got)
                    .map(|(a, &b)| (a - f64::from(b)).abs())
                    .fold(0.0, f64::max);
                assert!(peak > 0.0 || radii[0] > w.max(h) as Scalar, "no votes");
                assert!(error <= 1e-5 * peak, "{w}x{h}: {error}");
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn the_thread_count_does_not_change_a_bit() {
        let grad = gradient(300, 260);
        let radii: Vec<Scalar> = (3..=45).map(|r| r as Scalar).collect();
        let with = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut all = bits(&vote(&grad, &radii, 1.0, Polarity::Both));
                    let voter = Voter::new(&grad, 1.0, Polarity::Both).tilted(&Tilt::new(0.4, 0.6));
                    let mut tilted = vec![0.0; grad.width() * grad.height()];
                    voter.vote(&radii, None, &mut tilted);
                    all.extend(bits(&tilted));
                    all
                })
        };
        let one = with(1);
        for threads in [2, 3, 8] {
            assert_eq!(one, with(threads), "{threads} threads");
        }
    }
}
