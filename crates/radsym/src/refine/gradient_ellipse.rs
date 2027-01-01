//! Ellipse around a rough center, fitted to gradient directions in closed form.
//!
//! An edge pixel with unit gradient `n` at `p` gives a tangent line of the
//! outline, `n · x = d` with `d = n · p`. The ellipse with center `c` and shape
//! matrix `M` (semi-axes are the square roots of its eigenvalues) touches that
//! line if
//!
//! ```text
//! d² = nᵀ (M - c cᵀ) n + 2 d (n · c)
//! ```
//!
//! which is linear in the five numbers `M - c cᵀ` and `c`. Weighted least squares
//! over all pixels of a window therefore finds the ellipse without a start shape,
//! edge points or a search. This is the dual (tangential) equation of a conic:
//! Latour, P., Van Droogenbroeck, M. "Dual approaches for elliptic Hough
//! transform: eccentricity/orientation vs center based." DGCI 2019, LNCS 11414.
//! Fitting it to raw image gradients: Ouellet, J.-N., Hébert, P. "Precise ellipse
//! estimation without contour point extraction." Machine Vision and Applications
//! 21, 59-67 (2009).
//!
//! The size of the target is unknown, so the fit is started from windows of many
//! sizes. All of them come from one scan of the largest window: its pixels are
//! sorted by distance, and the sums of the normal equations run outwards. Every
//! start is then repeated on the pixels near its own outline, which drops
//! neighbors, clutter and other edges of the same target.
//!
//! # Limits
//!
//! The fit takes the positions `p` as exact, but the pixels of an edge lie up to its
//! width off the outline. The resulting bias cancels around a whole outline and not on
//! an arc. A circle of radius 30 cut off at its center comes out 4.5 px off without any
//! noise; an ellipse of 30 by 10.5 px cut off halfway from its center to the tip, 3.6 px,
//! and 11 px with noise of 4 gray levels. The result does not show this, so a caller has
//! to check how much of the outline lies on an edge.

use nalgebra::{SMatrix, SVector};

use crate::core::coords::PixelCoord;
use crate::core::geometry::Ellipse;
use crate::core::gradient::GradientField;
use crate::core::scalar::Scalar;

use super::ellipse_fit::normalize_ellipse;

type Matrix5 = SMatrix<f64, 5, 5>;
type Vector5 = SVector<f64, 5>;

/// Ratio of consecutive window radii. A window of 1 to 1.8 semi-major axes finds
/// its target, so each target has at least one good window.
const WINDOW_STEP: f64 = 1.3;
/// Every pixel is used up to this distance from the center, every second one up to
/// twice the distance, and so on: the cost grows with the logarithm of the window.
const FULL_RADIUS: f64 = 32.0;
/// Half-widths of the band around the outline that the repeated fits use, as
/// fractions of the ellipse.
const BANDS: [f64; 4] = [0.7, 0.45, 0.3, 0.2];
/// Narrowest half-width of a band, in pixels across the minor axis.
const MIN_BAND: f64 = 2.5;
/// Gradients below this fraction of the strongest in the window are left out. Their
/// weight would be less than its square.
const NEGLIGIBLE: f64 = 0.06;
/// Width of the rings that the pixels are sorted into, in pixels.
const RING: f64 = 2.0;
/// Smallest semi-minor axis, in pixels.
const MIN_AXIS: f64 = 1.5;

/// A pixel with a gradient, relative to the window center.
#[derive(Clone, Copy)]
struct Tangent {
    /// Position.
    p: [f64; 2],
    /// Outward unit normal of the outline this pixel can belong to.
    n: [f64; 2],
    /// Squared gradient magnitude times the number of pixels it stands for.
    weight: f64,
}

/// Center, and shape matrix as `[xx, xy, yy]`, relative to the window center.
#[derive(Clone, Copy)]
struct Shape {
    c: [f64; 2],
    m: [f64; 3],
}

/// Normal equations of the tangent condition in units of `scale` pixels.
#[derive(Clone, Copy)]
struct Equations {
    a: Matrix5,
    b: Vector5,
}

impl Equations {
    fn new() -> Self {
        Self {
            a: Matrix5::zeros(),
            b: Vector5::zeros(),
        }
    }

    #[inline]
    fn add(&mut self, t: &Tangent, weight: f64, scale: f64) {
        let [u, v] = t.n;
        let d = (u * t.p[0] + v * t.p[1]) / scale;
        let row = [u * u, 2.0 * u * v, v * v, 2.0 * d * u, 2.0 * d * v];
        for j in 0..5 {
            let wj = weight * row[j];
            for i in j..5 {
                self.a[(i, j)] += wj * row[i];
            }
            self.b[j] += wj * d * d;
        }
    }

    /// The ellipse, or `None` if the tangents do not determine one.
    fn solve(&self, scale: f64) -> Option<Shape> {
        // Uses the lower triangle only.
        let factor = self.a.cholesky()?;
        let l = factor.l_dirty();
        let pivots = (0..5).map(|i| l[(i, i)]);
        let (low, high) = pivots.fold((f64::INFINITY, 0.0), |(lo, hi), p| {
            (f64::min(lo, p), f64::max(hi, p))
        });
        if low.is_nan() || low < 1e-4 * high {
            return None;
        }
        let q = factor.solve(&self.b);
        let c = [q[3], q[4]];
        let m = [q[0] + c[0] * c[0], q[1] + c[0] * c[1], q[2] + c[1] * c[1]];
        Some(Shape {
            c: c.map(|v| v * scale),
            m: m.map(|v| v * scale * scale),
        })
    }
}

impl Shape {
    /// Semi-axes, larger first; `None` if this is not an ellipse.
    fn axes(&self) -> Option<(f64, f64)> {
        let (mean, half) = (0.5 * (self.m[0] + self.m[2]), 0.5 * (self.m[0] - self.m[2]));
        let spread = half.hypot(self.m[1]);
        let minor = mean - spread;
        (minor > 0.0 && spread.is_finite()).then(|| ((mean + spread).sqrt(), minor.sqrt()))
    }

    /// Whether this can be a target inside a window of this radius.
    fn is_plausible(&self, window: f64, max_axis_ratio: f64) -> bool {
        self.axes().is_some_and(|(a, b)| {
            b >= MIN_AXIS
                && a <= 1.2 * window
                && a <= 1.3 * max_axis_ratio * b
                && self.c[0].hypot(self.c[1]) <= window
        })
    }

    /// How far the centers are apart, squared, and how much the shape matrices differ;
    /// both relative to the size of `other`.
    fn difference(&self, other: &Shape) -> (f64, f64) {
        let size = other.m[0] + other.m[2];
        let moved = (self.c[0] - other.c[0]).hypot(self.c[1] - other.c[1]);
        let change = |i: usize| (self.m[i] - other.m[i]).abs();
        (
            moved * moved / size,
            (change(0) + 2.0 * change(1) + change(2)) / size,
        )
    }

    /// Whether the outlines differ by a few percent at most.
    fn is_near(&self, other: &Shape) -> bool {
        let (moved, changed) = self.difference(other);
        moved < 0.002 && changed < 0.1
    }

    fn ellipse(&self, center: PixelCoord) -> Option<Ellipse> {
        let (a, b) = self.axes()?;
        let angle = 0.5 * (2.0 * self.m[1]).atan2(self.m[0] - self.m[2]);
        normalize_ellipse(
            PixelCoord::new(
                center.x + self.c[0] as Scalar,
                center.y + self.c[1] as Scalar,
            ),
            a as Scalar,
            b as Scalar,
            angle as Scalar,
        )
    }
}

/// Pixels that can lie on an outline around a center, sorted by their distance from
/// it in steps of [`RING`].
struct Tangents {
    sorted: Vec<Tangent>,
    /// Ring `i` starts at `starts[i]` and ends at `starts[i + 1]`.
    starts: Vec<usize>,
}

impl Tangents {
    /// The pixels up to `reach` from `center`. `sign` is that of the gradient along
    /// the outward normal: 1 for dark targets, -1 for bright ones.
    fn collect(gradient: &GradientField, center: PixelCoord, reach: f64, sign: f64) -> Self {
        let (w, h) = (gradient.width() as i64, gradient.height() as i64);
        let (gx, gy) = (gradient.gx.data(), gradient.gy.data());
        let (cx, cy) = (center.x as f64, center.y as f64);
        let (x0, y0) = (cx.round() as i64, cy.round() as i64);

        // Position, gradient along the outward side, and pixels each stands for.
        let mut found: Vec<([f64; 2], [f64; 2], f64)> = Vec::new();
        let mut strongest = 0.0;
        let mut row = |y: i64, xs: (i64, i64), step: i64| {
            // The multiples of `step` in `xs`, relative to the center, in the image.
            let (from, to) = (xs.0.max(-x0), xs.1.min(w - 1 - x0));
            let mut dx = from + (-from).rem_euclid(step);
            while dx <= to {
                let index = (y * w + x0 + dx) as usize;
                let (u, v) = (sign * gx[index] as f64, sign * gy[index] as f64);
                let p = [(x0 + dx) as f64 - cx, y as f64 - cy];
                let power = u * u + v * v;
                // The normal of an outline around the center points away from it.
                if u * p[0] + v * p[1] > 0.0 && power > NEGLIGIBLE * NEGLIGIBLE * strongest {
                    strongest = f64::max(strongest, power);
                    found.push((p, [u, v], (step * step) as f64));
                }
                dx += step;
            }
        };
        // Square frames with one pixel step each: up to 32, 64, 128 ... pixels.
        let (mut step, mut inner, mut outer) = (1, -1, FULL_RADIUS as i64);
        let side = reach.ceil() as i64;
        loop {
            let frame = outer.min(side);
            let mut dy = -(frame - frame % step);
            while dy <= frame {
                if (0..h).contains(&(y0 + dy)) {
                    // The chord of the disc in this row.
                    let chord = (reach * reach - (dy * dy) as f64).max(0.0).sqrt().ceil() as i64;
                    let chord = chord.min(frame);
                    if dy.abs() > inner {
                        row(y0 + dy, (-chord, chord), step);
                    } else {
                        row(y0 + dy, (-chord, -inner - 1), step);
                        row(y0 + dy, (inner + 1, chord), step);
                    }
                }
                dy += step;
            }
            if outer >= side {
                break;
            }
            (inner, outer, step) = (outer, 2 * outer, 2 * step);
        }

        // Counting sort by ring; it is stable, so the order of all sums is fixed.
        let rings = (reach / RING) as usize + 2;
        let ring = |p: &[f64; 2]| ((p[0].hypot(p[1]) / RING) as usize).min(rings - 1);
        let limit = NEGLIGIBLE * NEGLIGIBLE * strongest;
        found.retain(|(_, [u, v], _)| u * u + v * v > limit);
        let mut starts = vec![0usize; rings + 1];
        let indices: Vec<usize> = found.iter().map(|(p, ..)| ring(p)).collect();
        for &i in &indices {
            starts[i + 1] += 1;
        }
        for i in 0..rings {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let none = Tangent {
            p: [0.0; 2],
            n: [0.0; 2],
            weight: 0.0,
        };
        let mut sorted = vec![none; found.len()];
        for ((p, [u, v], area), &i) in found.iter().zip(&indices) {
            let power = u * u + v * v;
            let length = power.sqrt();
            sorted[next[i]] = Tangent {
                p: *p,
                n: [u / length, v / length],
                weight: power * area,
            };
            next[i] += 1;
        }
        Self { sorted, starts }
    }

    /// The pixels in the rings that overlap the distances `from..to`.
    fn between(&self, from: f64, to: f64) -> &[Tangent] {
        let last = self.starts.len() - 1;
        let lo = ((from / RING).max(0.0) as usize).min(last);
        let hi = ((to / RING).max(0.0) as usize + 1).clamp(lo, last);
        &self.sorted[self.starts[lo]..self.starts[hi]]
    }
}

/// Repeat the fit on the tangents near the outline of `start`. Also returns how much the
/// last repetition still changed it: small if the fit has settled.
fn follow_outline(
    tangents: &Tangents,
    start: Shape,
    window: f64,
    max_axis_ratio: f64,
) -> Option<(Shape, f64)> {
    let (mut shape, mut last_change) = (start, f64::INFINITY);
    for band in BANDS {
        let (major, minor) = shape.axes()?;
        let half_width = f64::max(band, MIN_BAND / minor);
        let det = shape.m[0] * shape.m[2] - shape.m[1] * shape.m[1];
        let inverse = [shape.m[2] / det, -shape.m[1] / det, shape.m[0] / det];
        let shift = shape.c[0].hypot(shape.c[1]);
        let near = (1.0 - half_width) * minor - shift;
        // May reach past the window, which can end before the far side of the outline.
        let far = (1.0 + half_width) * major + shift;
        let mut equations = Equations::new();
        for t in tangents.between(near, far) {
            let (x, y) = (t.p[0] - shape.c[0], t.p[1] - shape.c[1]);
            // Relative size of the ellipse through this pixel.
            let size = (inverse[0] * x * x + 2.0 * inverse[1] * x * y + inverse[2] * y * y).sqrt();
            let z = (size - 1.0) / half_width;
            if z.abs() < 1.0 && t.n[0] * x + t.n[1] * y > 0.0 {
                let near = 1.0 - z * z;
                equations.add(t, t.weight * near * near, window);
            }
        }
        let fitted = equations
            .solve(window)
            .filter(|s| s.is_plausible(window, max_axis_ratio))?;
        let (moved, changed) = fitted.difference(&shape);
        (shape, last_change) = (fitted, moved.sqrt() + changed);
    }
    Some((shape, last_change))
}

/// Different ellipses around `center` with semi-major axes of about `sizes`.
pub(super) fn ellipses_around(
    gradient: &GradientField,
    center: PixelCoord,
    sizes: (Scalar, Scalar),
    sign: Scalar,
    max_axis_ratio: Scalar,
) -> Vec<Ellipse> {
    // A window should be a bit larger than its target.
    let (lo, hi) = (1.3 * sizes.0 as f64, 1.3 * sizes.1 as f64);
    if !(lo > 0.0 && hi >= lo) {
        return Vec::new();
    }
    let hi = hi.min(2.0 * gradient.width().max(gradient.height()) as f64);
    let tangents = Tangents::collect(gradient, center, hi, sign as f64);
    let max_axis_ratio = max_axis_ratio as f64;
    // Different outlines, with the last change of their fit.
    let mut found: Vec<(Shape, f64)> = Vec::new();
    // The sums run over all windows, so they have one unit.
    let mut equations = Equations::new();
    let (mut window, mut summed) = (lo.min(hi), 0);
    loop {
        let inside = tangents.between(0.0, window);
        for t in &inside[summed..] {
            equations.add(t, t.weight, hi);
        }
        summed = inside.len();
        let fitted = equations
            .solve(hi)
            .filter(|s| s.is_plausible(window, max_axis_ratio))
            .and_then(|s| follow_outline(&tangents, s, window, max_axis_ratio));
        if let Some(new) = fitted {
            // Several windows lead to one outline: keep the fit that settled best.
            match found.iter_mut().find(|(known, _)| new.0.is_near(known)) {
                Some(known) if new.1 < known.1 => *known = new,
                Some(_) => {}
                None => found.push(new),
            }
        }
        if window >= hi {
            break;
        }
        window = (window * WINDOW_STEP).min(hi);
    }
    found
        .iter()
        .filter_map(|(s, _)| s.ellipse(center))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;
    use crate::core::image_view::ImageView;

    const SIZE: usize = 120;

    /// Dark (30) ellipses on a bright (180) ground with soft edges.
    fn gradient(ellipses: &[Ellipse]) -> GradientField {
        let data: Vec<f32> = (0..SIZE * SIZE)
            .map(|i| {
                let p = PixelCoord::new((i % SIZE) as f32, (i / SIZE) as f32);
                let inside = |e: &Ellipse| {
                    let (sin, cos) = e.angle.sin_cos();
                    let d = p - e.center;
                    let x = (d.x * cos + d.y * sin) / e.semi_major;
                    let y = (d.y * cos - d.x * sin) / e.semi_minor;
                    ((1.0 - x.hypot(y)) * e.semi_minor + 0.5).clamp(0.0, 1.0)
                };
                180.0 - 150.0 * ellipses.iter().map(inside).fold(0.0, f32::max)
            })
            .collect();
        sobel_gradient(&ImageView::from_slice(&data, SIZE, SIZE).unwrap()).unwrap()
    }

    /// Close enough for the fit to the edge, which reaches about a pixel.
    fn is_close(found: &Ellipse, truth: &Ellipse) -> bool {
        (found.center - truth.center).norm() < 1.0
            && (found.semi_major - truth.semi_major).abs() < 1.0
            && (found.semi_minor - truth.semi_minor).abs() < 1.0
    }

    #[test]
    fn finds_an_ellipse_from_off_its_center() {
        for ratio in [1.0f32, 0.6, 0.35] {
            let truth = Ellipse::new(PixelCoord::new(58.4, 61.7), 24.0, 24.0 * ratio, 0.6);
            let g = gradient(&[truth]);
            for k in 0..8 {
                let (sin, cos) = (0.8 * k as f32).sin_cos();
                let shift = 0.5 * truth.semi_minor;
                let start = PixelCoord::new(58.4 + shift * cos, 61.7 + shift * sin);
                let found = ellipses_around(&g, start, (8.0, 30.0), 1.0, 3.0);
                let good =
                    |e: &Ellipse| is_close(e, &truth) && (e.center - truth.center).norm() < 0.3;
                assert!(
                    found.iter().any(good),
                    "ratio {ratio}, direction {k}: {found:?}"
                );
            }
        }
    }

    /// A dark coded ring: two strokes, joined where `code` has a bit for the sector.
    fn coded_ring(outline: &Ellipse, code: u32) -> GradientField {
        const SS: usize = 4;
        let (sin, cos) = outline.angle.sin_cos();
        let is_ink = |p: PixelCoord| {
            let d = p - outline.center;
            let x = (d.x * cos + d.y * sin) / outline.semi_major;
            let y = (d.y * cos - d.x * sin) / outline.semi_minor;
            let sector = ((y.atan2(x) / std::f32::consts::TAU + 0.5) * 16.0) as u32 % 16;
            match x.hypot(y) {
                r if (0.49..0.7).contains(&r) || (0.79..1.0).contains(&r) => true,
                r => (0.7..0.79).contains(&r) && code >> sector & 1 == 1,
            }
        };
        let data: Vec<f32> = (0..SIZE * SIZE)
            .map(|i| {
                let sub = |k: usize| (k as f32 + 0.5) / SS as f32 - 0.5;
                let (x, y) = ((i % SIZE) as f32, (i / SIZE) as f32);
                let points =
                    (0..SS * SS).map(|k| PixelCoord::new(x + sub(k % SS), y + sub(k / SS)));
                200.0 - 150.0 * points.filter(|&p| is_ink(p)).count() as f32 / (SS * SS) as f32
            })
            .collect();
        sobel_gradient(&ImageView::from_slice(&data, SIZE, SIZE).unwrap()).unwrap()
    }

    /// Several windows lead to the outline of a coded ring, and not all of their fits have
    /// settled. The best one counts, not the first.
    #[test]
    fn the_settled_one_of_equal_outlines_is_kept() {
        for (code, k) in [0xa3c1, 0x1234]
            .into_iter()
            .flat_map(|c| (0..12).map(move |k| (c, k)))
        {
            let truth = Ellipse::new(PixelCoord::new(58.4, 61.7), 24.0, 12.0, 0.3 * k as f32);
            let g = coded_ring(&truth, code);
            let found = ellipses_around(&g, truth.center, (0.7 * 24.0, 1.4 * 24.0), 1.0, 3.0);
            let error = |e: &Ellipse| (e.semi_major - truth.semi_major).abs();
            let best = found.iter().map(error).fold(f32::INFINITY, f32::min);
            assert!(
                best < 0.1,
                "code {code:#x}, direction {k}: off by {best:.2}, {found:?}"
            );
        }
    }

    #[test]
    fn a_neighbor_does_not_pull_the_ellipse() {
        let truth = Ellipse::new(PixelCoord::new(40.2, 59.8), 18.0, 12.0, 1.4);
        let neighbor = Ellipse::new(PixelCoord::new(70.5, 60.3), 18.0, 12.0, 1.4);
        let g = gradient(&[truth, neighbor]);
        let found = ellipses_around(&g, PixelCoord::new(41.0, 60.0), (9.0, 24.0), 1.0, 3.0);
        assert!(found.iter().any(|e| is_close(e, &truth)), "{found:?}");
    }

    #[test]
    fn nothing_comes_from_no_edge_a_line_or_the_other_polarity() {
        let middle = PixelCoord::new(60.0, 60.0);
        let around = |g: &GradientField, sign| ellipses_around(g, middle, (6.0, 30.0), sign, 3.0);
        assert!(around(&gradient(&[]), 1.0).is_empty());

        let step: Vec<f32> = (0..SIZE * SIZE)
            .map(|i| if i % SIZE > 70 { 200.0 } else { 20.0 })
            .collect();
        let step = sobel_gradient(&ImageView::from_slice(&step, SIZE, SIZE).unwrap()).unwrap();
        assert!(around(&step, 1.0).is_empty());

        let disc = gradient(&[Ellipse::new(middle, 20.0, 14.0, 0.0)]);
        assert!(!around(&disc, 1.0).is_empty());
        assert!(around(&disc, -1.0).is_empty());
    }

    /// Windows that leave the image, or start outside of it.
    #[test]
    fn the_image_border_is_safe() {
        let g = gradient(&[Ellipse::new(PixelCoord::new(3.0, 110.0), 30.0, 20.0, 0.3)]);
        for (x, y) in [(0.0, 0.0), (119.4, 119.4), (2.0, 111.0), (-9.0, 130.0)] {
            ellipses_around(&g, PixelCoord::new(x, y), (3.0, 500.0), 1.0, 3.0);
        }
    }
}
