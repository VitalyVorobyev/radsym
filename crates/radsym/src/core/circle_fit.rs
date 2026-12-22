//! Algebraic circle fitting via the Kasa method.
//!
//! Fits a circle to a set of 2D points by minimizing the algebraic distance
//! to the implicit circle equation `x^2 + y^2 + Dx + Ey + F = 0`.
//!
//! Reference: Kasa, I. (1976). *A circle fitting procedure and its error
//! analysis.* IEEE Transactions on Instrumentation and Measurement, 25(1), 8-14.

use nalgebra::{SMatrix, SVector};

use super::coords::PixelCoord;
use super::geometry::Circle;
use super::scalar::Scalar;

/// Fit a circle to weighted 2D points using the Kasa method.
///
/// Each point contributes to the normal equations proportionally to its
/// weight. Weights are clamped to a minimum of `1e-3` to avoid
/// degeneracies.
///
/// The system is accumulated in `f64` relative to the centroid. The normal
/// matrix mixes `x²` with `1`, so in raw `f32` pixel coordinates a 10 px circle
/// 1000 px from the origin is already off by several pixels.
///
/// Returns `None` if fewer than 3 points are provided, if the normal
/// equations are singular, or if the solution yields a degenerate circle.
pub fn fit_circle_weighted<I>(points: I) -> Option<Circle>
where
    I: Iterator<Item = (PixelCoord, Scalar)> + Clone,
{
    let mut count = 0usize;
    let (mut mx, mut my) = (0.0f64, 0.0f64);
    for (point, _) in points.clone() {
        mx += point.x as f64;
        my += point.y as f64;
        count += 1;
    }
    if count < 3 {
        return None;
    }
    mx /= count as f64;
    my /= count as f64;

    let mut h = SMatrix::<f64, 3, 3>::zeros();
    let mut g = SVector::<f64, 3>::zeros();
    for (point, weight) in points {
        let (x, y) = (point.x as f64 - mx, point.y as f64 - my);
        let row = SVector::<f64, 3>::new(x, y, 1.0);
        let w = weight.max(1e-3) as f64;
        h += row * row.transpose() * w;
        g -= row * ((x * x + y * y) * w);
    }

    let solution = h.lu().solve(&g)?;
    let (cx, cy) = (-0.5 * solution[0], -0.5 * solution[1]);
    let radius2 = cx * cx + cy * cy - solution[2];
    if !cx.is_finite() || !cy.is_finite() || !radius2.is_finite() || radius2 <= 1e-6 {
        return None;
    }
    let center = PixelCoord::new((cx + mx) as Scalar, (cy + my) as Scalar);
    Some(Circle::new(center, radius2.sqrt() as Scalar))
}

/// Fit a circle to 2D points using the Kasa method (uniform weights).
///
/// See [`fit_circle_weighted`].
pub fn fit_circle(points: &[PixelCoord]) -> Option<Circle> {
    fit_circle_weighted(points.iter().map(|&p| (p, 1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn circle_points(cx: f32, cy: f32, r: f32, n: usize) -> Vec<PixelCoord> {
        (0..n)
            .map(|i| {
                let angle = 2.0 * PI * i as f32 / n as f32;
                PixelCoord::new(cx + r * angle.cos(), cy + r * angle.sin())
            })
            .collect()
    }

    #[test]
    fn fit_circle_from_exact_points() {
        let points = circle_points(50.0, 50.0, 20.0, 36);
        let c = fit_circle(&points).unwrap();
        assert!((c.center.x - 50.0).abs() < 0.01);
        assert!((c.center.y - 50.0).abs() < 0.01);
        assert!((c.radius - 20.0).abs() < 0.01);
    }

    #[test]
    fn fit_circle_weighted_uniform_matches_unweighted() {
        let points = circle_points(30.0, 40.0, 15.0, 24);
        let c1 = fit_circle(&points).unwrap();
        let c2 = fit_circle_weighted(points.iter().map(|&p| (p, 2.0))).unwrap();
        assert!((c1.center.x - c2.center.x).abs() < 1e-4);
        assert!((c1.center.y - c2.center.y).abs() < 1e-4);
        assert!((c1.radius - c2.radius).abs() < 1e-4);
    }

    #[test]
    fn fit_circle_too_few_points() {
        let points = vec![PixelCoord::new(0.0, 0.0), PixelCoord::new(1.0, 0.0)];
        assert!(fit_circle(&points).is_none());
    }

    #[test]
    fn fit_circle_is_accurate_far_from_the_origin() {
        let points = circle_points(4000.0, 3000.0, 10.0, 48);
        let c = fit_circle(&points).unwrap();
        assert!((c.center.x - 4000.0).abs() < 1e-3);
        assert!((c.center.y - 3000.0).abs() < 1e-3);
        assert!((c.radius - 10.0).abs() < 1e-3);
    }
}
