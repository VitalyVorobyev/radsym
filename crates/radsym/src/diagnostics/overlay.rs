//! Shape overlay drawing for diagnostic images.
//!
//! Provides functions to draw geometric primitives (circles, ellipses,
//! markers) onto [`DiagnosticImage`] buffers.

use crate::core::geometry::{Circle, Ellipse};
use crate::core::scalar::Scalar;
use crate::propose::seed::Proposal;

use super::heatmap::DiagnosticImage;

/// Half the width of an outline, in pixels.
const HALF_WIDTH: Scalar = 0.75;

/// Draw an anti-aliased circle outline onto a diagnostic image.
pub fn overlay_circle(img: &mut DiagnosticImage, circle: &Circle, color: [u8; 4]) {
    overlay_ellipse(img, &(*circle).into(), color);
}

/// Draw an anti-aliased ellipse outline onto a diagnostic image.
///
/// The outline is 1.5 px wide and centered on the contour with subpixel accuracy.
/// Shapes without a finite center or with an axis that is not positive are not
/// drawn.
pub fn overlay_ellipse(img: &mut DiagnosticImage, ellipse: &Ellipse, color: [u8; 4]) {
    let (cx, cy) = (ellipse.center.x, ellipse.center.y);
    let (a, b) = (ellipse.semi_major, ellipse.semi_minor);
    let valid = [cx, cy, a, b, ellipse.angle].iter().all(|v| v.is_finite());
    if !valid || a <= 0.0 || b <= 0.0 {
        return;
    }
    let (sin, cos) = ellipse.angle.sin_cos();
    let margin = HALF_WIDTH + 1.0;
    let (reach_x, reach_y) = ((a * cos).hypot(b * sin), (a * sin).hypot(b * cos));
    // Pixels between `center - reach` and `center + reach`, inside the image.
    let span = |center: Scalar, reach: Scalar, size: usize| {
        let lo = (center - reach - margin).floor().max(0.0) as usize;
        let hi = (center + reach + margin).ceil().max(-1.0) + 1.0;
        lo..(hi as usize).min(size)
    };

    for y in span(cy, reach_y, img.height()) {
        for x in span(cx, reach_x, img.width()) {
            let (dx, dy) = (x as Scalar - cx, y as Scalar - cy);
            let (u, v) = ((dx * cos + dy * sin) / a, (dy * cos - dx * sin) / b);
            // Distance to the contour, to first order: the level of the point over
            // the gradient of the level.
            let level = u.hypot(v);
            let slope = (u / a).hypot(v / b) / level;
            let distance = if level > 1e-6 {
                (level - 1.0).abs() / slope
            } else {
                a.min(b)
            };
            let coverage = (HALF_WIDTH + 0.5 - distance).clamp(0.0, 1.0);
            if coverage > 0.0 {
                blend(img, x, y, color, coverage);
            }
        }
    }
}

/// Mix `color` into a pixel.
fn blend(img: &mut DiagnosticImage, x: usize, y: usize, color: [u8; 4], coverage: Scalar) {
    let old = img.get_pixel(x, y);
    img.set_pixel(
        x,
        y,
        std::array::from_fn(|i| {
            let (from, to) = (old[i] as Scalar, color[i] as Scalar);
            (from + coverage * (to - from)).round() as u8
        }),
    );
}

/// Draw a cross marker at a position.
pub fn overlay_marker(
    img: &mut DiagnosticImage,
    x: Scalar,
    y: Scalar,
    size: usize,
    color: [u8; 4],
) {
    let cx = x.round() as i32;
    let cy = y.round() as i32;
    let s = size as i32;

    for dx in -s..=s {
        let px = cx + dx;
        if px >= 0 && (px as usize) < img.width() && cy >= 0 && (cy as usize) < img.height() {
            img.set_pixel(px as usize, cy as usize, color);
        }
    }
    for dy in -s..=s {
        let py = cy + dy;
        if cx >= 0 && (cx as usize) < img.width() && py >= 0 && (py as usize) < img.height() {
            img.set_pixel(cx as usize, py as usize, color);
        }
    }
}

/// Draw markers at each proposal location.
pub fn overlay_proposals(
    img: &mut DiagnosticImage,
    proposals: &[Proposal],
    color: [u8; 4],
    marker_size: usize,
) {
    for p in proposals {
        overlay_marker(
            img,
            p.seed.position.x,
            p.seed.position.y,
            marker_size,
            color,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::coords::PixelCoord;

    #[test]
    fn overlay_circle_draws_pixels() {
        let mut img = DiagnosticImage::new(80, 80);
        let circle = Circle::new(PixelCoord::new(40.0, 40.0), 15.0);
        overlay_circle(&mut img, &circle, [255, 0, 0, 255]);

        // Check that some pixels near the circle are non-zero
        let px = img.get_pixel(55, 40); // right edge
        assert_eq!(px, [255, 0, 0, 255]);
    }

    #[test]
    fn overlay_marker_draws_cross() {
        let mut img = DiagnosticImage::new(20, 20);
        overlay_marker(&mut img, 10.0, 10.0, 3, [0, 255, 0, 255]);

        assert_eq!(img.get_pixel(10, 10), [0, 255, 0, 255]);
        assert_eq!(img.get_pixel(13, 10), [0, 255, 0, 255]);
        assert_eq!(img.get_pixel(10, 13), [0, 255, 0, 255]);
    }

    #[test]
    fn overlay_ellipse_draws_pixels() {
        let mut img = DiagnosticImage::new(80, 80);
        let ellipse = Ellipse::new(PixelCoord::new(40.0, 40.0), 20.0, 10.0, 0.0);
        overlay_ellipse(&mut img, &ellipse, [0, 0, 255, 255]);

        // Check right edge of semi-major axis
        let px = img.get_pixel(60, 40);
        assert_eq!(px, [0, 0, 255, 255]);
    }

    /// The opacity of every pixel follows its true distance to the contour, at
    /// subpixel positions and any angle.
    #[test]
    fn outline_is_centered_on_the_contour() {
        for (cx, cy, a, b, angle) in [
            (40.3, 39.6, 20.4, 20.4, 0.0f32),
            (40.3, 39.6, 25.7, 12.2, 0.6),
            (39.8, 40.5, 30.0, 21.0, -1.2),
        ] {
            let mut img = DiagnosticImage::new(80, 80);
            let ellipse = Ellipse::new(PixelCoord::new(cx, cy), a, b, angle);
            overlay_ellipse(&mut img, &ellipse, [255; 4]);
            let (sin, cos) = angle.sin_cos();
            let contour: Vec<_> = (0..4000)
                .map(|i| {
                    let (v, u) = (std::f32::consts::TAU * i as Scalar / 4000.0).sin_cos();
                    let (u, v) = (a * u, b * v);
                    (cx + u * cos - v * sin, cy + u * sin + v * cos)
                })
                .collect();
            for y in 0..80 {
                for x in 0..80 {
                    let distance = contour
                        .iter()
                        .map(|(px, py)| (x as Scalar - px).hypot(y as Scalar - py))
                        .fold(Scalar::INFINITY, Scalar::min);
                    let expected = (HALF_WIDTH + 0.5 - distance).clamp(0.0, 1.0);
                    let opacity = img.get_pixel(x, y)[3] as Scalar / 255.0;
                    assert!(
                        (opacity - expected).abs() < 0.15,
                        "({x}, {y}): {opacity}, not {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_and_outside_shapes_draw_nothing() {
        let mut img = DiagnosticImage::new(20, 20);
        for (x, r) in [(10.0, 0.0), (Scalar::NAN, 5.0), (-90.0, 5.0), (900.0, 5.0)] {
            let circle = Circle::new(PixelCoord::new(x, 10.0), r);
            overlay_circle(&mut img, &circle, [255; 4]);
        }
        assert!(img.data().iter().all(|&v| v == 0));
    }
}
