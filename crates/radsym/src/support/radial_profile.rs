//! Mean signed radial gradient as a function of radius.
//!
//! Averaging the *signed* projection of the gradient on the outward direction
//! over a whole circle cancels noise and straight background structure, while a
//! concentric edge adds up coherently. The profile therefore peaks at the
//! radius of the edge, for any candidate range that contains it.

use crate::core::coords::PixelCoord;
use crate::core::gradient::GradientField;
use crate::core::polarity::Polarity;
use crate::core::scalar::Scalar;

/// Largest radial distance between profile samples, in pixels.
const MAX_STEP: Scalar = 0.5;

/// Radius in `[inner, outer]` at which the mean signed radial gradient peaks,
/// refined to subpixel precision with a parabola through the peak sample.
///
/// `Bright` targets have gradients pointing towards the center, `Dark` ones
/// away from it; `Both` takes the stronger of the two. Samples outside the image
/// count as zero.
///
/// Returns `None` if the profile has no peak strictly inside the range.
pub(crate) fn peak_radius(
    gradient: &GradientField,
    center: PixelCoord,
    (inner, outer): (Scalar, Scalar),
    polarity: Polarity,
    angular_samples: usize,
) -> Option<Scalar> {
    let (gx, gy) = (gradient.gx(), gradient.gy());
    let intervals = ((outer - inner) / MAX_STEP).ceil();
    if !intervals.is_finite() || intervals < 2.0 {
        return None;
    }
    let count = intervals as usize + 1;
    let step = (outer - inner) / intervals;

    let mut profile = vec![0.0 as Scalar; count];
    for ai in 0..angular_samples {
        let theta = 2.0 * std::f32::consts::PI * ai as Scalar / angular_samples as Scalar;
        let (sin_t, cos_t) = theta.sin_cos();
        for (ri, sum) in profile.iter_mut().enumerate() {
            let r = inner + ri as Scalar * step;
            let (x, y) = (center.x + r * cos_t, center.y + r * sin_t);
            if let (Some(dx), Some(dy)) = (gx.sample(x, y), gy.sample(x, y)) {
                *sum += dx * cos_t + dy * sin_t;
            }
        }
    }
    for value in &mut profile {
        *value = match polarity {
            Polarity::Bright => -*value,
            Polarity::Dark => *value,
            Polarity::Both => value.abs(),
        };
    }

    // Strongest interior local maximum; the innermost one wins a tie.
    let mut best: Option<usize> = None;
    for i in 1..count - 1 {
        let v = profile[i];
        if v > 0.0
            && v >= profile[i - 1]
            && v >= profile[i + 1]
            && best.is_none_or(|b| v > profile[b])
        {
            best = Some(i);
        }
    }
    let i = best?;
    let (l, c, r) = (profile[i - 1], profile[i], profile[i + 1]);
    let curvature = l - 2.0 * c + r;
    let shift = if curvature < 0.0 {
        (0.5 * (l - r) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(inner + (i as Scalar + shift) * step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;
    use crate::core::image_view::ImageView;

    /// Smooth-edged ring: bright between `r_in` and `r_out`.
    fn ring(r_in: f32, r_out: f32) -> GradientField {
        let data: Vec<f32> = (0..96 * 96)
            .map(|i| {
                let r = ((i % 96) as f32 - 47.7).hypot((i / 96) as f32 - 48.2);
                100.0 * ((r - r_in + 0.5).clamp(0.0, 1.0) - (r - r_out + 0.5).clamp(0.0, 1.0))
            })
            .collect();
        sobel_gradient(&ImageView::from_slice(&data, 96, 96).unwrap()).unwrap()
    }

    #[test]
    fn polarity_selects_the_edge() {
        let grad = ring(15.3, 24.6);
        let at = |polarity| {
            peak_radius(
                &grad,
                PixelCoord::new(47.7, 48.2),
                (8.0, 32.0),
                polarity,
                64,
            )
            .unwrap()
        };
        assert!((at(Polarity::Dark) - 15.3).abs() < 0.1);
        assert!((at(Polarity::Bright) - 24.6).abs() < 0.1);
    }

    #[test]
    fn no_edge_in_range_is_none() {
        let grad = ring(15.3, 24.6);
        let center = PixelCoord::new(47.7, 48.2);
        for range in [(3.0, 10.0), (10.0, 10.0), (12.0, 8.0), (4.0, Scalar::NAN)] {
            assert!(peak_radius(&grad, center, range, Polarity::Both, 64).is_none());
        }
    }
}
