//! The tilt of a plane, for votes that meet in the center of an ellipse.

use core::f32::consts::{FRAC_PI_2, PI};

use crate::core::error::{RadSymError, Result};
use crate::core::scalar::Scalar;

/// How circles look on a tilted plane: as ellipses of one axis ratio and direction.
///
/// [`rsd_response_fused_tilted`](super::rsd::rsd_response_fused_tilted) casts votes
/// that meet in the center of such ellipses. One tilt also serves its neighbors: votes
/// for an axis ratio of 0.45 find ratios from about 0.3 to 0.6.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct Tilt {
    /// Minor axis divided by major axis, in `(0, 1]`; the cosine of the angle between
    /// the plane and the image plane when the camera is far away.
    #[cfg_attr(
        feature = "schemars",
        schemars(range(max = 1.0), extend("exclusiveMinimum" = 0.0))
    )]
    pub axis_ratio: Scalar,
    /// Direction of the major axis in radians, as
    /// [`Ellipse::angle`](crate::Ellipse::angle).
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "rad")))]
    pub angle: Scalar,
}

impl Tilt {
    /// No tilt: circles stay circles.
    pub const NONE: Tilt = Tilt {
        axis_ratio: 1.0,
        angle: 0.0,
    };

    /// Ellipses of `axis_ratio` whose major axes have the direction `angle` (radians).
    pub fn new(axis_ratio: Scalar, angle: Scalar) -> Self {
        Self { axis_ratio, angle }
    }

    /// [`Tilt::NONE`] and `directions` tilts of `axis_ratio` in evenly spaced
    /// directions: for targets whose tilt is not known.
    pub fn all_directions(axis_ratio: Scalar, directions: usize) -> Vec<Self> {
        let angle = |i: usize| PI * i as Scalar / directions as Scalar - FRAC_PI_2;
        core::iter::once(Self::NONE)
            .chain((1..=directions).map(|i| Self::new(axis_ratio, angle(i))))
            .collect()
    }

    /// Check that the values are usable.
    pub fn validate(&self) -> Result<()> {
        let reason = if !(self.axis_ratio > 0.0 && self.axis_ratio <= 1.0) {
            "the axis_ratio of a tilt must be in (0, 1]"
        } else if !self.angle.is_finite() {
            "the angle of a tilt must be finite"
        } else {
            return Ok(());
        };
        Err(RadSymError::InvalidConfig { reason })
    }

    /// Semi-major axis of an ellipse of mean radius 1.
    pub(crate) fn major_per_mean_radius(&self) -> Scalar {
        2.0 / (1.0 + self.axis_ratio)
    }

    /// The matrix `M = [xx, xy, yy]` of the ellipse with semi-major axis 1; `None`
    /// without a tilt.
    ///
    /// The point of that ellipse with the unit normal `n` is `M n / sqrt(nᵀ M n)`, at
    /// most 1 from its center.
    pub(crate) fn matrix(&self) -> Option<[Scalar; 3]> {
        let (sin, cos) = self.angle.sin_cos();
        let q2 = self.axis_ratio * self.axis_ratio;
        (self.axis_ratio < 1.0).then_some([
            cos * cos + q2 * sin * sin,
            (1.0 - q2) * sin * cos,
            sin * sin + q2 * cos * cos,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_gives_the_point_with_a_normal() {
        let tilt = Tilt::new(0.4, 0.7);
        let [xx, xy, yy] = tilt.matrix().unwrap();
        for i in 0..12 {
            let (s, c) = (0.5 * i as f32).sin_cos();
            // The point (c, q s) of the ellipse in its own axes has the normal (q c, s).
            let n = [0.4 * c, s];
            let length = n[0].hypot(n[1]);
            let (sin, cos) = 0.7f32.sin_cos();
            let turn = |v: [f32; 2]| [cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]];
            let n = turn([n[0] / length, n[1] / length]);
            let want = turn([c, 0.4 * s]);
            let m = [xx * n[0] + xy * n[1], xy * n[0] + yy * n[1]];
            let scale = (m[0] * n[0] + m[1] * n[1]).sqrt();
            assert!((m[0] / scale - want[0]).abs() < 1e-5);
            assert!((m[1] / scale - want[1]).abs() < 1e-5);
        }
        assert!(Tilt::NONE.matrix().is_none());
    }

    #[test]
    fn directions_are_distinct_half_turns() {
        let tilts = Tilt::all_directions(0.5, 4);
        assert_eq!(tilts.len(), 5);
        assert_eq!(tilts[0], Tilt::NONE);
        for (a, b) in tilts[1..].iter().zip(&tilts[2..]) {
            assert!((b.angle - a.angle - PI / 4.0).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_unusable_values() {
        for (ratio, angle) in [(0.0, 0.0), (1.1, 0.0), (f32::NAN, 0.0), (0.5, f32::NAN)] {
            assert!(Tilt::new(ratio, angle).validate().is_err());
        }
        Tilt::NONE.validate().unwrap();
    }
}
