//! Final subpixel fit of a parametric contour to the gradient field.
//!
//! The contour is moved to where the gradient across it, summed over the whole
//! contour, is largest. This uses every edge pixel at once and needs no
//! detection of individual edge points, so it stays accurate in noise. Each
//! step solves the normal equations of a Gauss-Newton update: a contour point
//! contributes the slope of its gradient profile, weighted by edge strength.
//!
//! Blur moves the steepest point of a curved edge towards the center of
//! curvature by `σ²κ/2`, with `σ` the width of the edge and `κ` its curvature.
//! The fit measures `σ` and undoes the shift. Reference: Bouma, H., Vilanova,
//! A., van Vliet, L.J., Gerritsen, F.A. "Correction for the dislocation of
//! curved surfaces caused by the PSF in 2D and 3D CT images." IEEE TPAMI 27(9),
//! 1501-1507 (2005).

use nalgebra::{SMatrix, SVector};

use crate::core::gradient::GradientField;
use crate::core::scalar::Scalar;

/// Newton steps; two or three suffice from a start within a pixel.
const MAX_STEPS: usize = 10;
/// Stop when no contour point moves farther than this (pixels).
const TOLERANCE: f64 = 1e-3;
/// A fit that moves a contour point farther than this has left its edge.
const MAX_DISPLACEMENT: f64 = 2.0;
/// Edge widths beyond this are not a blurred step edge (pixels squared).
const MAX_EDGE_VARIANCE: f64 = 16.0;

/// A fitted contour.
#[derive(Clone, Copy, Debug)]
pub(super) struct ContourFit<const N: usize> {
    pub params: SVector<f64, N>,
}

/// One contour point: gradient profile across the contour and geometry.
struct Sample<const N: usize> {
    /// Gradient along the normal at -1, 0 and 1 px. A wider profile averages more
    /// noise, but real edges are not symmetric and pull it off the steepest point.
    profile: [f64; 3],
    /// Displacement along the normal per unit of each parameter.
    jacobian: SVector<f64, N>,
    curvature: f64,
    /// Arc length this point stands for.
    length: f64,
}

/// Move the contour `point(params, t)`, `t` in `[0, 2π)`, onto the nearest edge.
///
/// `scale` is a typical step of each parameter that moves the contour by about a
/// pixel. Returns `None` if the contour does not follow one edge.
pub(super) fn fit_contour<const N: usize>(
    gradient: &GradientField,
    start: SVector<f64, N>,
    scale: SVector<f64, N>,
    point: impl Fn(&SVector<f64, N>, f64) -> Option<[f64; 2]>,
) -> Option<ContourFit<N>> {
    let mut params = start;
    let mut sign = 0.0;
    for _ in 0..MAX_STEPS {
        let samples = sample_contour(gradient, &params, &scale, &point)?;
        let mean = mean_profile(&samples);
        if sign == 0.0 {
            sign = mean[1].signum();
        }
        let (normal, slope) = normal_equations(&samples, &mean, sign)?;
        let mut step = normal.cholesky()?.solve(&slope);
        let moved = largest_displacement(&samples, &step);
        if !moved.is_finite() {
            return None;
        }
        // The profile is linear within about a pixel only.
        if moved > 1.0 {
            step /= moved;
        }
        params += step;
        if largest_displacement(&samples, &(params - start)) > MAX_DISPLACEMENT {
            return None;
        }
        if moved < TOLERANCE {
            break;
        }
    }

    let samples = sample_contour(gradient, &params, &scale, &point)?;
    let mean = mean_profile(&samples);
    let (normal, _) = normal_equations(&samples, &mean, sign)?;
    params += normal
        .cholesky()?
        .solve(&blur_shift(&samples, &mean, sign)?);
    Some(ContourFit { params })
}

fn sample_contour<const N: usize>(
    gradient: &GradientField,
    params: &SVector<f64, N>,
    scale: &SVector<f64, N>,
    point: &impl Fn(&SVector<f64, N>, f64) -> Option<[f64; 2]>,
) -> Option<Vec<Sample<N>>> {
    use std::f64::consts::TAU;
    const DT: f64 = 1e-3;
    const STEP: f64 = 1e-3;

    // About one point per pixel of circumference.
    let coarse: Vec<[f64; 2]> = (0..16)
        .map(|i| point(params, TAU * i as f64 / 16.0))
        .collect::<Option<_>>()?;
    let perimeter: f64 = (0..16)
        .map(|i| {
            let (p, q) = (coarse[i], coarse[(i + 1) % 16]);
            (p[0] - q[0]).hypot(p[1] - q[1])
        })
        .sum();
    let count = (perimeter.ceil() as usize).clamp(24, 4096);

    let (gx, gy) = (gradient.gx(), gradient.gy());
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let t = TAU * i as f64 / count as f64;
        let [x, y] = point(params, t)?;
        let [xa, ya] = point(params, t - DT)?;
        let [xb, yb] = point(params, t + DT)?;
        let (dx, dy) = ((xb - xa) / (2.0 * DT), (yb - ya) / (2.0 * DT));
        let (ddx, ddy) = (
            (xb - 2.0 * x + xa) / (DT * DT),
            (yb - 2.0 * y + ya) / (DT * DT),
        );
        let speed = dx.hypot(dy);
        if speed.is_nan() || speed < 1e-9 {
            return None;
        }
        let (nx, ny) = (dy / speed, -dx / speed);

        let mut profile = [0.0; 3];
        let mut inside = true;
        for (o, value) in profile.iter_mut().enumerate() {
            let offset = o as f64 - 1.0;
            let (px, py) = ((x + offset * nx) as Scalar, (y + offset * ny) as Scalar);
            match (gx.sample(px, py), gy.sample(px, py)) {
                (Some(sx), Some(sy)) => *value = sx as f64 * nx + sy as f64 * ny,
                _ => inside = false,
            }
        }
        // Points outside the image carry no evidence.
        if !inside {
            continue;
        }

        let mut jacobian = SVector::zeros();
        for k in 0..N {
            let mut shifted = *params;
            shifted[k] += STEP * scale[k];
            let [sx, sy] = point(&shifted, t)?;
            jacobian[k] = ((sx - x) * nx + (sy - y) * ny) / (STEP * scale[k]);
        }
        samples.push(Sample {
            profile,
            jacobian,
            curvature: (dx * ddy - dy * ddx) / speed.powi(3),
            length: speed * TAU / count as f64,
        });
    }
    Some(samples)
}

/// Gradient profile averaged over the contour.
fn mean_profile<const N: usize>(samples: &[Sample<N>]) -> [f64; 3] {
    let mut mean = [0.0; 3];
    for s in samples {
        for (m, v) in mean.iter_mut().zip(&s.profile) {
            *m += s.length * v;
        }
    }
    mean
}

/// Gradient, its slope and its curvature at the middle of a profile.
fn derivatives(p: &[f64; 3], sign: f64) -> (f64, f64, f64) {
    (
        sign * p[1],
        sign * (p[2] - p[0]) / 2.0,
        sign * (p[2] - 2.0 * p[1] + p[0]),
    )
}

/// Matrix and right-hand side of one step.
///
/// The curvature of a single profile is mostly noise. All points are taken to
/// have the shape of the mean profile, scaled by their own edge strength.
fn normal_equations<const N: usize>(
    samples: &[Sample<N>],
    mean: &[f64; 3],
    sign: f64,
) -> Option<(SMatrix<f64, N, N>, SVector<f64, N>)> {
    let (_, _, mean_curvature) = derivatives(mean, sign);
    let strength: f64 = samples
        .iter()
        .map(|s| s.length * derivatives(&s.profile, sign).0.max(0.0))
        .sum();
    // Written so that NaN fails too.
    let sharpness = -mean_curvature / strength;
    if !(sharpness > 0.0 && sharpness.is_finite()) {
        return None;
    }
    let (mut normal, mut slope) = (SMatrix::zeros(), SVector::zeros());
    for s in samples {
        let (value, first, _) = derivatives(&s.profile, sign);
        normal += s.jacobian * s.jacobian.transpose() * (s.length * value.max(0.0) * sharpness);
        slope += s.jacobian * (s.length * first);
    }
    Some((normal, slope))
}

/// Right-hand side that moves every point out by `σ²κ/2`.
fn blur_shift<const N: usize>(
    samples: &[Sample<N>],
    mean: &[f64; 3],
    sign: f64,
) -> Option<SVector<f64, N>> {
    let [before, middle, after] = mean.map(|v| (sign * v).max(0.0));
    // Exact for a Gaussian profile, whatever its height.
    let variance = 1.0 / (2.0 * middle.ln() - before.ln() - after.ln());
    if !(0.0..=MAX_EDGE_VARIANCE).contains(&variance) {
        return Some(SVector::zeros());
    }
    let (_, _, mean_curvature) = derivatives(mean, sign);
    let strength: f64 = samples
        .iter()
        .map(|s| s.length * derivatives(&s.profile, sign).0.max(0.0))
        .sum();
    let sharpness = -mean_curvature / strength;
    let mut shift = SVector::zeros();
    for s in samples {
        let weight = s.length * derivatives(&s.profile, sign).0.max(0.0) * sharpness;
        shift += s.jacobian * (weight * 0.5 * variance * s.curvature);
    }
    Some(shift)
}

fn largest_displacement<const N: usize>(samples: &[Sample<N>], step: &SVector<f64, N>) -> f64 {
    samples
        .iter()
        .map(|s| s.jacobian.dot(step).abs())
        .fold(0.0, f64::max)
}
