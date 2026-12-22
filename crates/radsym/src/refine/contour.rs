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

use std::f64::consts::TAU;

use nalgebra::{SMatrix, SVector};

use crate::core::gradient::GradientField;
use crate::core::scalar::Scalar;

/// `[cos t, sin t]` of a contour parameter `t`.
type Direction = [f64; 2];

/// Step of `t` for derivatives along the contour.
const DT: f64 = 1e-3;
/// Newton steps. Sharp edges take three or four, very blurred ones more.
const MAX_STEPS: usize = 30;
/// Stop when no contour point moves farther than this (pixels).
const TOLERANCE: f64 = 3e-3;
/// A fit whose last step was larger than this has not settled (pixels).
const MAX_LAST_STEP: f64 = 0.05;
/// A fit that moves a contour point farther than this many edge widths (sigmas,
/// at least a pixel each) has left its edge.
const MAX_DISPLACEMENT: f64 = 3.0;
/// Edge widths beyond this are not a blurred step edge (pixels squared).
const MAX_EDGE_VARIANCE: f64 = 16.0;

/// Contributions of points up to this many pixels apart along the contour are
/// correlated: the gradient operator and the interpolation share their pixels.
const CORRELATION_LENGTH: usize = 3;
/// White pixel noise has this much more variance than the weighted window below
/// sees after the Sobel operator and bilinear sampling (measured).
const WINDOW_LOSS: f64 = 1.3;

/// A fitted contour.
#[derive(Clone, Copy, Debug)]
pub(super) struct ContourFit<const N: usize> {
    pub params: SVector<f64, N>,
    pub covariance: SMatrix<f64, N, N>,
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

/// Move the contour `point(params, [cos t, sin t])`, `t` in `[0, 2π)`, onto the
/// nearest edge.
///
/// `scale` is a typical step of each parameter that moves the contour by about a
/// pixel. Returns `None` if the contour does not follow one edge.
pub(super) fn fit_contour<const N: usize>(
    gradient: &GradientField,
    start: SVector<f64, N>,
    scale: SVector<f64, N>,
    point: impl Fn(&SVector<f64, N>, Direction) -> Option<[f64; 2]>,
) -> Option<ContourFit<N>> {
    let directions = contour_directions(&start, &point)?;
    let mut params = start;
    let mut sign = 0.0;
    let mut moved = f64::INFINITY;
    let mut previous = SVector::zeros();
    let mut gain = 1.0;
    for _ in 0..MAX_STEPS {
        let samples = sample_contour(gradient, &directions, &params, &scale, &point)?;
        let mean = mean_profile(&samples);
        if sign == 0.0 {
            sign = mean[1].signum();
        }
        let (normal, slope) = normal_equations(&samples, &mean, sign)?;
        let mut step = normal.cholesky()?.solve(&slope);
        // Edges off the contour are flatter than assumed, which makes steps too
        // short. Consecutive steps in one direction reveal that.
        let along: f64 = step.dot(&previous);
        gain = if along > 0.5 * step.norm() * previous.norm() {
            f64::min(1.5 * gain, 4.0)
        } else {
            1.0
        };
        previous = step;
        step *= gain;
        moved = largest_displacement(&samples, &step);
        if !moved.is_finite() {
            return None;
        }
        // The profile is linear within about a pixel only.
        if moved > 1.0 {
            step /= moved;
        }
        params += step;
        let width = edge_variance(&mean, sign)?.sqrt().max(1.0);
        if largest_displacement(&samples, &(params - start)) > MAX_DISPLACEMENT * width {
            return None;
        }
        if moved < TOLERANCE {
            break;
        }
    }
    if moved > MAX_LAST_STEP {
        return None;
    }

    let samples = sample_contour(gradient, &directions, &params, &scale, &point)?;
    let mean = mean_profile(&samples);
    let (normal, _) = normal_equations(&samples, &mean, sign)?;
    let inverse = normal.cholesky()?.inverse();
    params += inverse * blur_shift(&samples, &mean, sign)?;
    Some(ContourFit {
        params,
        covariance: inverse * slope_covariance(&samples, sign) * inverse,
    })
}

/// Directions of about one contour point per pixel of circumference, each with
/// its neighbors `DT` before and after.
fn contour_directions<const N: usize>(
    params: &SVector<f64, N>,
    point: &impl Fn(&SVector<f64, N>, Direction) -> Option<[f64; 2]>,
) -> Option<Vec<[Direction; 3]>> {
    let direction = |t: f64| [t.cos(), t.sin()];
    let coarse: Vec<[f64; 2]> = (0..16)
        .map(|i| point(params, direction(TAU * i as f64 / 16.0)))
        .collect::<Option<_>>()?;
    let perimeter: f64 = (0..16)
        .map(|i| {
            let (p, q) = (coarse[i], coarse[(i + 1) % 16]);
            (p[0] - q[0]).hypot(p[1] - q[1])
        })
        .sum();
    let count = (perimeter.ceil() as usize).clamp(24, 4096);
    Some(
        (0..count)
            .map(|i| {
                let t = TAU * i as f64 / count as f64;
                [t - DT, t, t + DT].map(direction)
            })
            .collect(),
    )
}

fn sample_contour<const N: usize>(
    gradient: &GradientField,
    directions: &[[Direction; 3]],
    params: &SVector<f64, N>,
    scale: &SVector<f64, N>,
    point: &impl Fn(&SVector<f64, N>, Direction) -> Option<[f64; 2]>,
) -> Option<Vec<Sample<N>>> {
    const STEP: f64 = 1e-3;

    let count = directions.len();
    let (gx, gy) = (gradient.gx(), gradient.gy());
    let mut samples = Vec::with_capacity(count);
    for &[before, here, after] in directions {
        let [x, y] = point(params, here)?;
        let [xa, ya] = point(params, before)?;
        let [xb, yb] = point(params, after)?;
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
            let [sx, sy] = point(&shifted, here)?;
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

/// Edge strength at the middle of a profile, and the slope there.
fn strength_and_slope(p: &[f64; 3], sign: f64) -> (f64, f64) {
    ((sign * p[1]).max(0.0), sign * (p[2] - p[0]) / 2.0)
}

/// Width of the edge as a variance, from the mean profile; exact for a Gaussian.
/// `None` if the profile does not peak in the middle.
fn edge_variance(mean: &[f64; 3], sign: f64) -> Option<f64> {
    let [before, middle, after] = mean.map(|v| (sign * v).max(0.0));
    let variance = 1.0 / (2.0 * middle.ln() - before.ln() - after.ln());
    (variance > 0.0 && variance.is_finite()).then_some(variance)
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
    // Change of the measured slope per pixel of displacement, relative to the
    // strength: that of a Gaussian of this width.
    let variance = edge_variance(mean, sign)?;
    let sharpness = (-0.5 / variance).exp() / variance;
    let (mut normal, mut slope) = (SMatrix::zeros(), SVector::zeros());
    for s in samples {
        let (strength, first) = strength_and_slope(&s.profile, sign);
        normal += s.jacobian * s.jacobian.transpose() * (s.length * strength * sharpness);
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
    let variance = edge_variance(mean, sign)?;
    if variance > MAX_EDGE_VARIANCE {
        return Some(SVector::zeros());
    }
    let sharpness = (-0.5 / variance).exp() / variance;
    let mut shift = SVector::zeros();
    for s in samples {
        let weight = s.length * strength_and_slope(&s.profile, sign).0 * sharpness;
        shift += s.jacobian * (weight * 0.5 * variance * s.curvature);
    }
    Some(shift)
}

/// Covariance of the right-hand side, from its scatter along the contour.
///
/// At the optimum the slopes average to zero, so what is left of them is noise
/// and model error. This is the sandwich estimator with Bartlett weights for the
/// correlation of neighbors: Newey, W.K., West, K.D., Econometrica 55(3),
/// 703-708 (1987).
fn slope_covariance<const N: usize>(samples: &[Sample<N>], sign: f64) -> SMatrix<f64, N, N> {
    let terms: Vec<SVector<f64, N>> = samples
        .iter()
        .map(|s| s.jacobian * (s.length * strength_and_slope(&s.profile, sign).1))
        .collect();
    let mut sum = SMatrix::zeros();
    for (i, a) in terms.iter().enumerate() {
        sum += a * a.transpose();
        for lag in 1..=CORRELATION_LENGTH {
            let weight = 1.0 - lag as f64 / (CORRELATION_LENGTH + 1) as f64;
            let product = a * terms[(i + lag) % terms.len()].transpose() * weight;
            sum += product + product.transpose();
        }
    }
    // The fit has absorbed part of the noise: `N` of the independent stretches of
    // the contour, each as long as the window.
    let absorbed = (N * (CORRELATION_LENGTH + 1)) as f64 / terms.len() as f64;
    sum * (WINDOW_LOSS / (1.0 - absorbed).max(0.25))
}

fn largest_displacement<const N: usize>(samples: &[Sample<N>], step: &SVector<f64, N>) -> f64 {
    samples
        .iter()
        .map(|s| s.jacobian.dot(step).abs())
        .fold(0.0, f64::max)
}
