//! Radial center refinement (Parthasarathy, Nature Methods 2012).
//!
//! Computes the subpixel center of radial symmetry as the point closest, in
//! the weighted least-squares sense, to the lines that run through each pixel
//! along its image gradient. The algorithm is non-iterative and achieves
//! subpixel accuracy in a single pass.
//!
//! Lines are weighted by `|∇I|²`. The paper additionally divides each weight
//! by the distance to the gradient-magnitude centroid; that term is omitted.
//!
//! Two variants are provided:
//!
//! - **Reference**: Roberts-cross gradient on the half-pixel grid, as in the
//!   paper (which also smooths the gradient with a 3x3 box filter; this does
//!   not).
//! - **Production**: Uses the precomputed Sobel gradient field, which is
//!   faster when the gradient is already available.
//!
//! Literature: Parthasarathy, R. "Rapid, accurate particle tracking by
//! calculation of radial symmetry centers." Nature Methods 9, 724–726 (2012).

use crate::core::coords::PixelCoord;
use crate::core::error::Result;
use crate::core::gradient::GradientField;
use crate::core::image_view::ImageView;
use crate::core::scalar::Scalar;

use super::result::{RefinementResult, RefinementStatus};

/// Configuration for radial center refinement.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RadialCenterConfig {
    /// Half-width of the patch around the seed (in pixels); must be at least 1.
    /// The full patch is `(2*patch_radius+1)²`.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub patch_radius: usize,
    /// Minimum gradient magnitude to include a pixel in the fit; must be at
    /// least 0.
    ///
    /// Magnitudes scale with the input's value range, so the threshold is
    /// bit-depth dependent (see `gradient_threshold` of the FRST tuning).
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub gradient_threshold: Scalar,
}

impl RadialCenterConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> crate::core::error::Result<()> {
        use crate::core::validate::{count_in, non_negative};
        count_in(
            self.patch_radius,
            1..=4096,
            "patch_radius must be in 1..=4096",
        )?;
        non_negative(
            self.gradient_threshold,
            "gradient_threshold must be finite and >= 0",
        )
    }
}

impl Default for RadialCenterConfig {
    fn default() -> Self {
        Self {
            patch_radius: 12,
            gradient_threshold: 1e-4,
        }
    }
}

/// Smallest accepted `det / trace²` of the normal matrix, about the ratio of
/// its smallest to largest eigenvalue. Below it the gradient lines are close
/// to parallel (a straight edge) and do not fix a point.
///
/// The test is scale free. Clean 8-bit straight edges reach 0.014 through
/// pixel discretisation; closed contours sit near the maximum of 0.25.
const MIN_CONDITION: f64 = 0.03;

/// Normal equations of the weighted least-squares intersection of the lines
/// through each sample `p` along its gradient `g`.
///
/// Each line has unit normal `m = (-gy, gx) / |g|` and weight `|g|²`, so the
/// weighted products `w m mᵀ` need no square root or division.
///
/// `f64` accumulation: summing many squared gradient magnitudes in `f32` loses
/// enough precision to spoil the 2x2 solve.
#[derive(Default)]
struct LineFit {
    sxx: f64,
    sxy: f64,
    syy: f64,
    bx: f64,
    by: f64,
}

impl LineFit {
    /// Add the gradient `(gx, gy)` sampled at `(px, py)`, relative to the seed.
    #[inline]
    fn add(&mut self, gx: f64, gy: f64, px: f64, py: f64, threshold: f64) {
        let (xx, xy, yy) = (gy * gy, -gx * gy, gx * gx);
        if (xx + yy).sqrt() < threshold {
            return;
        }
        self.sxx += xx;
        self.sxy += xy;
        self.syy += yy;
        self.bx += xx * px + xy * py;
        self.by += xy * px + yy * py;
    }

    fn solve(&self, seed: PixelCoord, max_shift: Scalar) -> RefinementResult<PixelCoord> {
        let det = self.sxx * self.syy - self.sxy * self.sxy;
        let trace = self.sxx + self.syy;
        // `<=` so that an empty fit (trace = 0) is rejected.
        if det <= MIN_CONDITION * trace * trace {
            return RefinementResult {
                hypothesis: seed,
                status: RefinementStatus::Degenerate,
                residual: 0.0,
                iterations: 0,
                uncertainty: None,
            };
        }

        let dcx = (self.syy * self.bx - self.sxy * self.by) / det;
        let dcy = (self.sxx * self.by - self.sxy * self.bx) / det;

        // Flag centers that left the support region.
        let shift = ((dcx * dcx + dcy * dcy).sqrt()) as Scalar;
        let status = if shift > max_shift {
            RefinementStatus::OutOfBounds
        } else {
            RefinementStatus::Converged
        };

        RefinementResult {
            hypothesis: PixelCoord::new(seed.x + dcx as Scalar, seed.y + dcy as Scalar),
            status,
            residual: shift,
            iterations: 1,
            uncertainty: None,
        }
    }
}

/// Refine a seed center using the reference Parthasarathy algorithm.
///
/// Computes Roberts-cross gradients on the half-pixel grid from the raw
/// image patch, then solves the weighted least-squares intersection.
///
/// The returned center is in image coordinates (not patch-local). The status
/// is [`RefinementStatus::Degenerate`], with the seed returned unchanged, when
/// the patch has no gradient or its gradient lines are near parallel (e.g. a
/// straight edge).
pub fn radial_center_refine(
    image: &ImageView<'_, u8>,
    seed: PixelCoord,
    config: &RadialCenterConfig,
) -> Result<RefinementResult<PixelCoord>> {
    config.validate()?;
    let pr = config.patch_radius as i32;
    let cx = seed.x.round() as i32;
    let cy = seed.y.round() as i32;
    let w = image.width() as i32;
    let h = image.height() as i32;

    // Check bounds
    if cx - pr < 0 || cx + pr >= w || cy - pr < 0 || cy + pr >= h {
        return Ok(RefinementResult {
            hypothesis: seed,
            status: RefinementStatus::OutOfBounds,
            residual: 0.0,
            iterations: 0,
            uncertainty: None,
        });
    }

    // Roberts-cross gradient on half-pixel grid:
    //   dI/dx(i+0.5, j+0.5) = [I(i+1,j) - I(i,j) + I(i+1,j+1) - I(i,j+1)] / 2
    //   dI/dy(i+0.5, j+0.5) = [I(i,j+1) - I(i,j) + I(i+1,j+1) - I(i+1,j)] / 2
    let mut fit = LineFit::default();
    let threshold = config.gradient_threshold as f64;

    let x_min = cx - pr;
    let y_min = cy - pr;
    let x_max = cx + pr; // exclusive for Roberts cross: need (x+1, y+1)
    let y_max = cy + pr;

    for iy in y_min..y_max {
        for ix in x_min..x_max {
            let p00 = *image.get(ix as usize, iy as usize).unwrap_or(&0) as f64;
            let p10 = *image.get((ix + 1) as usize, iy as usize).unwrap_or(&0) as f64;
            let p01 = *image.get(ix as usize, (iy + 1) as usize).unwrap_or(&0) as f64;
            let p11 = *image
                .get((ix + 1) as usize, (iy + 1) as usize)
                .unwrap_or(&0) as f64;

            let gx = (p10 - p00 + p11 - p01) * 0.5;
            let gy = (p01 - p00 + p11 - p10) * 0.5;

            // Half-pixel position relative to seed
            let px = (ix as f64 + 0.5) - seed.x as f64;
            let py = (iy as f64 + 0.5) - seed.y as f64;

            fit.add(gx, gy, px, py, threshold);
        }
    }

    Ok(fit.solve(seed, config.patch_radius as Scalar))
}

/// Radial center fit over the pixels between `inner` and `outer` from `seed`.
///
/// Unlike a square patch the annulus holds the edge of a circle of known radius
/// whatever its size, and leaves out structure inside and around it. Parts
/// outside the image are skipped.
pub(super) fn radial_center_in_annulus(
    gradient: &GradientField,
    seed: PixelCoord,
    (inner, outer): (Scalar, Scalar),
    gradient_threshold: Scalar,
) -> RefinementResult<PixelCoord> {
    let mut fit = LineFit::default();
    // Saturating float-to-int casts: far-away or NaN seeds give an empty range.
    let range = |c: Scalar, n: usize| {
        let lo = (c - outer).ceil().max(0.0) as usize;
        let hi = ((c + outer).floor() + 1.0).max(0.0) as usize;
        lo..hi.min(n)
    };
    let (inner_sq, outer_sq) = (inner * inner, outer * outer);
    for y in range(seed.y, gradient.height()) {
        for x in range(seed.x, gradient.width()) {
            let (px, py) = (x as Scalar - seed.x, y as Scalar - seed.y);
            if !(inner_sq..=outer_sq).contains(&(px * px + py * py)) {
                continue;
            }
            if let Some((gx, gy)) = gradient.get(x, y) {
                fit.add(
                    gx as f64,
                    gy as f64,
                    px as f64,
                    py as f64,
                    gradient_threshold as f64,
                );
            }
        }
    }
    fit.solve(seed, outer)
}

/// Refine a seed center using a precomputed Sobel gradient field.
///
/// This is the production variant — faster when the gradient field is already
/// available (e.g., from proposal generation). Same fit and statuses as
/// [`radial_center_refine`].
pub fn radial_center_refine_from_gradient(
    gradient: &GradientField,
    seed: PixelCoord,
    config: &RadialCenterConfig,
) -> Result<RefinementResult<PixelCoord>> {
    config.validate()?;
    let pr = config.patch_radius as i32;
    let cx = seed.x.round() as i32;
    let cy = seed.y.round() as i32;
    let w = gradient.width() as i32;
    let h = gradient.height() as i32;

    if cx - pr < 0 || cx + pr >= w || cy - pr < 0 || cy + pr >= h {
        return Ok(RefinementResult {
            hypothesis: seed,
            status: RefinementStatus::OutOfBounds,
            residual: 0.0,
            iterations: 0,
            uncertainty: None,
        });
    }

    // Inclusive, so the patch is symmetric about the rounded seed; the bounds
    // check above keeps it inside the field.
    let mut fit = LineFit::default();
    let threshold = config.gradient_threshold as f64;

    for iy in (cy - pr) as usize..=(cy + pr) as usize {
        for ix in (cx - pr) as usize..=(cx + pr) as usize {
            if let Some((gx, gy)) = gradient.get(ix, iy) {
                // Pixel position relative to seed
                let px = ix as f64 - seed.x as f64;
                let py = iy as f64 - seed.y as f64;

                fit.add(gx as f64, gy as f64, px, py, threshold);
            }
        }
    }

    Ok(fit.solve(seed, config.patch_radius as Scalar))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradient::sobel_gradient;

    const SIZE: usize = 80;

    /// Area-sample `intensity(x, y)` (16x16 per pixel, pixel centres at
    /// integer coordinates) and quantise to 8 bits.
    fn render(intensity: impl Fn(f32, f32) -> f32) -> Vec<u8> {
        const N: usize = 16;
        let mut data = vec![0u8; SIZE * SIZE];
        for y in 0..SIZE {
            for x in 0..SIZE {
                let mut sum = 0.0;
                for j in 0..N {
                    for i in 0..N {
                        sum += intensity(
                            x as f32 - 0.5 + (i as f32 + 0.5) / N as f32,
                            y as f32 - 0.5 + (j as f32 + 0.5) / N as f32,
                        );
                    }
                }
                data[y * SIZE + x] = (255.0 * sum / (N * N) as f32).round() as u8;
            }
        }
        data
    }

    fn disc(cx: f32, cy: f32) -> Vec<u8> {
        render(|x, y| f32::from((x - cx).hypot(y - cy) <= 8.0))
    }

    fn ring(cx: f32, cy: f32) -> Vec<u8> {
        render(|x, y| f32::from((6.0..=10.0).contains(&(x - cx).hypot(y - cy))))
    }

    /// A disc larger than the patch: only parts of its edge are seen.
    fn large_disc(cx: f32, cy: f32) -> Vec<u8> {
        render(|x, y| f32::from((x - cx).hypot(y - cy) <= 16.0))
    }

    fn blob(cx: f32, cy: f32) -> Vec<u8> {
        render(|x, y| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * 4.0 * 4.0)).exp())
    }

    /// Worst centre error of (Roberts, Sobel) over subpixel centres and seeds
    /// 1 to 3 px off in eight directions.
    fn worst_errors(scene: fn(f32, f32) -> Vec<u8>, patch_radius: usize) -> (f32, f32) {
        let config = RadialCenterConfig {
            patch_radius,
            ..RadialCenterConfig::default()
        };
        let mut worst = (0.0f32, 0.0f32);
        for (fx, fy) in [
            (0.0, 0.0),
            (0.3, -0.3),
            (0.5, 0.25),
            (-0.2, 0.45),
            (0.13, 0.71),
        ] {
            let (cx, cy) = (40.0 + fx, 40.0 + fy);
            let data = scene(cx, cy);
            let image = ImageView::from_slice(&data, SIZE, SIZE).unwrap();
            let grad = sobel_gradient(&image).unwrap();
            for k in 0..8 {
                let angle = k as f32 * std::f32::consts::FRAC_PI_4 + 0.2;
                for off in [1.0, 2.0, 3.0] {
                    let seed = PixelCoord::new(cx + off * angle.cos(), cy + off * angle.sin());
                    let a = radial_center_refine(&image, seed, &config).unwrap();
                    let b = radial_center_refine_from_gradient(&grad, seed, &config).unwrap();
                    assert!(
                        a.converged() && b.converged(),
                        "{:?} {:?}",
                        a.status,
                        b.status
                    );
                    worst.0 = worst
                        .0
                        .max((a.hypothesis.x - cx).hypot(a.hypothesis.y - cy));
                    worst.1 = worst
                        .1
                        .max((b.hypothesis.x - cx).hypot(b.hypothesis.y - cy));
                }
            }
        }
        worst
    }

    fn check(name: &str, scene: fn(f32, f32) -> Vec<u8>, patch_radius: usize, bound: (f32, f32)) {
        let (roberts, sobel) = worst_errors(scene, patch_radius);
        eprintln!("{name}: worst error roberts {roberts:.4} px, sobel {sobel:.4} px");
        assert!(
            roberts < bound.0,
            "{name}: roberts {roberts} >= {}",
            bound.0
        );
        assert!(sobel < bound.1, "{name}: sobel {sobel} >= {}", bound.1);
    }

    #[test]
    fn subpixel_accuracy_on_disc() {
        check("disc", disc, 14, (0.1, 0.1));
    }

    #[test]
    fn subpixel_accuracy_on_ring() {
        check("ring", ring, 15, (0.1, 0.1));
    }

    #[test]
    fn subpixel_accuracy_on_truncated_disc() {
        // Roberts: 2x2 gradient directions are biased, and a truncated contour
        // does not cancel the bias (0.177 px; the float image gives the same).
        check("truncated disc", large_disc, 14, (0.18, 0.1));
    }

    #[test]
    fn subpixel_accuracy_on_gaussian_blob() {
        check("blob", blob, 12, (0.1, 0.1));
    }

    /// A straight edge constrains the centre in one direction only.
    #[test]
    fn straight_edges_are_degenerate() {
        let config = RadialCenterConfig::default();
        for deg in 0..36 {
            let a = (deg as f32 * 5.0).to_radians();
            for shift in [0.0, 0.3, 2.7] {
                let data =
                    render(|x, y| f32::from((x - 40.0) * a.cos() + (y - 40.0) * a.sin() > shift));
                let image = ImageView::from_slice(&data, SIZE, SIZE).unwrap();
                let grad = sobel_gradient(&image).unwrap();
                let seed = PixelCoord::new(40.0, 40.0);
                for r in [
                    radial_center_refine(&image, seed, &config).unwrap(),
                    radial_center_refine_from_gradient(&grad, seed, &config).unwrap(),
                ] {
                    assert_eq!(
                        r.status,
                        RefinementStatus::Degenerate,
                        "angle {} shift {shift}: {:?}",
                        deg * 5,
                        r.hypothesis
                    );
                    assert_eq!(r.hypothesis, seed);
                }
            }
        }
    }

    #[test]
    fn degenerate_on_uniform() {
        let data = vec![128u8; 64 * 64];
        let image = ImageView::from_slice(&data, 64, 64).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let seed = PixelCoord::new(32.0, 32.0);
        let config = RadialCenterConfig::default();

        let a = radial_center_refine(&image, seed, &config).unwrap();
        let b = radial_center_refine_from_gradient(&grad, seed, &config).unwrap();
        assert_eq!(a.status, RefinementStatus::Degenerate);
        assert_eq!(b.status, RefinementStatus::Degenerate);
    }

    #[test]
    fn out_of_bounds_near_edge() {
        let data = blob(5.0, 5.0);
        let image = ImageView::from_slice(&data, SIZE, SIZE).unwrap();

        let result = radial_center_refine(
            &image,
            PixelCoord::new(5.0, 5.0),
            &RadialCenterConfig::default(),
        )
        .unwrap();
        assert_eq!(result.status, RefinementStatus::OutOfBounds);
    }

    #[test]
    fn default_config_passes_validation() {
        RadialCenterConfig::default().validate().unwrap();
    }

    #[test]
    fn zero_patch_radius_fails_validation() {
        let config = RadialCenterConfig {
            patch_radius: 0,
            ..RadialCenterConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(crate::core::error::RadSymError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn reference_vs_production_consistency() {
        let data = blob(40.0, 40.0);
        let image = ImageView::from_slice(&data, SIZE, SIZE).unwrap();
        let grad = sobel_gradient(&image).unwrap();

        let seed = PixelCoord::new(42.0, 38.0);
        let config = RadialCenterConfig::default();
        let a = radial_center_refine(&image, seed, &config).unwrap();
        let b = radial_center_refine_from_gradient(&grad, seed, &config).unwrap();

        assert!(a.converged() && b.converged());
        let diff = (a.hypothesis.x - b.hypothesis.x).hypot(a.hypothesis.y - b.hypothesis.y);
        assert!(
            diff < 0.01,
            "reference and production differ by {diff} pixels"
        );
    }
}
