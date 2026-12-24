//! Gaussian blur for response maps.
//!
//! For small sigma (≤ 2.0) uses direct separable convolution.
//! For larger sigma uses a 3-pass stacked box blur approximation,
//! which is O(1) per pixel regardless of sigma.
//!
//! Reference for stacked box blur:
//! - Wells, W.M. (1986). *Efficient Synthesis of Gaussian Filters by
//!   Cascaded Uniform Filters.* IEEE TPAMI 8(2).
//! - W3C Filter Effects Module Level 1, §12.2.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::image_view::OwnedImage;
use super::scalar::Scalar;

/// Gaussian blur on an `OwnedImage<f32>`, in-place.
///
/// Uses a 1D Gaussian kernel with `radius = ceil(3 * sigma)` for small sigma.
/// Samples outside the image repeat the edge pixel. For sigma > 2.0, switches to a
/// 3-pass stacked box blur approximation (O(1) per pixel).
///
/// No-op if `sigma <= 0.5` (kernel radius would be zero).
///
/// Allocates a `w * h` scratch buffer per call. Hot paths that blur repeatedly
/// (e.g. per-radius FRST) should call [`gaussian_blur_inplace_buf`] with a
/// reused buffer instead.
pub(crate) fn gaussian_blur_inplace(image: &mut OwnedImage<Scalar>, sigma: Scalar) {
    let mut scratch = Vec::new();
    gaussian_blur_inplace_buf(image, sigma, &mut scratch);
}

/// Gaussian blur, in-place, reusing a caller-owned scratch buffer.
///
/// Identical result to [`gaussian_blur_inplace`]; the only difference is that
/// the `w * h` temporary is taken from `scratch` (resized as needed) instead of
/// freshly allocated, so repeated calls at the same resolution allocate and
/// fault those pages once rather than every call. `scratch` contents are fully
/// overwritten before being read, so its incoming value is irrelevant.
pub(crate) fn gaussian_blur_inplace_buf(
    image: &mut OwnedImage<Scalar>,
    sigma: Scalar,
    scratch: &mut Vec<Scalar>,
) {
    if sigma <= 0.5 {
        return;
    }
    if sigma <= 2.0 {
        direct_gaussian_blur_inplace(image, sigma, scratch);
    } else {
        stacked_box_blur_inplace(image, sigma, scratch);
    }
}

/// Resize `buf` to exactly `len` elements (the fill value is irrelevant because
/// every blur pass overwrites the buffer before reading it).
#[inline]
fn ensure_buf(buf: &mut Vec<Scalar>, len: usize) {
    if buf.len() != len {
        buf.clear();
        buf.resize(len, 0.0);
    }
}

/// Direct separable Gaussian convolution (original implementation).
///
/// Cost: O(w * h * ceil(3*sigma)) per pass.
fn direct_gaussian_blur_inplace(
    image: &mut OwnedImage<Scalar>,
    sigma: Scalar,
    buf: &mut Vec<Scalar>,
) {
    let w = image.width();
    let h = image.height();

    let krad = (3.0 * sigma).ceil() as usize;
    if krad == 0 {
        return;
    }
    let ksize = 2 * krad + 1;

    // Build 1D Gaussian kernel
    let mut kernel = vec![0.0f32; ksize];
    let s2 = 2.0 * sigma * sigma;
    let mut sum = 0.0f32;
    for (i, k) in kernel.iter_mut().enumerate() {
        let d = i as Scalar - krad as Scalar;
        *k = (-d * d / s2).exp();
        sum += *k;
    }
    for k in &mut kernel {
        *k /= sum;
    }

    // Both passes add the kernel terms of a pixel in the same order, one term for
    // many pixels at a time, which vectorizes.
    ensure_buf(buf, w * h);
    let mut padded = vec![0.0f32; w + 2 * krad];
    for (src, dst) in image.data().chunks(w).zip(buf.chunks_mut(w)) {
        padded[..krad].fill(src[0]);
        padded[krad..krad + w].copy_from_slice(src);
        padded[krad + w..].fill(src[w - 1]);
        dst.fill(0.0);
        for (ki, &kv) in kernel.iter().enumerate() {
            add_scaled(dst, &padded[ki..ki + w], kv);
        }
    }
    for (y, dst) in image.data_mut().chunks_mut(w).enumerate() {
        dst.fill(0.0);
        for (ki, &kv) in kernel.iter().enumerate() {
            let sy = (y + ki).saturating_sub(krad).min(h - 1);
            add_scaled(dst, &buf[sy * w..(sy + 1) * w], kv);
        }
    }
}

/// `dst += factor * src`, element by element.
#[inline]
fn add_scaled(dst: &mut [Scalar], src: &[Scalar], factor: Scalar) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s * factor;
    }
}

// ---------------------------------------------------------------------------
// Stacked box blur: 3-pass O(1)-per-pixel Gaussian approximation
// ---------------------------------------------------------------------------

/// Compute box radii for a 3-pass stacked box blur approximating a Gaussian
/// with standard deviation `sigma`.
///
/// Returns three box half-widths (radii). A box of radius `r` has width `2r+1`.
fn box_radii_for_sigma(sigma: Scalar) -> [usize; 3] {
    // Ideal box width: w_ideal = sqrt(12 * sigma^2 / N + 1), N = 3 passes
    let w_ideal = (12.0 * sigma * sigma / 3.0 + 1.0).sqrt();
    let wl_raw = w_ideal.floor() as usize;
    let wl = if wl_raw.is_multiple_of(2) {
        wl_raw - 1
    } else {
        wl_raw
    }; // largest odd <= w_ideal
    let wu = wl + 2;

    // How many passes use wl vs wu:
    // variance of N box blurs = N * (w^2 - 1) / 12
    // We need: m * (wl^2-1)/12 + (3-m) * (wu^2-1)/12 = sigma^2
    // Solving for m:
    let target_var = 12.0 * sigma * sigma;
    let wl2 = (wl * wl) as Scalar;
    let wu2 = (wu * wu) as Scalar;
    let m_ideal = (3.0 * wu2 - 3.0 - target_var) / (wu2 - wl2);
    let m = m_ideal.round().clamp(0.0, 3.0) as usize;

    let rl = wl / 2;
    let ru = wu / 2;
    match m {
        0 => [ru, ru, ru],
        1 => [rl, ru, ru],
        2 => [rl, rl, ru],
        _ => [rl, rl, rl],
    }
}

/// 3-pass stacked box blur approximating Gaussian with standard deviation `sigma`.
///
/// Each box blur pass is O(1) per pixel using running sums, making the total
/// cost independent of sigma. Repeats the edge pixel outside the image.
fn stacked_box_blur_inplace(image: &mut OwnedImage<Scalar>, sigma: Scalar, buf: &mut Vec<Scalar>) {
    let w = image.width();
    let h = image.height();
    ensure_buf(buf, w * h);

    let radii = box_radii_for_sigma(sigma);
    for &r in &radii {
        if r == 0 {
            continue;
        }
        box_blur_horizontal(image.data(), buf, w, r);
        box_blur_vertical(buf, image.data_mut(), w, h, r);
    }
}

/// Images with fewer pixels are blurred on one thread, because starting the others
/// takes longer than it saves (break-even near 384x288 on an Apple M4 Pro).
#[cfg(feature = "rayon")]
const PARALLEL_PIXELS: usize = 512 * 384;

/// Number of adjacent rows processed together in the horizontal pass.
///
/// Each step of a running sum waits for the one before. Rows are independent, so
/// the processor can work on several sums during that wait.
const HROWS: usize = 8;

/// Horizontal box blur pass using running sums. O(1) per pixel.
///
/// Reads from `src`, writes to `dst`. Box radius `r` gives window width `2r+1`.
/// Repeats the edge pixel outside the image. Bit-identical to blurring one row
/// after the other (see `passes_match_naive`).
fn box_blur_horizontal(src: &[Scalar], dst: &mut [Scalar], w: usize, r: usize) {
    let blur_block = |(src, dst): (&[Scalar], &mut [Scalar])| {
        if src.len() == HROWS * w {
            box_blur_rows::<HROWS>(src, dst, w, r);
        } else {
            for (src, dst) in src.chunks(w).zip(dst.chunks_mut(w)) {
                box_blur_rows::<1>(src, dst, w, r);
            }
        }
    };
    #[cfg(feature = "rayon")]
    if src.len() >= PARALLEL_PIXELS {
        let blocks = src.par_chunks(HROWS * w);
        blocks
            .zip(dst.par_chunks_mut(HROWS * w))
            .with_min_len(4)
            .for_each(blur_block);
        return;
    }
    src.chunks(HROWS * w)
        .zip(dst.chunks_mut(HROWS * w))
        .for_each(blur_block);
}

/// [`box_blur_horizontal`] for exactly `N` rows.
#[allow(clippy::needless_range_loop)] // `x` runs along all rows at once
fn box_blur_rows<const N: usize>(src: &[Scalar], dst: &mut [Scalar], w: usize, r: usize) {
    let inv = 1.0 / (2 * r + 1) as Scalar;
    let src: [&[Scalar]; N] = std::array::from_fn(|c| &src[c * w..][..w]);
    let mut rows = dst.chunks_exact_mut(w);
    let dst: [&mut [Scalar]; N] = std::array::from_fn(|_| rows.next().unwrap());

    // First window, centered at x = 0.
    let mut sums = [0.0f32; N];
    for i in 0..2 * r + 1 {
        let x = i.saturating_sub(r).min(w - 1);
        for c in 0..N {
            sums[c] += src[c][x];
        }
    }
    for c in 0..N {
        dst[c][0] = sums[c] * inv;
    }

    for x in 1..w {
        let enter = (x + r).min(w - 1);
        let leave = x.saturating_sub(r + 1);
        for c in 0..N {
            sums[c] += src[c][enter] - src[c][leave];
            dst[c][x] = sums[c] * inv;
        }
    }
}

/// Number of adjacent columns processed together in the vertical pass.
///
/// A vertical box blur walks *down* columns; on a row-major buffer that is a
/// stride-`w` access that touches a fresh cache line almost every step. Handling
/// a strip of `VSTRIP` contiguous columns at once turns each row access into one
/// fully-used 64-byte cache line and exposes `VSTRIP` independent running sums
/// that the autovectorizer maps onto SIMD lanes. `16` = one cache line of `f32`
/// and a clean multiple of both NEON (4) and AVX (8) widths.
const VSTRIP: usize = 16;

/// Vertical box blur pass using running sums. O(1) per pixel.
///
/// Reads from `src`, writes to `dst`. Box radius `r` gives window width `2r+1`.
/// Repeats the edge pixel outside the image.
///
/// Columns are processed in [`VSTRIP`]-wide strips so the memory access is
/// cache-line-contiguous and vectorizable. Each column's running sum is updated
/// in exactly the same order as a naive per-column sweep, so the output is
/// bit-identical to the scalar reference (see `passes_match_naive`).
fn box_blur_vertical(src: &[Scalar], dst: &mut [Scalar], w: usize, h: usize, r: usize) {
    #[cfg(feature = "rayon")]
    if src.len() >= PARALLEL_PIXELS {
        // One group of whole strips per thread, as a list of row pieces.
        let strips = w.div_ceil(VSTRIP);
        let group = strips.div_ceil(rayon::current_num_threads()) * VSTRIP;
        let mut groups: Vec<Vec<&mut [Scalar]>> = (0..w.div_ceil(group))
            .map(|_| Vec::with_capacity(h))
            .collect();
        for row in dst.chunks_mut(w) {
            for (rows, piece) in groups.iter_mut().zip(row.chunks_mut(group)) {
                rows.push(piece);
            }
        }
        groups
            .par_iter_mut()
            .enumerate()
            .for_each(|(g, rows)| box_blur_columns(src, rows, g * group, w, r));
        return;
    }
    let mut rows: Vec<&mut [Scalar]> = dst.chunks_mut(w).take(h).collect();
    box_blur_columns(src, &mut rows, 0, w, r);
}

/// [`box_blur_vertical`] for the columns from `x_start`; `dst` holds the piece of
/// each row that covers them.
fn box_blur_columns(src: &[Scalar], dst: &mut [&mut [Scalar]], x_start: usize, w: usize, r: usize) {
    let (h, columns) = (dst.len(), dst[0].len());
    let inv = 1.0 / (2 * r + 1) as Scalar;

    for x0 in (0..columns).step_by(VSTRIP) {
        let cw = VSTRIP.min(columns - x0);
        let row = |y: usize| &src[y * w + x_start + x0..][..cw];

        // One running sum per column in the strip.
        let mut sums = [0.0f32; VSTRIP];
        for i in 0..2 * r + 1 {
            for (sum, &v) in sums.iter_mut().zip(row(i.saturating_sub(r).min(h - 1))) {
                *sum += v;
            }
        }

        // Slide all columns of the strip down together.
        for (y, out) in dst.iter_mut().enumerate() {
            if y > 0 {
                let enter = row((y + r).min(h - 1));
                let leave = row(y.saturating_sub(r + 1));
                for ((sum, &e), &l) in sums.iter_mut().zip(enter).zip(leave) {
                    *sum += e - l;
                }
            }
            for (o, &sum) in out[x0..][..cw].iter_mut().zip(&sums) {
                *o = sum * inv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image_view::OwnedImage;

    /// Stacked box blur should approximate a Gaussian within tolerance.
    ///
    /// Applies both methods to a centered impulse and checks that the
    /// peak-normalized maximum absolute difference is small.
    #[test]
    fn box_blur_approximates_gaussian() {
        let size = 64;
        let sigma = 10.0;

        // Create impulse image
        let mut data = vec![0.0f32; size * size];
        data[size / 2 * size + size / 2] = 1.0;

        let mut img_direct = OwnedImage::from_vec(data.clone(), size, size).unwrap();
        let mut img_box = OwnedImage::from_vec(data, size, size).unwrap();

        direct_gaussian_blur_inplace(&mut img_direct, sigma, &mut Vec::new());
        stacked_box_blur_inplace(&mut img_box, sigma, &mut Vec::new());

        let d = img_direct.data();
        let b = img_box.data();

        let peak = d.iter().copied().fold(0.0f32, Scalar::max);
        assert!(peak > 0.0, "direct Gaussian peak should be positive");

        let max_err = d
            .iter()
            .zip(b.iter())
            .map(|(&dv, &bv)| (dv - bv).abs())
            .fold(0.0f32, Scalar::max);

        let relative_err = max_err / peak;
        assert!(
            relative_err < 0.10,
            "box blur should approximate Gaussian within 10%, got {:.1}%",
            relative_err * 100.0
        );
    }

    /// Both box passes must be bit-identical to a naive sweep over one column or row
    /// at a time, including the incomplete strip or block at the end.
    #[test]
    fn passes_match_naive() {
        fn transposed(data: &[Scalar], w: usize) -> Vec<Scalar> {
            let columns = (0..w).flat_map(|x| data[x..].iter().step_by(w));
            columns.copied().collect()
        }

        fn naive_vertical(src: &[Scalar], dst: &mut [Scalar], w: usize, h: usize, r: usize) {
            let diameter = 2 * r + 1;
            let inv = 1.0 / diameter as Scalar;
            let h_i32 = h as i32;
            for x in 0..w {
                let mut sum = 0.0f32;
                for i in 0..diameter {
                    let sy = (i as i32 - r as i32).clamp(0, h_i32 - 1) as usize;
                    sum += src[sy * w + x];
                }
                dst[x] = sum * inv;
                for y in 1..h {
                    let enter = (y as i32 + r as i32).clamp(0, h_i32 - 1) as usize;
                    let leave = (y as i32 - r as i32 - 1).clamp(0, h_i32 - 1) as usize;
                    sum += src[enter * w + x] - src[leave * w + x];
                    dst[y * w + x] = sum * inv;
                }
            }
        }

        // Widths chosen to exercise full strips, a single strip, and tails of
        // various widths (17 = 16 + 1, 30 = 16 + 14, 7 < 16). The last two are large
        // enough for several threads.
        let sizes = [
            (7usize, 9usize),
            (16, 16),
            (17, 5),
            (30, 13),
            (64, 40),
            (611, 397),
            (21, 9999),
        ];
        for &(w, h) in &sizes {
            let mut src = vec![0.0f32; w * h];
            for (i, v) in src.iter_mut().enumerate() {
                // Deterministic non-trivial pattern.
                *v = ((i * 37 % 251) as f32) - 125.0;
            }
            for &r in &[1usize, 3, 6] {
                let mut a = vec![0.0f32; w * h];
                let mut b = vec![0.0f32; w * h];
                box_blur_vertical(&src, &mut a, w, h, r);
                naive_vertical(&src, &mut b, w, h, r);
                assert_eq!(a, b, "strip != naive for w={w} h={h} r={r}");

                box_blur_horizontal(&src, &mut a, w, r);
                naive_vertical(&transposed(&src, w), &mut b, h, w, r);
                assert_eq!(a, transposed(&b, h), "block != naive for w={w} h={h} r={r}");
            }
        }
    }

    /// The direct blur is bit-identical to the convolution of one pixel at a time.
    #[test]
    fn direct_blur_matches_naive() {
        for (w, h) in [(1usize, 1usize), (3, 9), (17, 4), (40, 31)] {
            for sigma in [0.6, 1.3, 2.0] {
                let src: Vec<Scalar> = (0..w * h).map(|i| (i * 37 % 251) as f32 - 9.7).collect();
                let krad = (3.0 * sigma as Scalar).ceil() as usize;
                let weight = |i: usize| {
                    let d = i as Scalar - krad as Scalar;
                    (-d * d / (2.0 * sigma * sigma)).exp()
                };
                let total: Scalar = (0..=2 * krad).fold(0.0, |sum, i| sum + weight(i));
                let convolve = |at: &dyn Fn(usize) -> Scalar| {
                    (0..=2 * krad).fold(0.0, |sum, i| sum + at(i) * (weight(i) / total))
                };
                let near = |v: usize, i: usize, n: usize| (v + i).saturating_sub(krad).min(n - 1);
                let row = |i: usize| convolve(&|k| src[i / w * w + near(i % w, k, w)]);
                let rows: Vec<Scalar> = (0..w * h).map(row).collect();
                let column = |i: usize| convolve(&|k| rows[near(i / w, k, h) * w + i % w]);
                let expected: Vec<Scalar> = (0..w * h).map(column).collect();

                let mut image = OwnedImage::from_vec(src, w, h).unwrap();
                direct_gaussian_blur_inplace(&mut image, sigma, &mut Vec::new());
                assert_eq!(image.data(), expected, "w={w} h={h} sigma={sigma}");
            }
        }
    }

    /// Box radii computation produces reasonable values.
    #[test]
    fn box_radii_sanity() {
        // For large sigma, all radii should be > 0
        let radii = box_radii_for_sigma(10.0);
        for &r in &radii {
            assert!(r > 0, "radius should be positive for sigma=10");
        }

        // Variance of 3 box blurs should approximate sigma^2
        let sigma = 10.0;
        let radii = box_radii_for_sigma(sigma);
        let total_var: f32 = radii
            .iter()
            .map(|&r| {
                let w = (2 * r + 1) as f32;
                (w * w - 1.0) / 12.0
            })
            .sum();
        let target_var = sigma * sigma;
        let var_err = (total_var - target_var).abs() / target_var;
        assert!(
            var_err < 0.1,
            "variance should approximate sigma^2 within 10%, got err={:.1}%",
            var_err * 100.0
        );
    }

    /// Blur preserves total energy (sum of pixels).
    #[test]
    fn blur_preserves_energy() {
        let size = 32;
        let mut data = vec![0.0f32; size * size];
        // Place some energy away from boundaries
        data[size / 2 * size + size / 2] = 100.0;
        data[size / 3 * size + size / 3] = 50.0;

        let sum_before: f32 = data.iter().sum();
        let mut img = OwnedImage::from_vec(data, size, size).unwrap();
        gaussian_blur_inplace(&mut img, 5.0);
        let sum_after: f32 = img.data().iter().sum();

        let energy_err = (sum_after - sum_before).abs() / sum_before;
        assert!(
            energy_err < 0.01,
            "blur should preserve energy within 1%, got err={:.2}%",
            energy_err * 100.0
        );
    }

    /// Dispatch: small sigma uses direct, large sigma uses box blur.
    /// Both should produce non-zero output for an impulse input.
    #[test]
    fn dispatch_both_paths() {
        for &sigma in &[1.0, 5.0, 15.0] {
            let size = 32;
            let mut data = vec![0.0f32; size * size];
            data[size / 2 * size + size / 2] = 1.0;
            let mut img = OwnedImage::from_vec(data, size, size).unwrap();
            gaussian_blur_inplace(&mut img, sigma);
            let peak = img.data().iter().copied().fold(0.0f32, Scalar::max);
            assert!(peak > 0.0, "sigma={sigma}: peak should be positive");
        }
    }
}
