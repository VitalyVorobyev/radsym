//! Synthetic scenes with exact ground truth, shared by `tests/accuracy.rs` and
//! `examples/accuracy_report.rs`.
//!
//! Shapes are painted with 8x8 supersampling at subpixel positions, optionally
//! blurred, and rendered to 8 bits with optional Gaussian noise.
#![allow(dead_code)]

use radsym::Ellipse;

/// Grey level of an empty scene.
pub const BACKGROUND: f32 = 60.0;

/// Deterministic random numbers (xorshift).
pub struct Noise(u32);

impl Noise {
    pub fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9) | 1)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Standard normal (Box-Muller).
    pub fn gaussian(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

/// A grey-level image under construction.
pub struct Scene {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Scene {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![BACKGROUND; w * h],
        }
    }

    /// Paint a disc of the given grey level.
    pub fn disc(self, cx: f32, cy: f32, r: f32, level: f32) -> Self {
        let center = radsym::PixelCoord::new(cx, cy);
        self.ellipse(&Ellipse::new(center, r, r, 0.0), level)
    }

    /// Paint an ellipse of the given grey level.
    pub fn ellipse(mut self, e: &Ellipse, level: f32) -> Self {
        const SS: usize = 8;
        let (sin, cos) = e.angle.sin_cos();
        let reach = e.semi_major.max(e.semi_minor);
        let lo = |c: f32| (c - reach - 2.0).max(0.0) as usize;
        let hi = |c: f32, n: usize| ((c + reach + 3.0) as usize).min(n);
        for y in lo(e.center.y)..hi(e.center.y, self.h) {
            for x in lo(e.center.x)..hi(e.center.x, self.w) {
                let mut inside = 0;
                for sy in 0..SS {
                    for sx in 0..SS {
                        let off = |s: usize| (s as f32 + 0.5) / SS as f32 - 0.5;
                        let dx = x as f32 + off(sx) - e.center.x;
                        let dy = y as f32 + off(sy) - e.center.y;
                        let u = (dx * cos + dy * sin) / e.semi_major;
                        let v = (dy * cos - dx * sin) / e.semi_minor;
                        inside += usize::from(u * u + v * v <= 1.0);
                    }
                }
                let cover = inside as f32 / (SS * SS) as f32;
                let px = &mut self.data[y * self.w + x];
                *px += cover * (level - *px);
            }
        }
        self
    }

    /// Gaussian blur with replicated borders.
    pub fn blur(mut self, sigma: f32) -> Self {
        if sigma <= 0.0 {
            return self;
        }
        let half = (4.0 * sigma).ceil() as isize;
        let mut kernel: Vec<f32> = (-half..=half)
            .map(|k| (-0.5 * (k as f32 / sigma).powi(2)).exp())
            .collect();
        let sum: f32 = kernel.iter().sum();
        kernel.iter_mut().for_each(|k| *k /= sum);
        let (w, h) = (self.w as isize, self.h as isize);
        for (dx, dy) in [(1, 0), (0, 1)] {
            self.data = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    kernel
                        .iter()
                        .zip(-half..)
                        .map(|(k, o)| {
                            let sx = (x + dx * o).clamp(0, w - 1);
                            let sy = (y + dy * o).clamp(0, h - 1);
                            k * self.data[(sy * w + sx) as usize]
                        })
                        .sum()
                })
                .collect();
        }
        self
    }

    /// Add noise of the given standard deviation and round to 8 bits.
    pub fn render(&self, sigma: f32, seed: u32) -> Vec<u8> {
        let mut noise = Noise::new(seed);
        self.data
            .iter()
            .map(|&v| {
                let n = if sigma > 0.0 {
                    sigma * noise.gaussian()
                } else {
                    0.0
                };
                (v + n).round().clamp(0.0, 255.0) as u8
            })
            .collect()
    }
}
