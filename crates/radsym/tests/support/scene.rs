//! Synthetic scenes with exact ground truth, shared by the accuracy tests, the
//! accuracy report, the performance page and the figures of the book.
//!
//! Shapes are painted with 8x8 supersampling at subpixel positions, optionally
//! blurred, and rendered to 8 bits with optional Gaussian noise.
#![allow(dead_code)]

use radsym::{Circle, DetectCirclesConfig, Ellipse, OwnedImage, PixelCoord, Polarity};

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

    /// Paint an axis-aligned rectangle of the given grey level.
    pub fn rectangle(mut self, x0: usize, y0: usize, w: usize, h: usize, level: f32) -> Self {
        for y in y0..(y0 + h).min(self.h) {
            for x in x0..(x0 + w).min(self.w) {
                self.data[y * self.w + x] = level;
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

/// Discs of radius 6 to 36 px and different contrast, with rectangles among them,
/// blurred and noisy: the example scene of the documentation. Returns the image and
/// the true circles.
pub fn mixed_scene() -> (OwnedImage<u8>, Vec<Circle>) {
    const DISCS: [(f32, f32, f32, f32); 12] = [
        (62.3, 58.7, 36.0, 150.0),
        (150.6, 40.2, 16.0, 190.0),
        (215.4, 76.8, 24.0, 120.0),
        (290.1, 38.5, 10.0, 170.0),
        (352.7, 74.3, 30.0, 180.0),
        (441.2, 48.9, 20.0, 135.0),
        (44.8, 158.4, 12.0, 200.0),
        (128.5, 146.1, 28.0, 165.0),
        (402.6, 176.2, 34.0, 125.0),
        (60.9, 262.7, 22.0, 140.0),
        (236.3, 262.4, 32.0, 195.0),
        (330.8, 292.6, 7.0, 185.0),
    ];
    let (w, h) = (480, 320);
    let mut scene = Scene::new(w, h)
        .rectangle(196, 140, 64, 40, 170.0)
        .rectangle(300, 150, 26, 70, 130.0)
        .rectangle(120, 226, 48, 48, 150.0)
        .rectangle(396, 250, 56, 34, 185.0);
    for (x, y, r, level) in DISCS {
        scene = scene.disc(x, y, r, level);
    }
    let pixels = scene.blur(1.0).render(6.0, 7);
    let truth = DISCS.map(|(x, y, r, _)| Circle::new(PixelCoord::new(x, y), r));
    (OwnedImage::from_vec(pixels, w, h).unwrap(), truth.to_vec())
}

/// Detection for [`mixed_scene`]: radii 15% apart cover its range. The default
/// `min_score` of 0.5 would also accept a square, which scores about 0.6.
pub fn mixed_scene_config() -> DetectCirclesConfig {
    let radii = std::iter::successors(Some(6.0f32), |r| Some(r * 1.15));
    let radii = radii.take_while(|&r| r < 40.0).map(|r| r.round() as u32);
    DetectCirclesConfig::for_radii(radii)
        .polarity(Polarity::Bright)
        .min_score(0.7)
}

/// A scene of circles seen at an angle, or of any ellipses.
pub struct EllipseScene {
    pub scene: Scene,
    /// The outlines to find.
    pub targets: Vec<Ellipse>,
    /// Further true outlines, such as the inner edge of a ring. Finding one is
    /// not an error, missing it neither.
    pub others: Vec<Ellipse>,
    /// Smallest and largest semi-major axis of the targets.
    pub sizes: (f32, f32),
}

impl EllipseScene {
    fn empty(size: usize, sizes: (f32, f32)) -> Self {
        Self {
            scene: Scene::new(size, size),
            targets: Vec::new(),
            others: Vec::new(),
            sizes,
        }
    }

    /// Radii 15% apart that cover the distances from a contour to its center.
    pub fn radii(&self, axis_ratio: f32) -> Vec<u32> {
        let (lo, hi) = ((axis_ratio * self.sizes.0).max(3.0), 1.1 * self.sizes.1);
        let steps = std::iter::successors(Some(lo), |r| Some((r * 1.15).max(r + 1.0)));
        steps
            .take_while(|&r| r < hi)
            .map(|r| r.round() as u32)
            .collect()
    }

    /// `count` targets of random place, direction and semi-major axis, apart from
    /// each other.
    fn scatter(&mut self, count: usize, axis_ratio: f32, rng: &mut Noise) {
        let size = self.scene.w as f32;
        let (lo, hi) = self.sizes;
        for _ in 0..4000 {
            if self.targets.len() == count {
                break;
            }
            // Equally many of each scale.
            let a = lo * (hi / lo).powf(rng.uniform());
            let mut place = || a + 4.0 + (size - 2.0 * a - 8.0) * rng.uniform();
            let center = PixelCoord::new(place(), place());
            let angle = std::f32::consts::PI * rng.uniform();
            let apart = |t: &Ellipse| (t.center - center).norm() > a + t.semi_major + 6.0;
            if self.targets.iter().all(apart) {
                self.targets
                    .push(Ellipse::new(center, a, axis_ratio * a, angle));
            }
        }
    }

    /// Separate discs of many sizes among rectangles.
    pub fn clutter(axis_ratio: f32, sizes: (f32, f32), rng: &mut Noise) -> Self {
        let size = (12.0 * sizes.1) as usize;
        let mut out = Self::empty(size, sizes);
        out.scatter(11, axis_ratio, rng);
        for t in &out.targets {
            let level = 110.0 + 90.0 * rng.uniform();
            out.scene = std::mem::replace(&mut out.scene, Scene::new(1, 1)).ellipse(t, level);
        }
        for _ in 0..12 {
            let side = |u: f32| (sizes.1 * (0.5 + 1.5 * u)) as usize;
            let (w, h) = (side(rng.uniform()), side(rng.uniform()));
            let x = (rng.uniform() * (size - w) as f32) as usize;
            let y = (rng.uniform() * (size - h) as f32) as usize;
            let level = 110.0 + 90.0 * rng.uniform();
            let clear = |t: &Ellipse| {
                let reach = t.semi_major + 4.0;
                t.center.x + reach < x as f32
                    || t.center.x - reach > (x + w) as f32
                    || t.center.y + reach < y as f32
                    || t.center.y - reach > (y + h) as f32
            };
            if out.targets.iter().all(clear) {
                out.scene = std::mem::replace(&mut out.scene, Scene::new(1, 1))
                    .rectangle(x, y, w, h, level);
            }
        }
        out
    }

    /// Separate bright discs, each with a darker disc of 0.7 and a bright one of
    /// 0.4 times its size inside: three edges around one center.
    pub fn concentric(axis_ratio: f32, rng: &mut Noise) -> Self {
        let mut out = Self::empty(360, (16.0, 32.0));
        out.scatter(8, axis_ratio, rng);
        for t in &out.targets {
            let scaled =
                |s: f32| Ellipse::new(t.center, s * t.semi_major, s * t.semi_minor, t.angle);
            let (middle, inner) = (scaled(0.7), scaled(0.4));
            out.scene = std::mem::replace(&mut out.scene, Scene::new(1, 1))
                .ellipse(t, 170.0)
                .ellipse(&middle, 70.0)
                .ellipse(&inner, 170.0);
            out.others.extend([middle, inner]);
        }
        out
    }

    /// A hexagonal board of dark rings, 2.6 semi-major axes apart before the tilt.
    pub fn board(axis_ratio: f32, rng: &mut Noise) -> Self {
        Self::board_of(300, 16.0, 0.62, axis_ratio, rng)
    }

    /// A [`board`](Self::board) of larger rings with bright marks in the dark band, as
    /// on coded targets, out of focus by `sigma`.
    pub fn blurred_board(axis_ratio: f32, sigma: f32, rng: &mut Noise) -> Self {
        let mut out = Self::board_of(400, 22.0, 0.5, axis_ratio, rng);
        for t in &out.targets {
            let (sin, cos) = t.angle.sin_cos();
            for i in 0..6 {
                if rng.uniform() < 0.5 {
                    continue;
                }
                let (v, u) = (std::f32::consts::TAU * i as f32 / 6.0).sin_cos();
                let (x, y) = (0.74 * t.semi_major * u, 0.74 * t.semi_minor * v);
                let center = PixelCoord::new(
                    t.center.x + cos * x - sin * y,
                    t.center.y + sin * x + cos * y,
                );
                let mark = Ellipse::new(center, 0.12 * t.semi_major, 0.12 * t.semi_minor, t.angle);
                out.scene =
                    std::mem::replace(&mut out.scene, Scene::new(1, 1)).ellipse(&mark, 170.0);
            }
        }
        out.scene = out.scene.blur(sigma);
        out
    }

    fn board_of(size: usize, a: f32, hole: f32, axis_ratio: f32, rng: &mut Noise) -> Self {
        let mut out = Self::empty(size, (a, a));
        out.scene = out.scene.rectangle(0, 0, size, size, 170.0);
        let angle = std::f32::consts::PI * rng.uniform();
        let (sin, cos) = angle.sin_cos();
        let (u0, v0) = (rng.uniform(), rng.uniform());
        for i in -20..=20 {
            for j in -20..=20 {
                let u = 2.6 * a * (i as f32 + 0.5 * j as f32 + u0);
                let v = 2.6 * a * axis_ratio * (0.866 * j as f32 + v0);
                let middle = 0.5 * size as f32;
                let center =
                    PixelCoord::new(middle + cos * u - sin * v, middle + sin * u + cos * v);
                let inside = |c: f32| c > a + 2.0 && c < size as f32 - a - 2.0;
                if inside(center.x) && inside(center.y) {
                    out.targets
                        .push(Ellipse::new(center, a, axis_ratio * a, angle));
                    let inner = Ellipse::new(center, hole * a, hole * axis_ratio * a, angle);
                    out.others.push(inner);
                }
            }
        }
        for (shapes, level) in [(&out.targets, 40.0), (&out.others, 170.0)] {
            for e in shapes {
                out.scene = std::mem::replace(&mut out.scene, Scene::new(1, 1)).ellipse(e, level);
            }
        }
        out
    }
}

/// Whether `found` is the outline `truth`: center within 1 px and axes within 1 px
/// or 5%.
pub fn same_outline(found: &Ellipse, truth: &Ellipse) -> bool {
    let close = |f: f32, t: f32| (f - t).abs() < f32::max(1.0, 0.05 * t);
    (found.center - truth.center).norm() < 1.0
        && close(found.semi_major, truth.semi_major)
        && close(found.semi_minor, truth.semi_minor)
}
