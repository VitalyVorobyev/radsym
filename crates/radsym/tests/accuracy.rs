//! Ground-truthed accuracy tests for proposal extraction and refinement.
//!
//! Scenes are anti-aliased 8-bit renderings with subpixel centres and optional
//! Gaussian noise. Unlike the unit tests next to each algorithm they start
//! refinement from a *wrong* radius, place targets far from the image origin
//! and put competing edges next to the target.

use radsym::{
    Circle, CircleRefineConfig, DetectCirclesConfig, Ellipse, EllipseRefineConfig, FrstConfig,
    Homography, HomographyEllipseRefineConfig, HomographyRerankConfig, ImageView, NmsConfig,
    PixelCoord, Polarity, Proposer, RefinementStatus, detect_circles, extract_proposals,
    frst_response, refine_circle, refine_ellipse, refine_ellipse_homography,
    rerank_proposals_homography, sobel_gradient,
};

/// Deterministic Gaussian noise (xorshift + Box-Muller).
struct Noise(u32);

impl Noise {
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }

    fn gaussian(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

const BACKGROUND: f32 = 60.0;

const PROPOSERS: [Proposer; 4] = [
    Proposer::Frst,
    Proposer::FrstFused,
    Proposer::Rsd,
    Proposer::RsdFused,
];

struct Scene {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Scene {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![BACKGROUND; w * h],
        }
    }

    /// Paint a disc of the given grey level, 8x8 supersampled at its rim.
    fn disc(mut self, cx: f32, cy: f32, r: f32, level: f32) -> Self {
        const SS: usize = 8;
        let lo = |c: f32| (c - r - 2.0).max(0.0) as usize;
        let hi = |c: f32, n: usize| ((c + r + 3.0) as usize).min(n);
        for y in lo(cy)..hi(cy, self.h) {
            for x in lo(cx)..hi(cx, self.w) {
                let mut inside = 0;
                for sy in 0..SS {
                    for sx in 0..SS {
                        let off = |s: usize| (s as f32 + 0.5) / SS as f32 - 0.5;
                        let dx = x as f32 + off(sx) - cx;
                        let dy = y as f32 + off(sy) - cy;
                        inside += usize::from(dx * dx + dy * dy <= r * r);
                    }
                }
                let cover = inside as f32 / (SS * SS) as f32;
                let px = &mut self.data[y * self.w + x];
                *px += cover * (level - *px);
            }
        }
        self
    }

    fn render(&self, sigma: f32, seed: u32) -> Vec<u8> {
        let mut noise = Noise(seed.wrapping_mul(0x9e37_79b9) | 1);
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

fn dist(a: PixelCoord, x: f32, y: f32) -> f32 {
    ((a.x - x).powi(2) + (a.y - y).powi(2)).sqrt()
}

/// The refined radius is that of the edge, not an echo of the initial radius,
/// with the default configuration and for every radius.
#[test]
fn refine_circle_recovers_radius_from_a_wrong_start() {
    let mut failures = Vec::new();
    for true_r in [8.0f32, 10.0, 14.0, 20.0, 28.0, 40.0] {
        for sigma in [0.0f32, 2.0, 5.0] {
            for (k, scale) in [0.8f32, 0.9, 1.0, 1.1, 1.2].into_iter().enumerate() {
                let size = (3.2 * true_r) as usize + 24;
                let (cx, cy) = (size as f32 * 0.5 + 0.3, size as f32 * 0.5 - 0.2);
                let data = Scene::new(size, size)
                    .disc(cx, cy, true_r, 190.0)
                    .render(sigma, k as u32 + 1);
                let image = ImageView::from_slice(&data, size, size).unwrap();
                let grad = sobel_gradient(&image).unwrap();
                let seed = Circle::new(PixelCoord::new(cx + 0.7, cy - 0.6), scale * true_r);
                let res = refine_circle(&grad, &seed, &CircleRefineConfig::default()).unwrap();
                let c = res.hypothesis;
                let (dr, dc) = (c.radius - true_r, dist(c.center, cx, cy));
                if res.status != RefinementStatus::Converged || dr.abs() > 0.2 || dc > 0.2 {
                    failures.push(format!(
                        "r={true_r} sigma={sigma} start={scale}: dr={dr:.2} dc={dc:.2} {:?}",
                        res.status
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// `detect_circles` reports the disc's radius for any candidate range that
/// contains it.
#[test]
fn detect_circles_reports_the_true_radius() {
    let data = Scene::new(128, 128)
        .disc(64.3, 63.8, 22.0, 190.0)
        .render(2.0, 7);
    let image = ImageView::from_slice(&data, 128, 128).unwrap();
    for radii in [20..=25u32, 15..=30] {
        let label = format!("{radii:?}");
        let config = DetectCirclesConfig::for_radii(radii).polarity(Polarity::Bright);
        let found = detect_circles(&image, &config).unwrap();
        let best = found
            .iter()
            .min_by(|a, b| {
                dist(a.hypothesis.center, 64.3, 63.8).total_cmp(&dist(
                    b.hypothesis.center,
                    64.3,
                    63.8,
                ))
            })
            .unwrap()
            .hypothesis;
        assert!(
            (best.radius - 22.0).abs() < 1.0 && dist(best.center, 64.3, 63.8) < 0.5,
            "{label}: {best:?}"
        );
    }
}

/// Homography-aware refinement does not depend on where in the image the
/// target sits.
#[test]
fn homography_refinement_is_translation_invariant() {
    let h = Homography::identity();
    let mut reference: Option<(PixelCoord, f32)> = None;
    for at in [60.0f32, 500.0, 1000.0, 2000.0] {
        // A tall or wide strip keeps the far targets cheap to render.
        let (cx, cy) = (at + 0.3, 40.4);
        let (w, height) = (at as usize + 48, 80);
        let data = Scene::new(w, height)
            .disc(cx, cy, 12.0, 190.0)
            .render(0.0, 1);
        let image = ImageView::from_slice(&data, w, height).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let seed = Ellipse::new(PixelCoord::new(cx + 1.0, cy - 1.0), 12.0, 12.0, 0.0);
        let res =
            refine_ellipse_homography(&grad, &seed, &h, &HomographyEllipseRefineConfig::default())
                .unwrap();
        let e = res.image_ellipse;
        let error = (
            PixelCoord::new(e.center.x - cx, e.center.y - cy),
            e.mean_radius() - 12.0,
        );
        let (center0, radius0) = *reference.get_or_insert(error);
        assert!(
            dist(error.0, 0.0, 0.0) < 0.1
                && error.1.abs() < 0.3
                && dist(error.0, center0.x, center0.y) < 0.05
                && (error.1 - radius0).abs() < 0.05,
            "at x={at}: error {error:?}, at the first position {reference:?}, {:?}",
            res.status
        );
    }
}

/// With two concentric edges the fitted ellipse follows one of them.
#[test]
fn ellipse_refinement_does_not_blend_concentric_edges() {
    for inner_level in [130.0f32, 200.0] {
        let data = Scene::new(128, 128)
            .disc(64.2, 63.7, 20.0, 90.0)
            .disc(64.2, 63.7, 14.0, inner_level)
            .render(0.0, 1);
        let image = ImageView::from_slice(&data, 128, 128).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        for seed_r in [14.0f32, 20.0] {
            let seed = Ellipse::new(PixelCoord::new(64.0, 64.0), seed_r, seed_r, 0.0);
            let res = refine_ellipse(&grad, &seed, &EllipseRefineConfig::default()).unwrap();
            let e = res.hypothesis;
            let on = |r: f32| (e.semi_major - r).abs() < 0.5 && (e.semi_minor - r).abs() < 0.5;
            assert!(
                on(14.0) || on(20.0),
                "inner level {inner_level}, seed {seed_r}: {:.2}/{:.2} {:?}",
                e.semi_major,
                e.semi_minor,
                res.status
            );
        }
    }
}

/// A disc centred between pixels has a flat-topped response; it must still
/// yield exactly one proposal.
#[test]
fn half_pixel_centres_are_proposed() {
    for (size, c) in [(65usize, 32.0f32), (66, 32.5)] {
        let data: Vec<u8> = (0..size * size)
            .map(|i| {
                let (x, y) = ((i % size) as f32 - c, (i / size) as f32 - c);
                if (x * x + y * y).sqrt() <= 10.0 {
                    200
                } else {
                    0
                }
            })
            .collect();
        let image = ImageView::from_slice(&data, size, size).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let mut frst = FrstConfig::default();
        frst.radii = vec![9, 10, 11];
        frst.gradient_threshold = 1.0;
        let mut nms = NmsConfig::default();
        nms.threshold = 0.01;
        let response = frst_response(&grad, &frst).unwrap();
        let found = extract_proposals(&response, &nms, Polarity::Bright);
        assert_eq!(found.len(), 1, "centre {c}: {found:?}");
        assert!(dist(found[0].seed.position, c, c) < 1.0);
    }
}

/// Invalid (non-finite) pixels affect their neighbourhood only.
#[test]
fn non_finite_pixels_do_not_spread() {
    let clean: Vec<f32> = Scene::new(128, 128)
        .disc(64.0, 64.0, 14.0, 190.0)
        .render(0.0, 1)
        .into_iter()
        .map(f32::from)
        .collect();
    for bad in [f32::NAN, f32::INFINITY] {
        let mut data = clean.clone();
        data[20 * 128 + 20] = bad;
        let image = ImageView::from_slice(&data, 128, 128).unwrap();
        let grad = sobel_gradient(&image).unwrap();
        let mut frst = FrstConfig::default();
        frst.radii = vec![13, 14, 15];
        let response = frst_response(&grad, &frst).unwrap();
        assert!(response.response().data().iter().all(|v| v.is_finite()));
        let config = DetectCirclesConfig::for_radii([13, 14, 15]);
        let found = detect_circles(&image, &config).unwrap();
        assert!(
            found
                .iter()
                .any(|d| dist(d.hypothesis.center, 64.0, 64.0) < 0.5)
        );
    }
}

/// Rerank scores order candidates instead of saturating.
#[test]
fn rerank_scores_do_not_saturate() {
    let centres = [(60.0f32, 60.0f32), (180.0, 70.0), (120.0, 170.0)];
    let mut scene = Scene::new(256, 256);
    for (cx, cy) in centres {
        scene = scene.disc(cx, cy, 14.0, 190.0);
    }
    let data = scene.render(3.0, 5);
    let image = ImageView::from_slice(&data, 256, 256).unwrap();
    let grad = sobel_gradient(&image).unwrap();
    let mut frst = FrstConfig::default();
    frst.radii = vec![13, 14, 15];
    frst.gradient_threshold = 5.0;
    let proposals = extract_proposals(
        &frst_response(&grad, &frst).unwrap(),
        &NmsConfig::default(),
        Polarity::Both,
    );
    let ranked = rerank_proposals_homography(
        &grad,
        &proposals,
        &Homography::identity(),
        &HomographyRerankConfig::default(),
    )
    .unwrap();
    assert!(ranked.len() > centres.len());
    assert!(ranked.iter().all(|r| r.total_score < 1.0));
    for r in &ranked[..centres.len()] {
        let p = r.proposal.seed.position;
        assert!(centres.iter().any(|&(x, y)| dist(p, x, y) < 3.0), "{p:?}");
    }
}

/// On the real ring-grid image the default refinement improves on the proposals
/// and finds the outer ring's radius for any candidate range that contains it.
#[cfg(all(feature = "image-io", feature = "serde"))]
#[test]
fn ringgrid_circles_are_refined() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/");
    let image = radsym::load_grayscale(format!("{root}ringgrid.png")).unwrap();
    let json = std::fs::read_to_string(format!("{root}ringgrid_features.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let num = |v: &serde_json::Value| v.as_f64().unwrap() as f32;
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };

    for radii in [20..=25u32, 15..=30] {
        let label = format!("{radii:?}");
        let mut config = DetectCirclesConfig::for_radii(radii).polarity(Polarity::Dark);
        config.advanced.nms.radius = 10;
        let (found, diagnostics) =
            radsym::detect_circles_with_diagnostics(&image.view(), &config).unwrap();
        let (mut raw, mut refined, mut radius) = (Vec::new(), Vec::new(), Vec::new());
        for marker in json["detected_markers"].as_array().unwrap() {
            let (x, y) = (num(&marker["center"][0]), num(&marker["center"][1]));
            let outer = &marker["ellipse_outer"];
            let true_radius = 0.5 * (num(&outer["a"]) + num(&outer["b"]));
            let nearest = |centers: &mut dyn Iterator<Item = PixelCoord>| {
                centers.map(|c| dist(c, x, y)).fold(f32::INFINITY, f32::min)
            };
            raw.push(nearest(
                &mut diagnostics.proposals.iter().map(|p| p.seed.position),
            ));
            let error = nearest(&mut found.iter().map(|d| d.hypothesis.center));
            assert!(error < 3.0, "{label}: no detection near ({x}, {y})");
            refined.push(error);
            let hit = found
                .iter()
                .find(|d| dist(d.hypothesis.center, x, y) == error)
                .unwrap();
            radius.push((hit.hypothesis.radius - true_radius).abs());
        }
        let (raw, refined, radius) = (median(raw), median(refined), median(radius));
        assert!(
            refined < 0.45 && refined < raw && radius < 0.2,
            "{label}: median error raw {raw} refined {refined} radius {radius}"
        );
    }
}

/// Refined circles found in pure noise stay below the default `min_score`.
/// Smaller radii are left out: noise does contain blobs of a few pixels.
#[test]
fn noise_gives_no_detections() {
    for proposer in PROPOSERS {
        for seed in 1..=6 {
            let data = Scene::new(192, 192).render(10.0, seed);
            let image = ImageView::from_slice(&data, 192, 192).unwrap();
            let config = DetectCirclesConfig::for_radii([6, 8, 10, 14, 20]).proposer(proposer);
            let (found, diagnostics) =
                radsym::detect_circles_with_diagnostics(&image, &config).unwrap();
            assert!(!diagnostics.proposals.is_empty());
            assert!(found.is_empty(), "{proposer:?}, seed {seed}: {found:?}");
        }
    }
}

/// Every proposer finds each target once, and only targets of its polarity.
#[test]
fn each_target_is_detected_once() {
    let discs = [(40.3, 41.7, 9.0), (110.6, 44.2, 14.0), (72.8, 118.1, 20.0)];
    let mut scene = Scene::new(160, 160);
    for (x, y, r) in discs {
        scene = scene.disc(x, y, r, 180.0);
    }
    let data = scene.disc(130.0, 125.0, 12.0, 20.0).render(4.0, 3);
    let image = ImageView::from_slice(&data, 160, 160).unwrap();
    for proposer in PROPOSERS {
        let config = DetectCirclesConfig::for_radii([9, 14, 20])
            .polarity(Polarity::Bright)
            .proposer(proposer);
        let found = detect_circles(&image, &config).unwrap();
        assert_eq!(found.len(), discs.len(), "{proposer:?}: {found:#?}");
        for (x, y, r) in discs {
            assert!(
                found.iter().any(|d| dist(d.hypothesis.center, x, y) < 0.3
                    && (d.hypothesis.radius - r).abs() < 0.3),
                "{proposer:?}: nothing at ({x}, {y})"
            );
        }
    }
}
