//! Ground-truthed accuracy tests for proposal extraction and refinement.
//!
//! Scenes are anti-aliased 8-bit renderings with subpixel centres and optional
//! Gaussian noise. Unlike the unit tests next to each algorithm they start
//! refinement from a *wrong* radius, place targets far from the image origin
//! and put competing edges next to the target.

use radsym::{
    Circle, CircleRefineConfig, DetectCirclesConfig, DetectEllipsesConfig, Ellipse,
    EllipseRefineConfig, FrstConfig, Homography, HomographyEllipseRefineConfig,
    HomographyRerankConfig, ImageView, NmsConfig, PixelCoord, Polarity, Proposer, RefinementStatus,
    Tilt, detect_circles, detect_ellipses, extract_proposals, frst_response, refine_circle,
    refine_ellipse, refine_ellipse_homography, rerank_proposals_homography, sobel_gradient,
};

#[path = "support/scene.rs"]
mod scene;

use scene::{EllipseScene, Noise, Scene, same_outline};

const PROPOSERS: [Proposer; 2] = [Proposer::Frst, Proposer::RsdFused];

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
        println!(
            "{label}: center {refined:.3}, radius {radius:.3}, {} found",
            found.len()
        );
        assert!(
            refined < 0.3 && refined < raw && radius < 0.2,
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

/// Refinement error in pixels: center, then the larger axis error.
fn ellipse_error(found: &Ellipse, truth: &Ellipse) -> (f32, f32) {
    (
        dist(found.center, truth.center.x, truth.center.y),
        (found.semi_major - truth.semi_major)
            .abs()
            .max((found.semi_minor - truth.semi_minor).abs()),
    )
}

/// All three refiners locate a clean edge to a few hundredths of a pixel, at any
/// subpixel position and whatever the blur.
#[test]
fn refinement_is_accurate_to_hundredths_of_a_pixel() {
    let size = 100;
    let mut rng = Noise::new(5);
    for blur in [0.0f32, 0.7, 2.0] {
        for trial in 0..12 {
            let at = PixelCoord::new(50.0 + rng.uniform(), 50.0 + rng.uniform());
            let disc = Ellipse::new(at, 20.0, 20.0, 0.0);
            let tilted = Ellipse::new(at, 22.0, 15.0, 0.25 * trial as f32);
            for truth in [disc, tilted] {
                let data = Scene::new(size, size)
                    .ellipse(&truth, 160.0)
                    .blur(blur)
                    .render(0.0, 1);
                let grad =
                    sobel_gradient(&ImageView::from_slice(&data, size, size).unwrap()).unwrap();
                let r = truth.mean_radius();
                let seed = Circle::new(PixelCoord::new(at.x + 0.8, at.y - 0.6), 1.05 * r);
                let ellipse =
                    refine_ellipse(&grad, &seed.into(), &EllipseRefineConfig::default()).unwrap();
                let mut found = vec![ellipse.hypothesis];
                if truth.semi_major == truth.semi_minor {
                    let circle =
                        refine_circle(&grad, &seed, &CircleRefineConfig::default()).unwrap();
                    let rectified = refine_ellipse_homography(
                        &grad,
                        &seed.into(),
                        &Homography::identity(),
                        &HomographyEllipseRefineConfig::default(),
                    )
                    .unwrap();
                    found.extend([circle.hypothesis.into(), rectified.image_ellipse]);
                }
                for e in found {
                    let (center, axes) = ellipse_error(&e, &truth);
                    assert!(
                        center < 0.03 && axes < 0.05,
                        "blur {blur}, {truth:?}: center {center:.3}, axes {axes:.3}"
                    );
                }
            }
        }
    }
}

/// Half of the edge is hidden, or another object nearly touches it. The visible
/// edge still determines the circle.
#[test]
fn occlusion_and_neighbours_do_not_bias_the_circle() {
    let size = 120;
    let truth = Circle::new(PixelCoord::new(60.3, 59.6), 20.0);
    let disc = || Scene::new(size, size).disc(truth.center.x, truth.center.y, truth.radius, 160.0);
    let mut half = disc();
    for y in 0..size {
        for x in 0..60 {
            half.data[y * size + x] = 110.0;
        }
    }
    let crowded = disc().disc(60.3 + 41.0 + 3.0, 59.6, 21.0, 200.0);
    for (name, scene, tolerance) in [("half", half, 0.3), ("crowded", crowded, 0.1)] {
        let data = scene.blur(0.7).render(2.0, 3);
        let grad = sobel_gradient(&ImageView::from_slice(&data, size, size).unwrap()).unwrap();
        let seed = Circle::new(PixelCoord::new(61.0, 59.0), 20.5);
        let res = refine_circle(&grad, &seed, &CircleRefineConfig::default()).unwrap();
        let (center, axes) = ellipse_error(&res.hypothesis.into(), &truth.into());
        println!(
            "{name}: center {center:.3}, radius {axes:.3}, {:?}",
            res.status
        );
        assert!(
            center < tolerance && axes < tolerance,
            "{name}: {center} {axes} {:?}",
            res.status
        );
    }
}

/// The reported uncertainty matches the actual errors: squared errors divided by
/// their predicted variance average to about 1.
#[test]
fn uncertainty_predicts_the_error() {
    let size = 100;
    for (noise, r) in [(5.0f32, 8.0f32), (5.0, 12.0), (15.0, 25.0)] {
        let mut sums = [0.0f32; 4];
        let trials = 150;
        for seed in 0..trials {
            let mut rng = Noise::new(seed + 1);
            (0..16).for_each(|_| {
                rng.uniform();
            });
            let at = PixelCoord::new(49.5 + rng.uniform(), 49.5 + rng.uniform());
            let data = Scene::new(size, size)
                .disc(at.x, at.y, r, 160.0)
                .blur(0.7)
                .render(noise, seed + 1);
            let grad = sobel_gradient(&ImageView::from_slice(&data, size, size).unwrap()).unwrap();
            let seed = Circle::new(PixelCoord::new(at.x + 0.5, at.y), r);
            let circle = refine_circle(&grad, &seed, &CircleRefineConfig::default()).unwrap();
            let ellipse =
                refine_ellipse(&grad, &seed.into(), &EllipseRefineConfig::default()).unwrap();
            for (k, (c, radius, u)) in [
                (
                    circle.hypothesis.center,
                    circle.hypothesis.radius,
                    circle.uncertainty,
                ),
                (
                    ellipse.hypothesis.center,
                    ellipse.hypothesis.mean_radius(),
                    ellipse.uncertainty,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let u = u.unwrap();
                let d = c - at;
                let inverse = u.center_covariance.try_inverse().unwrap();
                sums[2 * k] += (d.transpose() * inverse * d)[0] / 2.0;
                sums[2 * k + 1] += ((radius - r) / u.radius_sigma).powi(2);
            }
        }
        let ratios = sums.map(|s| s / trials as f32);
        println!("noise {noise}, radius {r}: {ratios:.2?}");
        assert!(
            ratios.iter().all(|r| (0.65..1.6).contains(r)),
            "noise {noise}, radius {r}: {ratios:?}"
        );
    }
}

/// Circles seen at an angle are found, exactly once and accurately, up to the
/// configured axis ratio. Beyond it they are rejected, not misreported.
#[test]
fn tilted_circles_are_detected_as_ellipses() {
    let size = 140;
    for (ratio, limit) in [
        (1.0f32, 3.0),
        (0.8, 3.0),
        (0.6, 3.0),
        (0.45, 3.0),
        (0.35, 3.0),
        (0.3, 4.0),
        (0.3, 3.0),
    ] {
        for seed in 1..=15 {
            let mut rng = Noise::new(seed);
            (0..16).for_each(|_| {
                rng.uniform();
            });
            let a = 16.0 + 10.0 * rng.uniform();
            let center = PixelCoord::new(70.0 + rng.uniform(), 70.0 + rng.uniform());
            let truth = Ellipse::new(center, a, ratio * a, 3.0 * rng.uniform());
            let data = Scene::new(size, size)
                .ellipse(&truth, 140.0)
                .blur(0.7)
                .render(4.0, seed);
            let image = ImageView::from_slice(&data, size, size).unwrap();
            // The votes meet in the center only if the radii include the minor axis.
            let search = DetectCirclesConfig::for_radii(5..=27).polarity(Polarity::Bright);
            let mut config = DetectEllipsesConfig::from(search);
            config.refinement.max_axis_ratio = limit;
            if ratio < 0.35 {
                // FRST wants votes of one direction in the center and misses some.
                config.search.proposer = Proposer::RsdFused;
            }
            let found = detect_ellipses(&image, &config).unwrap();
            if ratio * limit < 1.0 {
                assert!(found.is_empty(), "ratio {ratio}, seed {seed}: {found:?}");
                continue;
            }
            assert_eq!(found.len(), 1, "ratio {ratio}, seed {seed}: {found:?}");
            let (center, axes) = ellipse_error(&found[0].hypothesis, &truth);
            // At the tips of a narrow ellipse the edge is as curved as it is wide.
            let tolerance = if ratio < 0.4 { 0.35 } else { 0.15 };
            assert!(
                center < 0.15 && axes < tolerance,
                "ratio {ratio}, seed {seed}: center {center:.3}, axes {axes:.3}"
            );
        }
    }
}

/// Share of the targets found, and the number of detections that are no true outline.
fn recall(
    scene: EllipseScene,
    ratio: f32,
    seed: u32,
    setup: impl Fn(&mut DetectEllipsesConfig),
    polarity: Polarity,
) -> (f32, usize) {
    let radii = scene.radii(ratio);
    let (w, h) = (scene.scene.w, scene.scene.h);
    let data = scene.scene.blur(0.8).render(4.0, seed);
    let image = ImageView::from_slice(&data, w, h).unwrap();
    let search = DetectCirclesConfig::for_radii(radii)
        .polarity(polarity)
        .proposer(Proposer::RsdFused)
        .min_score(0.7);
    let mut config = DetectEllipsesConfig::from(search);
    setup(&mut config);
    let found = detect_ellipses(&image, &config).unwrap();
    let has = |t: &&Ellipse| found.iter().any(|d| same_outline(&d.hypothesis, t));
    let hits = scene.targets.iter().filter(has).count();
    let real = |e: &Ellipse| {
        let mut all = scene.targets.iter().chain(&scene.others);
        all.any(|t| same_outline(e, t))
    };
    let wrong = found.iter().filter(|d| !real(&d.hypothesis)).count();
    (hits as f32 / scene.targets.len() as f32, wrong)
}

/// Of several edges around one center the outer one is reported, at any tilt.
#[test]
fn concentric_tilted_rings_give_their_outer_edge() {
    for ratio in [1.0f32, 0.6, 0.5, 0.4] {
        for seed in 1..=4 {
            let scene = EllipseScene::concentric(ratio, &mut Noise::new(7919 * seed));
            let (share, wrong) = recall(scene, ratio, seed, |_| {}, Polarity::Bright);
            assert_eq!((share, wrong), (1.0, 0), "ratio {ratio}, seed {seed}");
        }
    }
}

/// In a dense pattern the votes for circles drown from an axis ratio of about 0.4 on.
/// Votes for tilted circles still find all of it, with the tilt unknown or known.
#[test]
fn tilted_votes_find_dense_rings_at_strong_tilt() {
    for ratio in [1.0f32, 0.5, 0.4, 0.35] {
        for seed in 1..=3 {
            let scene = || EllipseScene::board(ratio, &mut Noise::new(7919 * seed));
            let angle = scene().targets[0].angle;
            let any = Tilt::all_directions(0.45, 6);
            for tilts in [any, vec![Tilt::new(ratio, angle)]] {
                let count = tilts.len();
                let (share, wrong) = recall(
                    scene(),
                    ratio,
                    seed,
                    |c| c.tilts = tilts.clone(),
                    Polarity::Dark,
                );
                assert!(
                    share >= 0.99 && wrong == 0,
                    "ratio {ratio}, seed {seed}, {count} tilts: {share}, {wrong} wrong"
                );
            }
        }
    }
}

/// Blurred edges, where the gradient directions alone are not enough.
#[test]
fn blurred_coded_rings_are_found() {
    for ratio in [1.0f32, 0.6] {
        let scene = EllipseScene::blurred_board(ratio, 3.0, &mut Noise::new(7919));
        let (share, _) = recall(scene, ratio, 1, |_| {}, Polarity::Dark);
        assert!(share >= 0.95, "ratio {ratio}: {share}");
    }
}

/// The radius of a target need not be known: radii 15% apart cover any range.
/// Radii without a target must not hide the one that has one.
#[test]
fn one_disc_is_found_over_a_wide_range_of_radii() {
    for proposer in PROPOSERS {
        for noise in [0.0, 3.0, 10.0] {
            for i in 0..15 {
                let radius = 7.0 + 6.0 * i as f32;
                let scene = Scene::new(260, 260).disc(130.4, 128.7, radius, 180.0);
                assert_wide_search_finds(&scene, noise, i + 1, proposer, &[(130.4, 128.7, radius)]);
            }
        }
    }
}

/// Targets of very different size do not hide each other either. The fused vote blurs
/// all sizes alike, and loses the smallest disc in strong noise.
#[test]
fn discs_of_all_sizes_are_found_together() {
    let discs = [
        (42.3, 41.1, 6.2),
        (112.6, 52.4, 12.1),
        (203.2, 72.9, 23.4),
        (101.8, 232.5, 49.3),
        (351.4, 302.2, 88.7),
    ];
    let mut scene = Scene::new(500, 460);
    for (x, y, r) in discs {
        scene = scene.disc(x, y, r, 180.0);
    }
    for (proposer, noise) in [
        (Proposer::Frst, 3.0),
        (Proposer::Frst, 10.0),
        (Proposer::RsdFused, 3.0),
    ] {
        assert_wide_search_finds(&scene, noise, 5, proposer, &discs);
    }
}

/// Detect with radii 15% apart from 5 to 100 px, and check every target.
fn assert_wide_search_finds(
    scene: &Scene,
    noise: f32,
    seed: u32,
    proposer: Proposer,
    targets: &[(f32, f32, f32)],
) {
    let mut radii = vec![5u32];
    while let Some(&last) = radii.last().filter(|&&r| r < 100) {
        radii.push((last as f32 * 1.15).ceil() as u32);
    }
    let data = scene.render(noise, seed);
    let (w, h) = (scene.w, scene.h);
    let image = ImageView::from_slice(&data, w, h).unwrap();
    let config = DetectCirclesConfig::for_radii(radii)
        .polarity(Polarity::Bright)
        .proposer(proposer);
    let found = detect_circles(&image, &config).unwrap();
    for &(x, y, r) in targets {
        assert!(
            found
                .iter()
                .any(|d| dist(d.hypothesis.center, x, y) < 0.3
                    && (d.hypothesis.radius - r).abs() < 0.3),
            "{proposer:?}, noise {noise}: ({x}, {y}, {r}) not in {found:?}"
        );
    }
}

/// Whatever ends the iterations, a circle that is reported has been fitted to an
/// edge, which gives it an uncertainty.
#[test]
fn circles_without_an_edge_are_failures() {
    let data = Scene::new(240, 240)
        .disc(120.4, 118.7, 84.5, 180.0)
        .render(3.0, 1);
    let gradient = sobel_gradient(&ImageView::from_slice(&data, 240, 240).unwrap()).unwrap();
    for start in (30..=110).step_by(4) {
        for max_iterations in [1, 2, 10] {
            let mut config = CircleRefineConfig::default();
            config.max_iterations = max_iterations;
            let initial = Circle::new(PixelCoord::new(122.0, 118.0), start as f32);
            let result = refine_circle(&gradient, &initial, &config).unwrap();
            let failed = matches!(
                result.status,
                RefinementStatus::Degenerate | RefinementStatus::OutOfBounds
            );
            assert_eq!(result.uncertainty.is_none(), failed, "{result:?}");
        }
    }
}

/// The scene drawn in the documentation and timed on the performance page: every
/// disc is found, and nothing else.
#[test]
fn mixed_scene_is_detected_exactly() {
    let (image, truth) = scene::mixed_scene();
    let found = detect_circles(&image.view(), &scene::mixed_scene_config()).unwrap();
    for t in &truth {
        let near = |d: &&radsym::CircleDetection| {
            dist(d.hypothesis.center, t.center.x, t.center.y) < 0.3
                && (d.hypothesis.radius - t.radius).abs() < 0.3
        };
        assert!(found.iter().any(|d| near(&d)), "{t:?} not in {found:?}");
    }
    assert_eq!(found.len(), truth.len(), "{found:?}");
}
