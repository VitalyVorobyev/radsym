//! Generate the figures of the README and the book.
//!
//! ```sh
//! cargo run --release -p radsym --example gen_figures --features image-io
//! ```
//!
//! Writes PNGs to `book/src/img/`. Every figure shows real output of the library on
//! generated images; `tests/accuracy.rs` checks the scene of `pipeline.png` against
//! its ground truth.

use std::path::Path;

use radsym::diagnostics::{
    Colormap, DiagnosticImage, overlay_circle, overlay_ellipse, overlay_proposals, response_heatmap,
};
use radsym::{
    Circle, DetectCirclesConfig, DetectEllipsesConfig, Ellipse, FrstConfig, ImageView, OwnedImage,
    PixelCoord, Polarity, Proposer, ScoringConfig, Tilt, detect_circles,
    detect_circles_with_diagnostics, detect_ellipses, detect_ellipses_with_diagnostics,
    frst_response, save_diagnostic, score_circle_support, sobel_gradient,
};

#[path = "../tests/support/scene.rs"]
mod scene;
use scene::{EllipseScene, Noise, Scene, mixed_scene, mixed_scene_config};

const FOUND: [u8; 4] = [255, 107, 107, 255];
const MARK: [u8; 4] = [120, 200, 255, 255];
/// Space between the panels of a figure, in pixels.
const GAP: usize = 8;

fn gray(image: &ImageView<'_, u8>) -> DiagnosticImage {
    let mut out = DiagnosticImage::new(image.width(), image.height());
    for y in 0..image.height() {
        for (x, &v) in image.row(y).unwrap().iter().enumerate() {
            out.set_pixel(x, y, [v, v, v, 255]);
        }
    }
    out
}

/// Repeat every pixel `factor` times in both directions.
fn enlarge(image: &DiagnosticImage, factor: usize) -> DiagnosticImage {
    let mut out = DiagnosticImage::new(image.width() * factor, image.height() * factor);
    for y in 0..out.height() {
        for x in 0..out.width() {
            out.set_pixel(x, y, image.get_pixel(x / factor, y / factor));
        }
    }
    out
}

/// A circle of the original image in the enlarged one.
fn enlarged(circle: Circle, factor: usize) -> Circle {
    let f = factor as f32;
    let map = |c: f32| (c + 0.5) * f - 0.5;
    let center = PixelCoord::new(map(circle.center.x), map(circle.center.y));
    Circle::new(center, circle.radius * f)
}

/// Put panels of equal height next to each other, on a transparent background.
fn side_by_side(panels: &[DiagnosticImage]) -> DiagnosticImage {
    let width = panels.iter().map(|p| p.width() + GAP).sum::<usize>() - GAP;
    let mut out = DiagnosticImage::new(width, panels[0].height());
    let mut left = 0;
    for panel in panels {
        for y in 0..panel.height() {
            for x in 0..panel.width() {
                out.set_pixel(left + x, y, panel.get_pixel(x, y));
            }
        }
        left += panel.width() + GAP;
    }
    out
}

/// Input, response with proposals, and detections.
fn pipeline() -> DiagnosticImage {
    let (image, truth) = mixed_scene();
    let view = image.view();
    let (found, evidence) = detect_circles_with_diagnostics(&view, &mixed_scene_config()).unwrap();
    assert_eq!(found.len(), truth.len());

    let mut response = response_heatmap(evidence.response.response(), Colormap::Magma);
    overlay_proposals(&mut response, &evidence.proposals, MARK, 3);
    let mut detections = gray(&view);
    for d in &found {
        overlay_circle(&mut detections, &d.hypothesis, FOUND);
    }
    side_by_side(&[gray(&view), response, detections])
}

/// Votes for a disc of radius 20 at a radius that is too small, right and too large.
fn voting() -> DiagnosticImage {
    const SIZE: usize = 88;
    const ENLARGE: usize = 4;
    let data = Scene::new(SIZE, SIZE)
        .disc(43.5, 43.5, 20.0, 190.0)
        .blur(0.8)
        .render(2.0, 3);
    let view = ImageView::from_slice(&data, SIZE, SIZE).unwrap();
    let gradient = sobel_gradient(&view).unwrap();
    let mut panels = vec![enlarge(&gray(&view), ENLARGE)];
    for radius in [12, 20, 28] {
        let mut config = FrstConfig::default();
        config.radii = vec![radius];
        config.polarity = Polarity::Bright;
        // Show the votes, not their smoothed sum.
        config.alpha = 0.0;
        config.smoothing_factor = 0.01;
        config.gradient_threshold = 40.0;
        let votes = frst_response(&gradient, &config).unwrap();
        // The square root makes single votes visible next to the peak.
        let votes = votes.response().data().iter().map(|v| v.sqrt()).collect();
        let votes = OwnedImage::from_vec(votes, SIZE, SIZE).unwrap();
        let mut panel = enlarge(&response_heatmap(&votes, Colormap::Magma), ENLARGE);
        let disc = Circle::new(PixelCoord::new(43.5, 43.5), 20.0);
        overlay_circle(&mut panel, &enlarged(disc, ENLARGE), MARK);
        panels.push(panel);
    }
    side_by_side(&panels)
}

/// Scores of a full disc, a half-hidden one, a square and pure noise.
fn scoring() -> DiagnosticImage {
    const SIZE: usize = 72;
    const ENLARGE: usize = 4;
    let circle = Circle::new(PixelCoord::new(35.5, 35.5), 20.0);
    let disc = |s: Scene| s.disc(35.5, 35.5, 20.0, 190.0);
    let empty = || Scene::new(SIZE, SIZE);
    let scenes = [
        disc(empty()),
        disc(empty()).rectangle(36, 0, 36, SIZE, scene::BACKGROUND),
        empty().rectangle(18, 18, 36, 36, 190.0),
        empty(),
    ];
    let panels = scenes.map(|s| {
        let data = s.blur(0.8).render(10.0, 5);
        let view = ImageView::from_slice(&data, SIZE, SIZE).unwrap();
        let gradient = sobel_gradient(&view).unwrap();
        let score = score_circle_support(&gradient, &circle, &ScoringConfig::default());
        println!("  score {:.2}", score.total);
        let mut panel = enlarge(&gray(&view), ENLARGE);
        overlay_circle(&mut panel, &enlarged(circle, ENLARGE), FOUND);
        panel
    });
    side_by_side(&panels)
}

/// Tilted discs, found as circles and as ellipses.
fn ellipses() -> DiagnosticImage {
    let shapes = [
        (60.4, 62.1, 34.0, 32.0, 0.3),
        (158.2, 60.7, 34.0, 26.0, 0.3),
        (260.8, 62.4, 34.0, 20.0, 0.3),
        (360.3, 61.5, 34.0, 15.0, 0.3),
    ];
    let (w, h) = (420, 124);
    let mut scene = Scene::new(w, h);
    for (x, y, a, b, angle) in shapes {
        scene = scene.ellipse(&Ellipse::new(PixelCoord::new(x, y), a, b, angle), 180.0);
    }
    let data = scene.blur(1.0).render(6.0, 11);
    let view = ImageView::from_slice(&data, w, h).unwrap();
    let config =
        DetectCirclesConfig::for_radii([15, 18, 21, 24, 28, 32, 36]).polarity(Polarity::Bright);

    let (mut left, mut right) = (gray(&view), gray(&view));
    let circles = detect_circles(&view, &config).unwrap();
    let ellipses = detect_ellipses(&view, &config.into()).unwrap();
    println!("  {} circles, {} ellipses", circles.len(), ellipses.len());
    assert_eq!(ellipses.len(), shapes.len());
    for d in &circles {
        overlay_circle(&mut left, &d.hypothesis, FOUND);
    }
    for d in &ellipses {
        overlay_ellipse(&mut right, &d.hypothesis, FOUND);
    }
    side_by_side(&[left, right])
}

/// Votes of a dense ring pattern seen at 69°: for circles, and for tilted circles.
fn tilt() -> DiagnosticImage {
    const RATIO: f32 = 0.35;
    let board = EllipseScene::board(RATIO, &mut Noise::new(7919));
    let (w, h) = (board.scene.w, board.scene.h);
    let data = board.scene.blur(0.8).render(4.0, 1);
    let view = ImageView::from_slice(&data, w, h).unwrap();
    let mut config = DetectEllipsesConfig::from(
        DetectCirclesConfig::for_radii(8..=13)
            .polarity(Polarity::Dark)
            .proposer(Proposer::RsdFused)
            .min_score(0.7),
    );
    let mut panels = vec![gray(&view)];
    for tilts in [vec![], Tilt::all_directions(0.45, 6)] {
        config.tilts = tilts;
        let (found, evidence) = detect_ellipses_with_diagnostics(&view, &config).unwrap();
        println!("  {} of {} rings", found.len(), board.targets.len());
        let votes = evidence.response.response();
        panels.push(response_heatmap(votes, Colormap::Magma));
        if !config.tilts.is_empty() {
            let mut image = gray(&view);
            for d in &found {
                overlay_ellipse(&mut image, &d.hypothesis, FOUND);
            }
            panels.push(image);
        }
    }
    side_by_side(&panels)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../book/src/img");
    std::fs::create_dir_all(&out)?;
    for (name, figure) in [
        ("pipeline", pipeline()),
        ("voting", voting()),
        ("scoring", scoring()),
        ("ellipses", ellipses()),
        ("tilt", tilt()),
    ] {
        save_diagnostic(&figure, out.join(format!("{name}.png")))?;
    }
    Ok(())
}
