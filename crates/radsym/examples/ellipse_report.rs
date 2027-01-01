//! How well `detect_ellipses` finds circles seen at an angle.
//!
//! Renders scenes with exact ground truth and prints, per scene, axis ratio and
//! voting algorithm: the share of targets with a proposal near the center, the share
//! detected, false detections per image, and the errors of the detections. The tables
//! of `docs/performance.md` come from here.
//!
//! ```sh
//! cargo run --release -p radsym --example ellipse_report [noise] [scene]
//! ```

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use radsym::{
    DetectCirclesConfig, DetectEllipsesConfig, Ellipse, ImageView, Polarity, Proposer, Tilt,
    detect_ellipses_with_diagnostics,
};

#[path = "../tests/support/scene.rs"]
mod scene;

use scene::{EllipseScene, Noise, same_outline};

const RATIOS: [f32; 7] = [1.0, 0.8, 0.6, 0.5, 0.4, 0.35, 0.3];

type MakeScene = fn(f32, &mut Noise) -> EllipseScene;

/// Name, generator, polarity of the targets, and number of images.
const SCENES: [(&str, MakeScene, Polarity, u32); 7] = [
    (
        "separate",
        |q, rng| EllipseScene::clutter(q, (10.0, 30.0), rng),
        Polarity::Bright,
        12,
    ),
    (
        "wide",
        |q, rng| EllipseScene::clutter(q, (8.0, 80.0), rng),
        Polarity::Bright,
        5,
    ),
    ("concentric", EllipseScene::concentric, Polarity::Bright, 10),
    ("board", EllipseScene::board, Polarity::Dark, 5),
    ("board-both", EllipseScene::board, Polarity::Both, 5),
    (
        "blur 3",
        |q, rng| EllipseScene::blurred_board(q, 3.0, rng),
        Polarity::Dark,
        5,
    ),
    (
        "blur 5",
        |q, rng| EllipseScene::blurred_board(q, 5.0, rng),
        Polarity::Dark,
        5,
    ),
];

#[derive(Default)]
struct Tally {
    targets: usize,
    proposed: usize,
    found: usize,
    wrong: usize,
    center: Vec<f32>,
    axes: Vec<f32>,
}

impl Tally {
    fn row(mut self, images: u32) -> String {
        let share = |n: usize| n as f32 / self.targets as f32;
        format!(
            "| {:.3} | {:.3} | {:.2} | {:.3} / {:.3} | {:.3} / {:.3} |",
            share(self.proposed),
            share(self.found),
            self.wrong as f32 / images as f32,
            quantile(&mut self.center, 0.5),
            quantile(&mut self.center, 0.95),
            quantile(&mut self.axes, 0.5),
            quantile(&mut self.axes, 0.95),
        )
    }
}

fn quantile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    values.sort_by(f32::total_cmp);
    values[((values.len() - 1) as f32 * q).round() as usize]
}

fn axis_error(found: &Ellipse, truth: &Ellipse) -> f32 {
    let major = (found.semi_major - truth.semi_major).abs();
    major.max((found.semi_minor - truth.semi_minor).abs())
}

fn run(
    make: MakeScene,
    polarity: Polarity,
    seeds: u32,
    ratio: f32,
    noise: f32,
    setup: Setup,
) -> Tally {
    let mut tally = Tally::default();
    for seed in 1..=seeds {
        let mut rng = Noise::new(seed);
        (0..16).for_each(|_| {
            rng.uniform();
        });
        let truth = make(ratio, &mut rng);
        let radii = truth.radii(ratio);
        let EllipseScene {
            scene,
            targets,
            others,
            ..
        } = truth;
        let (w, h) = (scene.w, scene.h);
        let data = scene.blur(0.8).render(noise, seed);
        let image = ImageView::from_slice(&data, w, h).unwrap();
        // A rectangle scores about 0.6.
        let search = DetectCirclesConfig::for_radii(radii)
            .polarity(polarity)
            .min_score(0.7);
        let config = setup(search);
        let (found, diagnostics) = detect_ellipses_with_diagnostics(&image, &config).unwrap();

        tally.targets += targets.len();
        for t in &targets {
            let near = 0.3 * t.semi_minor;
            let mut seeds = diagnostics.proposals.iter().map(|p| p.seed.position);
            tally.proposed += usize::from(seeds.any(|p| (p - t.center).norm() < near.max(2.0)));
            if let Some(d) = found.iter().find(|d| same_outline(&d.hypothesis, t)) {
                tally.found += 1;
                tally.center.push((d.hypothesis.center - t.center).norm());
                tally.axes.push(axis_error(&d.hypothesis, t));
            }
        }
        let real = |e: &Ellipse| targets.iter().chain(&others).any(|t| same_outline(e, t));
        tally.wrong += found.iter().filter(|d| !real(&d.hypothesis)).count();
    }
    tally
}

type Setup = fn(DetectCirclesConfig) -> DetectEllipsesConfig;

fn fused(search: DetectCirclesConfig, max_axis_ratio: f32) -> DetectEllipsesConfig {
    let mut config: DetectEllipsesConfig = search.proposer(Proposer::RsdFused).into();
    config.refinement.max_axis_ratio = max_axis_ratio;
    config
}

const SETUPS: [(&str, Setup); 4] = [
    ("frst", |c| c.proposer(Proposer::Frst).into()),
    ("fused", |c| c.proposer(Proposer::RsdFused).into()),
    ("fused, limit 4", |c| fused(c, 4.0)),
    ("7 tilts, limit 4", |c| {
        let mut config = fused(c, 4.0);
        config.tilts = Tilt::all_directions(0.45, 6);
        config
    }),
];

fn main() {
    let mut args = std::env::args().skip(1);
    let noise: f32 = args.next().map_or(6.0, |a| a.parse().expect("noise level"));
    let only = args.next();
    println!("Noise {noise}.\n");
    println!(
        "| scene | ratio | voting | proposed | found | false/image | center 50% / 95% | axes 50% / 95% |"
    );
    println!("|---|---:|---|---:|---:|---:|---:|---:|");

    let mut cells = Vec::new();
    for scene in &SCENES {
        if only.as_ref().is_none_or(|o| o == scene.0) {
            cells.extend(
                RATIOS
                    .iter()
                    .flat_map(|q| SETUPS.iter().map(move |s| (scene, *q, s))),
            );
        }
    }
    // Workers take the next cell; the rows are printed in order.
    let next = AtomicUsize::new(0);
    let rows: Vec<OnceLock<String>> = cells.iter().map(|_| OnceLock::new()).collect();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                while let Some(cell) = cells.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (&(name, make, polarity, seeds), ratio, (label, setup)) = *cell;
                    let i = cells.iter().position(|c| std::ptr::eq(c, cell)).unwrap();
                    let t = run(make, polarity, seeds, ratio, noise, *setup);
                    rows[i]
                        .set(format!("| {name} | {ratio} | {label} {}", t.row(seeds)))
                        .unwrap();
                }
            });
        }
    });
    for row in &rows {
        println!("{}", row.get().unwrap());
    }
}
