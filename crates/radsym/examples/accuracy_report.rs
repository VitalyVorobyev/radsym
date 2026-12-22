//! Accuracy of the refinement algorithms against exact ground truth.
//!
//! Renders discs, ellipses and discs seen through a homography at random
//! subpixel positions, refines each from a wrong start, and prints Markdown
//! tables of the errors. `book/src/accuracy.md` holds the output.
//!
//! ```sh
//! cargo run --release -p radsym --example accuracy_report
//! ```

use radsym::{
    Circle, CircleRefineConfig, Ellipse, EllipseRefineConfig, GradientField, Homography,
    HomographyEllipseRefineConfig, ImageView, PixelCoord, rectified_circle_to_image_ellipse,
    refine_circle, refine_ellipse, refine_ellipse_homography, sobel_gradient,
};

#[path = "../tests/support/scene.rs"]
mod scene;

use scene::{BACKGROUND, Noise, Scene};

/// Targets per table row.
const TRIALS: u32 = 200;
/// Grey-level step of the targets.
const CONTRAST: f32 = 100.0;

/// A refined shape: center, then mean radius or the two axes.
struct Estimate {
    center: PixelCoord,
    axes: [f32; 2],
}

struct Row {
    radius: f32,
    noise: f32,
    blur: f32,
}

const ROWS: [Row; 9] = [
    row(8.0, 2.0, 0.7),
    row(12.0, 2.0, 0.7),
    row(20.0, 2.0, 0.7),
    row(40.0, 2.0, 0.7),
    row(20.0, 0.0, 0.7),
    row(20.0, 10.0, 0.7),
    row(20.0, 20.0, 0.7),
    row(20.0, 2.0, 0.0),
    row(20.0, 2.0, 2.0),
];

const fn row(radius: f32, noise: f32, blur: f32) -> Row {
    Row {
        radius,
        noise,
        blur,
    }
}

fn quantile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    values.sort_by(f32::total_cmp);
    values[((values.len() - 1) as f32 * q).round() as usize]
}

/// Run one algorithm over all rows. `truth` draws a target, `refine` returns
/// `None` if the algorithm did not converge.
fn table(
    title: &str,
    truth: impl Fn(&mut Noise, f32) -> Ellipse,
    refine: impl Fn(&GradientField, &Ellipse, &mut Noise) -> Option<Estimate>,
) {
    println!("### {title}\n");
    println!(
        "| Radius | Noise | Blur | Center, median | Center, 95% | Axes, bias | Axes, 95% | Found |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    for Row {
        radius,
        noise,
        blur,
    } in ROWS
    {
        let (mut centers, mut axes, mut abs_axes) = (Vec::new(), Vec::new(), Vec::new());
        for seed in 0..TRIALS {
            let mut rng = Noise::new(seed + 1);
            // The first few outputs of xorshift are correlated with the seed.
            for _ in 0..16 {
                let _ = rng.uniform();
            }
            let target = truth(&mut rng, radius);
            let size = (3.4 * radius) as usize + 32;
            let data = Scene::new(size, size)
                .ellipse(&target, BACKGROUND + CONTRAST)
                .blur(blur)
                .render(noise, seed + 1);
            let image = ImageView::from_slice(&data, size, size).unwrap();
            let gradient = sobel_gradient(&image).unwrap();
            if let Some(found) = refine(&gradient, &target, &mut rng) {
                let (dx, dy) = (
                    found.center.x - target.center.x,
                    found.center.y - target.center.y,
                );
                centers.push(dx.hypot(dy));
                axes.push(found.axes[0] - target.semi_major);
                axes.push(found.axes[1] - target.semi_minor);
            }
        }
        abs_axes.extend(axes.iter().map(|e| e.abs()));
        println!(
            "| {radius} | {noise} | {blur} | {:.3} | {:.3} | {:+.3} | {:.3} | {}% |",
            quantile(&mut centers, 0.5),
            quantile(&mut centers, 0.95),
            axes.iter().sum::<f32>() / axes.len().max(1) as f32,
            quantile(&mut abs_axes, 0.95),
            100 * centers.len() / TRIALS as usize,
        );
    }
    println!();
}

/// A center at a random subpixel position near the middle of the image.
fn position(rng: &mut Noise, radius: f32) -> PixelCoord {
    let mid = ((3.4 * radius) as usize + 32) as f32 / 2.0;
    PixelCoord::new(mid + rng.uniform() - 0.5, mid + rng.uniform() - 0.5)
}

/// A start that is off by up to 10% of the radius in position and size.
fn start(target: &Ellipse, rng: &mut Noise) -> Circle {
    let r = target.mean_radius();
    let mut off = |scale: f32| scale * r * (2.0 * rng.uniform() - 1.0);
    let center = PixelCoord::new(target.center.x + off(0.07), target.center.y + off(0.07));
    Circle::new(center, r + off(0.1))
}

fn main() {
    let disc = |rng: &mut Noise, r: f32| Ellipse::new(position(rng, r), r, r, 0.0);

    table("Circle (`refine_circle`)", disc, |gradient, target, rng| {
        let config = CircleRefineConfig::default();
        let result = refine_circle(gradient, &start(target, rng), &config).unwrap();
        result.converged().then_some(Estimate {
            center: result.hypothesis.center,
            axes: [result.hypothesis.radius; 2],
        })
    });

    let ellipse = |rng: &mut Noise, r: f32| {
        let angle = std::f32::consts::PI * (rng.uniform() - 0.5);
        Ellipse::new(position(rng, r), r, 0.7 * r, angle)
    };
    table(
        "Ellipse with aspect ratio 0.7 (`refine_ellipse`)",
        ellipse,
        |gradient, target, rng| {
            let config = EllipseRefineConfig::default();
            let result = refine_ellipse(gradient, &start(target, rng).into(), &config).unwrap();
            result.converged().then_some(Estimate {
                center: result.hypothesis.center,
                axes: [result.hypothesis.semi_major, result.hypothesis.semi_minor],
            })
        },
    );

    // Perspective view of a plane, scaled so that a circle keeps its size.
    let plane = |r: f32| {
        let mid = ((3.4 * r) as usize + 32) as f32 / 2.0;
        let k = 0.1 / r;
        // image = mid + (x, 0.75 y) / (1 + k y), with (x, y) relative to mid.
        let to_image = Homography::new([
            [1.0, mid * k, -mid * mid * k],
            [0.0, 0.75 + mid * k, 0.25 * mid - mid * mid * k],
            [0.0, k, 1.0 - k * mid],
        ])
        .unwrap();
        // `Homography` maps from the image to the plane.
        let m = to_image.inverse_matrix();
        Homography::new([0, 1, 2].map(|i| [0, 1, 2].map(|j| m[(i, j)]))).unwrap()
    };
    table(
        "Circle under a known homography (`refine_ellipse_homography`)",
        |rng, r| {
            let circle = Circle::new(position(rng, r), r);
            rectified_circle_to_image_ellipse(&plane(r), &circle).unwrap()
        },
        |gradient, target, rng| {
            let size = gradient.width() as f32;
            let r = (0..ROWS.len())
                .map(|i| ROWS[i].radius)
                .find(|r| ((3.4 * r) as usize + 32) as f32 == size)
                .unwrap();
            let config = HomographyEllipseRefineConfig::default();
            let seed = start(target, rng).into();
            let result = refine_ellipse_homography(gradient, &seed, &plane(r), &config).unwrap();
            let e = result.image_ellipse;
            (result.status == radsym::RefinementStatus::Converged).then_some(Estimate {
                center: e.center,
                axes: [e.semi_major, e.semi_minor],
            })
        },
    );
}
