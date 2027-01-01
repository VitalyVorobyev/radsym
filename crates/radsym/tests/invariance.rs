//! Properties that hold for any image: the same input gives the same output, and a
//! shifted or mirrored image gives shifted or mirrored detections.

use radsym::{CircleDetection, DetectCirclesConfig, ImageView, Polarity, Proposer, detect_circles};

#[path = "support/scene.rs"]
mod scene;
use scene::{Noise, Scene};

const SIZE: usize = 160;

/// A few discs at random places, clear of each other and of the border, with noise.
fn random_scene(seed: u32) -> Vec<u8> {
    let mut rng = Noise::new(seed);
    (0..16).for_each(|_| {
        rng.uniform();
    });
    let mut scene = Scene::new(SIZE, SIZE);
    for (x, y) in [(45.0, 45.0), (112.0, 50.0), (50.0, 110.0), (115.0, 115.0)] {
        let (dx, dy) = (6.0 * rng.uniform(), 6.0 * rng.uniform());
        let radius = 9.0 + 7.0 * rng.uniform();
        scene = scene.disc(x + dx, y + dy, radius, 180.0);
    }
    scene.render(6.0, seed)
}

fn detect(data: &[u8], size: usize, proposer: Proposer) -> Vec<CircleDetection> {
    let image = ImageView::from_slice(data, size, size).unwrap();
    let config = DetectCirclesConfig::for_radii(8..=17)
        .polarity(Polarity::Bright)
        .proposer(proposer);
    detect_circles(&image, &config).unwrap()
}

/// The detections as (x, y, radius), sorted by `x`.
fn shapes(found: &[CircleDetection]) -> Vec<(f32, f32, f32)> {
    let mut shapes: Vec<_> = found
        .iter()
        .map(|d| {
            let c = d.hypothesis;
            (c.center.x, c.center.y, c.radius)
        })
        .collect();
    shapes.sort_by(|a, b| a.0.total_cmp(&b.0));
    shapes
}

fn assert_same_shapes(expected: &[(f32, f32, f32)], actual: &[(f32, f32, f32)], what: &str) {
    assert_eq!(expected.len(), actual.len(), "{what}");
    for (e, a) in expected.iter().zip(actual) {
        let difference = (e.0 - a.0)
            .abs()
            .max((e.1 - a.1).abs())
            .max((e.2 - a.2).abs());
        assert!(
            difference < 0.01,
            "{what}: {e:?} became {a:?} ({difference})"
        );
    }
}

fn for_each_case(check: impl Fn(&[u8], Proposer, &[CircleDetection], &str)) {
    for proposer in [Proposer::Frst, Proposer::RsdFused] {
        for seed in 1..=8 {
            let data = random_scene(seed);
            let found = detect(&data, SIZE, proposer);
            assert_eq!(found.len(), 4, "{proposer:?}, seed {seed}");
            check(
                &data,
                proposer,
                &found,
                &format!("{proposer:?}, seed {seed}"),
            );
        }
    }
}

#[test]
fn detection_is_deterministic_and_ordered_by_score() {
    for_each_case(|data, proposer, found, what| {
        let again = detect(data, SIZE, proposer);
        assert_eq!(format!("{found:?}"), format!("{again:?}"), "{what}");
        assert!(
            found.is_sorted_by(|a, b| a.score.total >= b.score.total),
            "{what}"
        );
    });
}

#[test]
fn shifting_the_image_shifts_the_detections() {
    let (dx, dy) = (13, 7);
    let size = SIZE + 20;
    for_each_case(|data, proposer, found, what| {
        // Continue the border pixels, so that no new edge appears.
        let shifted: Vec<u8> = (0..size * size)
            .map(|i| {
                let x = (i % size).saturating_sub(dx).min(SIZE - 1);
                let y = (i / size).saturating_sub(dy).min(SIZE - 1);
                data[y * SIZE + x]
            })
            .collect();
        let expected: Vec<_> = shapes(found)
            .iter()
            .map(|&(x, y, r)| (x + dx as f32, y + dy as f32, r))
            .collect();
        assert_same_shapes(&expected, &shapes(&detect(&shifted, size, proposer)), what);
    });
}

#[test]
fn mirroring_the_image_mirrors_the_detections() {
    let last = (SIZE - 1) as f32;
    for_each_case(|data, proposer, found, what| {
        let mirror = |source: &dyn Fn(usize, usize) -> usize| -> Vec<u8> {
            (0..SIZE * SIZE)
                .map(|i| data[source(i % SIZE, i / SIZE)])
                .collect()
        };
        let flipped = mirror(&|x, y| y * SIZE + SIZE - 1 - x);
        let mut expected: Vec<_> = shapes(found)
            .iter()
            .map(|&(x, y, r)| (last - x, y, r))
            .collect();
        expected.reverse();
        assert_same_shapes(&expected, &shapes(&detect(&flipped, SIZE, proposer)), what);

        let transposed = mirror(&|x, y| x * SIZE + y);
        let mut expected: Vec<_> = shapes(found).iter().map(|&(x, y, r)| (y, x, r)).collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_same_shapes(
            &expected,
            &shapes(&detect(&transposed, SIZE, proposer)),
            what,
        );
    });
}

/// The fits of `detect_ellipses` run in parallel, its output does not show it.
#[cfg(feature = "rayon")]
#[test]
fn ellipses_do_not_depend_on_the_thread_count() {
    use radsym::{DetectEllipsesConfig, Tilt, detect_ellipses};

    let data = random_scene(3);
    let image = ImageView::from_slice(&data, SIZE, SIZE).unwrap();
    let search = DetectCirclesConfig::for_radii(8..=24).proposer(Proposer::RsdFused);
    let mut config = DetectEllipsesConfig::from(search);
    config.tilts = Tilt::all_directions(0.5, 3);
    let with = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| format!("{:?}", detect_ellipses(&image, &config).unwrap()))
    };
    let one = with(1);
    assert!(one.contains("Converged"));
    for threads in [2, 8] {
        assert_eq!(one, with(threads), "{threads} threads");
    }
}
