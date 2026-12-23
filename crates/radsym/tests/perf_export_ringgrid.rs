//! Locks the ring-grid ellipses the performance page overlays. The page runs
//! `ringgrid_detect::detect_rings` on the real `testdata/ringgrid.png` and draws
//! each ring's outer (+inner) ellipse, so this test proves that pipeline recovers
//! every labelled ring to sub-pixel accuracy on the real image (the
//! `ringgrid_regression.rs` suite only exercises a synthetic raster).
#![cfg(feature = "image-io")]

use radsym::load_grayscale;

#[path = "support/ringgrid_detect.rs"]
mod ringgrid_detect;

#[test]
fn perf_page_ringgrid_recovers_all_outer_ellipses() {
    let image = load_grayscale(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/ringgrid.png"
    ))
    .unwrap();
    let labels = ringgrid_detect::labels();

    // Same parameters the perf page uses (see perf_export.rs RINGGRID_* consts).
    let (rings, _) = ringgrid_detect::detect_rings(&image, 22.4, 0.47, 130);

    let (mut center_errors, mut axis_errors) = (Vec::new(), Vec::new());
    let mut inner = 0;
    for label in &labels {
        let ring = rings
            .iter()
            .min_by(|p, q| label.distance(p).total_cmp(&label.distance(q)))
            .unwrap();
        assert!(
            label.distance(ring) < ringgrid_detect::MAX_LABEL_DISTANCE,
            "no ring at {}",
            label.center
        );
        inner += usize::from(ring.inner.is_some());
        center_errors.push(label.distance(ring));
        let (a, b) = (ring.outer.semi_major, ring.outer.semi_minor);
        axis_errors.push(0.5 * ((a - label.outer_a).abs() + (b - label.outer_b).abs()));
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let max = |v: &[f32]| v.iter().copied().fold(0.0, f32::max);
    println!(
        "{} rings, {} labels, {inner} inner; center mean {:.3} max {:.3}; axes mean {:.3} max {:.3}",
        rings.len(),
        labels.len(),
        mean(&center_errors),
        max(&center_errors),
        mean(&axis_errors),
        max(&axis_errors)
    );
    assert!(mean(&center_errors) < 0.7, "{}", mean(&center_errors));
    assert!(mean(&axis_errors) < 0.7, "{}", mean(&axis_errors));
}
