//! Locks the surface-hole ellipses that the performance page
//! (`examples/perf_export.rs`) overlays: exactly the target hole and the two
//! distractors of `CASES[0]`, all with subpixel accuracy.

#[path = "support/surf_hole_synthetic.rs"]
mod surf_hole_synthetic;

use surf_hole_synthetic::{CASES, DEFAULT_PYRAMID_LEVEL, detect_all_ellipses, render_case};

#[test]
fn perf_page_surf_overlay_matches_all_three_ellipses() {
    let case = CASES[0]; // the exact case perf_export publishes as "surf-hole".
    let (detection, _) = detect_all_ellipses(&render_case(&case), DEFAULT_PYRAMID_LEVEL).unwrap();
    assert_eq!(detection.ellipses.len(), 1 + case.distractors.len());

    for truth in std::iter::once(&case.target).chain(case.distractors) {
        let distance = |e: &radsym::Ellipse| (e.center - truth.center).norm();
        let found = detection
            .ellipses
            .iter()
            .map(|e| e.image_ellipse)
            .min_by(|p, q| distance(p).total_cmp(&distance(q)))
            .unwrap();
        println!("{truth:?}\n  -> {found:?}");
        assert!(distance(&found) < 0.5, "center: {found:?}, not {truth:?}");
        assert!(
            (found.semi_major - truth.semi_major).abs() < 0.5
                && (found.semi_minor - truth.semi_minor).abs() < 0.5,
            "axes: {found:?}, not {truth:?}"
        );
    }
}
