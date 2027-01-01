//! Every configuration field rejects the values the algorithms cannot handle,
//! NaN and unbounded counts included.

use radsym::*;

/// Asserts that the default config is valid, and invalid after each change.
macro_rules! rejects {
    ($config:ty: $($($field:ident).+ = $value:expr),+ $(,)?) => {
        <$config>::default().validate().unwrap();
        $({
            let mut config = <$config>::default();
            config.$($field).+ = $value;
            assert!(
                config.validate().is_err(),
                "{}: {} = {} was accepted",
                stringify!($config), stringify!($($field).+), stringify!($value),
            );
        })+
    };
}

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;
const HUGE: usize = usize::MAX;

#[test]
fn proposal_configs() {
    rejects!(NmsConfig: radius = 0, radius = HUGE, threshold = NAN, threshold = -1.0,
        max_detections = 0);
    rejects!(FrstConfig: radii = vec![], radii = vec![0], alpha = NAN, alpha = -1.0,
        gradient_threshold = NAN, gradient_threshold = -1.0,
        smoothing_factor = NAN, smoothing_factor = 0.0, smoothing_factor = INF);
    rejects!(RsdConfig: radii = vec![], radii = vec![0],
        gradient_threshold = NAN, gradient_threshold = -1.0,
        smoothing_factor = NAN, smoothing_factor = 0.0, smoothing_factor = INF);
    rejects!(HomographyRerankConfig: min_radius = NAN, min_radius = 0.0, max_radius = NAN,
        radius_step = NAN, radius_step = 0.0, advanced.ray_count = 0, advanced.ray_count = HUGE,
        advanced.radial_search_inner = NAN, advanced.radial_search_outer = NAN,
        advanced.radial_search_outer = 0.5, advanced.size_prior_sigma = NAN,
        advanced.center_prior_sigma_fraction = NAN);

    let bands = |smoothing, threshold| {
        RsdBandsConfig::new(
            vec![RsdBand::new(vec![3, 5], smoothing)],
            threshold,
            Polarity::Both,
        )
    };
    bands(0.5, 0.0).validate().unwrap();
    for (smoothing, threshold) in [(NAN, 0.0), (INF, 0.0), (0.5, NAN), (0.5, -1.0)] {
        assert!(bands(smoothing, threshold).validate().is_err());
    }
}

#[test]
fn scoring_and_refinement_configs() {
    rejects!(ScoringConfig: num_angular_samples = 3, num_angular_samples = HUGE,
        annulus_margin = NAN, annulus_margin = 0.0, annulus_margin = 1.5,
        min_samples = 0, min_samples = HUGE);
    rejects!(RadialCenterConfig: patch_radius = 0, patch_radius = HUGE,
        gradient_threshold = NAN, gradient_threshold = -1.0);
    rejects!(CircleRefineConfig: max_iterations = 0, max_iterations = HUGE,
        convergence_tol = NAN, convergence_tol = 0.0, max_center_drift = NAN,
        advanced.annulus_margin = NAN, advanced.gradient_threshold = NAN,
        advanced.num_angular_samples = 0, advanced.num_angular_samples = HUGE);
    rejects!(EllipseRefineConfig: max_iterations = 0, max_iterations = HUGE,
        convergence_tol = NAN, max_center_shift_fraction = NAN, max_axis_ratio = NAN,
        max_axis_ratio = 0.5, advanced.radial_center.patch_radius = 0,
        advanced.ray_count = 0, advanced.ray_count = HUGE, advanced.radial_search_inner = NAN,
        advanced.radial_search_outer = 0.5, advanced.normal_search_half_width = NAN,
        advanced.min_inlier_coverage = NAN, advanced.min_inlier_coverage = 2.0);
    rejects!(HomographyEllipseRefineConfig: max_iterations = 0, max_iterations = HUGE,
        convergence_tol = NAN, max_center_shift_fraction = NAN, max_radius_change_fraction = NAN,
        advanced.radial_center.patch_radius = 0, advanced.ray_count = 0, advanced.ray_count = HUGE,
        advanced.radial_search_inner = NAN, advanced.radial_search_outer = 0.5,
        advanced.normal_search_half_width = NAN, advanced.min_inlier_coverage = NAN);
}

#[test]
fn detection_config_checks_every_stage() {
    rejects!(DetectCirclesConfig: radii = vec![], radii = vec![0], radius_hint = NAN,
        radius_hint = 0.0, min_score = NAN, min_score = 1.5, advanced.frst.alpha = NAN,
        advanced.nms.radius = 0, advanced.scoring.min_samples = 0,
        advanced.refinement.max_iterations = 0);
    rejects!(DetectEllipsesConfig: search.radii = vec![], refinement.max_axis_ratio = NAN,
        tilts = vec![Tilt::new(0.5, 0.0)]);

    // Tilts need the fused proposer, and have to be valid themselves.
    let mut config = DetectEllipsesConfig::default();
    config.search.proposer = Proposer::RsdFused;
    config.tilts = Tilt::all_directions(0.5, 4);
    config.validate().unwrap();
    config.tilts.push(Tilt::new(0.0, 0.0));
    assert!(config.validate().is_err());
}
