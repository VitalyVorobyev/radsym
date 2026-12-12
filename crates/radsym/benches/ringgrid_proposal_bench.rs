#[cfg(feature = "image-io")]
use std::hint::black_box;
#[cfg(feature = "image-io")]
use std::path::PathBuf;

#[cfg(feature = "image-io")]
use criterion::{Criterion, criterion_group, criterion_main};

#[cfg(feature = "image-io")]
use radsym::core::gradient::sobel_gradient;
#[cfg(feature = "image-io")]
use radsym::core::nms::{NmsConfig, non_maximum_suppression};
#[cfg(feature = "image-io")]
use radsym::propose::extract::{ResponseMap, extract_proposals};
#[cfg(feature = "image-io")]
use radsym::propose::rsd::{
    RsdBand, RsdBandsConfig, RsdConfig, rsd_response, rsd_response_fused, rsd_response_fused_bands,
    rsd_response_single,
};
#[cfg(feature = "image-io")]
use radsym::{Polarity, load_grayscale, scharr_gradient};

#[cfg(feature = "image-io")]
struct BenchFixture {
    gradient: radsym::core::gradient::GradientField,
    response: ResponseMap,
    single_vote_only: RsdConfig,
    single_smoothed: RsdConfig,
    multi_vote_only: RsdConfig,
    multi_radius: RsdConfig,
    nms: NmsConfig,
}

#[cfg(feature = "image-io")]
fn ringgrid_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join("ringgrid.png")
}

/// The smallest-effort smoothing the config accepts: `smoothing_factor` must be > 0, and both
/// RSD paths skip the blur when `sigma = smoothing_factor * radius` is at most 0.5. At radius 22
/// (and median radius 22 for 18..=26) this gives sigma 0.44, so the "vote only" cases time the
/// voting pass alone.
#[cfg(feature = "image-io")]
const VOTE_ONLY_SMOOTHING: f32 = 0.02;

#[cfg(feature = "image-io")]
fn build_fixture() -> BenchFixture {
    let image = load_grayscale(ringgrid_path()).unwrap();
    let gradient = sobel_gradient(&image.view()).unwrap();

    let radii = vec![18, 20, 22, 24, 26];
    let mut single_vote_only = RsdConfig::default();
    single_vote_only.radii = vec![22];
    single_vote_only.gradient_threshold = 2.0;
    single_vote_only.polarity = Polarity::Dark;
    single_vote_only.smoothing_factor = VOTE_ONLY_SMOOTHING;
    let mut single_smoothed = RsdConfig::default();
    single_smoothed.radii = vec![22];
    single_smoothed.gradient_threshold = 2.0;
    single_smoothed.polarity = Polarity::Dark;
    single_smoothed.smoothing_factor = 0.5;
    let mut multi_vote_only = RsdConfig::default();
    multi_vote_only.radii = vec![18, 20, 22, 24, 26];
    multi_vote_only.gradient_threshold = 2.0;
    multi_vote_only.polarity = Polarity::Dark;
    multi_vote_only.smoothing_factor = VOTE_ONLY_SMOOTHING;
    let mut multi_radius = RsdConfig::default();
    multi_radius.radii = radii;
    multi_radius.gradient_threshold = 2.0;
    multi_radius.polarity = Polarity::Dark;
    multi_radius.smoothing_factor = 0.5;

    let response = rsd_response(&gradient, &multi_radius).unwrap();
    let mut nms = NmsConfig::default();
    nms.radius = 13;
    nms.threshold = 0.01;
    nms.max_detections = 256;

    BenchFixture {
        gradient,
        response,
        single_vote_only,
        single_smoothed,
        multi_vote_only,
        multi_radius,
        nms,
    }
}

#[cfg(feature = "image-io")]
fn bench_ringgrid_proposals(c: &mut Criterion) {
    let fixture = build_fixture();
    let mut group = c.benchmark_group("ringgrid_proposals");

    group.bench_function("rsd_single_vote_only_ringgrid_720x540_r22", |b| {
        b.iter(|| {
            rsd_response_single(
                black_box(&fixture.gradient),
                black_box(22),
                black_box(&fixture.single_vote_only),
            )
            .unwrap()
        })
    });

    group.bench_function("rsd_single_smoothed_ringgrid_720x540_r22", |b| {
        b.iter(|| {
            rsd_response_single(
                black_box(&fixture.gradient),
                black_box(22),
                black_box(&fixture.single_smoothed),
            )
            .unwrap()
        })
    });

    group.bench_function("rsd_multi_ringgrid_720x540_r18_26_n5", |b| {
        b.iter(|| {
            rsd_response(
                black_box(&fixture.gradient),
                black_box(&fixture.multi_radius),
            )
            .unwrap()
        })
    });

    group.bench_function("rsd_multi_vote_only_ringgrid_720x540_r18_26_n5", |b| {
        b.iter(|| {
            rsd_response(
                black_box(&fixture.gradient),
                black_box(&fixture.multi_vote_only),
            )
            .unwrap()
        })
    });

    group.bench_function("nms_ringgrid_720x540_r13", |b| {
        b.iter(|| {
            non_maximum_suppression(black_box(&fixture.response.view()), black_box(&fixture.nms))
        })
    });

    group.bench_function("extract_proposals_ringgrid_720x540_r13", |b| {
        b.iter(|| {
            extract_proposals(
                black_box(&fixture.response),
                black_box(&fixture.nms),
                black_box(Polarity::Dark),
            )
        })
    });

    group.finish();
}

/// The image the ringgrid-consumer benches run on: `RADSYM_BENCH_IMAGE` if set
/// (e.g. another 720×540 ringgrid capture), else `testdata/ringgrid.png`.
#[cfg(feature = "image-io")]
fn consumer_image_path() -> PathBuf {
    std::env::var_os("RADSYM_BENCH_IMAGE")
        .map(PathBuf::from)
        .unwrap_or_else(ringgrid_path)
}

/// Radius ranges of the 16 proposal passes ringgrid's `detect_adaptive` runs on
/// a 720×540 capture (scale probe + 15 tiers; ringgrid PR #147). 1052 radii in
/// total, 141 distinct (2..=142).
#[cfg(feature = "image-io")]
const ADAPTIVE_BANDS: [(u32, u32); 16] = [
    (2, 100),
    (5, 24),
    (4, 27),
    (8, 64),
    (2, 15),
    (5, 38),
    (11, 84),
    (24, 142),
    (4, 42),
    (4, 51),
    (4, 64),
    (4, 77),
    (3, 77),
    (4, 90),
    (5, 90),
    (2, 142),
];

/// ringgrid's proposal gradient: Scharr, voting threshold 5 % of the peak
/// magnitude, both polarities, smoothing factor 0.5.
#[cfg(feature = "image-io")]
fn consumer_config(
    gradient: &radsym::core::gradient::GradientField,
    lo: u32,
    hi: u32,
) -> RsdConfig {
    let mut c = RsdConfig::default();
    c.radii = (lo..=hi).collect();
    c.gradient_threshold = 0.05 * gradient.max_magnitude();
    c.polarity = Polarity::Both;
    c.smoothing_factor = 0.5;
    c
}

/// ringgrid's single-pass default (marker prior [14, 66] px → radii 4..=42)
/// and its 16-pass adaptive set, one `rsd_response_fused` per band vs one
/// `rsd_response_fused_bands` call. Run with `rayon` on and off, and with
/// `RAYON_NUM_THREADS=1`, to compare the sequential and parallel paths.
#[cfg(feature = "image-io")]
fn bench_ringgrid_consumer(c: &mut Criterion) {
    let image = load_grayscale(consumer_image_path()).unwrap();
    let gradient = scharr_gradient(&image.view()).unwrap();
    let single = consumer_config(&gradient, 4, 42);
    let bands: Vec<RsdConfig> = ADAPTIVE_BANDS
        .iter()
        .map(|&(lo, hi)| consumer_config(&gradient, lo, hi))
        .collect();
    let shared = RsdBandsConfig::new(
        bands
            .iter()
            .map(|cfg| RsdBand::new(cfg.radii.clone(), cfg.smoothing_factor))
            .collect(),
        single.gradient_threshold,
        Polarity::Both,
    );

    let mut group = c.benchmark_group("ringgrid_consumer");
    group.bench_function("fused_single_r4_42", |b| {
        b.iter(|| rsd_response_fused(black_box(&gradient), black_box(&single)).unwrap())
    });
    group.sample_size(20);
    group.bench_function("adaptive16_per_band_fused", |b| {
        b.iter(|| {
            bands
                .iter()
                .map(|cfg| rsd_response_fused(black_box(&gradient), cfg).unwrap())
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("adaptive16_shared_bands", |b| {
        b.iter(|| rsd_response_fused_bands(black_box(&gradient), black_box(&shared)).unwrap())
    });
    group.finish();
}

#[cfg(feature = "image-io")]
criterion_group!(benches, bench_ringgrid_proposals, bench_ringgrid_consumer);
#[cfg(feature = "image-io")]
criterion_main!(benches);

#[cfg(not(feature = "image-io"))]
fn main() {}
