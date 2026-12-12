//! How far `rsd_response_fused_bands` is from one `rsd_response_fused` per band.
//!
//! Runs the 16 radius bands of ringgrid's adaptive detection (scale probe + 15
//! tiers on a 720×540 capture) on an image, both ways, and reports per band the
//! largest absolute and relative difference of the response maps and whether
//! the proposals ringgrid extracts from them (NMS + distance suppression with
//! that tier's `min_distance` and `min_vote_frac`) change.
//!
//! ```sh
//! cargo run -p radsym --release --example fused_bands_diff --features image-io -- testdata/ringgrid.png
//! ```

use radsym::{
    NmsConfig, Polarity, Proposal, ResponseMap, RsdBand, RsdBandsConfig, RsdConfig,
    extract_proposals, load_grayscale, rsd_response_fused, rsd_response_fused_bands,
    scharr_gradient, suppress_proposals_by_distance,
};

/// `(r_lo, r_hi, min_distance, min_vote_frac)` of each pass (ringgrid PR #147).
const PASSES: [(u32, u32, f32, f32); 16] = [
    (2, 100, 4.0, 0.05),
    (5, 24, 24.5, 0.1),
    (4, 27, 17.2, 0.1),
    (8, 64, 44.2, 0.1),
    (2, 15, 9.8, 0.1),
    (5, 38, 24.5, 0.1),
    (11, 84, 61.3, 0.1),
    (24, 142, 135.0, 0.1),
    (4, 42, 17.2, 0.1),
    (4, 51, 17.2, 0.1),
    (4, 64, 22.1, 0.1),
    (4, 77, 19.6, 0.1),
    (3, 77, 12.3, 0.1),
    (4, 90, 17.2, 0.1),
    (5, 90, 24.5, 0.1),
    (2, 142, 9.8, 0.1),
];

/// ringgrid's proposal extraction from a response map.
fn proposals(response: &ResponseMap, min_distance: f32, min_vote_frac: f32) -> Vec<Proposal> {
    let max = response
        .response()
        .data()
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let mut nms = NmsConfig::default();
    nms.radius = (min_distance as usize).clamp(1, 10);
    nms.threshold = min_vote_frac * max;
    nms.max_detections = 4096;
    let raw = extract_proposals(response, &nms, Polarity::Both);
    suppress_proposals_by_distance(&raw, min_distance, 4096)
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "testdata/ringgrid.png".into());
    let image = load_grayscale(&path).unwrap();
    let gradient = scharr_gradient(&image.view()).unwrap();
    let threshold = 0.05 * gradient.max_magnitude();

    let bands = PASSES
        .iter()
        .map(|&(lo, hi, _, _)| RsdBand::new((lo..=hi).collect(), 0.5))
        .collect();
    let shared = rsd_response_fused_bands(
        &gradient,
        &RsdBandsConfig::new(bands, threshold, Polarity::Both),
    )
    .unwrap();

    println!("{path}");
    println!(
        "band       max|d|     max rel    peak       proposals  same positions  max |d score|"
    );
    let (mut worst_abs, mut worst_rel, mut changed) = (0.0f32, 0.0f32, 0);
    for (&(lo, hi, min_distance, min_vote_frac), banded) in PASSES.iter().zip(&shared) {
        let mut cfg = RsdConfig::default();
        cfg.radii = (lo..=hi).collect();
        cfg.gradient_threshold = threshold;
        cfg.polarity = Polarity::Both;
        cfg.smoothing_factor = 0.5;
        let single = rsd_response_fused(&gradient, &cfg).unwrap();

        let (a, b) = (single.response().data(), banded.response().data());
        let peak = a.iter().copied().fold(0.0f32, f32::max);
        let max_abs = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_rel = max_abs / peak;

        let pa = proposals(&single, min_distance, min_vote_frac);
        let pb = proposals(banded, min_distance, min_vote_frac);
        let same = pa.len() == pb.len()
            && pa
                .iter()
                .zip(&pb)
                .all(|(p, q)| p.seed.position == q.seed.position);
        let score_diff = pa
            .iter()
            .zip(&pb)
            .map(|(p, q)| (p.seed.score - q.seed.score).abs())
            .fold(0.0f32, f32::max);
        worst_abs = worst_abs.max(max_abs);
        worst_rel = worst_rel.max(max_rel);
        changed += usize::from(!same);
        println!(
            "{lo:>3}..={hi:<3}  {max_abs:9.3e}  {max_rel:9.3e}  {peak:9.1}  {:>4}/{:<4}  {same:<14}  {score_diff:9.3e}",
            pa.len(),
            pb.len(),
        );
    }
    println!(
        "worst: max|d| {worst_abs:.3e}, max rel {worst_rel:.3e}; bands whose proposals changed: {changed}/16"
    );
}
