//! Golden bit-patterns for the fused voting passes.
//!
//! Every build must reproduce these hashes bit for bit: with and without
//! `rayon`, with and without `unsafe-opt`, and for any rayon thread count
//! (`RAYON_NUM_THREADS`). The fused passes vote through fixed source-row
//! partitions summed in a fixed order, and the multi-band pass votes each
//! radius segment in one raster pass, so neither depends on the scheduling.
//!
//! The `RADSYM_0_4_4` hashes are what `rsd_response_fused` returned in radsym
//! 0.4.4 (one raster pass over all source rows). 0.5.0 sums the source-row
//! partitions separately, which changes the `f32` rounding; a single-band
//! `rsd_response_fused_bands` of at most 16 radii (one segment) is still one
//! raster pass and reproduces them.

use radsym::core::gradient::{GradientField, sobel_gradient};
use radsym::propose::rsd::{
    RsdBand, RsdBandsConfig, RsdConfig, rsd_response_fused, rsd_response_fused_bands,
};
use radsym::{ImageView, Polarity};

/// Deterministic test scene: a jittered grid of dark rings on a bright,
/// noisy background, non-square so row/column mix-ups show up.
fn scene(w: usize, h: usize) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % 21) as f32 - 10.0
    };
    let mut rings = Vec::new();
    let mut k = 0u32;
    for gy in 0..4 {
        for gx in 0..5 {
            k += 1;
            let cx = 25.0 + gx as f32 * 45.0 + (k % 3) as f32 * 1.3;
            let cy = 22.0 + gy as f32 * 42.0 + (k % 5) as f32 * 0.7;
            let r = 6.0 + (k % 7) as f32 * 2.5;
            rings.push((cx, cy, r));
        }
    }
    let mut data = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = 200.0;
            for &(cx, cy, r) in &rings {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                if (d - r).abs() < 2.0 {
                    v = 40.0;
                }
            }
            data[y * w + x] = (v + noise()).clamp(0.0, 255.0) as u8;
        }
    }
    data
}

fn gradient() -> GradientField {
    let (w, h) = (230, 175);
    let data = scene(w, h);
    sobel_gradient(&ImageView::from_slice(&data, w, h).unwrap()).unwrap()
}

/// FNV-1a over the IEEE-754 bit patterns.
fn hash(data: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in data {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn rsd(radii: Vec<u32>, thr: f32, polarity: Polarity, sf: f32) -> RsdConfig {
    let mut c = RsdConfig::default();
    c.radii = radii;
    c.gradient_threshold = thr;
    c.polarity = polarity;
    c.smoothing_factor = sf;
    c
}

fn rsd_cases() -> Vec<(&'static str, RsdConfig)> {
    vec![
        (
            "both_3_20_thr0",
            rsd((3..=20).collect(), 0.0, Polarity::Both, 0.5),
        ),
        (
            "bright_unsorted_dup",
            rsd(vec![9, 4, 4, 30, 12], 5.0, Polarity::Bright, 0.5),
        ),
        (
            "dark_2_60",
            rsd((2..=60).collect(), 10.0, Polarity::Dark, 0.5),
        ),
        // Radii far larger than the image: most votes fall outside.
        (
            "both_wide_400",
            rsd(vec![5, 90, 200, 400], 1.0, Polarity::Both, 0.3),
        ),
        (
            "both_vote_only",
            rsd((4..=16).collect(), 2.0, Polarity::Both, 0.02),
        ),
    ]
}

/// `rsd_response_fused` of each case in radsym 0.4.4.
const RADSYM_0_4_4: [(&str, u64); 5] = [
    ("both_3_20_thr0", 0xb74ceb4ea849241f),
    ("bright_unsorted_dup", 0x4391075b4a6f4978),
    ("dark_2_60", 0xffba985971f5a61b),
    ("both_wide_400", 0x05b281602fc989f1),
    ("both_vote_only", 0x37e0bd8db57154bd),
];

#[test]
fn rsd_fused_matches_recorded_bits() {
    let grad = gradient();
    let expected: &[(&str, u64)] = &[
        ("both_3_20_thr0", 0x8fcd117a16a557e9),
        ("bright_unsorted_dup", 0x1edd3de3ae60421d),
        ("dark_2_60", 0x1742e1a270d155b2),
        ("both_wide_400", 0xb8a5fa48187c497b),
        ("both_vote_only", 0xb4ff1974fb6e3fae),
    ];
    let mut failures = Vec::new();
    for ((name, cfg), (ename, want)) in rsd_cases().into_iter().zip(expected) {
        assert_eq!(name, *ename);
        let got = hash(rsd_response_fused(&grad, &cfg).unwrap().response().data());
        println!("(\"{name}\", {got:#018x}),");
        if got != *want {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "hash mismatch: {failures:?}");
}

/// The hash is the one of `frst_response_fused`, which 0.8.0 removed as a duplicate.
#[test]
fn rsd_fused_replaces_the_fused_frst() {
    let grad = gradient();
    let mut cfg = RsdConfig::default();
    cfg.radii = (3..=24).collect();
    cfg.gradient_threshold = 3.0;
    cfg.polarity = Polarity::Both;
    let got = hash(rsd_response_fused(&grad, &cfg).unwrap().response().data());
    println!("fused {got:#018x}");
    assert_eq!(got, 0x3b61dc85d82cfc19);
}

/// One band of at most 16 radii is one segment, voted in one raster pass:
/// the 0.4.4 `rsd_response_fused` bits.
#[test]
fn single_segment_band_reproduces_radsym_0_4_4() {
    let grad = gradient();
    let mut checked = 0;
    for ((name, cfg), (ename, want)) in rsd_cases().into_iter().zip(RADSYM_0_4_4) {
        assert_eq!(name, ename);
        let mut radii = cfg.radii.clone();
        radii.sort_unstable();
        radii.dedup();
        if radii != cfg.radii || radii.len() > 16 {
            continue; // not strictly increasing, or more than one segment
        }
        checked += 1;
        let config = RsdBandsConfig::new(
            vec![RsdBand::new(radii, cfg.smoothing_factor)],
            cfg.gradient_threshold,
            cfg.polarity,
        );
        let got = rsd_response_fused_bands(&grad, &config).unwrap();
        assert_eq!(hash(got[0].response().data()), want, "{name}");
    }
    assert_eq!(checked, 2);
}

#[test]
fn rsd_fused_bands_match_recorded_bits() {
    let grad = gradient();
    let bands = vec![
        RsdBand::new((2..=60).collect(), 0.5),
        RsdBand::new((5..=24).collect(), 0.5),
        RsdBand::new((4..=27).collect(), 0.5),
        RsdBand::new((8..=40).collect(), 0.3),
        RsdBand::new(vec![3, 6, 9, 12], 0.5),
    ];
    let mut config = RsdBandsConfig::new(bands, 3.0, Polarity::Both);
    let expected: [u64; 5] = [
        0x0752dd3059b0ca13,
        0x252d860eceb6e0c0,
        0x0c5773f82954693a,
        0x481dc36734ad02a5,
        0xc1a503cd9410e063,
    ];
    for budget in [usize::MAX, 1] {
        config.scratch_budget_bytes = budget;
        let got: Vec<u64> = rsd_response_fused_bands(&grad, &config)
            .unwrap()
            .iter()
            .map(|m| hash(m.response().data()))
            .collect();
        println!("{got:#018x?}");
        assert_eq!(got, expected, "budget {budget}");
    }
}
