//! Golden bit-patterns for the fused voting passes.
//!
//! Every build must reproduce these hashes bit for bit: with and without
//! `rayon`, with and without `unsafe-opt`, and for any rayon thread count
//! (`RAYON_NUM_THREADS`). The votes are summed cell by cell in an order that
//! depends on the image size and the radii only.

use radsym::core::gradient::{GradientField, sobel_gradient};
use radsym::propose::rsd::{
    RsdBand, RsdBandsConfig, RsdConfig, rsd_response_fused, rsd_response_fused_bands,
    rsd_response_fused_tilted,
};
use radsym::{ImageView, Polarity, Tilt};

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

#[test]
fn rsd_fused_matches_recorded_bits() {
    let grad = gradient();
    let expected: &[(&str, u64)] = &[
        ("both_3_20_thr0", 0xea41a08dab63f143),
        ("bright_unsorted_dup", 0x8066810af86d0061),
        ("dark_2_60", 0x5196bccdb7b41cd0),
        ("both_wide_400", 0x364d0fb9491910d4),
        ("both_vote_only", 0x867ef8d6c1bbd5a1),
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

/// The largest response over circles and a tilt. The sine and cosine of other angles
/// than 0 may differ in the last bit between platforms.
#[test]
fn rsd_fused_tilted_matches_recorded_bits() {
    let cfg = rsd((4..=30).collect(), 2.0, Polarity::Both, 0.3);
    let tilts = [Tilt::NONE, Tilt::new(0.5, 0.0)];
    let response = rsd_response_fused_tilted(&gradient(), &cfg, &tilts).unwrap();
    let got = hash(response.response().data());
    println!("{got:#018x}");
    assert_eq!(got, 0x6ce9e34274fa3c5f);
}

/// One band of at most 16 radii is one segment: the bits of the fused pass.
#[test]
fn single_segment_band_is_the_fused_pass() {
    let grad = gradient();
    let cfg = rsd((4..=16).collect(), 2.0, Polarity::Both, 0.5);
    let config = RsdBandsConfig::new(
        vec![RsdBand::new(cfg.radii.clone(), cfg.smoothing_factor)],
        cfg.gradient_threshold,
        cfg.polarity,
    );
    let bands = rsd_response_fused_bands(&grad, &config).unwrap();
    let fused = rsd_response_fused(&grad, &cfg).unwrap();
    assert_eq!(
        hash(bands[0].response().data()),
        hash(fused.response().data())
    );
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
        0x6f2eeb14c2d14362,
        0xa008dd6ab97b0b38,
        0xc38a3b9d0c50449f,
        0x6cb6e2619b90f5e5,
        0xf046b9a34ec50604,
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
