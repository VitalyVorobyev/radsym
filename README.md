# radsym

[![CI](https://github.com/VitalyVorobyev/radsym/actions/workflows/ci.yml/badge.svg)](https://github.com/VitalyVorobyev/radsym/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/radsym.svg)](https://crates.io/crates/radsym)
[![docs.rs](https://docs.rs/radsym/badge.svg)](https://docs.rs/radsym)
[![License](https://img.shields.io/crates/l/radsym.svg)](LICENSE-MIT)
[![MSRV](https://img.shields.io/badge/MSRV-1.91-blue.svg)](https://blog.rust-lang.org/2025/10/30/Rust-1.91.0/)

Radial symmetry detection in Rust. Fast gradient-based center voting,
local support scoring, and subpixel refinement — composable tools for
finding circles and ellipses in images.

## Why radsym?

- **Fast** — cache-blocked voting, optionally parallel, with single-pass fused variants
- **Accurate** — subpixel centers and radii, tested against ground truth
- **Composable** — use any stage independently: propose, score, refine
- **Minimal deps** — `nalgebra`, `thiserror` and the small `box-image-pyramid`; no OpenCV
- **Deterministic** — same input always produces the same output

## Pipeline overview

```
Image --> Gradient --> Proposals --> Support scoring --> Refinement
           Sobel       FRST/RSD     annulus sampling     radial center
                                    coverage analysis    circle/ellipse fit
```

## Quick start

Add to `Cargo.toml`:

```toml
[dependencies]
radsym = "0.5"
```

Detect circles in an image with the one-call pipeline:

```rust
use radsym::{detect_circles, DetectCirclesConfig, ImageView, Polarity};

let size = 64;
let mut data = vec![0u8; size * size];
for y in 0..size {
    for x in 0..size {
        let dx = x as f32 - 32.0;
        let dy = y as f32 - 32.0;
        if (dx * dx + dy * dy).sqrt() <= 10.0 {
            data[y * size + x] = 255;
        }
    }
}

let image = ImageView::from_slice(&data, size, size).unwrap();

let config = DetectCirclesConfig::for_radii([9, 10, 11])
    .polarity(Polarity::Bright)
    .radius_hint(10.0)
    .min_score(0.7);
let detections = detect_circles(&image, &config).unwrap();

for det in &detections {
    println!(
        "center=({:.1}, {:.1}) r={:.1} score={:.3}",
        det.hypothesis.center.x, det.hypothesis.center.y,
        det.hypothesis.radius, det.score.total,
    );
}
```

`detect_circles` returns `Vec<CircleDetection>` sorted by descending support
score. Each `CircleDetection` carries the refined `Circle`, a `SupportScore`,
and a `RefinementStatus`. Need the response map, raw proposals, rejected
candidates, and per-detection score breakdowns? Call
`detect_circles_with_diagnostics`, which returns the same result plus a
`CircleDetectionDiagnostics`.

### Composable stages

For per-stage control, drive the propose-score-refine stages directly:

```rust
use radsym::{
    sobel_gradient, frst_response, extract_proposals, score_circle_support,
    Circle, FrstConfig, NmsConfig, Polarity, ScoringConfig,
};

let image = ImageView::from_slice(&data, size, size).unwrap();
let gradient = sobel_gradient(&image).unwrap();

let mut config = FrstConfig::default();
config.radii = vec![9, 10, 11];
let response = frst_response(&gradient, &config).unwrap();

let mut nms = NmsConfig::default();
nms.radius = 5;
let proposals = extract_proposals(&response, &nms, Polarity::Bright);

if let Some(best) = proposals.first() {
    let circle = Circle::new(best.seed.position, 10.0);
    // For the components of the score (`ringness`, `angular_coverage`) call
    // `score_circle_support_detailed`.
    let score = score_circle_support(&gradient, &circle, &ScoringConfig::default());
    assert!(score.total >= 0.0);
}
```

The fused, magnitude-only proposal variant is `frst_response_fused` (likewise
`rsd_response_fused`). Most config and result structs are `#[non_exhaustive]`,
so construct them via `Config::default()` plus field assignment rather than
struct literals.

## Modules

| Module | Purpose |
|--------|---------|
| `core` | Types, image views, geometry, gradient, NMS, pyramids |
| `propose` | Center voting: FRST (Loy & Zelinsky 2002), RSD (Barnes et al. 2008) |
| `support` | Annulus gradient sampling, support scoring |
| `refine` | Parthasarathy radial center (2012), iterative circle/ellipse fit |
| `diagnostics` | Heatmap rendering, shape overlays, detection diagnostics |
| `affine` | GFRS elliptical voting (Ni et al. 2012) -- feature-gated |

The crate root re-exports the common detect-score-refine contract. Low-level
helpers stay under their module paths: pyramids under `core::pyramid`,
non-maximum suppression under `core::nms`, and visualization under
`diagnostics`.

## Feature flags

All features are opt-in.

| Feature | What it enables |
|---------|----------------|
| `rayon` | Parallel proposal voting (multi-radius, fused and multi-band); output identical to the sequential build |
| `image-io` | PNG/JPEG image loading via the `image` crate |
| `tracing` | Log events from the pyramid dependency; radsym itself emits none yet |
| `affine` | Experimental affine-aware extensions (GFRS) |
| `serde` | Serialization for configs and results |
| `schemars` | `JsonSchema` for the detection config types (implies `serde`); schema in `schemas/detect_circles_config.json` |
| `unsafe-opt` | Unchecked-indexing fast paths in the voting hot loops (RSD/FRST scatter); identical output to the safe build |

## Known limitations

- **The support score is a ranking, not a probability.** It ignores edge
  strength and polarity: circles in pure noise score 0.58 to 0.76, a clean disc
  0.99 and a noisy one about 0.88. Set `min_score` from your own images; values
  below 0.6 reject almost nothing.
- **Detections can carry a failed refinement.** Check `status`: only `Converged`
  means that the circle was refined.
- **Near-duplicates are not merged.** Several proposals can converge to the same
  circle.
- **`gradient_threshold` is in input units**, so it depends on bit depth.
- **`gradient_threshold` 0 lets every textured pixel vote.** Raising it is the
  simplest way to speed up detection.

See the [roadmap](docs/ROADMAP.md) for what is planned.

## Conventions

- **Coordinates**: `(x=col, y=row)` everywhere, matching `nalgebra::Point2<f32>`
- **Precision**: `f32` for all pixel-level computation
- **Images**: borrow-based `ImageView<'a, T>` with stride support

## Algorithm references

| Algorithm | Paper |
|-----------|-------|
| FRST | Loy, G. & Zelinsky, A. *Fast Radial Symmetry for Detecting Points of Interest.* IEEE TPAMI 25(8), 2003 |
| RSD | Barnes, N., Zelinsky, A., Fletcher, L.S. *Real-time speed sign detection using the radial symmetry detector.* IEEE T-ITS 9(2), 2008 |
| Radial center | Parthasarathy, R. *Rapid, accurate particle tracking by calculation of radial symmetry centers.* Nature Methods 9, 2012 |
| GFRS | Ni, K., Singh, M., Bahlmann, C. *Fast Radial Symmetry Detection Under Affine Transformations.* CVPR, 2012 |
| Gradient thinning (`core::gradient::thin_gradient`) | Canny, J. *A Computational Approach to Edge Detection.* IEEE TPAMI 8(6), 1986 |

## License

Licensed under either of

- [MIT License](LICENSE-MIT)
- [Apache License 2.0](LICENSE-APACHE)

at your option.
