# radsym

[![CI](https://github.com/VitalyVorobyev/radsym/actions/workflows/ci.yml/badge.svg)](https://github.com/VitalyVorobyev/radsym/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/radsym.svg)](https://crates.io/crates/radsym)
[![docs.rs](https://docs.rs/radsym/badge.svg)](https://docs.rs/radsym)
[![License](https://img.shields.io/crates/l/radsym.svg)](LICENSE-MIT)
[![MSRV](https://img.shields.io/badge/MSRV-1.91-blue.svg)](https://blog.rust-lang.org/2025/10/30/Rust-1.91.0/)

Radial symmetry detection in Rust. Fast gradient-based center voting,
local support scoring, and subpixel refinement — composable tools for
finding circles and ellipses in images.

**[Guide](https://vitalyvorobyev.github.io/radsym/book/)** ·
**[Demo in the browser](https://vitalyvorobyev.github.io/radsym/demo/)** ·
**[Performance](https://vitalyvorobyev.github.io/radsym/performance/)** ·
**[API](https://docs.rs/radsym)** ·
**[Python](https://pypi.org/project/radsym/)** ·
**[JavaScript](https://www.npmjs.com/package/@vitavision/radsym)**

![A noisy image of discs and rectangles, the center votes, and the circles found](https://vitalyvorobyev.github.io/radsym/book/img/pipeline.png)

*Input, center votes with the proposals, and the circles that `detect_circles` returns.*

## Why radsym?

- **Fast** — cache-blocked voting, optionally parallel, with a single-pass fused variant
- **Accurate** — [about 0.01 px](book/src/algorithms/contour-fit.md) on clean synthetic edges, with an uncertainty for each result
- **Composable** — use any stage independently: propose, refine, score
- **Minimal deps** — `nalgebra`, `thiserror` and the small `box-image-pyramid`; no OpenCV
- **Deterministic** — same input always produces the same output

## Pipeline overview

```
Image --> Gradient --> Proposals --> Refinement --> Support score
           Sobel       FRST/RSD      circle or       visible fraction
           Scharr                    ellipse fit     of the contour
```

## Quick start

Add to `Cargo.toml`:

```toml
[dependencies]
radsym = "0.8"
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
    .min_score(0.6);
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
`DetectionDiagnostics`. For circles seen at an angle, `detect_ellipses` takes the
same config (`&config.into()`).

### Composable stages

For per-stage control, drive the propose-refine-score stages directly:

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

The faster, magnitude-only voting is `rsd_response_fused`. Most config and result structs are `#[non_exhaustive]`,
so construct them via `Config::default()` plus field assignment rather than
struct literals.

## Modules

| Module | Purpose |
|--------|---------|
| `core` | Types, image views, geometry, gradient, NMS, pyramids |
| `propose` | Center voting: FRST (Loy & Zelinsky 2002), RSD (Barnes et al. 2008), RSD for tilted circles (Ni et al. 2012) |
| `support` | Support scoring |
| `refine` | Parthasarathy radial center (2012), iterative circle/ellipse fit |
| `diagnostics` | Heatmap rendering, shape overlays, detection diagnostics |

The crate root re-exports the common propose-refine-score contract. Low-level
helpers stay under their module paths: pyramids under `core::pyramid`,
non-maximum suppression under `core::nms`, and visualization under
`diagnostics`.

## Feature flags

All features are opt-in.

| Feature | What it enables |
|---------|----------------|
| `rayon` | Voting, and in `detect_circles` and `detect_ellipses` also refinement and scoring, on several threads; output identical to the sequential build |
| `image-io` | PNG/JPEG image loading via the `image` crate |
| `serde` | Serialization for configs and results |
| `schemars` | `JsonSchema` for the detection config types (implies `serde`); schema in `schemas/detect_circles_config.json` |
| `unsafe-opt` | Unchecked-indexing fast paths in the voting hot loops (RSD/FRST scatter); identical output to the safe build |

## Known limitations

- **Noise contains small blobs.** Below a radius of about 5 px they score like
  targets. Raise `gradient_threshold` to reject them by contrast.
- **Partly visible circles score low**, about the visible fraction. Lower
  `min_score` (default 0.5) to keep them.
- **A square scores 0.6 to 0.7 as a circle.** Raise `min_score` if the image has
  compact shapes that are not round.
- **Tilted circles are ellipses.** Use `detect_ellipses` for them. It finds separate
  circles tilted by up to 66°, or 70° with `RsdFused`. Dense patterns beyond 60° also need `tilts`; see
  [circles seen at an angle](https://vitalyvorobyev.github.io/radsym/book/algorithms/tilted-circles.html).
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
| Tilted votes | Ni, K., Singh, M., Bahlmann, C. *Fast Radial Symmetry Detection Under Affine Transformations.* CVPR, 2012 |
| Gradient thinning (`core::gradient::thin_gradient`) | Canny, J. *A Computational Approach to Edge Detection.* IEEE TPAMI 8(6), 1986 |

## License

Licensed under either of

- [MIT License](LICENSE-MIT)
- [Apache License 2.0](LICENSE-APACHE)

at your option.
