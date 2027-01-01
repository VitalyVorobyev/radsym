# radsym

`radsym` is a Rust library for radial symmetry detection: center proposal
generation, local circular and elliptical support analysis, support scoring,
and local image-space refinement.

The crate is CPU-first, deterministic, and composable. You can use proposal
generation, scoring, and refinement independently instead of committing to a
single end-to-end pipeline.

**[Guide](https://vitalyvorobyev.github.io/radsym/book/)** ·
**[Demo in the browser](https://vitalyvorobyev.github.io/radsym/demo/)** ·
**[Performance](https://vitalyvorobyev.github.io/radsym/performance/)** ·
**[API](https://docs.rs/radsym)** ·
**[Python](https://pypi.org/project/radsym/)** ·
**[JavaScript](https://www.npmjs.com/package/@vitavision/radsym)**

![A noisy image of discs and rectangles, the center votes, and the circles found](https://vitalyvorobyev.github.io/radsym/book/img/pipeline.png)

*Input, center votes with the proposals, and the circles that `detect_circles` returns.*

## Installation

```toml
[dependencies]
radsym = "0.8"
```

## Quick start

The one-call `detect_circles` runs the full propose-refine-score pipeline.
Configure it with the `DetectCirclesConfig::for_radii` builder:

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
score. Use `detect_circles_with_diagnostics` to also receive a
`DetectionDiagnostics` with the response map, raw proposals, rejected
candidates, and per-detection `SupportScoreBreakdown`.

For per-stage control, the propose-refine-score stages remain available as
free functions: `sobel_gradient`, `frst_response` /
`rsd_response_fused`, `extract_proposals`,
`score_circle_support` / `score_ellipse_support`, and `refine_circle` /
`refine_ellipse`.

## Modules

- `core`: image views, geometry, gradients, NMS, pyramids, errors
- `propose`: FRST, RSD, proposal extraction, homography-aware proposal tools
- `support`: support scoring
- `refine`: radial center, circle refinement, ellipse refinement
- `diagnostics`: response heatmaps, overlays, detection diagnostics

The crate root carries the common propose-refine-score contract. Low-level
helpers stay under their module paths — pyramids under `core::pyramid`,
non-maximum suppression under `core::nms`, and visualization under
`diagnostics`.

Most config and result structs are `#[non_exhaustive]`: construct them via
`Config::default()` plus field assignment rather than struct literals.

## Feature flags

- `rayon`: voting, and in `detect_circles` and `detect_ellipses` also refinement
  and scoring, on several threads; identical output
- `image-io`: PNG and JPEG image loading via `image`
- `serde`: serialization for configs and results
- `schemars`: `JsonSchema` for the detection config types (implies `serde`)
- `unsafe-opt`: unchecked-indexing fast paths in the voting hot loops
  (RSD/FRST scatter); identical output to the safe build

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

## Conventions

- Coordinates use `(x=col, y=row)` everywhere.
- Pixel-level computation uses `f32`.
- `ImageView<'a, T>` is the core borrowed image abstraction.

## References

- FRST: Loy and Zelinsky, IEEE TPAMI 2003
- RSD: Barnes, Zelinsky, Fletcher, IEEE T-ITS 2008
- Radial center: Parthasarathy, Nature Methods 2012
- Tilted votes: Ni, Singh, Bahlmann, CVPR 2012
- Gradient thinning (`core::gradient::thin_gradient`): Canny, IEEE TPAMI 1986

## License

Licensed under MIT OR Apache-2.0.
