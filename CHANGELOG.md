# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.0] - 2027-01-01

`detect_ellipses` finds circles at much stronger tilt: separate ones up to 66° instead of 60°, or
70° with `RsdFused`, and dense patterns too with the new `tilts`. Results of `rsd_response_fused` and
`rsd_response_fused_bands` are bit-identical to 0.9.0.

### Migration

- **`rsd_response`, `rsd_response_single` and `Proposer::Rsd` are removed**, in Python and
  JavaScript too (`"rsd"`). They were as slow as FRST and less selective. Use
  `rsd_response_fused` and `RsdFused` (`"rsd_fused"`), or FRST if sizes span a factor of
  10 or more.
- **The `affine` feature and module are removed.** Instead of `affine_frst_responses`, use
  `rsd_response_fused_tilted` with `Tilt::all_directions`; for the shape, use
  `detect_ellipses`.
- **`EllipseRefineConfig::max_axis_ratio` is 3 by default**, not 2.5. Set 2.5 to get the old
  limit back.
- **`detect_ellipses` no longer uses `max_center_shift_fraction`**, except on strongly blurred
  edges. It accepts an ellipse that contains its proposal and has a mean radius in the
  range of `radii`.

### Added

- `Tilt`, `rsd_response_fused_tilted` and `DetectEllipsesConfig::tilts`: votes that meet in the
  center of tilted circles, for dense patterns beyond a tilt of 60°. One fused vote per tilt.
- Python: `Tilt`, `rsd_response_fused_tilted` and the `tilts` argument of `detect_ellipses`.
- Book: a chapter on circles seen at an angle.

### Changed

- `detect_ellipses` fits an ellipse to the gradient directions around each proposal, instead of
  starting from a circle. With concentric edges it reports the outermost.
- `detect_ellipses` takes longer: about 20–35% on `testdata/ringgrid.png`, measured on a busy machine.
  Very faint, strongly blurred rings can be missed that 0.9.0 found: two of about 130 on that image.

### Fixed

- Book: formulas are rendered; they were shown as LaTeX source.

## [0.9.0] - 2026-12-30

Faster voting, above all on large images. On a 4096×3000 image (Apple M4 Pro, 12
threads, `unsafe-opt`), 0.8.1 against 0.9.0:

| | 0.8.1 | 0.9.0 |
|---|---:|---:|
| `rsd_response_fused`, radii 6–20 | 69 ms | 32 ms |
| `rsd_response_fused`, radii 4–110 | 321 ms | 99 ms |
| `rsd_response_fused_bands`, 7 bands | 1279 ms | 267 ms |
| `scharr_gradient` | 10.2 ms | 1.7 ms |
| `extract_proposals` | 8.2 ms | 1.1 ms |

On one thread the fused passes are 2–4 times as fast at that size and 1.1–1.3 times
at 720×540.

### Migration

- **nalgebra 0.35.** `PixelCoord` is `nalgebra::Point2<f32>`, so code that passes its
  own nalgebra points needs nalgebra 0.35 too.
- **`SourcePixel` requires `Sync`.** Every plain pixel type already is.

### Changed

- `rsd_response_fused` and `rsd_response_fused_bands` add up the votes in another
  order. Responses change by `f32` rounding (about 1e-6 of the peak), so a peak may
  move between two equal neighbours.
- With `rayon`, the gradients, `GradientField::max_magnitude` and non-maximum
  suppression also use several threads. Their results are the same.
- `RsdBandsConfig::scratch_budget_bytes` now counts all the scratch images of the
  voting and of the final blur, not only one per radius segment.

### Fixed

- Python: the Linux wheels since 0.7.1, and installs from the source package, had no
  type stubs, so type checkers and editors did not know the API. Every wheel and the
  source package now contain `__init__.pyi` and `py.typed`.

## [0.8.1] - 2026-12-25

Dependency updates only; detection results are bit-identical to 0.8.0.

### Changed

- `box-image-pyramid` 2.2.1 or later is required. It fixes the last columns of a
  pyramid level when its `simd` feature is on. radsym does not turn that feature on,
  but another crate in the same build can.

### Security

- The npm package is built with `serde_json` 1.0.157 and the Python wheels with
  `crossbeam-epoch` 0.9.21, which fix published advisories.

## [0.8.0] - 2026-12-24

Faster detection with the same results, and one way to do each thing.

### Migration

- **`frst_response_fused` is gone.** Use `rsd_response_fused` with an `RsdConfig`; it
  returns the same values. Likewise `Proposer::RsdFused` replaces `Proposer::FrstFused`,
  and `"rsd_fused"` replaces `"frst_fused"` in Python, JavaScript and JSON.
- **`frst_response_scaled` and `ScaledResponse` are gone.** The responses of different
  radii are not comparable, so the radius they gave was not reliable. `detect_circles`
  measures the radius of each target.

### Added

- JSON Schema for the config of `detect_ellipses`, also in the npm package.
- JavaScript: `set_ellipse_config_json` and `ellipse_config_json` for the ellipse
  refinement, `set_proposer`, and functions such as `circle_columns` that name the
  columns of the result arrays.
- Python: all arguments of all configs can be read back.
- An ellipse mode in the demo, and figures and a Python and JavaScript chapter in the
  book.

### Changed

- `detect_circles` and `detect_ellipses` are about 1.4 times faster, and 1.6 to 1.7
  times with `rayon`, on a noisy 800x600 image. Non-maximum suppression is 12 times
  faster, fused voting with radii of 2 to 4 pixels 2 times, refinement and scoring 1.1
  to 1.2 times. Results are bit-identical.
- With `rayon`, the blur of large images also runs on several threads.
- `overlay_circle` and `overlay_ellipse` draw anti-aliased outlines.

### Fixed

- The performance page reported part of the ellipse refinement as scoring, and drew
  ellipses whose fit had failed.
- The JSON Schema had empty or cut descriptions for the `proposer` values.

## [0.7.1] - 2026-12-22

Packaging and documentation only; the library is the same as 0.7.0.

### Fixed

- Python: `pip install radsym` on Python 3.15 or on a platform without a wheel
  installed version 0.1.0, the only one with a source package. One wheel per platform
  now covers Python 3.10 and later, and a source package is published too.
- Docs: RSD is about 5% faster than FRST, not 1.15 or 2 times. The performance page
  shows current measurements.

## [0.7.0] - 2026-12-22

`detect_circles` finds separate targets of unknown size: radii 15% apart cover a wide
range.

### Migration

- **FRST and RSD responses have a new scale.** Adjust `nms.threshold` if you set it.
  Per radius, with `g = 2π (smoothing_factor · radius)²`, FRST is `g` times the old
  response and RSD `g / radius` times. The fused variants are unchanged.
- JavaScript: rows of `detect_circles_detailed` have 9 values instead of 8. The
  degenerate flag, which was always 0, is gone, so `status` is now at index 6.
  `center_sigma` and `radius_sigma` follow it.

### Added

- Python: type stubs, `detect_circles_with_diagnostics` and
  `detect_ellipses_with_diagnostics`.
- JavaScript: `detect_ellipses`, and uncertainties for circles and ellipses.

### Changed

- With the `rayon` feature, `detect_circles` and `detect_ellipses` refine and score
  proposals in parallel. The output is identical.

### Fixed

- FRST (also with a homography) and RSD missed many targets when given a wide range of
  radii: the stray votes of small radii drowned large targets.
- `frst_response_homography` validates its config.
- `refine_circle` reported a circle without an edge as `MaxIterations`. It is now
  `Degenerate`, and `detect_circles` no longer returns such circles.
- A refined shape could get the score of a strong edge farther away.
- The browser bindings lowered 13 of the 256 gray levels by one.

## [0.6.0] - 2026-12-22

`detect_circles` tells targets from noise with its default settings, and refinement
is about ten times as accurate for ellipses.

### Migration

- **Score thresholds need new values.** The support score is now roughly the
  visible fraction of the circle. `min_score` defaults to 0.5 (was 0). Set it to 0
  to see every candidate.
- `ScoringConfig` has three fields: `num_angular_samples`, `annulus_margin` and
  `min_samples`. Drop `weight_ringness`, `weight_coverage` and
  `num_radial_samples`, also in Python and JavaScript.
- `CircleRefineAdvanced` has `gradient_threshold` and `num_angular_samples`
  directly, in place of `radial_center` and `sampling`.
- `rerank_proposals_homography` returns a `Result`.
- `ray_count` below 16 is an error; it was raised to 16 silently.
- `CircleDetectionDiagnostics` is now `DetectionDiagnostics`.

### Added

- `DetectCirclesConfig::proposer`: FRST, RSD and their fused variants in the
  one-call pipeline, in Rust, Python and JavaScript, all with ROI support.
- `detect_ellipses`, in Rust and Python: the one-call pipeline for circles seen at an
  angle.
- `validate()` on every config. NaN and unbounded counts are errors.
- `AffineFrstConfig::polarity` and `AffineMap::ellipse`.
- `Uncertainty` (covariance of the center, sigma of the radius) on refinement
  results and detections, in Rust and Python.
- `examples/accuracy_report.rs`: errors against exact ground truth, published in
  the book.

### Changed

- Circle, ellipse and homography refinement end with a fit to the whole edge.
  Median center errors of ellipses drop from 0.13 to 0.01 px on clean edges, those
  of circles in strong noise from 0.4 to 0.07 px. `refine_circle` takes about 30%
  longer.
- Radii and axes are corrected for the shift that blur causes on curved edges, so
  they come out slightly larger (0.03 px at radius 20 in a sharp image).
- A refinement whose shape is not on an edge, or that stopped at a limit such as
  `max_axis_ratio`, no longer reports `Converged`.
- `EllipseRefineConfig::max_axis_ratio` defaults to 2.5 (was 1.8).
- The support score is computed on the refined circle, weighted by gradient
  magnitude, and accepts only edges of the configured polarity.
- Proposals whose refinement fails are rejected as `RefinementFailed` instead of
  being returned as detections.
- Of several proposals that converge to one circle, only the best is returned; the
  others are rejected as `Duplicate`.

### Fixed

- GFRS votes meet in the center of an ellipse. Before, they were cast at a fixed
  distance and missed it. The sampled affine maps are now distinct.

### Removed

- `Annulus`, `AnnulusSamplingConfig`, `sobel_gradient_f32`, `scharr_gradient_f32`,
  `compute_gradient_f32` (use the generic functions), `affine_frst_response_single`
  and the `tracing` feature, which never emitted an event.

## [0.5.2] - 2026-12-22

Accuracy fixes, no API breaks. **Results change numerically** in circle and
homography refinement, reranking, `detect_circles` and the bindings.

### Fixed

- **`refine_circle` returned roughly the radius it was given.** It averaged the
  positions of the annulus samples without weighting them by gradient. The radius
  is now the peak of the mean signed radial gradient, and convergence requires the
  radius to settle too. On a noisy disc of radius 10 started at 12, the result was
  11.6; it is now within 0.2 px. On a ring with a bright and a dark edge the result
  is now one of the edges, no longer the midline.
- **`refine_circle` could not refine circles larger than about 17 px** with the
  default configuration. The center fit now covers the annulus around the circle
  instead of a fixed patch, so `CircleRefineConfig` ignores
  `radial_center.patch_radius`. On `testdata/ringgrid.png` the default
  `detect_circles` centers are 0.38 px off (median; 1.12 px in 0.5.1, 0.53 px for
  the raw proposals). The 95th percentile is about 1.5 px, against 1.2 px for the
  proposals.
- **`detect_circles` picked too small a radius.** Per-radius FRST responses are not
  comparable, so the scale map favored small radii: a disc of radius 22 was
  reported as 20 or 15. The radius of a proposal now comes from its gradient
  profile.
- **Homography refinement and reranking lost accuracy away from the origin**,
  2 px at x = 1000 and 66 px at x = 2000, because circles were fitted in `f32`
  image coordinates. The fit is now centered and uses `f64`.
- **Reranking ignored sharp edges and saturated.** Edges spread over two samples
  were not recognized as peaks, and scores in gradient units were clamped to 1.
  `total_score` is now relative to the strongest gradient of the image; ordering
  is meaningful, absolute values differ from 0.5.1.
- **Non-maximum suppression dropped tied maxima**, so a disc centered between two
  pixels could give no proposal. The first maximum in raster order is kept.
- **One NaN or infinite pixel blanked the whole response map.** Its neighborhood now
  has zero gradient.
- **FRST let flat pixels vote for themselves** at `gradient_threshold = 0` with
  `Bright` or `Dark` polarity.
- **Python: Fortran-ordered and transposed arrays were read in the wrong order**
  without an error. Every memory layout is accepted now.
- **WASM: `detect_circles_detailed_with` ignored `roi` and hid invalid
  configurations** for every algorithm except `"frst"`.

### Added

- Python: `CircleRefineConfig(max_center_drift, gradient_threshold,
  num_angular_samples)`, `ScoringConfig(num_angular_samples, num_radial_samples)`
  and `EllipseRefineConfig(patch_radius)`.

### Changed

- Pixels with zero gradient are skipped by all voting passes. On a flat 512x512
  image with small discs this takes 25 to 31% fewer CPU cycles for the unfused and
  about 70% fewer for the fused responses; textured images are unaffected.
- `detect_circles` takes about 15% more cycles on a textured test image, because
  proposals that used to fail refinement at once are now refined.
- Python: the pyramid, proposal, scoring and refinement functions release the GIL.
- CI tests the library without features, the Python bindings and the WASM bindings
  in a browser. Every publishing workflow depends on it.
- `Cargo.lock` is tracked.

### Documentation

- Corrected scoring return types, private modules, refinement algorithms and RSD
  speed; added known limitations and a roadmap (`docs/ROADMAP.md`), which replaces
  the backlog, status and review documents. GFRS is marked as incorrect until
  0.6.0, and the RSD and GFRS citations now link to the right papers.
- The performance page shows three images instead of five and no longer claims that
  voting always dominates.

## [0.5.1] - 2026-12-22

Radial-center bug fix. **Refined centres change numerically** in
`radial_center_refine`, `radial_center_refine_from_gradient` and everything
built on them (`refine_circle`, `refine_ellipse`, `refine_ellipse_homography`,
`detect_circles`, and the Python and WASM bindings). No API changes.

### Fixed

- **Radial-center refinement fitted the wrong lines.** Both variants minimised
  the distance to the line through each pixel *perpendicular* to its gradient
  (the tangent line) instead of the line *along* it (Parthasarathy 2012). A
  complete, symmetric contour hid much of the error; a patch that saw only part
  of one did not. Worst centre error on anti-aliased 8-bit scenes, seeds 1–3 px
  off, Roberts / Sobel:

  | Scene | 0.5.0 | 0.5.1 |
  |---|---:|---:|
  | disc, radius 8 | 0.569 / 0.217 px | 0.004 / 0.002 px |
  | ring, radii 6–10 | 0.578 / 0.220 px | 0.007 / 0.003 px |
  | Gaussian blob, sigma 4 | 0.132 / 0.217 px | 0.003 / 0.002 px |
  | disc, radius 16, patch radius 14 | 19.5 / 20.3 px | 0.177 / 0.087 px |

  On `testdata/ringgrid.png` (71 markers, default `detect_circles` refinement,
  against the marker centres of the `ringgrid` 0.20 detector) the median error
  drops from 7.69 px to 1.12 px. That is still above the 0.53 px of the
  unrefined proposals: the default patch radius (12 px) does not reach these
  markers' 22 px outer edge. With `patch_radius = 24` it is 0.60 px; much larger
  patches take in neighbouring markers and get worse.
- **Straight edges are now `Degenerate`.** The singularity test was an absolute
  `det < 1e-12`, which near-parallel gradient lines passed. It is now
  `det <= 0.03 · trace²`, independent of contrast and bit depth. A patch holding
  only one short arc is rejected too.
- **The `radial_center_refine_from_gradient` patch is `(2r+1)²`, as
  documented.** It skipped the last row and column.

## [0.5.0] - 2026-12-12

Proposal-voting performance release: several radius bands over one gradient
can be voted in one call, and the fused voting passes run in parallel with
`rayon` — deterministically, with the same output for any thread count and with
`rayon` off. Additive API; `rsd_response_fused` / `frst_response_fused` change
numerically by `f32` summation order (see *Changed*).

### Added

- **`rsd_response_fused_bands`** (+ `RsdBand`, `RsdBandsConfig`): fused RSD
  responses of several radius bands that share a gradient, threshold and
  polarity — e.g. the tiers of a multi-scale or adaptive search — voting each
  distinct radius once. The union of the radii is cut at the band boundaries
  into segments (at most 16 radii each); every segment is voted into its own
  accumulator and each band is the sum of its segments, in ascending order,
  blurred with its own `smoothing_factor × median(radii)`. One map per band,
  equal to that band's `rsd_response_fused` up to `f32` rounding (≤ 1.7e-6 of
  the band's peak on two 720×540 ring-grid captures; NMS proposal positions
  identical in 31 of 32 band maps, the other moved one pixel between two
  near-equal neighbours). `RsdBandsConfig::scratch_budget_bytes` (default
  256 MiB) caps the segment accumulators; past it the segments are voted in
  groups, with bit-identical output.
- `fused_bands_diff` example: per-band comparison of the two paths on an image.

### Changed

- **The fused voting pass (`rsd_response_fused`, `frst_response_fused`) votes
  fixed source-row partitions and sums them in partition order.** Partitions
  are `max(32, ⌈(r_max + 1)/2⌉)` rows, a function of the radii only; each votes
  into an accumulator covering just the rows it can reach. With `rayon` the
  partitions run in parallel; without it (or on one thread) the same partitions
  run in the same order, so the output is bit-identical across builds and
  thread counts (golden-hash test at 1/4/5/12 threads, `rayon` on/off,
  `unsafe-opt` on/off). Relative to 0.4.4 only the `f32` summation order
  changes: ≤ 1.7e-6 of the peak response on the 720×540 captures, NMS proposal
  sets unchanged on all 17 tested radius ranges.

### Performance

`ringgrid_proposal_bench` / `ringgrid_consumer`, a 720×540 ring-grid capture,
Scharr gradient, threshold 5 % of the peak magnitude, both polarities,
`unsafe-opt`; 12-core Apple Silicon, other load present (median of criterion
runs; 0.4.4 and 0.5.0 interleaved):

| | 0.4.4 | 0.5.0, no `rayon` | 0.5.0, `rayon` 1 thread | 0.5.0, `rayon` 12 threads |
|---|---:|---:|---:|---:|
| `rsd_response_fused`, radii 4..=42 | 11.6 ms | 12.0 ms | 11.9 ms | 3.3 ms |
| 16 adaptive bands (1052 radii, 141 distinct), one `rsd_response_fused` each | 282 ms | 287 ms | 285 ms | 78 ms |
| the same 16 bands, `rsd_response_fused_bands` | — | 74 ms | 74 ms | 14 ms |

The source-row partitions cost the sequential fused pass ~3.5 % (11.27 →
11.66 ms in a dedicated interleaved run) for the parallel speedup.

## [0.4.4] - 2026-12-04

Dependency release: `box-image-pyramid` moves from 0.4.2 to 2.1.0, so projects
that also depend on 2.x (directly or through other crates) resolve a single
copy instead of two. No API or behaviour changes.

### Changed

- **`box-image-pyramid` 0.4.2 → 2.1.0.** The 2.x line changes only
  documentation relative to 0.4.2: the downsampling code, the `ImageView`,
  `PyramidBuffers`, `PyramidParams` and `build_pyramid` signatures, and the
  feature names (`rayon`, `par_pyramid`, `tracing`) are the same, so
  `PyramidWorkspace`, `pyramid_level_owned` and their output are unchanged.
- **MSRV 1.88 → 1.91.** `box-image-pyramid` 2.1.0 declares `rust-version = "1.91"`
  (0.4.2 declared none), so radsym's `rust-version`, the README badge and the CI
  MSRV job move to 1.91. With Cargo's MSRV-aware resolver, projects pinned to an
  older toolchain keep resolving radsym 0.4.3.

## [0.4.3] - 2026-10-04

Republish of 0.4.2 for crates.io. The `v0.4.2` tag published the npm and PyPI
packages, but the crates.io job failed before publishing (its test step checked
out the repository without Git LFS, so the PNG fixtures were pointer files), and
the GitHub release job failed on a clippy lint in `radsym-wasm`. 0.4.2 is
therefore not on crates.io; 0.4.3 is the same library on every registry.

### Fixed

- `radsym-wasm`: the RGBA-to-gray conversion uses `as_chunks::<4>()` instead of
  `chunks_exact(4)` (clippy: "using `chunks_exact` with a constant chunk size").
  Same output.
- Release CI: the crates.io and GitHub release workflows check out LFS files
  before running the tests.
- `ringgrid_proposal_bench`: the two "vote only" cases set `smoothing_factor = 0.0`,
  which `RsdConfig` has rejected since 0.2.0, so the release workflow's
  `cargo test --all-targets` panicked on it. They now use 0.02, which is valid and
  still below the blur threshold (sigma 0.44 at radius 22), so they keep timing
  the voting pass alone.

## [0.4.2] - 2026-10-03

Config-schema release: the circle-detection config now has a machine-readable
JSON Schema, published in the npm package, and the WASM API can read and write
the whole config as JSON so a schema-driven form can edit it. No breaking
changes.

### Added

- **`schemars` feature** (implies `serde`) — derives `schemars::JsonSchema` on
  `DetectCirclesConfig` and every type reachable from it (`DetectCirclesAdvanced`,
  `FrstTuning`, `NmsConfig`, `ScoringConfig`, `AnnulusSamplingConfig`,
  `CircleRefineConfig`, `CircleRefineAdvanced`, `RadialCenterConfig`, `Rect`,
  `Polarity`, `GradientOperator`). The schema describes the serde shape exactly
  (enum values keep their Rust names, e.g. `"Bright"`, `"Sobel"`). Each field
  carries a `description`, the `default`, `minimum`/`maximum`/`exclusiveMinimum`
  where the code enforces or assumes bounds, and `x-unit: "px"` on pixel-valued
  fields.
- **`schemas/detect_circles_config.json`** — the generated schema, committed.
  Regenerate with `cargo xtask emit-schemas`; CI runs
  `cargo xtask emit-schemas --check` and fails on drift. New unpublished
  `xtask` workspace member (schemars pinned to an exact version so the committed
  output is reproducible without a committed `Cargo.lock`).
- **WASM JSON config API** (`@vitavision/radsym`): `default_config_json()`,
  `RadSymProcessor.with_config_json(json)` (static constructor),
  `set_config_json(json)` and `config_json()`. All existing `set_*` methods keep
  working and are reflected in `config_json()`. Malformed JSON or ill-typed
  fields throw an `Error` carrying the serde message. The proposal algorithm
  (`"frst"`, `"rsd"`, ...) is not part of the config and remains an argument of
  `detect_circles_detailed_with` / `response_heatmap` / `extract_proposals`.
- **npm package ships the schema** at `schemas/detect_circles_config.json`
  (added to `package.json` `files`; no `exports` map). CI's WASM job now builds
  the package and asserts the tarball contains it (`npm pack --dry-run`).

### Changed

- Config structs with a `Default` (`DetectCirclesConfig`, `DetectCirclesAdvanced`,
  `NmsConfig`, `ScoringConfig`, `AnnulusSamplingConfig`, `CircleRefineConfig`,
  `CircleRefineAdvanced`, `RadialCenterConfig`) now deserialize with
  `#[serde(default)]`, so partial JSON such as `{"radii": [8, 10]}` works.
  Strictly more lenient: every previously valid document still parses to the
  same value.
- The WASM build now enables radsym's `serde` feature; the `.wasm` grows from
  ~103 KiB to ~216 KiB (about 41 KiB to 92 KiB gzipped), mostly the JSON parser.
- Config-field doc comments now state units and valid ranges.

## [0.4.1] - 2026-07-05

Performance release: the RSD/FRST proposal stage is 2.7–4× faster with
**identical output**. Profiling showed the Gaussian blur — not the center
voting — dominated `rsd_response_fused` (~96 % of its time at 1024²), caused by
a cache-hostile column-major traversal in the box-blur vertical pass. Also adds
an opt-in edge-thinning transform and an opt-in unchecked-indexing feature for
the voting hot loops. No breaking changes.

### Added

- **`thin_gradient(&GradientField) -> Result<GradientField>`** — Canny-style
  gradient-direction non-maximum suppression (4-direction quantization, no
  `atan2`). Thins multi-pixel edge bands to single-pixel ridges before voting;
  composes with every proposer. Re-exported at the crate root. Distinct from
  `non_maximum_suppression` (which suppresses scalar response-map peaks). *Note:*
  the voting-cost reduction requires a positive `gradient_threshold`; at the
  default `0.0` it sharpens the response but does not skip the zeroed pixels.
- **`unsafe-opt` feature** (default off) — enables unchecked-indexing fast paths
  in the RSD/FRST voting scatter loops (`fused_voting_pass`,
  `rsd_response_single`, FRST voting). Indices are proven in-bounds by preceding
  range checks; the safe build (feature off) uses checked indexing with
  **identical** numerical output (verified by the FRST bit-for-bit test on both
  paths). ~20 % on the voting stage; ~3–4 % end-to-end where the blur dominates.

### Changed

- **Gaussian blur vertical pass is now cache-blocked** (16-column strips), fixing
  the stride-`w` access that made it scale super-linearly. Bit-identical output
  (guarded by a new reference test). Benchmarks (Apple M4 Pro, release):
  `rsd_response_fused` −63 % @1024² (35.4 → 13.1 ms); `rsd_response` (5 per-radius
  blurs) −75 % @1024² (129.6 → 32.7 ms); the blur alone ~7.4× faster.

## [0.4.0] - 2026-07-02

Public-API revision: the public surface is narrowed to the intended contract,
the scoring functions are split into Result and Diagnostic tiers, and the
detection config gains a single source of truth for `radii`/`polarity` (with the
dead "legacy" ellipse knobs pruned before they freeze). Breaking for the
`radsym` crate; the PyO3 `EllipseRefineConfig` drops one no-op argument. The
WASM/npm public API is unchanged.

### Changed

- **`DetectCirclesAdvanced::frst` is now a `FrstTuning`, not a `FrstConfig`.**
  `radii` and `polarity` were duplicated at the top level of
  `DetectCirclesConfig` *and* inside `advanced.frst`; the pipeline silently
  overwrote the nested copies, so `advanced.frst.{radii,polarity}` did nothing.
  The new `FrstTuning` carries only the voting knobs (`alpha`,
  `gradient_threshold`, `smoothing_factor`); the top-level
  `DetectCirclesConfig::{radii,polarity}` are the sole source of truth. The
  pipeline assembles the working FRST config via `FrstTuning::to_frst_config`.
  *Migration:* set `radii`/`polarity` only on `DetectCirclesConfig`; move any
  `advanced.frst` voting-knob tweaks onto the `FrstTuning` fields (or build one
  from a `FrstConfig` via `FrstTuning::from`). `DetectCirclesConfig::polarity()`
  no longer double-writes a shadow field.
- **`FrstTuning` is a new public type** (re-exported at the crate root),
  convertible to/from `FrstConfig`.
- **Scoring functions re-tiered into Result + Diagnostic variants.**
  `score_circle_support`, `score_ellipse_support`, and
  `score_rectified_circle_support` now return the compact `SupportScore`
  (the headline `total`, nameable from the crate root). The evidence-rich
  breakdown moved to new `*_detailed` variants returning
  `SupportScoreBreakdown`. *Migration:* call the `*_detailed` variant (or
  `.score()` on a breakdown) where you need `ringness` / `angular_coverage` /
  `is_degenerate`.
- **`frst_response_scaled` returns a named `ScaledResponse { response, scale_map }`**
  instead of an unnamed `(ResponseMap, OwnedImage<f32>)` tuple. *Migration:*
  bind the struct fields instead of destructuring a tuple.
- **`SeedPoint`, `Peak`, and `AffineResponse` are now `#[non_exhaustive]`** so
  they can gain fields without a future break. *Migration:* add `..` to any
  exhaustive struct pattern; construct them only via library functions.

### Removed

- **`EllipseRefineAdvanced` loses its dead legacy fields `annulus_margin`,
  `sampling`, and `min_alignment`.** They were documented "retained for
  compatibility" but never read by ellipse refinement. *Migration:* drop these
  fields from any `EllipseRefineAdvanced` you construct. The Python
  `EllipseRefineConfig(...)` constructor drops its `annulus_margin` argument
  (which previously set the dead field and had no effect).
- **`core::circle_fit` (`fit_circle`, `fit_circle_weighted`) is now
  `pub(crate)`** — internal algebraic-fit plumbing with no external consumers.
- **`propose::frst::frst_response_single` is now `pub(crate)`** — an internal
  single-radius vote primitive used only by the rayon voting path.
  (`rsd_response_single` stays public: a documented advanced primitive with a
  benchmark consumer.)
- `support::coverage` and `support::evidence` items corrected to `pub(crate)`
  (already unreachable through their `pub(crate)` modules).

### Added

- `#![deny(missing_docs)]` on the `radsym` crate to hold documentation coverage.

## [0.3.0] - 2026-07-02

Production-hardening pass. All changes are backward compatible for existing
`u8` call sites.

### Added

- **Multi-bit-depth input (`SourcePixel`)**: `detect_circles`, `compute_gradient`,
  `sobel_gradient`, and `scharr_gradient` are now generic over a `SourcePixel`
  trait implemented for `u8`, `u16`, and `f32`. 10/12/16-bit industrial imagery
  is read at full precision instead of requiring a lossy down-conversion to 8-bit.
  Existing `u8` calls are unchanged (the type parameter is inferred). The Python
  bindings accept `uint8`/`uint16`/`float32` numpy arrays.
- **Region of interest**: `DetectCirclesConfig::roi` / the `.roi(Rect)` builder
  restrict the whole pipeline to a rectangle; detection centers are translated
  back to full-frame coordinates. New `Rect` type at the crate root. Exposed in
  Python via `DetectCirclesConfig(roi=(x, y, w, h))`.
- **Per-proposal scale**: new `frst_response_scaled` returns the summed FRST
  response plus a per-pixel winning-radius map. `detect_circles` now scores and
  refines each proposal at its own winning radius (populating
  `Proposal::scale_hint`) instead of a single global `radius_hint`, so one call
  recovers circles across a wider range of sizes.
- **Python ergonomics**: `detect_circles` is drivable with a top-level
  `radii=[...]` keyword (no nested `FrstConfig` required); the GIL is released
  (`Python::detach`) during the native compute so frames can be parallelised
  across threads; unsupported dtypes / non-contiguous arrays raise a clear
  `ValueError`.

### Changed

- **`detect_circles` validates all stage configs up front**: the NMS and scoring
  configs are now validated alongside refinement, so an invalid config (e.g.
  `nms.max_detections == 0`, `scoring.annulus_margin == 0`) returns an
  actionable `InvalidConfig` error instead of silently producing zero or
  wrong-scored detections.
- **`radsym-py` upgraded to PyO3 0.29 / numpy 0.29** (from 0.28).

### Performance

- **FRST-unfused voting reuses per-radius scratch**: the unfused path
  (`frst_response` / `frst_response_scaled`, used by `detect_circles`) no longer
  allocates fresh `O_n`/`M_n`/`S_n`/blur buffers for every radius, nor collects
  all per-radius response images before summing. A single reused `FrstScratch`
  set is folded into the running accumulators in place, and the blur temporary is
  reused via a new internal `gaussian_blur_inplace_buf`. Output is **bit-for-bit
  identical** (covered by a new equivalence test against the previous algorithm).
  Criterion single-thread: −15 % at 512², −8 % at 1024². See
  [`docs/performance.md`](docs/performance.md)
  for the profiling, plus the two production throughput levers it documents:
  `rayon` (≈3–4× on real images, bit-identical) and the existing
  `frst_response_fused` (4–6×, but it drops the orientation term and diverges on
  cluttered real imagery — opt-in only).

## [0.2.0] - 2026-05-18

A coordinated public-API revision (see the migration notes in each entry).
Breaking for the `radsym` crate and both binding packages.

### Added

- **`DetectCirclesConfig` builder**: new `DetectCirclesConfig::for_radii(radii)`
  constructor plus chainable `polarity`, `radius_hint`, `min_score`, and
  `gradient_operator` setters, so the common detection case can be expressed
  without assembling the nested stage configs by hand. Purely additive —
  existing struct-literal construction keeps working.
- **`CircleDetection` type alias**: `pub type CircleDetection = Detection<Circle>;`
  for the circle-detection result produced by `detect_circles`, re-exported at
  the crate root and from the prelude. Purely additive — it is the same type as
  `Detection<Circle>`, which continues to work identically.
- **Diagnostics channel**: new `detect_circles_with_diagnostics` returns the
  `Vec<CircleDetection>` result plus a `CircleDetectionDiagnostics` carrying the
  response map, the raw proposals, the rejected candidates (`RejectedProposal` /
  `RejectionReason`), and a per-detection `SupportScoreBreakdown`. The new
  diagnostic types live under `radsym::diagnostics`. Purely additive.

### Changed

- **`multiradius_response` renamed to `frst_response_fused` (breaking)**: the
  fused single-pass FRST variant now uses a `_fused` suffix, matching
  `rsd_response_fused`. Re-exported at the crate root and in the prelude. The
  Python `radsym` package and the WASM `RadSymProcessor` class now also expose
  this as `frst_response_fused` (see below).
- **Python bindings — `multiradius_response` renamed to `frst_response_fused`
  (breaking)**: the Python `radsym.multiradius_response` function is renamed to
  `radsym.frst_response_fused`, matching the Rust crate. Migration: replace
  `radsym.multiradius_response(...)` with `radsym.frst_response_fused(...)`.
- **WASM bindings — `RadSymProcessor.multiradius_response` renamed to
  `frst_response_fused` (breaking)**: the WASM `RadSymProcessor` method for the
  fused single-pass FRST response is renamed to `frst_response_fused`, matching
  the Rust crate and the Python package. The method signature and the
  `Float32Array` output format are unchanged. Migration: replace
  `processor.multiradius_response(...)` with `processor.frst_response_fused(...)`.
- **Python bindings — `Detection.score` is now a `float` (breaking)**:
  `detect_circles` returns `Detection` objects whose `.score` attribute is the
  headline support total as a plain `float` rather than a structured score
  object. Migration: read `detection.score` directly; the per-component
  breakdown (`ringness`, `angular_coverage`, `is_degenerate`) is no longer on
  the detection. The standalone `SupportScore` returned by
  `score_circle_support` / `score_ellipse_support` is unchanged and still
  exposes `total`, `ringness`, `angular_coverage`, and `is_degenerate`.
- **Config split: stable core + `advanced` sub-config (breaking)**: the five
  tuning-heavy config structs now keep only their stable, user-intent fields
  and move their algorithm-acquisition knobs into a dedicated `advanced`
  sub-config:
  - `CircleRefineConfig` keeps `max_iterations`, `convergence_tol`,
    `max_center_drift`; the rest moves to `CircleRefineAdvanced`.
  - `EllipseRefineConfig` keeps `max_iterations`, `convergence_tol`,
    `max_center_shift_fraction`, `max_axis_ratio`; the rest moves to
    `EllipseRefineAdvanced`.
  - `HomographyRerankConfig` keeps `min_radius`, `max_radius`, `radius_step`;
    the rest moves to `HomographyRerankAdvanced`.
  - `HomographyEllipseRefineConfig` keeps `max_iterations`, `convergence_tol`,
    `max_center_shift_fraction`, `max_radius_change_fraction`; the rest moves to
    `HomographyEllipseRefineAdvanced`.
  - `DetectCirclesConfig` keeps `polarity`, `radius_hint`, `min_score`,
    `gradient_operator`, and a new top-level `radii: Vec<u32>` field (the source
    of truth for FRST voting radii); the `frst`, `nms`, `scoring`, and
    `refinement` stage configs move to `DetectCirclesAdvanced`.

  Each config gains a `pub advanced: <Name>Advanced` field; `<Config>::default()`
  is unchanged in effect, and pipeline/refinement results are identical.
  Migration: struct literals that set a moved field must nest it under
  `advanced: <Name>Advanced { .. }`. The new advanced structs are re-exported at
  the crate root.
- **Prelude no longer re-exports the `*Advanced` expert configs**: the
  `radsym::prelude` glob no longer brings `DetectCirclesAdvanced`,
  `CircleRefineAdvanced`, and `EllipseRefineAdvanced` into scope, keeping the
  expert tuning knobs out of the effortless common-case import. They remain
  reachable at the crate root (`radsym::CircleRefineAdvanced`) and via their
  modules. Migration: import the `*Advanced` type explicitly when needed.
- **Growth-prone config and result structs are now `#[non_exhaustive]`
  (breaking)**: the public configuration, advanced sub-config, result, and
  detection-diagnostics structs are now `#[non_exhaustive]`, so fields can be
  added in future releases without breaking downstream code. External crates can
  no longer construct these types with a struct literal (including the
  `..Default::default()` functional-update form) or exhaustively pattern-match
  them without `..`. Affected types:
  - Configs: `DetectCirclesConfig`, `DetectCirclesAdvanced`, `FrstConfig`,
    `RsdConfig`, `NmsConfig`, `ScoringConfig`, `AnnulusSamplingConfig`,
    `CircleRefineConfig`, `CircleRefineAdvanced`, `EllipseRefineConfig`,
    `EllipseRefineAdvanced`, `HomographyRerankConfig`, `HomographyRerankAdvanced`,
    `HomographyEllipseRefineConfig`, `HomographyEllipseRefineAdvanced`,
    `RadialCenterConfig`, `AffineFrstConfig`.
  - Results: `Detection<T>` (and its alias `CircleDetection`),
    `RefinementResult<H>`, `RerankedProposal`, `HomographyRefinementResult`,
    `Proposal`, `HomographyProposal`.
  - Detection diagnostics: `CircleDetectionDiagnostics`, `RejectedProposal`,
    `SupportScoreBreakdown`.

  Migration: construct configs via `Config::default()` followed by field
  assignment instead of a struct literal, e.g.
  `let mut cfg = FrstConfig::default(); cfg.radii = vec![9, 10, 11];`. The
  builders and chainable setters on `DetectCirclesConfig` (`for_radii`,
  `polarity`, …) are unaffected and remain the recommended entry point. Result
  and diagnostics structs are produced by the library, so most consumers need no
  change beyond adding `..` to any exhaustive pattern match.
- **`SupportScore` split into a compact result score and a diagnostic
  breakdown (breaking)**: `SupportScore` is now `{ total }` only — the compact,
  headline result-tier score. The `ringness`, `angular_coverage`, and
  `is_degenerate` evidence components moved to a dedicated
  `SupportScoreBreakdown` type (also `#[non_exhaustive]`). The scoring functions
  `score_circle_support`, `score_ellipse_support`, and
  `score_rectified_circle_support` now return `SupportScoreBreakdown` instead of
  `SupportScore`; `SupportScoreBreakdown::score()` and
  `From<SupportScoreBreakdown> for SupportScore` reduce it to the compact form.
  `Detection::score` stays typed `SupportScore` and now carries only `total`;
  the per-detection breakdown is available through the diagnostics channel
  (`CircleDetectionDiagnostics::score_breakdowns`), and `RejectedProposal::score`
  is now a `SupportScoreBreakdown`. `SupportScore` remains re-exported at the
  crate root and in the prelude; `SupportScoreBreakdown` is reachable via
  `radsym::support::score` and `radsym::diagnostics`. Migration: direct callers
  of the `score_*_support` functions keep `ringness`/`angular_coverage`/
  `is_degenerate` (the functions return the breakdown); code reading those
  components off a `Detection`'s `score` must instead read them from the
  diagnostics' `score_breakdowns` vec, which is index-aligned with the
  detections.

### Removed

- **Root-facade trim (breaking)**: these items are no longer re-exported at the
  crate root — use the module path instead:
  - `radsym::fit_circle`, `radsym::fit_circle_weighted` →
    `radsym::core::circle_fit::*`
  - `radsym::PyramidWorkspace`, `PyramidLevelView`, `OwnedPyramidLevel`,
    `pyramid_level_owned` → `radsym::core::pyramid::*`
  - `radsym::SupportEvidence` → `radsym::support::evidence::SupportEvidence`
  - `radsym::frst_response_single` →
    `radsym::propose::frst::frst_response_single`
  - `radsym::Colormap`, `radsym::DiagnosticImage`, `radsym::response_heatmap`,
    `radsym::overlay_circle`, `radsym::overlay_ellipse` → `radsym::diagnostics::*`
- **Support stage internals narrowed (breaking)**: `support::score::score_at` is
  removed (use `score_circle_support`); `support::coverage` is now a crate-private
  module; `support::annulus::{sample_annulus, sample_elliptical_annulus}` are now
  crate-private. `support::annulus::AnnulusSamplingConfig` remains public.
- **Support intermediate-state modules trimmed (breaking)**: the
  `support::hypothesis` and `support::profile` modules are deleted outright,
  removing the `AnnulusHypothesis`, `CircleHypothesis`, `ConcentricPairHypothesis`
  and `EllipseHypothesis` types together with `RadialProfile`,
  `compute_radial_profile` and `compute_normal_profile` — these had no consumers.
  `support::evidence` is now a crate-private module — its type `SupportEvidence`
  is no longer public. It holds intermediate state that `score_circle_support` /
  `score_ellipse_support` build and consume internally.

## [0.1.4] - 2026-04-09

### Added

- **RSD algorithm in WASM**: `rsd_response` and `rsd_response_fused` methods
  exposed via `RadSymProcessor`, providing ~2x faster magnitude-only proposal
  generation alongside FRST.
- **Fused FRST in WASM**: `multiradius_response` method for single-pass
  multi-radius FRST voting.
- **Proposal extraction in WASM**: `extract_proposals` method returns NMS seed
  proposals as stride-3 `[x, y, score]` arrays for any algorithm.
- **Detailed detection output**: `detect_circles_detailed` returns stride-8
  arrays with score breakdown (ringness, angular coverage) and refinement
  status per detection.
- **Algorithm selector in demo**: choose between FRST, FRST (fused), RSD, and
  RSD (fused) for heatmap and proposal visualization.
- **Seed Proposals panel** in demo showing NMS-extracted proposal locations.
- **Interactive demo in mdBook**: new "Interactive Demo" chapter with embedded
  WASM demo and `book/build.sh` for asset management.
- **demo/README.md** documenting scope, config reference, and overlay features.

### Changed

- **Circle refinement stability**: added `max_center_drift` parameter to
  `CircleRefineConfig` (default: 0.5x radius). Refinement now stops with
  `OutOfBounds` if the center drifts beyond `max_center_drift * radius` from
  its initial position, preventing cascading divergence over multiple
  iterations.
- **`response_heatmap` API**: now accepts an `algorithm` parameter (`"frst"`,
  `"frst_fused"`, `"rsd"`, `"rsd_fused"`) to select the proposal method.
- Demo layout: sidebar and main area scroll independently; Run button moved to
  top of sidebar; gradient magnitude panel restored alongside proposals.
- All 19 config parameters (including `max_center_drift`) exposed in demo UI.

## [0.1.3] - 2026-04-04

### Changed

- **Gradient computation 5x faster**: replaced bounds-checked `.get()` pixel
  access with direct slice indexing in all four gradient functions
  (`sobel_gradient`, `sobel_gradient_f32`, `scharr_gradient`,
  `scharr_gradient_f32`). Loop bounds guarantee in-bounds access.
- **FRST normalization ~10% faster**: special-case `powf(alpha)` for alpha=1
  and alpha=2 (the paper's default) to avoid the general `exp(a*ln(x))` path.
- **FRST voting loop tighter**: hoisted polarity checks and `n as Scalar`
  conversion out of the inner loop; use `mag.recip()` instead of division.
- Enabled `lto = "thin"` and `codegen-units = 1` in the release profile for
  better cross-crate inlining (~1.6x improvement on multiradius at 1024px).
- Pre-allocate annulus sampling `Vec` to avoid incremental growth.

## [0.1.2] - 2026-04-04

### Added

- `scharr_gradient` — Scharr 3×3 gradient operator for `u8` images, providing
  better rotational isotropy than Sobel for circular structure detection.
- `scharr_gradient_f32` — Scharr operator variant accepting `f32` images.
- `GradientOperator` — enum (`Sobel` | `Scharr`) for runtime operator selection;
  derives `serde` under the `serde` feature flag.
- `compute_gradient` — dispatcher that routes a `u8` image to `sobel_gradient`
  or `scharr_gradient` based on `GradientOperator`.
- `compute_gradient_f32` — same dispatcher for `f32` images.
- `gradient_operator` field on `DetectCirclesConfig` (default: `GradientOperator::Sobel`)
  so users can switch the pipeline gradient operator without touching internal code.
- `multiradius_response` — fused multi-radius magnitude-only FRST voting that
  processes all radii in a single pixel pass with one Gaussian blur, instead
  of FRST's per-radius passes. The `alpha` config field is ignored.
- `rsd_response_fused` — same fused single-pass strategy for RSD. Shares the
  voting kernel with `multiradius_response` via an internal helper.
- Criterion benchmarks for both fused variants vs their per-radius originals.
- Python bindings: `multiradius_response` and `rsd_response_fused` exposed
  via `radsym-py`.

## [0.1.1] - 2026-04-03

### Added

- `OwnedImage::into_data()` — consume an image and return the backing `Vec<T>`.
- `ResponseMap::into_response()` — consume a response map and return the
  underlying `OwnedImage<Scalar>`.
- `GradientField::max_magnitude()` — maximum gradient magnitude across the
  entire field (useful for relative-to-absolute threshold conversion).

### Fixed

- `detect_circles` now validates `CircleRefineConfig` eagerly, so invalid
  refinement settings (e.g. `max_iterations = 0`) return `Err(InvalidConfig)`
  instead of being silently swallowed and returning `Ok([])`.

### Changed

- Adapted release CI workflows (`release.yml`, `release-pypi.yml`) for the
  `radsym` package name and workspace version layout.

## [0.1.0] - 2026-04-02

### Added

- **Center proposal generation** via FRST (Loy & Zelinsky, TPAMI 2003) and RSD
  (Barnes, Zelinsky, Fletcher, IEEE T-ITS 2008), with optional rayon parallelism.
- **Homography-aware FRST** (`frst_response_homography`): votes in a rectified
  coordinate frame to handle oblique viewpoints.
- **Non-maximum suppression** (`extract_proposals`) with configurable radius,
  threshold, and detection budget.
- **Spatial deduplication** (`suppress_proposals_by_distance`) for downstream
  post-processing.
- **Annular support scoring** (`score_circle_support`, `score_ellipse_support`)
  measuring gradient alignment and angular coverage.
- **Iterative circle refinement** (`refine_circle`) combining the Parthasarathy
  radial center method (Nature Methods 2012) with annulus-based radius estimation.
- **Iterative ellipse refinement** (`refine_ellipse`) using Fitzgibbon et al.
  direct least-squares fitting (TPAMI 1999) with robust trimming.
- **Homography-aware ellipse refinement** (`refine_ellipse_homography`): fits a
  circle in rectified space and back-projects to an image-space ellipse.
- **One-call pipeline** (`detect_circles`) for the common propose-score-refine
  workflow.
- **Pyramid support** (`pyramid_level_owned`) for coarse-to-fine processing.
- **Kåsa circle fit** (`fit_circle`, `fit_circle_weighted`) for algebraic circle
  fitting (IEEE T-IM 1976).
- **Diagnostics**: response heatmaps (`response_heatmap`) and shape overlays
  (`overlay_circle`, `overlay_ellipse`).
- **Python bindings** (`radsym-py`) via PyO3/maturin exposing the full pipeline
  with numpy I/O.
- Feature flags: `rayon`, `image-io`, `tracing`, `affine`, `serde`.
- Zero unsafe code; zero clippy warnings; 138 unit and integration tests.
- mdBook documentation with full mathematical derivations.

[Unreleased]: https://github.com/VitalyVorobyev/radsym/compare/v0.8.1...HEAD
[0.10.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/VitalyVorobyev/radsym/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/VitalyVorobyev/radsym/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/VitalyVorobyev/radsym/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/VitalyVorobyev/radsym/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.4.4...v0.5.0
[0.4.4]: https://github.com/VitalyVorobyev/radsym/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/VitalyVorobyev/radsym/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/VitalyVorobyev/radsym/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/VitalyVorobyev/radsym/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/VitalyVorobyev/radsym/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/VitalyVorobyev/radsym/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/VitalyVorobyev/radsym/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/VitalyVorobyev/radsym/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/VitalyVorobyev/radsym/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/VitalyVorobyev/radsym/releases/tag/v0.1.0
