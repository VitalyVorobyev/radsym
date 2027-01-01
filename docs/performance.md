# Performance

Voting makes passes over whole images, so memory bandwidth limits it, not arithmetic. FRST votes each radius into two
accumulators, then combines and blurs them. Fused RSD votes all radii into one accumulator and blurs once.

## Levers

| lever | effect on results |
|---|---|
| `gradient_threshold > 0` | skips weak pixels; faint targets can be lost |
| `rayon` feature | none |
| `unsafe-opt` feature | none |
| fewer radii | fewer scales covered |
| `rsd_response_fused` instead of `frst_response` | none for a narrow range of sizes, see below |
| `rsd_response_fused_bands` | several radius bands over one image: each radius is voted once; sums differ from separate passes by `f32` rounding |
| fewer `tilts` | dense patterns at strong tilt are lost; each tilt costs one fused vote |

With `rayon`, FRST runs its radii in parallel, about 3x to 4x with five to seven radii on 12 cores. Fused voting
runs strips of the image in parallel, in cache-sized cells (`propose/fused.rs`), so it also gains with one radius.

**FRST or fused.** Share of discs among the first N and 3N peaks, for N discs among rectangles, and share that
`detect_circles` finds:

| sizes, noise | FRST N / 3N | fused N / 3N | FRST found | fused found |
|---|---:|---:|---:|---:|
| 10–30 px, 6 | 0.95 / 1.00 | 0.76 / 1.00 | 1.00 | 1.00 |
| 10–30 px, 15 | 0.84 / 1.00 | 0.75 / 0.99 | 1.00 | 0.99 |
| 10–30 px, 30 | 0.76 / 0.97 | 0.72 / 0.95 | 0.80 | 0.77 |
| 8–80 px, 6 | 0.71 / 1.00 | 0.58 / 0.84 | 1.00 | 0.96 |
| 8–80 px, 15 | 0.56 / 0.93 | 0.49 / 0.85 | 0.86 | 0.84 |

How many peaks of one agree with the other says nothing about either: on `testdata/ringgrid.png` few do, and both lead to
the same rings.

`optimized_frst_is_bit_identical_to_reference` compares the fast FRST path with a plain implementation;
`tests/fused_golden.rs` pins the fused one.

## Ellipses

Share of targets that `detect_ellipses` finds, from `cargo run --release -p radsym --example ellipse_report` (noise 6, all
with `min_score` 0.7):

| targets | voting | 1 | 0.8 | 0.6 | 0.5 | 0.4 | 0.35 | 0.3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| separate | FRST | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 | 0.96 | 0.00 |
| separate | fused | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| separate | fused, limit 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| separate | 7 tilts, limit 4 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| wide | FRST | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 | 0.00 |
| wide | fused | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.00 |
| wide | fused, limit 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.96 |
| wide | 7 tilts, limit 4 | 0.98 | 0.98 | 1.00 | 1.00 | 1.00 | 0.96 | 0.96 |
| concentric | FRST | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.06 |
| concentric | fused | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.09 |
| concentric | fused, limit 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| concentric | 7 tilts, limit 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| board | FRST | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 | 0.23 | 0.02 |
| board | fused | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.02 | 0.00 |
| board | fused, limit 4 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.02 | 0.02 |
| board | 7 tilts, limit 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- *Separate* and *wide* are discs of 10–30 and 8–80 px among rectangles, *concentric* three edges around one center, *board* a
  hexagonal pattern of rings 2.6 semi-major axes apart.
- False detections per image: 2 to 3 rectangles in *separate*, as before the change of the fit; up to 6 in *wide* with FRST,
  mostly noise blobs of a few pixels, and about 1 with fused; almost none in the others. With `min_score` 0.9 at most 0.2 remain and
  the same targets are found. A higher `max_axis_ratio` lets slightly more rectangles pass.
- Center errors are 0.02–0.04 px (median) and up to 0.12 px (95%).
- Axis errors grow with the tilt, to 0.24 px (median) for *board* at ratio 0.4 and 0.4 px at 0.3: at the tips the curvature is
  no longer small against the width of the edge, which the contour fit assumes. The center is not affected.
- Under blur the found axes are off by more than the 1 px that counts as found here. With a blur of 3 px and noise 4, 98% are
  found to ratio 0.5; with 5 px, 60% without tilt.

What was tried and dropped: starting `refine_ellipse` from circles of several radii (lost 30–45% of *concentric* at ratio 0.5 and
nearly all at 0.4); a search along the normals for blurred edges (recovered only part of the blurred rings); tilted
votes by default (finds fewer circles in clutter, and costs a pass per tilt); dividing the weights of the direction fit by
`nᵀMn`, because its residual grows with the distance from the center to the tangent (in 4320 fits to tilted coded rings in a
lattice the median axis errors changed by less than 0.01 px, and wrong outlines rose from 169 to 221).

## Measuring

`cargo bench` for one function, on an idle machine. Between runs on a laptop, 10–30% differences are normal, and moving
between performance and efficiency cores changes a call by about 4x. Ratios measured in one run are the stable signal.

The published [performance page](https://VitalyVorobyev.github.io/radsym/performance/) is drawn from one committed file.
Commit everything first, so that the recorded `git_sha` names the measured code:

```sh
cargo run --release -p radsym --example perf_export --features image-io,serde -- .github/pages/performance/data.json
```

It is single-threaded, with default features, the median of 8 to 50 runs after 5 warm-up runs. `tests/perf_export_ringgrid.rs`,
`tests/perf_export_surf.rs` and `mixed_scene_is_detected_exactly` check the outlines drawn on the page.

## Figures and demo

```sh
cargo run --release -p radsym --example gen_figures --features image-io   # figures of the book and README
./book/build.sh                                                           # WASM demo from demo/, then the book
```
