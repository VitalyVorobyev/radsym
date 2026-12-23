# Performance methodology

The published performance page
(`https://VitalyVorobyev.github.io/radsym/performance/`) is rendered from a
single committed data file, `.github/pages/performance/data.json`, produced by a
reproducible harness. This document explains what is measured and how to
regenerate it.

## What the page shows

1. **Per-image stage breakdown**: gradient, voting, extraction, scoring and
   refinement for three images.

   | Image | Pipeline |
   |---|---|
   | 12 discs of radius 7 to 36 in noise, 480x320 | `detect_circles` (FRST) |
   | `testdata/ringgrid.png` | RSD voting, two ellipse fits per ring |
   | synthetic surface hole, 2048x1536 | pyramid, FRST voting, ellipse fits, repeated at full resolution |

   Voting dominates the discs, which are few. On the ring grid, refinement takes most
   of the time: two ellipse fits for each of about 120 rings. Scoring is cheap
   everywhere.

   `tests/perf_export_ringgrid.rs`, `tests/perf_export_surf.rs` and
   `mixed_scene_is_detected_exactly` check the outlines drawn on the page. Rings
   without a label are grey.

2. **Voting-backend throughput** — FRST vs RSD, unfused vs fused, across image
   sizes, on synthetic disks with the gradient precomputed (radii `[5,7,9,11,13]`).

3. **Refinement cost** — per-call p50 (microseconds) of `radial_center`,
   `circle`, `ellipse`, and homography-aware ellipse refinement.

## Methodology

- **Single-threaded**, default features (no `rayon`).
- **Median of repeated runs.** Each measurement warms up (5 iterations) then
  takes the median (p50) of the timed iterations. Inputs and outputs are passed
  through `std::hint::black_box` so the optimizer cannot hoist or elide the work.
- **Adaptive repeat count.** Sub-megapixel images use 50 reps; larger images use
  fewer (20 for ~1 MP, 8 for the multi-megapixel surface-hole image) to keep the
  whole run to a few minutes. Medians stay stable.
- **Release build.** Timings are only meaningful with optimizations on.

> **Reading the absolute numbers.** On a laptop, a single plain-binary run is
> subject to OS scheduling and frequency/thermal state (on Apple Silicon, the
> P-core/E-core split alone moves an unfused-FRST call by ~4× for *identical*
> machine code). Run-to-run variance of ±10–30% on absolute timings is normal.
> The **cross-algorithm and cross-size ratios** on the page are the stable
> signal — they are measured in the same run, so drift cancels. Treat the
> absolute milliseconds as order-of-magnitude, not precise.

## Regenerate

The numbers are generated on a known machine and committed (CI runners are
shared and noisy, so absolute timings there are not comparable over time). The
`meta` block in `data.json` records the CPU, rustc version, and git SHA the
numbers were measured against.

```sh
cargo run --release -p radsym --example perf_export --features image-io,serde \
  -- .github/pages/performance/data.json
```

Commit everything first, so that `git_sha` names the measured code. Pass `-` as
the output path to print the JSON instead.

## Figures of the book

`gen_figures` draws them from real detections; the README shows one of them from the
published site.

```sh
cargo run --release -p radsym --example gen_figures --features image-io
```

## Refreshing the WASM demo

The interactive demo's canonical source is `demo/` at the repo root
(HTML/CSS/JS + sample images). The built WASM package (`pkg/*.wasm`) is a
gitignored build artifact both there and in the generated `book/src/demo/`
copy the build script stages it into. To rebuild against the current source:

```sh
./book/build.sh    # requires wasm-pack + mdbook
```

This rebuilds the WASM package, stages it into `book/src/demo/`, and rebuilds
the book. The `Docs` workflow then bundles it on the next push to `main`.
