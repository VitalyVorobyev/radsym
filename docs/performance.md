# Performance

Voting makes passes over whole images, so memory bandwidth limits it, not arithmetic. FRST votes each radius into two
accumulators, then combines and blurs them. RSD uses one. Fused RSD votes all radii into one accumulator and blurs once.

## Levers

| lever | effect on results |
|---|---|
| `gradient_threshold > 0` | skips weak pixels; faint targets can be lost |
| `rayon` feature | none |
| `unsafe-opt` feature | none |
| fewer radii | fewer scales covered |
| `rsd_response` instead of `frst_response` | loses the orientation term, about 5% faster |
| `rsd_response_fused` | a different detector, see below |
| `rsd_response_fused_bands` | several radius bands over one image: each radius is voted once; sums differ from separate passes by `f32` rounding |

With `rayon`, FRST and RSD run their radii in parallel, about 3x to 4x with five to seven radii on 12 cores. Fused voting
runs strips of the image in parallel, in cache-sized cells (`propose/fused.rs`), so it also gains with one radius.

**Fused voting does not replace FRST.** Without per-radius maps it cannot suppress structure that is not radially
symmetric. Peaks agree within a few pixels on clean discs, but on `testdata/ringgrid.png` only 3 of 60 fused proposals lie
within 2 px of an FRST one, and on a private surface image 0 of 10. Check it on your own images; it is not the
pipeline default for this reason.

`optimized_frst_is_bit_identical_to_reference` compares the fast FRST path with a plain implementation;
`tests/fused_golden.rs` pins the fused one.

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
