# radsym

Rust library that finds circles, rings and ellipses in grayscale images by radial symmetry: voting proposes centres,
support scoring ranks them, refinement makes them subpixel. Composable functions plus one ready pipeline
(`pipeline.rs`), with Python and WebAssembly bindings. Published on crates.io, PyPI and npm (`@vitavision/radsym`).
Its most demanding user is `ringgrid` (`~/vision/ringgrid`, same owner), through the fused voting path.

## Rules

- **Coordinates are `(x = col, y = row)`, and an integer coordinate is the centre of a pixel.** `PixelCoord` is
  `nalgebra::Point2<f32>`, so a nalgebra major version is a breaking change of radsym.
- **Output is bit-identical** for every thread count and with `rayon` or `unsafe-opt` on or off. Parallel sums run over
  a partition that depends on the image and the radii only, in a fixed order (`propose/fused.rs`). Peaks are sorted by
  score, then y, then x. No `HashMap` in an algorithm path.
- **`tests/fused_golden.rs` pins the fused response by hash.** A changed hash moves ringgrid's detections: bump the
  minor version, say so in the changelog, and run ringgrid's gate against the new code.
- **`f32` for pixels and in the public API**; `f64` only inside a solver.
- **Layers:** `core` depends on nothing here; `propose` and `support` on `core`; `refine` on `core` and `support`; `affine`
  on `core` and `propose`; `diagnostics` and `pipeline` on anything.
- **No heavy dependencies**, no OpenCV. The default build has no optional dependency; each capability is a feature. `affine`
  is experimental and may break in a minor release.
- Every public item has rustdoc. An algorithm names its paper there and in `book/src/references.md`.
- **Claims need evidence**: a failing test before a fix, a criterion run on an idle machine before and after a speedup.
  Test and publish numbers on scenes with ground truth, at a scale the detector can find.
- Private images stay in the gitignored `data/`. Never publish their pixels; publish a generated stand-in.
- Ask when the goal is ambiguous, and push back on a request that would worsen the design.

## Checks (what CI runs)

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo xtask emit-schemas --check                       # without --check after changing a config type
cargo test --workspace --exclude radsym-wasm --all-features
cargo test -p radsym --no-default-features             # also with --features rayon, and with unsafe-opt
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
cargo test -p radsym-wasm --lib && wasm-pack build crates/radsym-wasm --target web --release
wasm-pack test --headless --safari --release crates/radsym-wasm    # CI uses --chrome
```

Test feature sets with `-p radsym`: in a `--workspace` build, `radsym-py` turns `rayon` and `image-io` back on.
Test images are in Git LFS.

## Release

Only when the user asked for it. The version lives in the root `Cargo.toml` alone; `pyproject.toml` reads it. Bump it, run
`cargo update --workspace` (never a plain `cargo update`), move the changelog's Unreleased section, merge the PR, then
push the tag `vX.Y.Z`: it publishes to crates.io, PyPI and npm. A macOS job cancelled with "not acquired by Runner" is
missing capacity: `gh run rerun <id> --failed`.

## Docs

`docs/design.md`: decisions and their reasons. `docs/performance.md`: how to measure, levers, what was rejected.
`docs/ROADMAP.md`: open work and what is not planned. `book/`: algorithms, for users. Developer docs hold what is true
now, rewritten in place; history belongs to git and `CHANGELOG.md`.
