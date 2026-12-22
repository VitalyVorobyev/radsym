# radsym

Rust library for radial symmetry detection: center proposal generation, local
circular/elliptical support analysis, support scoring, and local image-space
refinement. CPU-first, deterministic, composable tools — not a monolithic pipeline.

## Build Commands

```sh
cargo fmt --all                                                    # format
cargo clippy --workspace --all-targets --all-features -- -D warnings  # lint
cargo test --workspace --all-features                              # test (all)
cargo test -p radsym --no-default-features                         # test (minimal; --workspace would re-enable rayon via radsym-py)
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps  # docs (CI enforces)
cargo bench                                                        # benchmarks
wasm-pack build crates/radsym-wasm --target web                    # WASM build
wasm-pack test --safari --headless --release crates/radsym-wasm    # WASM tests (Safari)
```

## Architecture

Workspace with three crates plus a dev-tooling `xtask`:

- `crates/radsym/`      — core Rust library
- `crates/radsym-py/`   — Python bindings via PyO3
- `crates/radsym-wasm/` — WebAssembly bindings via wasm-bindgen (npm: `@vitavision/radsym`)
- `xtask/`              — dev tooling (`cargo xtask emit-schemas [--check]`), not published

### radsym modules

- `core/`         — types, image view, errors, NMS, geometry, gradient (Sobel/Scharr),
                     homography, circle fitting (Kåsa)
- `propose/`      — FRST, RSD, center voting, proposal extraction,
                     homography-aware FRST and reranking
- `support/`      — annulus sampling, coverage analysis, evidence types, scoring
- `refine/`       — Parthasarathy radial center, circle/ellipse refinement,
                     homography-aware ellipse refinement
- `affine/`       — (feature-gated) affine-aware extensions (GFRS)
- `diagnostics/`  — heatmaps, overlays, export

## Coordinate Convention

**(x=col, y=row)** everywhere. Matches `nalgebra::Point2<f32>`. x increases
rightward, y increases downward. `PixelCoord = nalgebra::Point2<f32>`.

## Scalar Precision

`f32` everywhere for pixel-level computation. No `f64` in public API.

## Feature Flags

- `default = []` (no default features)
- `rayon` — parallel execution
- `image-io` — file I/O via `image` crate
- `tracing` — structured logging
- `affine` — experimental affine-aware extensions
- `serde` — serialization for configs/results
- `schemars` — `JsonSchema` for the detection config types (implies `serde`);
  `cargo xtask emit-schemas` writes `schemas/detect_circles_config.json`
  (CI runs it with `--check`; re-emit and commit after changing a config type)
- `unsafe-opt` — unchecked-indexing fast paths in the voting hot loops (RSD/FRST
  scatter). Indices proven in-bounds by preceding range checks; identical output
  to the safe build. Off by default; opt in for the voting speedup.

## Dependency Rules

- `core/` must not depend on algorithm modules
- `propose/`, `support/` depend only on `core/`
- `refine/` depends on `core/` and `support/`
- `affine/` depends on `core/` and `propose/`
- `diagnostics/` may depend on all other modules
- No opencv or heavy vision deps. `nalgebra` only for linear algebra.

## Key Conventions

- `thiserror` for all error types
- Concrete `ImageView<'a, T>` struct for image abstraction (not a trait)
- No allocations in hot loops where avoidable
- Deterministic output ordering
- Every public item must have rustdoc
- Literature traceability: algorithm implementations must cite source paper

## Versioning

- **Single source of truth**: `[workspace.package] version` in root `Cargo.toml`
- `crates/radsym/Cargo.toml` and `crates/radsym-py/Cargo.toml` use
  `version.workspace = true`
- `crates/radsym-py/pyproject.toml` uses `dynamic = ["version"]` so maturin
  reads the version from `Cargo.toml` automatically — **never hardcode a
  version in pyproject.toml**
- When bumping the version: update **only** root `Cargo.toml` and `CHANGELOG.md`

## Testing

- Synthetic test generators for circles, rings, ellipses
- Property tests: deterministic ordering, translation sanity
- Benchmark with criterion before optimizing hot paths
- **Performance metrics and overlays must be evaluated on sensible,
  ground-truthed examples — not dummy computation.** The performance page and
  any published detection overlay must exercise the detector at a realistic
  scale on a feature it can actually find (verified against ground truth), so
  the numbers and pictures reflect real detection quality. Configs must match
  the feature scale (e.g. pyramid-downscale large features rather than searching
  mismatched radii). Examples that use private data must not publish its pixels —
  validate privately and publish a generated stand-in instead.

## Working Principles

- **Every conclusion must be backed by reproducible proof.** Do not claim
  something works, is correct, or is equivalent without a passing test, a
  concrete benchmark result, or a verifiable code trace. "It should work" is
  not acceptable — run the test, show the output.
- **When in doubt, stop and ask.** If a requirement is ambiguous, a design
  trade-off is unclear, or you are unsure whether a change is safe, ask the
  user before proceeding. Do not guess or assume intent.

## Algorithm Families

| Family | Module | Source |
|--------|--------|--------|
| FRST | `propose::frst` | Loy & Zelinsky, ECCV 2002 / TPAMI 2003 |
| RSD | `propose::rsd` | Barnes, Zelinsky, Fletcher, IEEE T-ITS 2008 |
| Radial center | `refine::radial_center` | Parthasarathy, Nature Methods 2012 |
| GFRS | `affine::propose` | Ni, Singh, Bahlmann, CVPR 2012 |
| Kåsa circle fit | `core::circle_fit` | Kåsa, IEEE T-IM 1976 |
| Gradient thinning (NMS) | `core::gradient::thin_gradient` | Canny, IEEE TPAMI 1986 |
| Ellipse refinement | `refine::ellipse` | Fitzgibbon et al., TPAMI 1999 |
| Homography FRST | `propose::homography` | Novel: FRST in rectified space |
| Homography refinement | `refine::homography` | Novel: circle fit in rectified space |
