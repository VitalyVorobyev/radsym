# Design decisions

What was decided, why, and what it costs. How the algorithms work is in the [book](../book/src/SUMMARY.md); the module
layers and the working rules are in [`CLAUDE.md`](../CLAUDE.md).

**Functions, not a framework.** Each stage (gradient, voting, extraction, scoring, refinement) is a function from
borrowed data to an owned result, usable alone. `pipeline.rs` composes them for the common case. No global state.

**One crate with modules.** Users take one dependency, and boundaries between modules can move without a breaking release.
Splitting is worth it only when a part needs its own version.

**`(x = col, y = row)`, integers at pixel centres.** Matches `nalgebra::Point2`. On a canvas, where pixel `(0, 0)` covers
the square from 0 to 1, an overlay draws coordinate `c` at `c + 0.5`. Libraries that use `(row, col)` need a swap at the
boundary.

**`ImageView<'a, T>` is a struct, not a trait.** A slice, a size and a stride cover every caller, including regions of
interest without a copy, and avoid generic code over image types. Callers of other image libraries pass their buffer.

**`f32` for pixels.** Half the memory traffic of `f64`, which is what limits voting; far more precise than image noise
allows. Small solvers use `f64` inside and return `f32`.

**Determinism.** The same input gives the same bits on a platform, for any thread count and feature set, so tests can compare
exactly and algorithm changes are visible. The price: parallel sums need a fixed partition and order, not a
reduction by whichever thread is ready.

**Features are opt-in.** The default build compiles nothing optional.

| feature | adds |
|---|---|
| `rayon` | parallel voting, blur, gradient, extraction and refinement, same output |
| `unsafe-opt` | unchecked indexing in the voting loops after a range check, same output |
| `image-io` | reading and writing image files |
| `serde`, `schemars` | configs and results as JSON; JSON Schemas of the configs |
| `affine` | GFRS voting for ellipses; experimental, outside semver |

An experimental module becomes stable when it is validated on real data, its API has settled and it is fast enough without
special tuning.

**Diagnostics are an RGBA buffer.** Heatmaps and overlays draw into `DiagnosticImage`; PNG export needs `image-io`. Vector or
interactive output belongs in downstream tools.
