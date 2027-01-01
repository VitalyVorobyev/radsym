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

**Two voting algorithms.** FRST is the default: it ranks targets best and copes with a wide range of sizes. Fused RSD is
several times faster and equally good for a narrow range. RSD with one map per radius was as slow as FRST and less
selective, so it was removed.

**Ellipses are found by voting for circles, then fitting.** The votes of an ellipse are symmetric around its center, so a
blurred peak lies there or close by, and only the shape is missing. A linear fit to the gradient directions gives it
(`refine/gradient_ellipse.rs`). The alternative, one vote per possible shape (Ni et al. 2012), costs a pass over the image
for each and finds no more separate targets. In dense patterns the votes of neighbors mix, so there a few tilts can
be voted for (`Tilt`), at the caller's request. This is part of fused voting, not a module of its own.

**The fit to directions alone is not a result.** It takes the position of every pixel as exact. The bias from this cancels
around a whole outline, but not on an arc, and nothing in the fit reports how much of the outline it saw. Median center
errors of targets with a semi-major axis of 30 px, cut off by the image border across the major axis:

| axis ratio | cut at | no noise | noise 4 |
|---|---|---:|---:|
| 1 | half the radius from the center | 0.3 px | 0.5 px |
| 1 | the center | 4.5 px | 5.6 px |
| 0.5 | half the semi-major axis from the center | 1.4 px | 2.0 px |
| 0.35 | half the semi-major axis from the center | 3.6 px | 10.7 px |

`detect_ellipses` therefore scores every fit and moves it onto its edge. On the same images it is within 1 px of the center or
finds nothing. Any other caller needs checks of its own.

**The ray search of `refine_ellipse` stays.** The fit to directions does not replace it: with strong blur it ends too far from
the edge. Without the ray search, `detect_ellipses` finds 107 instead of 128 rings on `testdata/ringgrid.png` (dark, radii
14 to 26).

**No arc grouping.** The usual general ellipse detectors link edges to arcs. That is a second detector next to voting, and it
needs clean edge chains. AAMED, a strong one, is GPL-2.0 and needs OpenCV.

**Diagnostics are an RGBA buffer.** Heatmaps and overlays draw into `DiagnosticImage`; PNG export needs `image-io`. Vector or
interactive output belongs in downstream tools.
