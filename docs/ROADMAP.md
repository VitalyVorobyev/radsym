# Roadmap

Open work only, in order. Finished work is in [`CHANGELOG.md`](../CHANGELOG.md),
decisions are in [`decisions/`](decisions/), and algorithms are described in the
[book](../book/src/SUMMARY.md). An item is done when its acceptance test is in the
test suite.

## 0.6.0: breaking cleanup

| Item | Done when |
|---|---|
| Support score weighted by edge strength, aware of polarity, computed on the refined circle, with a non-zero default `min_score` | noise-only images give no detections by default; recall on the ring-grid and surface-hole images is unchanged |
| Failed refinements are rejected (`RefinementFailed`) and near-duplicates merged | every detection is `Converged` or `MaxIterations`; one detection per target |
| Correct GFRS vote offset, distinct affine maps, polarity | a known 24x12 ellipse is recovered within 1 px |
| Proposal backend (unfused, fused, RSD) selectable in `DetectCirclesConfig` | the WASM crate has no pipeline of its own |
| Every config validated, NaN and unbounded counts rejected | one test per field |
| Remove `Annulus` and the `_f32` gradient wrappers; emit `tracing` events or drop the feature | |

## 1. Metrology accuracy

1. Subpixel edge localisation in ellipse and homography refinement. Today: 0.1 px
   center error and 0.2 px axis error (medians) on synthetic discs.
2. Published accuracy benchmark over radius, noise and blur, against ground truth.
3. Covariance of center and radius per detection.
4. One-call `detect_ellipses`.

## 2. Throughput

1. Parallel, allocation-free scoring and refinement. They take 42 of the 56 ms of
   the ring-grid row on the performance page.
2. Reusable-buffer detector for video and line-scan input.

## 3. Reach

1. Python: `.pyi` stubs with `py.typed`, and the diagnostics channel.
2. Search over an unknown radius range through the pyramid.
3. Property tests for determinism and translation invariance.
4. Boolean region masks in addition to the rectangular ROI.

## Not planned

GST (Reisfeld 1995) and iterative voting (Parvin 2007): no use case needs them.
Fused FRST as the pipeline default: its proposals differ too much from the
unfused ones (see [voting performance](development/voting-performance.md)).
