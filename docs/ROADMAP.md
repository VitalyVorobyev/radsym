# Roadmap

Open work only, in order. Finished work is in [`CHANGELOG.md`](../CHANGELOG.md),
decisions are in [`decisions/`](decisions/), and algorithms are described in the
[book](../book/src/SUMMARY.md). An item is done when its acceptance test is in the
test suite.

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
