# Roadmap

Open work only, in order. Finished work is in [`CHANGELOG.md`](../CHANGELOG.md),
decisions are in [`decisions/`](decisions/), and algorithms are described in the
[book](../book/src/SUMMARY.md). An item is done when its acceptance test is in the
test suite.

## 1. Throughput

1. Parallel, allocation-free scoring and refinement. They take 42 of the 56 ms of
   the ring-grid row on the performance page.
2. Reusable-buffer detector for video and line-scan input.

## 2. Reach

1. Browser: `detect_ellipses` and uncertainties.
2. Python: `.pyi` stubs with `py.typed`, and the diagnostics channel.
3. Search over an unknown radius range through the pyramid.
4. Property tests for determinism and translation invariance.
5. Boolean region masks in addition to the rectangular ROI.

## Not planned

GST (Reisfeld 1995) and iterative voting (Parvin 2007): no use case needs them.
Fused FRST as the pipeline default: its proposals differ too much from the
unfused ones (see [voting performance](development/voting-performance.md)).
