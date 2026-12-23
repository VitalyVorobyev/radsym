# Roadmap

Open work only, in order. Finished work is in [`CHANGELOG.md`](../CHANGELOG.md),
decisions are in [`decisions/`](decisions/), and algorithms are described in the
[book](../book/src/SUMMARY.md). An item is done when its acceptance test is in the
test suite.

## 1. Throughput

1. Reusable-buffer detector for video and line-scan input.

## 2. Reach

1. Boolean region masks in addition to the rectangular ROI.
2. Elongated targets in `detect_ellipses`. The radius measured for a proposal is close
   to the minor axis when the axis ratio exceeds about 2.2, and refinement fails from
   there. From the mean radius it succeeds: the most tilted ellipse of the demo sample
   `perspective-ellipses` (26 by 11 px) is an example.

## Not planned

Radius search through the pyramid: for separate targets, a single run with radii 15%
apart covers 5 to 100 px (`one_disc_is_found_over_a_wide_range_of_radii`).
GST (Reisfeld 1995) and iterative voting (Parvin 2007): no use case needs them.
Fused voting as the pipeline default: its proposals differ too much from those of
FRST (see [voting performance](development/voting-performance.md)).
