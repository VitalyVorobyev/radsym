# Roadmap

Open work only, in order. Finished work is in [`CHANGELOG.md`](../CHANGELOG.md),
decisions are in the [design notes](design.md), and algorithms are described in the
[book](../book/src/SUMMARY.md). An item is done when its acceptance test is in the
test suite.

Research on ring targets that uses this library is indexed in ringgrid:
[research wiki](https://github.com/VitalyVorobyev/ringgrid/blob/main/research/README.md).

## 1. Throughput

1. Reusable-buffer detector for video and line-scan input.

## 2. Reach

1. Boolean region masks in addition to the rectangular ROI.

## Not planned

Radius search through the pyramid: for separate targets, a single run with radii 15%
apart covers 5 to 100 px (`one_disc_is_found_over_a_wide_range_of_radii`).
GST (Reisfeld 1995) and iterative voting (Parvin 2007): no use case needs them.
Fused voting as the pipeline default: it misses targets when sizes span a factor of 10
(see [performance](performance.md)).
A general ellipse detector from linked edges (see [design](design.md)).
