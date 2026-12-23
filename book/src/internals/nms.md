# Non-Maximum Suppression

## Overview

Non-maximum suppression (NMS) extracts discrete peak locations from a
continuous 2D response map (e.g., the output of [FRST](../algorithms/frst.md)
or [RSD](../algorithms/rsd.md)). It suppresses nearby weaker responses to
produce a sparse set of well-separated candidate centers.

## Algorithm

For each pixel in the response map:

1. Skip the pixel if its value is below `threshold`. Pixels closer than `radius`
   to the image border are never peaks.
2. Compare against all pixels within a square window of half-size `radius`.
   No neighbor in the window may be greater. Of several equal maxima, such as the
   flat top left by a target centered between two pixels, the first in raster
   order is kept.
3. Collect all qualifying peaks and sort by descending score.
4. Truncate to `max_detections` entries.

These rules define the result. The implementation gets there faster, with the block
algorithm of Neubeck and Van Gool (ICPR 2006). Two pixels of a block of
`radius + 1` pixels on a side are within reach of each other, so only the largest pixel
of each block has to be compared with its window.

The result is a `Vec<Peak>`, where each `Peak` carries a `PixelCoord`
(sub-pixel position at integer coordinates) and a `score` (the response
value at that location). Peaks are returned in descending score order,
providing a natural ranking for downstream stages.

`non_maximum_suppression` and `Peak` are exposed under `radsym::core::nms`.
`extract_proposals` is the higher-level wrapper that runs NMS on a `ResponseMap`
and returns `Proposal` values.

## Configuration

`NmsConfig` is `#[non_exhaustive]`; construct it from `NmsConfig::default()`
and assign fields. Its fields are:

```rust
pub struct NmsConfig {
    /// Suppression radius (half-window size in pixels). Default: 5.
    pub radius: usize,
    /// Minimum response to consider. Default: 0.0.
    pub threshold: f32,
    /// Maximum number of peaks to return. Default: 1000.
    pub max_detections: usize,
}
```

| Field | Effect of increasing |
|-------|---------------------|
| `radius` | Fewer, more spread-out peaks |
| `threshold` | Eliminates weak candidates early |
| `max_detections` | Higher budget cap, more proposals to evaluate |
