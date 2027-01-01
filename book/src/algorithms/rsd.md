# RSD: Radial Symmetry Detector

## Problem

RSD finds centers of round structures, as [FRST](frst.md) does, but several times faster. It
drops the orientation accumulator and the exponent $\alpha$, and votes all radii into
one map.

## Algorithm

Each pixel $p$ with gradient $\mathbf{g}(p)$ and unit direction $\hat{\mathbf{g}}(p)$ adds
its gradient magnitude at every radius $n$ of the set $\mathcal{N}$:

$$M(q) = \sum_{n \in \mathcal{N}} \;\sum_{\{p \,:\, p \pm \operatorname{round}(n\,\hat{\mathbf{g}}(p)) = q\}} |\mathbf{g}(p)|.$$

`Bright` votes along the gradient (+), `Dark` against it (−), `Both` in both directions. The
map is then blurred once, with $\sigma$ = `smoothing_factor` times the median radius.

FRST needs two accumulators and a blur for each radius. The blur takes most of the time,
so a single one makes the difference: on a 1024 × 1024 image with five radii, 3.1 ms
instead of 20.8 ms on one thread.

## FRST or RSD?

| | FRST | RSD |
|---|---|---|
| Time | grows with the number of radii | several times less |
| Ranking of the peaks | the first N peaks hold 84% of N targets | 75%; needs more proposals to reach them all |
| Sizes from 8 to 80 px together | all found: each radius has its own blur | 96%: one blur has to suit all sizes |
| Strong tilt | misses some beyond 66° | better, and can vote for [tilted circles](tilted-circles.md#tilted-votes) |

The numbers are from generated scenes of discs and rectangles in noise. When the sizes are
known within a factor of about three, `detect_circles` and `detect_ellipses` find the same
targets with either, because they refine and score every proposal. Then choose `RsdFused` for
speed. FRST is the default because it also copes with a wide range of sizes.

## Configuration

`RsdConfig` is `#[non_exhaustive]`; its fields are:

```rust
pub struct RsdConfig {
    /// Discrete radii to test (pixels). Default: [3, 5, 7, 9, 11].
    pub radii: Vec<u32>,
    /// Minimum gradient magnitude for voting. Default: 0.0.
    pub gradient_threshold: f32,
    /// Which polarity to detect. Default: Both.
    pub polarity: Polarity,
    /// Gaussian sigma = smoothing_factor * median radius. Default: 0.5.
    pub smoothing_factor: f32,
}
```

## API usage

Construct `RsdConfig` from `default()` and assign the fields you want to change:

```rust
use radsym::core::gradient::sobel_gradient;
use radsym::core::image_view::ImageView;
use radsym::propose::rsd::{rsd_response_fused, RsdConfig};
use radsym::core::polarity::Polarity;

let image = ImageView::from_slice(&pixels, width, height)?;
let gradient = sobel_gradient(&image)?;

let mut config = RsdConfig::default();
config.radii = vec![8, 10, 12];
config.gradient_threshold = 2.0;
config.polarity = Polarity::Bright;

let response_map = rsd_response_fused(&gradient, &config)?;
// response_map.response() is an OwnedImage<f32> — apply NMS to extract peaks
```

### Several radius bands over one gradient

Multi-scale and adaptive searches run the fused pass several times over the
same gradient with overlapping radius ranges. `rsd_response_fused_bands` takes
all the bands at once (`RsdBandsConfig`: the bands, each with its own radii and
smoothing factor, plus the shared gradient threshold and polarity), cuts the
union of their radii into segments at the band boundaries, votes every
distinct radius once, and returns one response map per band — equal to the
per-band `rsd_response_fused` up to `f32` rounding.

```rust
use radsym::{Polarity, RsdBand, RsdBandsConfig, rsd_response_fused_bands};

let config = RsdBandsConfig::new(
    vec![
        RsdBand::new((4..=27).collect(), 0.5),
        RsdBand::new((8..=64).collect(), 0.5),
        RsdBand::new((2..=142).collect(), 0.5),
    ],
    gradient_threshold,
    Polarity::Both,
);
let maps = rsd_response_fused_bands(&gradient, &config)?; // one per band
```

Voting a segment takes up to six images of scratch memory;
`scratch_budget_bytes` (default 256 MiB) caps it, voting the segments in
groups past it, without changing the output.

### Parallelism and determinism

The fused passes vote the image cell by cell, 128 × 32 pixels at a time, into
accumulators small enough for the processor caches; that keeps a vote about
equally fast on a 12-megapixel image and a small one. With the `rayon` feature
the rows of cells are voted in parallel, and so are the segments of the
multi-band pass. The cells do not depend on the thread count and are summed in
a fixed order, so the output is bit-identical with `rayon` on or off and for
any number of threads.

## Reference

Barnes, N., Zelinsky, A., Fletcher, L.S. "Real-time speed sign detection using
the radial symmetry detector." *IEEE Transactions on Intelligent Transportation
Systems* **9**(2), 322--332 (2008).
doi:[10.1109/TITS.2008.922935](https://doi.org/10.1109/TITS.2008.922935)
