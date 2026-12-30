# RSD: Radial Symmetry Detector

## Problem

RSD addresses the same center-detection problem as
[FRST](frst.md) -- finding centers of radially symmetric structures in
grayscale images -- but trades discrimination for speed. In time-critical
pipelines (real-time video, large radius sweeps), FRST's orientation
accumulator and $\alpha$-exponent combination step become the bottleneck. RSD
drops both, retaining only magnitude-based voting.

## Algorithm

### Magnitude-only voting

As in FRST, each pixel $p$ with gradient $\mathbf{g}(p)$ and unit direction
$\hat{\mathbf{g}}(p)$ defines affected pixels at radius $n$:

$$p_{+\text{ve}}(n) = p + \operatorname{round}\!\bigl(\hat{\mathbf{g}}(p) \cdot n\bigr),$$

$$p_{-\text{ve}}(n) = p - \operatorname{round}\!\bigl(\hat{\mathbf{g}}(p) \cdot n\bigr).$$

RSD maintains a **single accumulator** $M_n$ per radius. Each voter adds its
gradient magnitude at the affected pixel(s):

$$M_n(q) = \sum_{\{p \,:\, p_{+\text{ve}} = q\}} |\mathbf{g}(p)| \;+\;
           \sum_{\{p \,:\, p_{-\text{ve}} = q\}} |\mathbf{g}(p)|.$$

There is **no orientation accumulator** $O_n$ and **no $\alpha$-exponent
step**. The absence of $O_n$ means RSD cannot distinguish a location where
gradient directions converge coherently from one where strong but
randomly-oriented gradients happen to land. This is the source of the speed /
discrimination trade-off.

### Smoothing and fusion

The accumulator is Gaussian-smoothed exactly as in FRST:

$$S_n = G_{\sigma_n} * M_n, \qquad \sigma_n = k_n \cdot n,$$

and the multi-radius response is the sum over all tested radii:

$$S = \sum_{n \in \mathcal{N}} S_n.$$

As in FRST the kernel has height 1. Each $M_n$ is also divided by $n$, because a
larger circle casts more votes. A full circle then has the same peak at every radius.

### Computational advantage

Per radius, FRST performs three operations per voting pixel (orientation
increment, magnitude increment, combination via $\alpha$-power), plus
normalizes $O_n$ globally. RSD performs one magnitude accumulation per voter.
The Gaussian blur costs the same for both and takes most of the time, so the
measured gain is only about 5%. The larger gain, 4 to 5 times, comes from the fused variant,
which vote all radii into one accumulator and blur once.

### Polarity handling

Polarity logic is identical to FRST: `Bright` votes only at $p_{+\text{ve}}$,
`Dark` only at $p_{-\text{ve}}$, and `Both` votes at both locations. Each
polarity branch is implemented as a separate tight loop to avoid per-pixel
branching.

## When to use

- **Real-time pipelines** where proposal generation must finish within a fixed
  time budget.
- **Large radius sweeps** (many values of $n$): RSD's per-radius cost is lower,
  so the total cost scales more favorably.
- **Coarse proposal stage** followed by a discriminative refinement step (e.g.,
  radial center or ellipse fit) that will reject false positives anyway.

When orientation selectivity matters -- for example, distinguishing a bullseye
from a textured corner -- prefer FRST.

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
    /// Gaussian sigma = smoothing_factor * n. Default: 0.5.
    pub smoothing_factor: f32,
}
```

Note the absence of `alpha` -- no strictness exponent is needed because there
is no orientation accumulator to normalize.

## API usage

Because `RsdConfig` is `#[non_exhaustive]`, construct it from
`RsdConfig::default()` and assign the fields you want to change:

```rust
use radsym::core::gradient::sobel_gradient;
use radsym::core::image_view::ImageView;
use radsym::propose::rsd::{rsd_response, RsdConfig};
use radsym::core::polarity::Polarity;

let image = ImageView::from_slice(&pixels, width, height)?;
let gradient = sobel_gradient(&image)?;

let mut config = RsdConfig::default();
config.radii = vec![8, 10, 12];
config.gradient_threshold = 2.0;
config.polarity = Polarity::Bright;

let response_map = rsd_response(&gradient, &config)?;
// response_map.response() is an OwnedImage<f32> — apply NMS to extract peaks
```

The single-pass fused variant is `rsd_response_fused`. It is a different detector,
not a faster equivalent: with one accumulator for all radii, its peaks can lie
elsewhere. On the ring-grid test image only 3 of 60 fused proposals fall within
2 px of an FRST proposal. Validate on your images before switching.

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
