# Support Scoring

The support score says how well the image supports a circle or ellipse, as a
number in $[0, 1]$. It is roughly the visible fraction of the contour.

## Definition

The gradient $\mathbf{g}$ is sampled at evenly spaced points of the contour, in a
band three samples (at most 3 px) wide across it. Let $s$ be its component along
the contour normal, summed over the band at one point.

- **Ringness** is the coherent share of the gradient,
  $\left|\sum s\right| / \sum \lVert\mathbf{g}\rVert$. On an edge all terms
  point the same way and it is near 1. Unrelated gradients cancel.
- **Angular coverage** is the fraction of points that carry the edge: $s$ is more
  than half of the gradient there and more than a quarter of the average.
- **Total** is the product of the two.

The band is placed on the strongest edge within `annulus_margin` of the
hypothesis, so a slightly wrong radius does not lower the score.

`detect_circles` accepts only edges of the configured polarity. The standalone
functions accept either, as long as it is the same along the contour.

![A disc, half a disc, a square and noise](../img/scoring.png)

*The same circle on a full disc (score 1.0), half a disc (0.5), a square (0.7) and
noise (0.0).*

## Typical values

| Image | Score |
|---|---|
| Full disc, contrast 4 times the noise or more | above 0.9 |
| Full disc, contrast twice the noise | about 0.85 |
| Half-visible disc | about 0.5 |
| Square | 0.6 to 0.7 |
| Pure noise, radius 10 px or more | below 0.2 |
| Pure noise, radius 6 to 10 px | below 0.35 |
| Pure noise, radius 3 to 5 px | up to 0.8 |

Noise does contain small blobs, and blurred noise more so. A shape score cannot
reject those; a `gradient_threshold` can.

## Degenerate evidence

If fewer than `min_samples` points have a gradient, the score is 0 and
`is_degenerate` is set.

## API

`score_circle_support`, `score_ellipse_support` and
`score_rectified_circle_support` return a `SupportScore` with the `total`. Their
`_detailed` variants return a `SupportScoreBreakdown` with all components.

```rust
use radsym::{Circle, PixelCoord, ScoringConfig, score_circle_support};

let circle = Circle::new(PixelCoord::new(50.0, 50.0), 12.0);
let score = score_circle_support(&gradient, &circle, &ScoringConfig::default());
println!("{:.3}", score.total);
```
