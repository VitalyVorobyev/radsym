# GFRS: Generalized Fast Radial Symmetry

## Overview

GFRS extends [FRST](frst.md) to detect elliptical symmetry under affine
distortion. When a circular target is viewed under perspective, it projects to
an ellipse. Standard FRST misses such targets because gradient directions no
longer converge to a single center at a single radius. GFRS recovers the
detection by voting for the center of an ellipse instead, for a set of affine
maps.

## Algorithm

An affine map $G$ turns a circle of radius $n$ into an ellipse. For a boundary
pixel of that ellipse with gradient $\mathbf{g}$, the center lies at

$$V = n\,\frac{G G^\top \mathbf{g}}{\lVert G^\top \mathbf{g} \rVert}$$

along or against the gradient, depending on polarity. For every map of a sampled
set:

1. Each pixel votes at its offset $V$ with its gradient magnitude.
2. The accumulator is smoothed and its peak recorded.

The map with the strongest peak gives the center and, through `AffineMap::ellipse`,
the shape. The direction of $V$ is that of the paper, which votes at the fixed
distance $n$. The exact distance lets all votes meet in the center.

On a 24 x 12 px ellipse at any of the sampled angles, the center is found within
1 px. The shape is only as fine as the sampled set; use
[ellipse refinement](ellipse-refine.md) from there.

## Configuration

| Field | Default | Description |
|---|---|---|
| `radius` | `8` | Radius $n$; the semi-major axis for `sample_affine_maps` |
| `polarity` | `Both` | Target polarity |
| `gradient_threshold` | `0.0` | Minimum gradient magnitude to vote |
| `smoothing_factor` | `0.5` | Gaussian sigma as a fraction of `radius` |
| `affine_maps` | 13 maps | `sample_affine_maps(6, 3)`: 6 angles, aspect ratios 0.5, 0.75 and 1 |

The cost is one voting pass and one blur per map.

## Feature gate

GFRS is gated behind the `affine` feature flag:

```toml
radsym = { version = "...", features = ["affine"] }
```

## Reference

Ni, K., Singh, M., Bahlmann, C. "Fast radial symmetry detection under affine
transformations." *IEEE Conference on Computer Vision and Pattern Recognition
(CVPR)*, 932--939 (2012).
doi:[10.1109/CVPR.2012.6247768](https://doi.org/10.1109/CVPR.2012.6247768)
