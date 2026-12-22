# Contour Fit and Accuracy

`refine_circle`, `refine_ellipse` and `refine_ellipse_homography` first find the
edge, then fit the shape to all of it at once. This last step sets their accuracy.

## Method

The shape moves to where the gradient across its contour, summed over the contour,
is largest. No single edge point has to be detected, so the fit stays accurate in
noise.

At each contour point the gradient component $s$ along the normal is sampled at
$-1$, $0$ and $1$ px, about one point per pixel of circumference. The slope
$(s_1 - s_{-1}) / 2$ says how far the edge is off. A Gauss-Newton step combines the
slopes of all points into an update of the shape parameters, weighting each point
by its edge strength. It repeats until no point moves by more than 0.001 px.

**Blur correction.** Blur moves the steepest point of a curved edge towards the
center of curvature by $\sigma^2 \kappa / 2$, for an edge of width $\sigma$ and
curvature $\kappa$ (Bouma et al. 2005). The fit measures $\sigma$ from the profile
and moves the contour back. For $\sigma = 2$ px and a radius of 20 px that is
0.1 px.

## Uncertainty

The result carries an `Uncertainty`: the covariance of the center and the standard
deviation of the (mean) radius. It comes from the scatter of the slopes along the
contour, so it needs no noise model and grows with noise, texture and missing
edges. In white noise the sigmas are within about 20% of the actual errors. Errors
common to the whole contour, such as lens distortion, are not included.

## Accuracy

Errors in pixels for 200 random targets per row, 100 grey levels above the
background, in 8-bit images. Noise is the standard deviation in grey levels, blur
the Gaussian sigma in pixels. Refinement starts up to 10% off in radius and
position. All targets were found.

### Circle (`refine_circle`)

| Radius | Noise | Blur | Center, median | Center, 95% | Axes, bias | Axes, 95% |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 0.7 | 0.012 | 0.026 | +0.004 | 0.020 |
| 12 | 2 | 0.7 | 0.011 | 0.022 | +0.001 | 0.015 |
| 20 | 2 | 0.7 | 0.009 | 0.016 | +0.001 | 0.012 |
| 40 | 2 | 0.7 | 0.006 | 0.013 | +0.000 | 0.008 |
| 20 | 0 | 0.7 | 0.006 | 0.009 | +0.001 | 0.007 |
| 20 | 10 | 0.7 | 0.035 | 0.068 | +0.003 | 0.045 |
| 20 | 20 | 0.7 | 0.070 | 0.137 | +0.005 | 0.088 |
| 20 | 2 | 0 | 0.009 | 0.015 | +0.001 | 0.011 |
| 20 | 2 | 2 | 0.041 | 0.085 | +0.004 | 0.049 |

### Ellipse with aspect ratio 0.7 (`refine_ellipse`)

| Radius | Noise | Blur | Center, median | Center, 95% | Axes, bias | Axes, 95% |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 0.7 | 0.016 | 0.032 | +0.005 | 0.035 |
| 12 | 2 | 0.7 | 0.014 | 0.028 | +0.003 | 0.028 |
| 20 | 2 | 0.7 | 0.010 | 0.020 | +0.002 | 0.020 |
| 40 | 2 | 0.7 | 0.007 | 0.016 | +0.001 | 0.014 |
| 20 | 0 | 0.7 | 0.007 | 0.013 | +0.002 | 0.013 |
| 20 | 10 | 0.7 | 0.038 | 0.081 | +0.004 | 0.078 |
| 20 | 20 | 0.7 | 0.075 | 0.161 | +0.005 | 0.161 |
| 20 | 2 | 0 | 0.010 | 0.019 | +0.003 | 0.020 |
| 20 | 2 | 2 | 0.044 | 0.098 | +0.005 | 0.102 |

### Circle under a known homography (`refine_ellipse_homography`)

| Radius | Noise | Blur | Center, median | Center, 95% | Axes, bias | Axes, 95% |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 0.7 | 0.015 | 0.030 | +0.002 | 0.020 |
| 12 | 2 | 0.7 | 0.016 | 0.030 | +0.002 | 0.014 |
| 20 | 2 | 0.7 | 0.013 | 0.023 | +0.001 | 0.009 |
| 40 | 2 | 0.7 | 0.007 | 0.015 | +0.002 | 0.009 |
| 20 | 0 | 0.7 | 0.010 | 0.014 | +0.001 | 0.005 |
| 20 | 10 | 0.7 | 0.037 | 0.079 | +0.003 | 0.041 |
| 20 | 20 | 0.7 | 0.069 | 0.156 | +0.004 | 0.082 |
| 20 | 2 | 0 | 0.014 | 0.023 | +0.002 | 0.007 |
| 20 | 2 | 2 | 0.045 | 0.092 | +0.005 | 0.055 |

Reproduce with `cargo run --release -p radsym --example accuracy_report`.

Real edges are less regular than these. On the ring-grid image in `testdata/`,
which is partly out of focus, the median difference to independent labels is about
0.2 px.
