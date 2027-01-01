# Circles Seen at an Angle

A circle on a tilted plane is an ellipse in the image. Its gradients do not point to
its center, which is what voting relies on. This page explains why detection still
works, where it stops, and what to do there.

## What `detect_ellipses` finds

| Targets | Setting | Works down to |
|---|---|---|
| separate | default | axis ratio 0.4 (tilt 66°) |
| separate | `proposer` `RsdFused` | 0.35 (70°) |
| separate | `RsdFused` and `max_axis_ratio` 4 | 0.3 (73°) |
| dense pattern | default | 0.5 (60°) |
| dense pattern | `tilts` | 0.35 (70°), and 0.3 with `max_axis_ratio` 4 |

The axis ratio is the minor by the major axis, the cosine of the tilt for a distant
camera. "Works" means that at least 95% of targets of 10 to 30 px are found in generated
scenes with noise. [Measured results](#measured-results) has the numbers.

## Why votes stay centered

Turn an ellipse by 180° around its center and it is the same ellipse. So are its votes:
for every vote on one side of the center there is one on the other side. They spread
over a small star around the center, and after a blur as wide as that star the peak is
in its middle.

radsym blurs by half the radius. That keeps the peak near the center down to an axis ratio of
about 0.6. Beyond, and for the larger ones of targets voted for together, it may split into
several around the center. For a separate target this does no harm as long as one of them lies inside
the ellipse, because the fit below finds the center itself. In a dense pattern the peak has to be closer:
at axis ratios of 0.5 and 0.34, no fit succeeded from a point 0.8 semi-major axes along the major axis, and
at 0.34 up to half of them failed from 0.4.

Two conditions:

- **The radii have to include the minor axis.** The flat sides of an ellipse are only a
  semi-minor axis away from the center. Votes that go farther leave the ellipse on the
  other side. Start the `radii` at the smallest semi-minor axis you expect.
- **The targets have to be separate.** In a dense pattern the spread votes of neighbors
  run into each other. This is the case for [tilted votes](#tilted-votes).

## Fitting the ellipse

The peak gives a center and no shape. Trying all shapes around it would be slow, but the
gradient directions hold the answer. An edge pixel at $\mathbf{p}$ with unit gradient
$\mathbf{n}$ lies on a tangent of the outline: the line $\mathbf{n} \cdot \mathbf{x} = d$
with $d = \mathbf{n} \cdot \mathbf{p}$. The ellipse with center $\mathbf{c}$ and shape
matrix $M$ (its eigenvalues are the squared semi-axes) touches this line if

$$d^2 = \mathbf{n}^\top (M - \mathbf{c}\mathbf{c}^\top)\,\mathbf{n} + 2d\,(\mathbf{n} \cdot \mathbf{c}).$$

This is linear in the five unknowns $M - \mathbf{c}\mathbf{c}^\top$ and $\mathbf{c}$. One
weighted least-squares fit over all pixels around the peak gives the ellipse, without edge
points and without a start shape.

The size of the target is not known, so this is done in windows of growing size, each 1.3
times the last. One scan of the largest window serves all of them. Each result is then
fitted again to the pixels near its own outline, which drops neighbors and clutter.

Of these ellipses, the one with the best [support](../support/scoring.md) is the
result. If several are nearly as good, as with concentric rings, it is the outermost. The
[contour fit](contour-fit.md) then moves it onto its edge with subpixel accuracy.

Strong blur can spread an edge too wide for this fit. Then the edge search of
[ellipse refinement](ellipse-refine.md) takes over, starting from a circle.

## Tilted votes

If the shape of the ellipse is known, votes can meet in its center again. For an ellipse of
mean radius $r$ and axis ratio $q$, whose unit matrix is $M$, the offset from the edge to
the center is

$$V = \frac{2r}{1+q}\;\frac{M\mathbf{n}}{\sqrt{\mathbf{n}^\top M\,\mathbf{n}}}.$$

![Votes for circles and for tilted circles](../img/tilt.png)

*Rings seen at 70°; the votes for circles, which find none of them; the votes for circles and
six tilts; and the detections, all 131.*

```rust
use radsym::{DetectCirclesConfig, DetectEllipsesConfig, Polarity, Proposer, Tilt};

let search = DetectCirclesConfig::for_radii(8..=13)
    .polarity(Polarity::Dark)
    .proposer(Proposer::RsdFused);
let mut config = DetectEllipsesConfig::from(search);

// The tilt is unknown: circles, and axis ratio 0.45 in six directions.
config.tilts = Tilt::all_directions(0.45, 6);

// The tilt is known, for example from a first rough pose: a single vote.
config.tilts = vec![Tilt::new(0.4, 0.3)];
```

Each tilt costs one [fused vote](rsd.md), and the largest response counts. One axis ratio
serves its neighbors too, so six directions of 0.45 cover 0.3 to 0.6. This is the method
of Ni, Singh and Bahlmann. They use 50 to 200 maps; with all radii fused into each map, a few
are enough.

Leave `tilts` empty for separate targets. The votes cost more there and find nothing new.

`rsd_response_fused_tilted` is the voting step alone.

## The center of the ellipse is not the center of the circle

Under perspective, the image of the circle's center lies slightly off the center of the
ellipse, towards the far side. The difference grows with the size of the circle in the image
and with the tilt. It matters for calibration and pose. If you know the plane,
[homography-aware refinement](homography.md) fits the circle itself. Concentric circles
also allow a correction.

## Measured results

Share of targets found, by axis ratio. The images have noise with a standard deviation of 6 gray
levels, `min_score` is 0.7, and `max_axis_ratio` is 4 for RSD.

| targets | voting | 1 | 0.8 | 0.6 | 0.5 | 0.4 | 0.35 | 0.3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| separate | FRST | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 | 0.96 | 0.00 |
| separate | RSD | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| separate | RSD, 7 tilts | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| concentric | FRST | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.06 |
| concentric | RSD | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| concentric | RSD, 7 tilts | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dense | FRST | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 | 0.23 | 0.02 |
| dense | RSD | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.02 | 0.02 |
| dense | RSD, 7 tilts | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

*Separate* targets are discs of 10 to 30 px among rectangles, *concentric* ones have three edges
around one center, and *dense* ones are rings 2.6 semi-major axes apart.

- **Accuracy:** the center is off by 0.02 to 0.04 px (median), at any ratio. The axes are off by 0.03
  px for round targets, and by up to 0.4 px for narrow rings at ratio 0.3.
- **False detections:** two to three of the rectangles per image pass as ellipses. With `min_score` 0.9
  almost none do, and all targets remain, since a fully visible ellipse scores close to 1. Keep it lower
  if targets are partly hidden.
- **Blur:** with a blur of 3 px, 98% of dense rings are found down to ratio 0.5. With 5 px, half the
  width of the dark band, only 60% are found even without tilt.
- **Time:** each tilt adds one fused vote over the image. The fit works around the proposals only.

`cargo run --release -p radsym --example ellipse_report` prints the full tables.

## Alternatives

Most general ellipse detectors link edge pixels to arcs and group arcs into ellipses (Jia et
al. 2017 and many others). They need no radii and find ellipses of any ratio. They depend
on clean edge chains, though, and repeat work that voting has already done. radsym looks for
round targets of roughly known size, and votes find these in noise, blur and dense patterns.

## References

- Ni, K., Singh, M., Bahlmann, C. "Fast radial symmetry detection under affine
  transformations." *CVPR*, 932--939 (2012).
  doi:[10.1109/CVPR.2012.6247768](https://doi.org/10.1109/CVPR.2012.6247768)
- Latour, P., Van Droogenbroeck, M. "Dual approaches for elliptic Hough transform:
  eccentricity/orientation vs center based." *DGCI*, LNCS 11414 (2019). The tangent equation
  above.
- Ouellet, J.-N., Hébert, P. "Precise ellipse estimation without contour point extraction."
  *Machine Vision and Applications* **21**, 59--67 (2009).
  doi:[10.1007/s00138-008-0141-3](https://doi.org/10.1007/s00138-008-0141-3). Ellipses from
  image gradients without edge points.
- Jia, Q., Fan, X., Luo, Z., Song, L., Qiu, T. "A fast ellipse detector using projective
  invariant pruning." *IEEE Transactions on Image Processing* **26**(8) (2017).
  [arXiv:1608.07470](https://arxiv.org/abs/1608.07470)
