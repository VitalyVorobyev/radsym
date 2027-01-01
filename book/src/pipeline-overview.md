# Pipeline Overview

```text
           ┌─────────┐   ┌────────┐   ┌───────┐
 gradient ─▶ propose ├──▶ refine ├──▶ score ├──▶ detections
           └─────────┘   └────────┘   └───────┘
```

![Input image, center votes, detected circles](img/pipeline.png)

*Discs and rectangles in noise, the vote map with its peaks marked, and the
detections. The rectangles collect some votes, but their edges do not score as circles
(`min_score` is 0.7 here).*

`detect_circles` and `detect_ellipses` run all stages. Each stage is also a public pure function, so
you can skip, repeat or replace it.

| Stage | Input | Output |
|---|---|---|
| `compute_gradient` | `ImageView<u8, u16 or f32>` | `GradientField` |
| `frst_response`, `rsd_response_fused` | `GradientField` | `ResponseMap` |
| `extract_proposals` | `ResponseMap` | `Vec<Proposal>` |
| `refine_circle`, `refine_ellipse` | `GradientField` and a hypothesis | `RefinementResult` |
| `score_circle_support`, `score_ellipse_support` | `GradientField` and a hypothesis | `SupportScore` |

## 1. Propose

Every pixel votes at a distance of one candidate radius along its gradient, where
the center would be if the pixel lay on a circle of that radius. Peaks of the vote
map are the proposals. [FRST](algorithms/frst.md) also rewards votes that agree in
direction; [RSD](algorithms/rsd.md) counts magnitude only and is several times faster. The
`proposer` field selects the algorithm.

`detect_circles` then gives each proposal a radius: that of the strongest circular
edge around it, within the range of the candidate radii.

## 2. Refine

[Circle refinement](algorithms/circle-fit.md) alternates a
[radial-center](algorithms/radial-center.md) fit with a new measurement of the
radius. [Ellipse refinement](algorithms/ellipse-refine.md) searches edge points
along rays and fits them.

The result carries a `RefinementStatus`. `detect_circles` drops proposals that end
as `Degenerate` (no circular edge) or `OutOfBounds` (drifted too far).

`detect_ellipses` differs in this stage only: it fits, and then scores, ellipses. It finds
separate circles tilted by up to 66° (70° with `RsdFused`), and dense patterns too if it votes for tilted circles;
see [circles seen at an angle](algorithms/tilted-circles.md).

## 3. Score

The [support score](support/scoring.md) of the refined circle is roughly its
visible fraction. `detect_circles` drops circles below `min_score`, and keeps the
best of several proposals that converge to the same circle.

## Diagnostics

`detect_circles_with_diagnostics` also returns the response map, all proposals,
the rejected ones with a `RejectionReason`, and the components of each score.
These types may change more often than the main result.

## Perspective

If the homography to the target plane is known, `frst_response_homography` votes in
the rectified plane, where circles stay circles, and `refine_ellipse_homography`
fits the circle there. See [homography](algorithms/homography.md).
