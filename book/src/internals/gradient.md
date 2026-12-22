# Gradient Computation

## Overview

The gradient module provides Sobel and Scharr image gradients, which are
the first step in nearly every radsym pipeline. All proposal and refinement
algorithms operate on the precomputed gradient field rather than the raw image.

## Operators

`sobel_gradient` and `scharr_gradient` accept `u8`, `u16` and `f32` images;
`compute_gradient` selects between them with a `GradientOperator`. Scharr is more
isotropic. The Sobel kernels are:

$$G_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \qquad
  G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix},$$

producing horizontal ($\partial I / \partial x$) and vertical
($\partial I / \partial y$) derivatives respectively.

## GradientField

The result is stored in a `GradientField` struct with two `OwnedImage<f32>`
buffers:

- `gx` -- horizontal gradient. Positive values indicate intensity increasing
  rightward.
- `gy` -- vertical gradient. Positive values indicate intensity increasing
  downward.

Both buffers have the same dimensions as the input image. Accessor methods
`gx()` and `gy()` return borrowed `ImageView` slices for zero-copy downstream
use.

## Border handling

Border pixels (the outermost 1-pixel ring) are set to zero, since the 3x3
kernel requires a 1-pixel neighborhood that is not available at the boundary.

Pixels next to a NaN or infinite input value get a zero gradient too, so an
invalid pixel cannot spread through the running sums of the response blur.
