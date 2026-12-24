# Gaussian Blur

## Overview

Gaussian blur is applied to FRST and RSD response maps before peak extraction.
The blur module provides an in-place implementation with two execution paths
selected automatically based on kernel size.

## Dual-mode execution

- **Direct convolution** (sigma <= 2.0): a separable 1D Gaussian kernel with
  radius $\lceil 3\sigma \rceil$ is applied horizontally then vertically. This
  is straightforward and efficient for small kernels.

- **Stacked box blur** (sigma > 2.0): three successive passes of a uniform
  box filter approximate the Gaussian. Each pass is O(1) per pixel using a
  sliding-window accumulator, making the total cost independent of sigma.
  The box widths are chosen so that the cascade converges to the target
  Gaussian in the limit (Wells 1986; W3C Filter Effects Module Level 1,
  Section 12.2).

When sigma <= 0.5, the kernel radius would be zero, so the function is a
no-op.

With the `rayon` feature, the box blur of an image of at least 512x384 pixels runs on
several threads. Each running sum still adds the same pixels in the same order, so the
output is bit-identical.

## Boundary handling

Both paths repeat the edge pixel: a sample outside the image takes the value of the
nearest pixel inside. Padding with zeros would darken the response along the border.

## Usage

The blur function is `pub(crate)` and called internally by the FRST and RSD
response computation. It operates in-place on an `OwnedImage<f32>`, requiring
no additional output buffer.
