//! Local image-space hypothesis refinement.
//!
//! This module provides algorithms for refining seed locations and geometric
//! hypotheses (circles, ellipses) to subpixel accuracy using local image
//! evidence.
//!
//! ## Algorithms
//!
//! - **Radial center** ([`radial_center`]): Non-iterative subpixel center
//!   refinement via weighted least-squares intersection of gradient lines.
//!   Based on Parthasarathy, Nature Methods 2012.
//! - **Circle refinement** ([`circle`]): Alternates a radial-center fit with a
//!   measurement of the radius from the mean radial gradient.
//! - **Ellipse refinement** ([`ellipse`]): Iterative refinement of center,
//!   semi-axes, and orientation from edge points searched along rays.

pub mod circle;
pub mod ellipse;
pub mod homography;
pub mod radial_center;
pub mod result;

mod circle_fit;
mod contour;
mod edge_profiles;
mod ellipse_fit;
mod gradient_ellipse;
