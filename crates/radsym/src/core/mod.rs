//! Fundamental types, image views, geometry, gradient computation, and NMS.
//!
//! This module provides the stable foundation that all algorithm modules
//! depend on. It must remain small and free of algorithm-specific logic.

pub(crate) mod blur;
pub(crate) mod circle_fit;
pub mod coords;
pub mod error;
pub mod geometry;
pub mod gradient;
pub mod homography;
pub mod image_view;
#[cfg(feature = "image-io")]
pub mod io;
pub mod nms;
pub(crate) mod parallel;
pub mod polarity;
pub mod pyramid;
pub mod scalar;
pub(crate) mod unchecked;
pub(crate) mod validate;
