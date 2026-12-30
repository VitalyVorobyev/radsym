//! Ordered data parallelism behind the `rayon` feature. The callers' work per
//! index does not depend on the thread count, so neither do the results.

use super::scalar::Scalar;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// `f` of every index below `n`, in order.
pub(crate) fn map_indices<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    #[cfg(feature = "rayon")]
    return (0..n).into_par_iter().map(&f).collect();
    #[cfg(not(feature = "rayon"))]
    (0..n).map(f).collect()
}

/// `f(i, chunk)` for the consecutive `len`-element chunks of `data`.
pub(crate) fn for_each_chunk(
    data: &mut [Scalar],
    len: usize,
    f: impl Fn(usize, &mut [Scalar]) + Sync,
) {
    #[cfg(feature = "rayon")]
    let chunks = data.par_chunks_mut(len);
    #[cfg(not(feature = "rayon"))]
    let chunks = data.chunks_mut(len);
    chunks.enumerate().for_each(|(i, chunk)| f(i, chunk));
}

/// `f(i, a, b)` for the consecutive `len`-element chunks of `a` and `b`.
pub(crate) fn for_each_chunk_pair(
    a: &mut [Scalar],
    b: &mut [Scalar],
    len: usize,
    f: impl Fn(usize, &mut [Scalar], &mut [Scalar]) + Sync,
) {
    #[cfg(feature = "rayon")]
    let chunks = a.par_chunks_mut(len).zip(b.par_chunks_mut(len));
    #[cfg(not(feature = "rayon"))]
    let chunks = a.chunks_mut(len).zip(b.chunks_mut(len));
    chunks.enumerate().for_each(|(i, (a, b))| f(i, a, b));
}
