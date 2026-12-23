use std::cmp::Ordering;

use crate::core::coords::PixelCoord;
use crate::core::gradient::GradientField;
use crate::core::scalar::Scalar;

/// Edges kept per ray.
const MAX_EDGE_CANDIDATES: usize = 3;
/// Edges of a ray are at least this far apart.
const PEAK_MIN_SEPARATION_PX: Scalar = 2.0;

#[derive(Clone, Copy)]
enum EnvelopeSelector {
    Strongest,
    Inner,
    SecondInner,
    Outer,
    SecondOuter,
    Median,
}

pub(super) fn clamp_center_shift(
    seed: PixelCoord,
    candidate: PixelCoord,
    max_shift: Scalar,
) -> PixelCoord {
    let dx = candidate.x - seed.x;
    let dy = candidate.y - seed.y;
    let dist = (dx * dx + dy * dy).sqrt();
    if dist <= max_shift || dist <= 1e-8 {
        candidate
    } else {
        let scale = max_shift / dist;
        PixelCoord::new(seed.x + dx * scale, seed.y + dy * scale)
    }
}

fn smooth_profile(scores: &[Scalar], smoothed: &mut Vec<Scalar>) {
    smoothed.clear();
    smoothed.extend((0..scores.len()).map(|i| {
        let prev = scores[i.saturating_sub(1)];
        let next = scores[(i + 1).min(scores.len() - 1)];
        0.25 * prev + 0.5 * scores[i] + 0.25 * next
    }));
}

/// Up to [`MAX_EDGE_CANDIDATES`] peaks at least `min_separation` apart, by offset:
/// the strongest, the innermost and the outermost, then the others by strength.
fn select_peak_indices(
    offsets: &[Scalar],
    smooth_scores: &[Scalar],
    min_separation: Scalar,
    peaks: &mut Vec<usize>,
    selected: &mut Vec<usize>,
) {
    peaks.clear();
    selected.clear();
    for i in 0..smooth_scores.len() {
        let prev = if i > 0 {
            smooth_scores[i - 1]
        } else {
            smooth_scores[i]
        };
        let next = if i + 1 < smooth_scores.len() {
            smooth_scores[i + 1]
        } else {
            smooth_scores[i]
        };
        let is_peak = (i == 0 || smooth_scores[i] >= prev)
            && (i + 1 == smooth_scores.len() || smooth_scores[i] >= next);
        if is_peak && smooth_scores[i] > 1e-4 {
            peaks.push(i);
        }
    }

    if peaks.is_empty() {
        return;
    }

    let try_add = |index: usize, selected: &mut Vec<usize>| {
        if selected.len() >= MAX_EDGE_CANDIDATES || selected.contains(&index) {
            return;
        }
        if selected
            .iter()
            .any(|&other| (offsets[other] - offsets[index]).abs() < min_separation)
        {
            return;
        }
        selected.push(index);
    };

    let strongest = peaks
        .iter()
        .copied()
        .max_by(|&lhs, &rhs| {
            smooth_scores[lhs]
                .partial_cmp(&smooth_scores[rhs])
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    offsets[rhs]
                        .partial_cmp(&offsets[lhs])
                        .unwrap_or(Ordering::Equal)
                })
        })
        .unwrap();
    let inner = *peaks
        .iter()
        .min_by(|&&lhs, &&rhs| {
            offsets[lhs]
                .partial_cmp(&offsets[rhs])
                .unwrap_or(Ordering::Equal)
        })
        .unwrap();
    let outer = *peaks
        .iter()
        .max_by(|&&lhs, &&rhs| {
            offsets[lhs]
                .partial_cmp(&offsets[rhs])
                .unwrap_or(Ordering::Equal)
        })
        .unwrap();

    for index in [strongest, inner, outer] {
        try_add(index, selected);
    }

    if selected.len() < MAX_EDGE_CANDIDATES {
        peaks.sort_by(|&lhs, &rhs| {
            smooth_scores[rhs]
                .partial_cmp(&smooth_scores[lhs])
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    offsets[lhs]
                        .partial_cmp(&offsets[rhs])
                        .unwrap_or(Ordering::Equal)
                })
        });
        for &index in peaks.iter() {
            try_add(index, selected);
        }
    }

    selected.sort_by(|&lhs, &rhs| {
        offsets[lhs]
            .partial_cmp(&offsets[rhs])
            .unwrap_or(Ordering::Equal)
    });
}

/// An edge found by [`RaySearch::candidates`].
pub(super) struct RayEdge {
    pub(super) point: PixelCoord,
    /// Smoothed and weighted gradient along the ray.
    pub(super) score: Scalar,
    pub(super) offset: Scalar,
    /// Gradient along the ray, with its sign.
    pub(super) signed_projection: Scalar,
}

/// Edge search along many rays that are sampled at the same offsets.
pub(super) struct RaySearch<'a> {
    gradient: &'a GradientField,
    expected_sign: Scalar,
    min_separation: Scalar,
    offsets: Vec<Scalar>,
    /// Weight of the gradient at each offset.
    weights: Vec<Scalar>,
    // Buffers of a single ray.
    scores: Vec<Scalar>,
    smooth_scores: Vec<Scalar>,
    signed_projections: Vec<Scalar>,
    peaks: Vec<usize>,
    selected: Vec<usize>,
}

impl<'a> RaySearch<'a> {
    /// Search offsets from `start` to `stop`, preferring those near `bias_center`.
    /// An `expected_sign` of 0 accepts edges of both signs.
    pub(super) fn new(
        gradient: &'a GradientField,
        (start, stop): (Scalar, Scalar),
        step: Scalar,
        (bias_center, bias_sigma): (Scalar, Scalar),
        expected_sign: Scalar,
    ) -> Self {
        let samples = (((stop - start) / step).ceil() as usize).max(2) + 1;
        let offsets: Vec<_> = (0..samples)
            .map(|i| start + i as Scalar * step)
            .take_while(|&offset| offset <= stop + 1e-6)
            .collect();
        let weight = |&offset: &Scalar| {
            if bias_sigma > 1e-6 {
                let z = (offset - bias_center) / bias_sigma;
                (-0.5 * z * z).exp()
            } else {
                1.0
            }
        };
        Self {
            gradient,
            expected_sign,
            min_separation: PEAK_MIN_SEPARATION_PX.max(step),
            weights: offsets.iter().map(weight).collect(),
            offsets,
            scores: Vec::new(),
            smooth_scores: Vec::new(),
            signed_projections: Vec::new(),
            peaks: Vec::new(),
            selected: Vec::new(),
        }
    }

    /// The edges along the ray from `origin` in direction `(dir_x, dir_y)`, by offset.
    pub(super) fn candidates(
        &mut self,
        origin: PixelCoord,
        (dir_x, dir_y): (Scalar, Scalar),
    ) -> impl Iterator<Item = RayEdge> {
        self.scores.clear();
        self.signed_projections.clear();
        for (&offset, &weight) in self.offsets.iter().zip(&self.weights) {
            let (x, y) = (origin.x + dir_x * offset, origin.y + dir_y * offset);
            let (score, signed_projection) = match self.gradient.sample(x, y) {
                Some((gx, gy)) => {
                    let signed_projection = gx * dir_x + gy * dir_y;
                    let projected = if self.expected_sign.abs() > 0.5 {
                        (self.expected_sign * signed_projection).max(0.0)
                    } else {
                        signed_projection.abs()
                    };
                    (projected * weight, signed_projection)
                }
                None => (0.0, 0.0),
            };
            self.scores.push(score);
            self.signed_projections.push(signed_projection);
        }

        smooth_profile(&self.scores, &mut self.smooth_scores);
        select_peak_indices(
            &self.offsets,
            &self.smooth_scores,
            self.min_separation,
            &mut self.peaks,
            &mut self.selected,
        );
        let (offsets, scores) = (&self.offsets, &self.smooth_scores);
        let signed_projections = &self.signed_projections;
        self.selected.iter().map(move |&index| {
            let offset = offsets[index];
            RayEdge {
                point: PixelCoord::new(origin.x + dir_x * offset, origin.y + dir_y * offset),
                score: scores[index],
                offset,
                signed_projection: signed_projections[index],
            }
        })
    }
}

pub(super) fn infer_expected_sign<T, FScore, FProjection>(
    observations: &[T],
    score_of: FScore,
    signed_projection_of: FProjection,
) -> Scalar
where
    FScore: Fn(&T) -> Scalar,
    FProjection: Fn(&T) -> Scalar,
{
    let signed_sum: Scalar = observations
        .iter()
        .map(|obs| score_of(obs) * signed_projection_of(obs).signum())
        .sum();
    let magnitude_sum: Scalar = observations.iter().map(|obs| score_of(obs).abs()).sum();
    if magnitude_sum <= 1e-6 || signed_sum.abs() < 0.1 * magnitude_sum {
        0.0
    } else {
        signed_sum.signum()
    }
}

fn envelope_candidate<T, FScore, FOffset>(
    candidates: &[T],
    selector: EnvelopeSelector,
    score_of: FScore,
    offset_of: FOffset,
) -> Option<T>
where
    T: Copy,
    FScore: Fn(&T) -> Scalar,
    FOffset: Fn(&T) -> Scalar,
{
    match selector {
        EnvelopeSelector::Strongest => candidates.iter().copied().max_by(|lhs, rhs| {
            score_of(lhs)
                .partial_cmp(&score_of(rhs))
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    offset_of(lhs)
                        .partial_cmp(&offset_of(rhs))
                        .unwrap_or(Ordering::Equal)
                })
        }),
        EnvelopeSelector::Inner => candidates.first().copied(),
        EnvelopeSelector::SecondInner => candidates
            .get(1)
            .copied()
            .or_else(|| candidates.first().copied()),
        EnvelopeSelector::Outer => candidates.last().copied(),
        EnvelopeSelector::SecondOuter => candidates
            .get(candidates.len().saturating_sub(2))
            .copied()
            .or_else(|| candidates.last().copied()),
        EnvelopeSelector::Median => candidates.get(candidates.len() / 2).copied(),
    }
}

fn observations_from_envelope<T, FScore, FOffset>(
    sector_candidates: &[Vec<T>],
    selector: EnvelopeSelector,
    score_of: FScore,
    offset_of: FOffset,
) -> Vec<T>
where
    T: Copy,
    FScore: Fn(&T) -> Scalar + Copy,
    FOffset: Fn(&T) -> Scalar + Copy,
{
    sector_candidates
        .iter()
        .filter_map(|candidates| envelope_candidate(candidates, selector, score_of, offset_of))
        .collect()
}

fn push_unique_hypothesis<T>(hypotheses: &mut Vec<Vec<T>>, observations: Vec<T>)
where
    T: PartialEq,
{
    if observations.is_empty() || hypotheses.iter().any(|existing| existing == &observations) {
        return;
    }
    hypotheses.push(observations);
}

pub(super) fn best_hypotheses<T, FScore, FOffset>(
    sector_candidates: &[Vec<T>],
    score_of: FScore,
    offset_of: FOffset,
) -> Vec<Vec<T>>
where
    T: Copy + PartialEq,
    FScore: Fn(&T) -> Scalar + Copy,
    FOffset: Fn(&T) -> Scalar + Copy,
{
    let mut hypotheses = Vec::new();
    for selector in [
        EnvelopeSelector::Strongest,
        EnvelopeSelector::Inner,
        EnvelopeSelector::SecondInner,
        EnvelopeSelector::Outer,
        EnvelopeSelector::SecondOuter,
        EnvelopeSelector::Median,
    ] {
        push_unique_hypothesis(
            &mut hypotheses,
            observations_from_envelope(sector_candidates, selector, score_of, offset_of),
        );
    }
    hypotheses
}

fn select_best_candidate<T, FScore, FOffset, FResidual>(
    candidates: &[T],
    score_of: FScore,
    offset_of: FOffset,
    residual_of: FResidual,
) -> Option<T>
where
    T: Copy,
    FScore: Fn(&T) -> Scalar,
    FOffset: Fn(&T) -> Scalar,
    FResidual: Fn(&T) -> Option<Scalar>,
{
    let mut best = None;
    let mut best_residual = Scalar::INFINITY;
    let mut best_score = -Scalar::INFINITY;
    let mut best_offset = 0.0;

    for candidate in candidates {
        let residual = residual_of(candidate)?.abs();
        let score = score_of(candidate);
        let offset = offset_of(candidate);
        let is_better = score > best_score + 1e-6
            || ((score - best_score).abs() <= 1e-6
                && (residual + 1e-6 < best_residual
                    || ((residual - best_residual).abs() <= 1e-6 && offset > best_offset + 1e-6)));
        if is_better {
            best = Some(*candidate);
            best_residual = residual;
            best_score = score;
            best_offset = offset;
        }
    }

    best
}

pub(super) fn select_best_consistent_candidates<T, FScore, FOffset, FResidual>(
    sector_candidates: &[Vec<T>],
    score_of: FScore,
    offset_of: FOffset,
    residual_of: FResidual,
) -> Vec<T>
where
    T: Copy,
    FScore: Fn(&T) -> Scalar + Copy,
    FOffset: Fn(&T) -> Scalar + Copy,
    FResidual: Fn(&T) -> Option<Scalar> + Copy,
{
    sector_candidates
        .iter()
        .filter_map(|candidates| {
            select_best_candidate(candidates, score_of, offset_of, residual_of)
        })
        .collect()
}
