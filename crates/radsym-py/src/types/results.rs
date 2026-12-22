#[pyclass(name = "SupportScore")]
pub struct PySupportScore {
    pub inner: radsym::support::score::SupportScoreBreakdown,
}

#[pymethods]
impl PySupportScore {
    /// Combined total score in [0, 1].
    #[getter]
    fn total(&self) -> f32 {
        self.inner.total
    }

    /// Gradient alignment strength.
    #[getter]
    fn ringness(&self) -> f32 {
        self.inner.ringness
    }

    /// Angular coverage fraction in [0, 1].
    #[getter]
    fn angular_coverage(&self) -> f32 {
        self.inner.angular_coverage
    }

    /// True if evidence is degenerate (insufficient samples).
    #[getter]
    fn is_degenerate(&self) -> bool {
        self.inner.is_degenerate
    }

    fn __repr__(&self) -> String {
        format!(
            "SupportScore(total={:.3}, ringness={:.3}, coverage={:.3})",
            self.inner.total, self.inner.ringness, self.inner.angular_coverage
        )
    }
}

/// A detected center proposal from FRST or RSD voting.
///
/// Attributes:
///     position (tuple[float, float]): Detected center (x, y) in pixels.
///     score (float): Response strength at this location.
///     scale_hint (float | None): Approximate radius if available.
#[pyclass(name = "Proposal")]
pub struct PyProposal {
    pub inner: radsym::Proposal,
}

#[pymethods]
impl PyProposal {
    /// Detected center coordinates (x, y) in pixels.
    #[getter]
    fn position(&self) -> (f32, f32) {
        (self.inner.seed.position.x, self.inner.seed.position.y)
    }

    /// Response strength at this location.
    #[getter]
    fn score(&self) -> f32 {
        self.inner.seed.score
    }

    /// Approximate radius hint, if available.
    #[getter]
    fn scale_hint(&self) -> Option<f32> {
        self.inner.scale_hint
    }

    fn __repr__(&self) -> String {
        format!(
            "Proposal(position=({:.1}, {:.1}), score={:.3})",
            self.inner.seed.position.x, self.inner.seed.position.y, self.inner.seed.score
        )
    }
}

/// Proposal extracted from a rectified homography-aware response map.
#[pyclass(name = "HomographyProposal")]
pub struct PyHomographyProposal {
    pub inner: radsym::HomographyProposal,
}

#[pymethods]
impl PyHomographyProposal {
    #[getter]
    fn rectified_position(&self) -> (f32, f32) {
        (
            self.inner.rectified_seed.position.x,
            self.inner.rectified_seed.position.y,
        )
    }

    #[getter]
    fn rectified_score(&self) -> f32 {
        self.inner.rectified_seed.score
    }

    #[getter]
    fn rectified_circle_hint(&self) -> Option<PyCircle> {
        self.inner
            .rectified_circle_hint
            .map(|circle| PyCircle { inner: circle })
    }

    #[getter]
    fn image_ellipse_hint(&self) -> Option<PyEllipse> {
        self.inner
            .image_ellipse_hint
            .map(|ellipse| PyEllipse { inner: ellipse })
    }

    fn __repr__(&self) -> String {
        format!(
            "HomographyProposal(rectified_position=({:.1}, {:.1}), score={:.3})",
            self.inner.rectified_seed.position.x,
            self.inner.rectified_seed.position.y,
            self.inner.rectified_seed.score
        )
    }
}

/// Homography-aware reranked proposal.
#[pyclass(name = "RerankedProposal")]
pub struct PyRerankedProposal {
    pub inner: radsym::RerankedProposal,
}

#[pymethods]
impl PyRerankedProposal {
    #[getter]
    fn proposal(&self) -> PyProposal {
        PyProposal {
            inner: self.inner.proposal.clone(),
        }
    }

    #[getter]
    fn image_ellipse_hint(&self) -> Option<PyEllipse> {
        self.inner
            .image_ellipse_hint
            .map(|ellipse| PyEllipse { inner: ellipse })
    }

    #[getter]
    fn rectified_circle_hint(&self) -> Option<PyCircle> {
        self.inner
            .rectified_circle_hint
            .map(|circle| PyCircle { inner: circle })
    }

    #[getter]
    fn rectified_edge_score(&self) -> f32 {
        self.inner.rectified_edge_score
    }

    #[getter]
    fn rectified_coverage(&self) -> f32 {
        self.inner.rectified_coverage
    }

    #[getter]
    fn size_prior(&self) -> f32 {
        self.inner.size_prior
    }

    #[getter]
    fn center_prior(&self) -> f32 {
        self.inner.center_prior
    }

    #[getter]
    fn total_score(&self) -> f32 {
        self.inner.total_score
    }

    fn __repr__(&self) -> String {
        format!(
            "RerankedProposal(position=({:.1}, {:.1}), total_score={:.3})",
            self.inner.proposal.seed.position.x,
            self.inner.proposal.seed.position.y,
            self.inner.total_score
        )
    }
}

/// How well the image determines a refined circle or ellipse.
///
/// Estimated from the scatter of the gradient along the contour. It does not
/// cover errors common to the whole contour, such as lens distortion.
///
/// Attributes:
///     center_covariance (tuple[tuple[float, float], tuple[float, float]]):
///         Covariance of the center (x, y) in pixels squared.
///     center_sigma (float): Standard deviation of the center along one axis.
///     radius_sigma (float): Standard deviation of the (mean) radius.
#[pyclass(name = "Uncertainty", skip_from_py_object)]
#[derive(Clone, Copy)]
pub struct PyUncertainty {
    pub inner: radsym::Uncertainty,
}

#[pymethods]
impl PyUncertainty {
    /// Covariance of the center (x, y) in pixels squared.
    #[getter]
    fn center_covariance(&self) -> ((f32, f32), (f32, f32)) {
        let c = &self.inner.center_covariance;
        ((c[(0, 0)], c[(0, 1)]), (c[(1, 0)], c[(1, 1)]))
    }

    /// Standard deviation of the center along one axis, in pixels.
    #[getter]
    fn center_sigma(&self) -> f32 {
        self.inner.center_sigma()
    }

    /// Standard deviation of the (mean) radius, in pixels.
    #[getter]
    fn radius_sigma(&self) -> f32 {
        self.inner.radius_sigma
    }

    fn __repr__(&self) -> String {
        format!(
            "Uncertainty(center_sigma={:.4}, radius_sigma={:.4})",
            self.inner.center_sigma(),
            self.inner.radius_sigma
        )
    }
}

/// Result of iterative circle refinement.
///
/// Attributes:
///     hypothesis (Circle): The refined circle.
///     status (str): Convergence status — ``"converged"``, ``"max_iterations"``,
///         ``"degenerate"``, or ``"out_of_bounds"``.
///     residual (float): Final residual (center shift at last iteration).
///     iterations (int): Number of iterations performed.
///     converged (bool): True if status is ``"converged"``.
///     uncertainty (Uncertainty | None): Estimated error of the circle.
#[pyclass(name = "CircleRefinementResult")]
pub struct PyCircleRefinementResult {
    pub circle: radsym::Circle,
    pub status: radsym::RefinementStatus,
    pub residual: f32,
    pub iterations: usize,
    pub uncertainty: Option<radsym::Uncertainty>,
}

#[pymethods]
impl PyCircleRefinementResult {
    /// Uncertainty of the hypothesis; None if the final fit to the edge failed.
    #[getter]
    fn uncertainty(&self) -> Option<PyUncertainty> {
        self.uncertainty.map(|inner| PyUncertainty { inner })
    }

    /// The refined circle hypothesis.
    #[getter]
    fn hypothesis(&self) -> PyCircle {
        PyCircle { inner: self.circle }
    }

    /// Convergence status string.
    #[getter]
    fn status(&self) -> &'static str {
        status_to_str(&self.status)
    }

    /// Final residual (center shift at last iteration).
    #[getter]
    fn residual(&self) -> f32 {
        self.residual
    }

    /// Number of iterations performed.
    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    /// True if refinement converged.
    #[getter]
    fn converged(&self) -> bool {
        matches!(self.status, radsym::RefinementStatus::Converged)
    }

    fn __repr__(&self) -> String {
        format!(
            "CircleRefinementResult(status='{}', iterations={}, residual={:.4})",
            status_to_str(&self.status),
            self.iterations,
            self.residual,
        )
    }
}

/// Result of iterative ellipse refinement.
///
/// Attributes:
///     hypothesis (Ellipse): The refined ellipse.
///     status (str): Convergence status.
///     residual (float): Final residual.
///     iterations (int): Number of iterations performed.
///     converged (bool): True if status is ``"converged"``.
///     uncertainty (Uncertainty | None): Estimated error of the ellipse.
#[pyclass(name = "EllipseRefinementResult")]
pub struct PyEllipseRefinementResult {
    pub ellipse: radsym::Ellipse,
    pub status: radsym::RefinementStatus,
    pub residual: f32,
    pub iterations: usize,
    pub uncertainty: Option<radsym::Uncertainty>,
}

#[pymethods]
impl PyEllipseRefinementResult {
    /// Uncertainty of the hypothesis; None if the final fit to the edge failed.
    #[getter]
    fn uncertainty(&self) -> Option<PyUncertainty> {
        self.uncertainty.map(|inner| PyUncertainty { inner })
    }

    /// The refined ellipse hypothesis.
    #[getter]
    fn hypothesis(&self) -> PyEllipse {
        PyEllipse {
            inner: self.ellipse,
        }
    }

    /// Convergence status string.
    #[getter]
    fn status(&self) -> &'static str {
        status_to_str(&self.status)
    }

    /// Final residual.
    #[getter]
    fn residual(&self) -> f32 {
        self.residual
    }

    /// Number of iterations performed.
    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    /// True if refinement converged.
    #[getter]
    fn converged(&self) -> bool {
        matches!(self.status, radsym::RefinementStatus::Converged)
    }

    fn __repr__(&self) -> String {
        format!(
            "EllipseRefinementResult(status='{}', iterations={}, residual={:.4})",
            status_to_str(&self.status),
            self.iterations,
            self.residual,
        )
    }
}

/// Result of homography-aware ellipse refinement.
#[pyclass(name = "HomographyRefinementResult")]
pub struct PyHomographyRefinementResult {
    pub inner: radsym::HomographyRefinementResult,
}

#[pymethods]
impl PyHomographyRefinementResult {
    /// Uncertainty of the hypothesis; None if the final fit to the edge failed.
    #[getter]
    fn uncertainty(&self) -> Option<PyUncertainty> {
        self.inner.uncertainty.map(|inner| PyUncertainty { inner })
    }

    #[getter]
    fn image_ellipse(&self) -> PyEllipse {
        PyEllipse {
            inner: self.inner.image_ellipse,
        }
    }

    #[getter]
    fn rectified_circle(&self) -> PyCircle {
        PyCircle {
            inner: self.inner.rectified_circle,
        }
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_to_str(&self.inner.status)
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn image_residual(&self) -> f32 {
        self.inner.image_residual
    }

    #[getter]
    fn rectified_residual(&self) -> f32 {
        self.inner.rectified_residual
    }

    #[getter]
    fn inlier_coverage(&self) -> f32 {
        self.inner.inlier_coverage
    }

    #[getter]
    fn converged(&self) -> bool {
        matches!(self.inner.status, radsym::RefinementStatus::Converged)
    }

    fn __repr__(&self) -> String {
        format!(
            "HomographyRefinementResult(status='{}', iterations={}, rectified_residual={:.4})",
            status_to_str(&self.inner.status),
            self.inner.iterations,
            self.inner.rectified_residual,
        )
    }
}

/// Result of Parthasarathy radial center refinement.
///
/// Attributes:
///     hypothesis (tuple[float, float]): Refined center (x, y) in pixels.
///     status (str): Convergence status.
///     residual (float): Final residual.
///     iterations (int): Number of iterations (always 1 for radial center).
///     converged (bool): True if status is ``"converged"``.
#[pyclass(name = "PointRefinementResult")]
pub struct PyPointRefinementResult {
    pub point: (f32, f32),
    pub status: radsym::RefinementStatus,
    pub residual: f32,
    pub iterations: usize,
}

#[pymethods]
impl PyPointRefinementResult {
    /// Refined center coordinates (x, y) in pixels.
    #[getter]
    fn hypothesis(&self) -> (f32, f32) {
        self.point
    }

    /// Convergence status string.
    #[getter]
    fn status(&self) -> &'static str {
        status_to_str(&self.status)
    }

    /// Final residual.
    #[getter]
    fn residual(&self) -> f32 {
        self.residual
    }

    /// Number of iterations.
    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    /// True if refinement converged.
    #[getter]
    fn converged(&self) -> bool {
        matches!(self.status, radsym::RefinementStatus::Converged)
    }

    fn __repr__(&self) -> String {
        format!(
            "PointRefinementResult(hypothesis=({:.3}, {:.3}), status='{}')",
            self.point.0,
            self.point.1,
            status_to_str(&self.status),
        )
    }
}
/// A detected circle from the one-call :func:`detect_circles` pipeline.
///
/// Attributes:
///     hypothesis (Circle): Refined circle hypothesis.
///     score (float): Headline support score (``total``) in ``[0, 1]``. The
///         per-component breakdown (ringness, angular coverage, degeneracy) is
///         available through the diagnostics channel, not the detection.
///     status (str): Refinement convergence status.
///     converged (bool): True if refinement converged.
///     uncertainty (Uncertainty | None): Estimated error of the circle.
#[pyclass(name = "Detection")]
pub struct PyDetection {
    pub inner: radsym::Detection<radsym::Circle>,
}

#[pymethods]
impl PyDetection {
    /// Uncertainty of the hypothesis; None if the final fit to the edge failed.
    #[getter]
    fn uncertainty(&self) -> Option<PyUncertainty> {
        self.inner.uncertainty.map(|inner| PyUncertainty { inner })
    }

    /// Refined circle hypothesis.
    #[getter]
    fn hypothesis(&self) -> PyCircle {
        PyCircle {
            inner: self.inner.hypothesis,
        }
    }

    /// Headline support score (``total``) from gradient evidence.
    ///
    /// The compact :class:`Detection` carries only the headline total. The
    /// per-component breakdown is reached through the diagnostics channel.
    #[getter]
    fn score(&self) -> f32 {
        self.inner.score.total
    }

    /// Convergence status string.
    #[getter]
    fn status(&self) -> &'static str {
        status_to_str(&self.inner.status)
    }

    /// True if refinement converged.
    #[getter]
    fn converged(&self) -> bool {
        matches!(self.inner.status, radsym::RefinementStatus::Converged)
    }

    fn __repr__(&self) -> String {
        format!(
            "Detection(center=({:.1}, {:.1}), radius={:.1}, score={:.3}, status='{}')",
            self.inner.hypothesis.center.x,
            self.inner.hypothesis.center.y,
            self.inner.hypothesis.radius,
            self.inner.score.total,
            status_to_str(&self.inner.status),
        )
    }
}

/// A detected ellipse from the one-call :func:`detect_ellipses` pipeline.
///
/// Attributes:
///     hypothesis (Ellipse): Refined ellipse hypothesis.
///     score (float): Headline support score (``total``) in ``[0, 1]``. The
///         per-component breakdown (ringness, angular coverage, degeneracy) is
///         available through the diagnostics channel, not the detection.
///     status (str): Refinement convergence status.
///     converged (bool): True if refinement converged.
///     uncertainty (Uncertainty | None): Estimated error of the ellipse.
#[pyclass(name = "EllipseDetection")]
pub struct PyEllipseDetection {
    pub inner: radsym::Detection<radsym::Ellipse>,
}

#[pymethods]
impl PyEllipseDetection {
    /// Uncertainty of the hypothesis; None if the final fit to the edge failed.
    #[getter]
    fn uncertainty(&self) -> Option<PyUncertainty> {
        self.inner.uncertainty.map(|inner| PyUncertainty { inner })
    }

    /// Refined ellipse hypothesis.
    #[getter]
    fn hypothesis(&self) -> PyEllipse {
        PyEllipse {
            inner: self.inner.hypothesis,
        }
    }

    /// Headline support score (``total``) from gradient evidence.
    ///
    /// The compact :class:`EllipseDetection` carries only the headline total. The
    /// per-component breakdown is reached through the diagnostics channel.
    #[getter]
    fn score(&self) -> f32 {
        self.inner.score.total
    }

    /// Convergence status string.
    #[getter]
    fn status(&self) -> &'static str {
        status_to_str(&self.inner.status)
    }

    /// True if refinement converged.
    #[getter]
    fn converged(&self) -> bool {
        matches!(self.inner.status, radsym::RefinementStatus::Converged)
    }

    fn __repr__(&self) -> String {
        format!(
            "EllipseDetection(center=({:.1}, {:.1}), axes=({:.1}, {:.1}), score={:.3}, status='{}')",
            self.inner.hypothesis.center.x,
            self.inner.hypothesis.center.y,
            self.inner.hypothesis.semi_major,
            self.inner.hypothesis.semi_minor,
            self.inner.score.total,
            status_to_str(&self.inner.status),
        )
    }
}

/// A proposal that did not become a detection.
///
/// Attributes:
///     proposal (Proposal): The rejected proposal.
///     reason (str): ``"degenerate"``, ``"low_score"``, ``"refinement_failed"`` or
///         ``"duplicate"``.
///     score (SupportScore): Score of the refined shape, or of the initial circle
///         if refinement failed.
#[pyclass(name = "RejectedProposal")]
pub struct PyRejectedProposal {
    inner: radsym::diagnostics::RejectedProposal,
}

#[pymethods]
impl PyRejectedProposal {
    /// The rejected proposal.
    #[getter]
    fn proposal(&self) -> PyProposal {
        PyProposal {
            inner: self.inner.proposal.clone(),
        }
    }

    /// Why the proposal was rejected.
    #[getter]
    fn reason(&self) -> &'static str {
        match self.inner.reason {
            radsym::diagnostics::RejectionReason::Degenerate => "degenerate",
            radsym::diagnostics::RejectionReason::LowScore => "low_score",
            radsym::diagnostics::RejectionReason::RefinementFailed => "refinement_failed",
            radsym::diagnostics::RejectionReason::Duplicate => "duplicate",
            _ => "unknown",
        }
    }

    /// Score of the refined shape, or of the initial circle if refinement failed.
    #[getter]
    fn score(&self) -> PySupportScore {
        PySupportScore {
            inner: self.inner.score,
        }
    }

    fn __repr__(&self) -> String {
        let position = self.inner.proposal.seed.position;
        format!(
            "RejectedProposal(position=({:.1}, {:.1}), reason='{}', score={:.3})",
            position.x,
            position.y,
            self.reason(),
            self.inner.score.total,
        )
    }
}

/// How a detection run came to its result.
///
/// With a region of interest, positions and the response map are relative to it.
///
/// Attributes:
///     response (ResponseMap): The voting result.
///     proposals (list[Proposal]): All proposals, with the radius found for each.
///     rejected (list[RejectedProposal]): Proposals that were not detected.
///     scores (list[SupportScore]): Score of each detection, in the same order.
#[pyclass(name = "DetectionDiagnostics")]
pub struct PyDetectionDiagnostics {
    response: Py<PyResponseMap>,
    proposals: Vec<radsym::Proposal>,
    rejected: Vec<radsym::diagnostics::RejectedProposal>,
    scores: Vec<radsym::support::score::SupportScoreBreakdown>,
}

impl PyDetectionDiagnostics {
    pub fn new(py: Python<'_>, inner: radsym::diagnostics::DetectionDiagnostics) -> PyResult<Self> {
        let response = PyResponseMap {
            inner: inner.response,
        };
        Ok(Self {
            response: Py::new(py, response)?,
            proposals: inner.proposals,
            rejected: inner.rejected,
            scores: inner.score_breakdowns,
        })
    }
}

#[pymethods]
impl PyDetectionDiagnostics {
    /// The voting result.
    #[getter]
    fn response(&self, py: Python<'_>) -> Py<PyResponseMap> {
        self.response.clone_ref(py)
    }

    /// All proposals, with the radius found for each.
    #[getter]
    fn proposals(&self) -> Vec<PyProposal> {
        let wrap = |inner| PyProposal { inner };
        self.proposals.iter().cloned().map(wrap).collect()
    }

    /// Proposals that were not detected.
    #[getter]
    fn rejected(&self) -> Vec<PyRejectedProposal> {
        let wrap = |inner| PyRejectedProposal { inner };
        self.rejected.iter().cloned().map(wrap).collect()
    }

    /// Score of each detection, in the same order.
    #[getter]
    fn scores(&self) -> Vec<PySupportScore> {
        let wrap = |inner| PySupportScore { inner };
        self.scores.iter().cloned().map(wrap).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectionDiagnostics(proposals={}, rejected={}, detections={})",
            self.proposals.len(),
            self.rejected.len(),
            self.scores.len(),
        )
    }
}

use pyo3::prelude::*;

use crate::convert::status_to_str;
use crate::types::{PyCircle, PyEllipse, PyResponseMap};
