"""Type stubs for radsym. ``tests/test_stubs.py`` keeps them in step with the module."""

from collections.abc import Sequence
from typing import Any, Literal, Optional, Union, final

import numpy as np
from numpy.typing import NDArray

_Image = Union[NDArray[np.uint8], NDArray[np.uint16], NDArray[np.float32]]
_Point = tuple[float, float]
_Color = tuple[int, int, int, int]
_Polarity = Literal["bright", "dark", "both"]
_Status = Literal["converged", "max_iterations", "degenerate", "out_of_bounds"]

# Geometry

@final
class Circle:
    def __init__(self, center: _Point, radius: float) -> None: ...
    @property
    def center(self) -> _Point: ...
    @property
    def radius(self) -> float: ...

@final
class Ellipse:
    def __init__(
        self, center: _Point, semi_major: float, semi_minor: float, angle: float = 0.0
    ) -> None: ...
    @property
    def center(self) -> _Point: ...
    @property
    def semi_major(self) -> float: ...
    @property
    def semi_minor(self) -> float: ...
    @property
    def angle(self) -> float: ...

@final
class Homography:
    def __init__(self, matrix: Any) -> None: ...
    @staticmethod
    def identity() -> Homography: ...
    @property
    def matrix(self) -> list[list[float]]: ...

@final
class RectifiedGrid:
    def __init__(self, width: int, height: int) -> None: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...

# Images and maps

@final
class GradientField:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def gx_numpy(self) -> NDArray[np.float32]: ...
    def gy_numpy(self) -> NDArray[np.float32]: ...

@final
class ResponseMap:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def to_numpy(self) -> NDArray[np.float32]: ...

@final
class RectifiedResponseMap:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def to_numpy(self) -> NDArray[np.float32]: ...
    def scale_hints_numpy(self) -> NDArray[np.float32]: ...

@final
class PyramidLevelImage:
    @property
    def level(self) -> int: ...
    @property
    def factor(self) -> int: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def to_numpy(self) -> NDArray[np.uint8]: ...
    def map_point(self, point: _Point) -> _Point: ...
    def map_circle(self, circle: Circle) -> Circle: ...
    def map_ellipse(self, ellipse: Ellipse) -> Ellipse: ...
    def map_proposal(self, proposal: Proposal) -> Proposal: ...

@final
class DiagnosticImage:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def to_numpy(self) -> NDArray[np.uint8]: ...

# Configs

@final
class FrstConfig:
    def __init__(
        self,
        radii: Optional[Sequence[int]] = None,
        alpha: float = 2.0,
        gradient_threshold: float = 0.0,
        polarity: _Polarity = "both",
        smoothing_factor: float = 0.5,
    ) -> None: ...
    @property
    def radii(self) -> list[int]: ...
    @property
    def alpha(self) -> float: ...
    @property
    def gradient_threshold(self) -> float: ...
    @property
    def polarity(self) -> _Polarity: ...
    @property
    def smoothing_factor(self) -> float: ...

@final
class RsdConfig:
    def __init__(
        self,
        radii: Optional[Sequence[int]] = None,
        gradient_threshold: float = 0.0,
        polarity: _Polarity = "both",
        smoothing_factor: float = 0.5,
    ) -> None: ...

@final
class NmsConfig:
    def __init__(
        self, radius: int = 5, threshold: float = 0.0, max_detections: int = 1000
    ) -> None: ...
    @property
    def radius(self) -> int: ...
    @property
    def threshold(self) -> float: ...
    @property
    def max_detections(self) -> int: ...

@final
class ScoringConfig:
    def __init__(
        self, annulus_margin: float = 0.3, min_samples: int = 8, num_angular_samples: int = 64
    ) -> None: ...

@final
class RadialCenterConfig:
    def __init__(
        self, patch_radius: Optional[int] = None, gradient_threshold: Optional[float] = None
    ) -> None: ...

@final
class CircleRefineConfig:
    def __init__(
        self,
        max_iterations: int = 10,
        convergence_tol: float = 0.1,
        annulus_margin: float = 0.3,
        max_center_drift: float = 0.5,
        gradient_threshold: float = 0.0001,
        num_angular_samples: int = 64,
    ) -> None: ...

@final
class EllipseRefineConfig:
    def __init__(
        self,
        max_iterations: int = 5,
        convergence_tol: float = 0.1,
        ray_count: int = 96,
        radial_search_inner: float = 0.6,
        radial_search_outer: float = 1.45,
        normal_search_half_width: float = 6.0,
        min_inlier_coverage: float = 0.6,
        max_center_shift_fraction: float = 0.4,
        max_axis_ratio: float = 2.5,
        patch_radius: int = 12,
    ) -> None: ...

@final
class HomographyEllipseRefineConfig:
    def __init__(
        self,
        max_iterations: int = 5,
        convergence_tol: float = 0.1,
        ray_count: int = 96,
        radial_search_inner: float = 0.6,
        radial_search_outer: float = 1.45,
        normal_search_half_width: float = 6.0,
        min_inlier_coverage: float = 0.45,
        max_center_shift_fraction: float = 0.4,
        max_radius_change_fraction: float = 0.6,
    ) -> None: ...

@final
class HomographyRerankConfig:
    def __init__(
        self,
        min_radius: float = 6.0,
        max_radius: float = 0.0,
        radius_step: float = 2.0,
        ray_count: int = 64,
        radial_search_inner: float = 0.6,
        radial_search_outer: float = 1.45,
        size_prior_sigma: float = 0.22,
        center_prior_sigma_fraction: float = 0.45,
    ) -> None: ...

@final
class DetectCirclesConfig:
    def __init__(
        self,
        frst: Optional[FrstConfig] = None,
        nms: Optional[NmsConfig] = None,
        scoring: Optional[ScoringConfig] = None,
        refinement: Optional[CircleRefineConfig] = None,
        polarity: _Polarity = "both",
        radius_hint: float = 10.0,
        min_score: float = 0.5,
        gradient_operator: Literal["sobel", "scharr"] = "sobel",
        roi: Optional[tuple[int, int, int, int]] = None,
        *,
        radii: Optional[Sequence[int]] = None,
        proposer: Literal["frst", "frst_fused", "rsd", "rsd_fused"] = "frst",
    ) -> None: ...
    @property
    def radii(self) -> list[int]: ...
    @property
    def roi(self) -> Optional[tuple[int, int, int, int]]: ...
    @property
    def radius_hint(self) -> float: ...
    @property
    def min_score(self) -> float: ...

# Results

@final
class Uncertainty:
    @property
    def center_covariance(self) -> tuple[_Point, _Point]: ...
    @property
    def center_sigma(self) -> float: ...
    @property
    def radius_sigma(self) -> float: ...

@final
class SupportScore:
    @property
    def total(self) -> float: ...
    @property
    def ringness(self) -> float: ...
    @property
    def angular_coverage(self) -> float: ...
    @property
    def is_degenerate(self) -> bool: ...

@final
class Proposal:
    @property
    def position(self) -> _Point: ...
    @property
    def score(self) -> float: ...
    @property
    def scale_hint(self) -> Optional[float]: ...

@final
class HomographyProposal:
    @property
    def rectified_position(self) -> _Point: ...
    @property
    def rectified_score(self) -> float: ...
    @property
    def rectified_circle_hint(self) -> Optional[Circle]: ...
    @property
    def image_ellipse_hint(self) -> Optional[Ellipse]: ...

@final
class RerankedProposal:
    @property
    def proposal(self) -> Proposal: ...
    @property
    def image_ellipse_hint(self) -> Optional[Ellipse]: ...
    @property
    def rectified_circle_hint(self) -> Optional[Circle]: ...
    @property
    def rectified_edge_score(self) -> float: ...
    @property
    def rectified_coverage(self) -> float: ...
    @property
    def size_prior(self) -> float: ...
    @property
    def center_prior(self) -> float: ...
    @property
    def total_score(self) -> float: ...

@final
class CircleRefinementResult:
    @property
    def hypothesis(self) -> Circle: ...
    @property
    def uncertainty(self) -> Optional[Uncertainty]: ...
    @property
    def status(self) -> _Status: ...
    @property
    def converged(self) -> bool: ...
    @property
    def residual(self) -> float: ...
    @property
    def iterations(self) -> int: ...

@final
class EllipseRefinementResult:
    @property
    def hypothesis(self) -> Ellipse: ...
    @property
    def uncertainty(self) -> Optional[Uncertainty]: ...
    @property
    def status(self) -> _Status: ...
    @property
    def converged(self) -> bool: ...
    @property
    def residual(self) -> float: ...
    @property
    def iterations(self) -> int: ...

@final
class PointRefinementResult:
    @property
    def hypothesis(self) -> _Point: ...
    @property
    def status(self) -> _Status: ...
    @property
    def converged(self) -> bool: ...
    @property
    def residual(self) -> float: ...
    @property
    def iterations(self) -> int: ...

@final
class HomographyRefinementResult:
    @property
    def image_ellipse(self) -> Ellipse: ...
    @property
    def rectified_circle(self) -> Circle: ...
    @property
    def uncertainty(self) -> Optional[Uncertainty]: ...
    @property
    def status(self) -> _Status: ...
    @property
    def converged(self) -> bool: ...
    @property
    def image_residual(self) -> float: ...
    @property
    def rectified_residual(self) -> float: ...
    @property
    def inlier_coverage(self) -> float: ...
    @property
    def iterations(self) -> int: ...

@final
class Detection:
    @property
    def hypothesis(self) -> Circle: ...
    @property
    def uncertainty(self) -> Optional[Uncertainty]: ...
    @property
    def score(self) -> float: ...
    @property
    def status(self) -> _Status: ...
    @property
    def converged(self) -> bool: ...

@final
class EllipseDetection:
    @property
    def hypothesis(self) -> Ellipse: ...
    @property
    def uncertainty(self) -> Optional[Uncertainty]: ...
    @property
    def score(self) -> float: ...
    @property
    def status(self) -> _Status: ...
    @property
    def converged(self) -> bool: ...

@final
class RejectedProposal:
    @property
    def proposal(self) -> Proposal: ...
    @property
    def reason(
        self,
    ) -> Literal["degenerate", "low_score", "refinement_failed", "duplicate"]: ...
    @property
    def score(self) -> SupportScore: ...

@final
class DetectionDiagnostics:
    @property
    def response(self) -> ResponseMap: ...
    @property
    def proposals(self) -> list[Proposal]: ...
    @property
    def rejected(self) -> list[RejectedProposal]: ...
    @property
    def scores(self) -> list[SupportScore]: ...

# Detection

def detect_circles(
    image: _Image, config: Optional[DetectCirclesConfig] = None
) -> list[Detection]: ...
def detect_ellipses(
    image: _Image,
    config: Optional[DetectCirclesConfig] = None,
    refinement: Optional[EllipseRefineConfig] = None,
) -> list[EllipseDetection]: ...
def detect_circles_with_diagnostics(
    image: _Image, config: Optional[DetectCirclesConfig] = None
) -> tuple[list[Detection], DetectionDiagnostics]: ...
def detect_ellipses_with_diagnostics(
    image: _Image,
    config: Optional[DetectCirclesConfig] = None,
    refinement: Optional[EllipseRefineConfig] = None,
) -> tuple[list[EllipseDetection], DetectionDiagnostics]: ...

# Gradient and pyramid

def sobel_gradient(image: _Image) -> GradientField: ...
def scharr_gradient(image: _Image) -> GradientField: ...
def pyramid_level_image(image: NDArray[np.uint8], level: int) -> PyramidLevelImage: ...

# Proposals

def frst_response(
    gradient: GradientField, config: Optional[FrstConfig] = None
) -> ResponseMap: ...
def frst_response_fused(
    gradient: GradientField, config: Optional[FrstConfig] = None
) -> ResponseMap: ...
def frst_response_homography(
    gradient: GradientField,
    homography: Homography,
    grid: RectifiedGrid,
    config: Optional[FrstConfig] = None,
) -> RectifiedResponseMap: ...
def rsd_response(gradient: GradientField, config: Optional[RsdConfig] = None) -> ResponseMap: ...
def rsd_response_fused(
    gradient: GradientField, config: Optional[RsdConfig] = None
) -> ResponseMap: ...
def extract_proposals(
    response: ResponseMap, nms_config: Optional[NmsConfig] = None, polarity: _Polarity = "both"
) -> list[Proposal]: ...
def extract_rectified_proposals(
    response: RectifiedResponseMap,
    homography: Homography,
    nms_config: Optional[NmsConfig] = None,
    polarity: _Polarity = "both",
) -> list[HomographyProposal]: ...
def rerank_proposals_homography(
    gradient: GradientField,
    proposals: Sequence[Proposal],
    homography: Homography,
    config: Optional[HomographyRerankConfig] = None,
) -> list[RerankedProposal]: ...
def suppress_proposals_by_distance(
    proposals: Sequence[Proposal], min_distance: float, max_detections: int
) -> list[Proposal]: ...

# Scoring

def score_circle_support(
    gradient: GradientField, circle: Circle, config: Optional[ScoringConfig] = None
) -> SupportScore: ...
def score_ellipse_support(
    gradient: GradientField, ellipse: Ellipse, config: Optional[ScoringConfig] = None
) -> SupportScore: ...
def score_rectified_circle_support(
    gradient: GradientField,
    circle: Circle,
    homography: Homography,
    config: Optional[ScoringConfig] = None,
) -> SupportScore: ...

# Refinement

def refine_circle(
    gradient: GradientField, circle: Circle, config: Optional[CircleRefineConfig] = None
) -> CircleRefinementResult: ...
def refine_ellipse(
    gradient: GradientField, ellipse: Ellipse, config: Optional[EllipseRefineConfig] = None
) -> EllipseRefinementResult: ...
def refine_ellipse_homography(
    gradient: GradientField,
    ellipse: Ellipse,
    homography: Homography,
    config: Optional[HomographyEllipseRefineConfig] = None,
) -> HomographyRefinementResult: ...
def radial_center_refine(
    gradient: GradientField, seed: _Point, config: Optional[RadialCenterConfig] = None
) -> PointRefinementResult: ...
def rectified_circle_to_image_ellipse(homography: Homography, circle: Circle) -> Ellipse: ...

# Diagnostics

def load_grayscale(path: str) -> NDArray[np.uint8]: ...
def response_heatmap(
    response: ResponseMap, colormap: Literal["jet", "hot", "magma"] = "hot"
) -> DiagnosticImage: ...
def overlay_circle(
    image: DiagnosticImage, circle: Circle, color: _Color = (255, 0, 0, 255)
) -> None: ...
def overlay_ellipse(
    image: DiagnosticImage, ellipse: Ellipse, color: _Color = (0, 255, 0, 255)
) -> None: ...
def save_diagnostic(image: DiagnosticImage, path: str) -> None: ...
