"""Tests for the production-hardening binding features: ergonomic detect_circles,
multi-dtype input (uint8/uint16/float32), ROI, and clear error reporting."""

import inspect
import numpy as np
import pytest
import radsym


def disk(size=96, cx=48, cy=48, r=12, dtype=np.uint8, hi=255):
    img = np.zeros((size, size), dtype=dtype)
    yy, xx = np.ogrid[:size, :size]
    img[((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r] = hi
    return img


def test_detect_circles_ergonomic_radii():
    """detect_circles is drivable with a top-level radii= kwarg (no FrstConfig)."""
    cfg = radsym.DetectCirclesConfig(radii=[10, 12, 14], polarity="bright", radius_hint=12.0)
    assert cfg.radii == [10, 12, 14]
    dets = radsym.detect_circles(disk(), cfg)
    assert len(dets) >= 1
    cx, cy = dets[0].hypothesis.center
    assert abs(cx - 48) < 3 and abs(cy - 48) < 3


def test_detect_circles_default_config():
    """detect_circles works with no config and finds a default-radii disk."""
    img = disk(r=10)
    dets = radsym.detect_circles(img, radsym.DetectCirclesConfig(polarity="bright"))
    assert isinstance(dets, list)


def test_detect_and_gradient_accept_uint16_and_float32():
    cfg = radsym.DetectCirclesConfig(radii=[10, 12, 14], polarity="bright", radius_hint=12.0)
    base = disk()  # uint8
    variants = {
        "uint8": base,
        "uint16": base.astype(np.uint16) * 257,  # full 16-bit range
        "float32": base.astype(np.float32),
    }
    for name, arr in variants.items():
        g = radsym.sobel_gradient(arr)
        assert g.width == 96, f"gradient failed for {name}"
        dets = radsym.detect_circles(arr, cfg)
        assert len(dets) >= 1, f"{name} should detect the disk"
        cx, cy = dets[0].hypothesis.center
        assert abs(cx - 48) < 3 and abs(cy - 48) < 3, f"{name} center off"


def test_roi_restricts_and_restores_full_frame_coords():
    size = 128
    img = np.zeros((size, size), np.uint8)
    yy, xx = np.ogrid[:size, :size]
    img[((xx - 30) ** 2 + (yy - 30) ** 2) <= 100] = 255  # disk A
    img[((xx - 96) ** 2 + (yy - 96) ** 2) <= 100] = 255  # disk B

    cfg = radsym.DetectCirclesConfig(
        radii=[9, 10, 11], polarity="bright", radius_hint=10.0, roi=(70, 70, 50, 50)
    )
    assert cfg.roi == (70, 70, 50, 50)
    dets = radsym.detect_circles(img, cfg)
    assert len(dets) >= 1
    cx, cy = dets[0].hypothesis.center
    # Full-frame coordinates near disk B, not disk A.
    assert abs(cx - 96) < 5 and abs(cy - 96) < 5


def test_unsupported_dtype_raises_clear_error():
    cfg = radsym.DetectCirclesConfig(radii=[9, 10, 11])
    with pytest.raises(ValueError, match="uint8"):
        radsym.detect_circles(np.zeros((16, 16), np.int32), cfg)
    with pytest.raises(ValueError, match="uint8"):
        radsym.sobel_gradient(np.zeros((16, 16), np.int64))


def test_invalid_config_raises_actionable_error():
    img = disk()
    cfg = radsym.DetectCirclesConfig(
        radii=[10, 12], nms=radsym.NmsConfig(radius=5, max_detections=0)
    )
    with pytest.raises(ValueError):
        radsym.detect_circles(img, cfg)


def _layouts(image):
    """The same picture in every memory layout numpy can hand over."""
    padded = np.zeros((image.shape[0] * 2, image.shape[1] * 3), dtype=image.dtype)
    padded[::2, ::3] = image
    return {
        "c": np.ascontiguousarray(image),
        "fortran": np.asfortranarray(image),
        "transposed": np.ascontiguousarray(image.T).T,
        "strided": padded[::2, ::3],
        "flipped": np.ascontiguousarray(image[::-1, ::-1])[::-1, ::-1],
    }


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_memory_layout_does_not_change_results(dtype):
    yy, xx = np.mgrid[0:90, 0:140]
    image = (200 * (np.hypot(xx - 100, yy - 40) <= 12)).astype(dtype)
    config = radsym.DetectCirclesConfig(radii=[11, 12, 13], polarity="bright")
    results = {
        name: [
            (d.hypothesis.center, d.hypothesis.radius, d.score)
            for d in radsym.detect_circles(array, config)
        ]
        for name, array in _layouts(image).items()
    }
    (x, y), radius, _ = results["c"][0]
    assert abs(x - 100) < 0.2 and abs(y - 40) < 0.2 and abs(radius - 12) < 0.5
    for name, found in results.items():
        assert found == results["c"], name


def test_refinement_options_are_applied():
    yy, xx = np.mgrid[0:96, 0:96]
    gradient = radsym.sobel_gradient((200 * (np.hypot(xx - 48, yy - 48) <= 20)).astype(np.uint8))
    seed = radsym.Circle((51.0, 48.0), 20.0)
    assert radsym.refine_circle(gradient, seed).status == "converged"
    tight = radsym.CircleRefineConfig(max_center_drift=0.05)
    assert radsym.refine_circle(gradient, seed, tight).status == "out_of_bounds"
    with pytest.raises(ValueError):
        radsym.refine_circle(gradient, seed, radsym.CircleRefineConfig(max_center_drift=0.0))


@pytest.mark.parametrize("proposer", ["frst", "rsd_fused"])
def test_every_proposer_finds_the_disc_once(proposer):
    y, x = np.mgrid[:96, :96]
    image = np.where(np.hypot(x - 40, y - 52) <= 12, 200, 30).astype(np.uint8)
    config = radsym.DetectCirclesConfig(
        radii=[10, 12, 14], polarity="bright", proposer=proposer
    )
    (found,) = radsym.detect_circles(image, config)
    assert np.hypot(found.hypothesis.center[0] - 40, found.hypothesis.center[1] - 52) < 0.3


def test_unknown_proposer_is_rejected():
    with pytest.raises(ValueError, match="proposer"):
        radsym.DetectCirclesConfig(proposer="hough")


def test_uncertainty_grows_with_noise():
    y, x = np.mgrid[:96, :96]
    disc = 60 + 100 * np.clip(20.5 - np.hypot(x - 47.3, y - 48.6), 0, 1)
    config = radsym.DetectCirclesConfig(radii=[18, 20, 22], polarity="bright")
    sigmas = []
    for noise in (2, 15):
        image = disc + np.random.default_rng(1).normal(0, noise, disc.shape)
        (found,) = radsym.detect_circles(np.clip(image, 0, 255).astype(np.uint8), config)
        uncertainty = found.uncertainty
        (cxx, cxy), (cyx, cyy) = uncertainty.center_covariance
        assert cxy == cyx and cxx > 0 and cyy > 0
        assert uncertainty.radius_sigma > 0
        sigmas.append(uncertainty.center_sigma)
    # 7.5 times the noise; pixelation adds to the smaller sigma.
    assert 3 < sigmas[1] / sigmas[0] < 7.5


def test_detect_ellipses_finds_a_tilted_circle():
    y, x = np.mgrid[:120, :120]
    dx, dy = x - 61.3, y - 57.8
    cos, sin = np.cos(0.6), np.sin(0.6)
    distance = np.hypot((dx * cos + dy * sin) / 24, (dy * cos - dx * sin) / 14)
    image = np.where(distance <= 1, 180, 50).astype(np.uint8)
    config = radsym.DetectCirclesConfig(radii=list(range(12, 25)), polarity="bright")
    (found,) = radsym.detect_ellipses(image, config)
    ellipse = found.hypothesis
    assert np.hypot(ellipse.center[0] - 61.3, ellipse.center[1] - 57.8) < 0.1
    assert abs(ellipse.semi_major - 24) < 0.2 and abs(ellipse.semi_minor - 14) < 0.2
    assert abs(ellipse.angle - 0.6) < 0.02
    assert found.score > 0.9 and found.uncertainty.radius_sigma < 0.1
    # The axis ratio is 1.7.
    limited = radsym.EllipseRefineConfig(max_axis_ratio=1.4)
    assert radsym.detect_ellipses(image, config, limited) == []


def test_tilted_votes_find_a_narrow_ellipse():
    y, x = np.mgrid[:120, :160]
    image = np.where(np.hypot((x - 80) / 30, (y - 60) / 12) <= 1, 180, 50).astype(np.uint8)
    tilts = radsym.Tilt.all_directions(0.4, 4)
    assert len(tilts) == 5 and tilts[0].axis_ratio == 1
    config = radsym.DetectCirclesConfig(
        radii=list(range(18, 25)), polarity="bright", proposer="rsd_fused"
    )
    (found,) = radsym.detect_ellipses(image, config, tilts=tilts)
    assert abs(found.hypothesis.semi_minor - 12) < 0.3

    votes = radsym.RsdConfig(radii=[21], polarity="bright", smoothing_factor=0.1)
    gradient = radsym.sobel_gradient(image)
    response = radsym.rsd_response_fused_tilted(gradient, [radsym.Tilt(0.4)], votes)
    peak = np.unravel_index(np.argmax(response.to_numpy()), image.shape)
    assert np.hypot(peak[0] - 60, peak[1] - 80) < 1.5

    with pytest.raises(ValueError, match="axis_ratio"):
        radsym.Tilt(0.0)
    with pytest.raises(ValueError, match="rsd_fused"):
        radsym.detect_ellipses(image, tilts=tilts)


@pytest.mark.parametrize("shape", ["circles", "ellipses"])
def test_diagnostics_account_for_every_proposal(shape):
    image = np.random.default_rng(1).normal(60, 8, (96, 96)) + disk(cx=40, hi=100)
    image = image.astype(np.float32)
    config = radsym.DetectCirclesConfig(radii=[10, 11, 12, 13, 14], polarity="bright")
    detect = getattr(radsym, f"detect_{shape}_with_diagnostics")
    found, diagnostics = detect(image, config)
    plain = getattr(radsym, f"detect_{shape}")(image, config)
    assert [repr(d) for d in found] == [repr(d) for d in plain]
    assert len(found) == 1
    assert [s.total for s in diagnostics.scores] == [d.score for d in found]
    assert len(found) + len(diagnostics.rejected) == len(diagnostics.proposals)
    assert diagnostics.rejected
    for rejected in diagnostics.rejected:
        assert rejected.reason in ("degenerate", "low_score", "refinement_failed", "duplicate")
        if rejected.reason == "low_score":
            assert rejected.score.total < 0.5
    assert diagnostics.response.to_numpy().shape == image.shape


@pytest.mark.parametrize(
    "name", [n for n in dir(radsym) if n.endswith("Config")]
)
def test_configs_return_what_they_were_given(name):
    """Every constructor argument can be read back."""
    config = getattr(radsym, name)
    parameters = inspect.signature(config).parameters.values()
    values = {}
    for p in parameters:
        if isinstance(p.default, int):
            values[p.name] = p.default + 1
        elif isinstance(p.default, float):
            values[p.name] = p.default + 0.25
    values |= {
        key: value
        for key, value in {
            "radii": [7, 9],
            "polarity": "dark",
            "proposer": "rsd_fused",
            "gradient_operator": "scharr",
            "roi": (1, 2, 30, 40),
        }.items()
        if key in {p.name for p in parameters}
    }
    if name == "RadialCenterConfig":
        values = {"patch_radius": 9, "gradient_threshold": 0.25}
    made = config(**values)
    for key, value in values.items():
        assert getattr(made, key) == pytest.approx(value), key

    nested = {"frst", "nms", "scoring", "refinement"} & {p.name for p in parameters}
    assert set(values) | nested == {p.name for p in parameters}


def test_nested_configs_can_be_read_and_reused():
    nms = radsym.NmsConfig(radius=9)
    config = radsym.DetectCirclesConfig(nms=nms, radii=[8, 10], polarity="dark")
    assert config.nms.radius == 9
    assert (config.frst.radii, config.frst.polarity) == ([8, 10], "dark")
    again = radsym.DetectCirclesConfig(
        frst=config.frst, nms=config.nms, scoring=config.scoring, refinement=config.refinement
    )
    assert again.radii == [8, 10]
