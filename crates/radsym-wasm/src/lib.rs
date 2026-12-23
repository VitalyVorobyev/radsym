//! WebAssembly bindings for the radsym radial symmetry detection library.
//!
//! Exposes a stateful [`RadSymProcessor`] class to JavaScript with flat
//! typed-array inputs/outputs. All methods accept RGBA pixel data from
//! `canvas.getImageData()` and return `Float32Array` or `Uint8Array`.

use serde::{Serialize, de::DeserializeOwned};
use wasm_bindgen::prelude::*;

use radsym::diagnostics::{Colormap, response_heatmap};
use radsym::{
    DetectCirclesConfig, DetectEllipsesConfig, EllipseRefineConfig, FrstConfig, GradientField,
    GradientOperator, ImageView, Polarity, Proposer, RefinementStatus, ResponseMap, RsdConfig,
    Uncertainty, compute_gradient, detect_circles, detect_circles_with_diagnostics,
    detect_ellipses, extract_proposals, frst_response, rsd_response, rsd_response_fused,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a `RadSymError` into a JS-friendly error string.
fn to_js_err(e: radsym::RadSymError) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Build a real JS `Error` (with `message` and a stack) from a message.
///
/// Used by the JSON config API so callers can `catch (e) { e.message }`.
fn js_error(message: &str) -> JsValue {
    js_sys::Error::new(message).into()
}

/// Parse a JSON document into a config.
///
/// Missing fields fall back to their defaults (the config is deserialized with
/// `serde(default)`), so a partial document such as `{"radii": [8, 10]}` is
/// valid. Ill-typed fields are errors; unknown fields are ignored.
fn parse_config_json<T: DeserializeOwned>(json: &str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|e| format!("invalid config JSON: {e}"))
}

/// Serialize a config to compact JSON.
fn config_to_json(config: &impl Serialize) -> Result<String, String> {
    serde_json::to_string(config).map_err(|e| format!("cannot serialize config: {e}"))
}

/// Convert RGBA pixels to grayscale using BT.601 luma weights.
///
/// Reuses `buf` to avoid per-call allocation.
fn rgba_to_gray(rgba: &[u8], w: usize, h: usize, buf: &mut Vec<u8>) -> Result<(), JsValue> {
    if w == 0 || h == 0 {
        return Err(JsValue::from_str("width and height must be > 0"));
    }
    let expected = w * h * 4;
    if rgba.len() != expected {
        return Err(JsValue::from_str(&format!(
            "expected {expected} bytes for {w}x{h} RGBA, got {}",
            rgba.len()
        )));
    }
    buf.resize(w * h, 0);
    let (pixels, _) = rgba.as_chunks::<4>();
    for (dst, &[r, g, b, _]) in buf.iter_mut().zip(pixels) {
        let luma = 0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b);
        *dst = luma.round() as u8;
    }
    Ok(())
}

/// Parse a colormap name string.
fn parse_colormap(name: &str) -> Result<Colormap, JsValue> {
    match name {
        "jet" => Ok(Colormap::Jet),
        "hot" => Ok(Colormap::Hot),
        "magma" => Ok(Colormap::Magma),
        _ => Err(JsValue::from_str(&format!(
            "unknown colormap \"{name}\": expected \"jet\", \"hot\", or \"magma\""
        ))),
    }
}

// ---------------------------------------------------------------------------
// JSON config
// ---------------------------------------------------------------------------

/// The default detection configuration as a JSON string.
///
/// The JSON shape is described by `schemas/detect_circles_config.json`, which
/// ships inside the npm package. Enum values keep their Rust names
/// (`"Bright"`, `"Dark"`, `"Both"`; `"Sobel"`, `"Scharr"`), unlike the
/// lowercase strings accepted by `set_polarity` / `set_gradient_operator`.
///
/// `response_heatmap` and `extract_proposals` take the proposal algorithm as an
/// argument and ignore the configured `proposer`.
#[wasm_bindgen]
pub fn default_config_json() -> Result<String, JsValue> {
    config_to_json(&DetectCirclesConfig::default()).map_err(|e| js_error(&e))
}

/// The default configuration of `detect_ellipses` as a JSON string.
///
/// It has the parts `search`, which is a circle config, and `refinement`. The JSON
/// shape is described by `schemas/detect_ellipses_config.json`.
#[wasm_bindgen]
pub fn default_ellipse_config_json() -> Result<String, JsValue> {
    config_to_json(&DetectEllipsesConfig::default()).map_err(|e| js_error(&e))
}

// ---------------------------------------------------------------------------
// Result columns
// ---------------------------------------------------------------------------

const CIRCLE_COLUMNS: [&str; 4] = ["x", "y", "radius", "score"];
const DETAILED_CIRCLE_COLUMNS: [&str; 9] = [
    "x",
    "y",
    "radius",
    "score",
    "ringness",
    "coverage",
    "status",
    "center_sigma",
    "radius_sigma",
];
const ELLIPSE_COLUMNS: [&str; 8] = [
    "x",
    "y",
    "semi_major",
    "semi_minor",
    "angle",
    "score",
    "center_sigma",
    "radius_sigma",
];
const PROPOSAL_COLUMNS: [&str; 3] = ["x", "y", "score"];

fn names(columns: &[&str]) -> Vec<String> {
    columns.iter().map(|&c| c.to_owned()).collect()
}

/// Column names of the rows of `detect_circles`. Their number is the row length.
#[wasm_bindgen]
pub fn circle_columns() -> Vec<String> {
    names(&CIRCLE_COLUMNS)
}

/// Column names of the rows of `detect_circles_detailed` and
/// `detect_circles_detailed_with`. Their number is the row length.
#[wasm_bindgen]
pub fn detailed_circle_columns() -> Vec<String> {
    names(&DETAILED_CIRCLE_COLUMNS)
}

/// Column names of the rows of `detect_ellipses`. Their number is the row length.
#[wasm_bindgen]
pub fn ellipse_columns() -> Vec<String> {
    names(&ELLIPSE_COLUMNS)
}

/// Column names of the rows of `extract_proposals`. Their number is the row length.
#[wasm_bindgen]
pub fn proposal_columns() -> Vec<String> {
    names(&PROPOSAL_COLUMNS)
}

// ---------------------------------------------------------------------------
// RadSymProcessor
// ---------------------------------------------------------------------------

/// Stateful radial symmetry processor.
///
/// Holds configuration and a reusable grayscale buffer. Create one instance,
/// configure it with `set_*` methods, then call processing methods repeatedly.
///
/// ## Proposal algorithms
///
/// | Method | Algorithm | Description |
/// |--------|-----------|-------------|
/// | `frst_response` | FRST | Multi-radius with orientation accumulator |
/// | `rsd_response` | RSD | Magnitude-only voting |
/// | `rsd_response_fused` | RSD (fused) | Single-pass RSD; faster, different peaks |
///
/// ## Output formats
///
/// `circle_columns()`, `detailed_circle_columns()`, `ellipse_columns()` and
/// `proposal_columns()` return the field names.
///
/// | Method | Type | Stride | Fields |
/// |--------|------|--------|--------|
/// | `detect_circles` | `Float32Array` | 4 | `[x, y, radius, score, ...]` |
/// | `detect_circles_detailed` | `Float32Array` | 9 | `[x, y, r, score, ringness, coverage, status, center_sigma, radius_sigma, ...]` |
/// | `detect_circles_detailed_with` | `Float32Array` | 9 | same layout, for a chosen proposer |
/// | `detect_ellipses` | `Float32Array` | 8 | `[x, y, semi_major, semi_minor, angle, score, center_sigma, radius_sigma, ...]` |
/// | `frst_response` | `Float32Array` | 1 | row-major response values |
/// | `rsd_response` | `Float32Array` | 1 | row-major response values |
/// | `response_heatmap` | `Uint8Array` | 4 | RGBA pixels, row-major |
/// | `gradient_field` | `Float32Array` | 2 | `[gx, gy, ...]` per pixel |
/// | `extract_proposals` | `Float32Array` | 3 | `[x, y, score, ...]` per proposal |
#[wasm_bindgen]
pub struct RadSymProcessor {
    config: DetectCirclesConfig,
    ellipse_refinement: EllipseRefineConfig,
    gray_buf: Vec<u8>,
}

impl Default for RadSymProcessor {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl RadSymProcessor {
    // -- Constructor --------------------------------------------------------

    /// Create a new processor with default configuration.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            config: DetectCirclesConfig::default(),
            ellipse_refinement: EllipseRefineConfig::default(),
            gray_buf: Vec::new(),
        }
    }

    /// Create a processor from a JSON config.
    ///
    /// Fields missing from the JSON take their default values, so a partial
    /// document such as `{"radii": [8, 10], "polarity": "Bright"}` is valid.
    /// Throws on malformed JSON or ill-typed fields (unknown fields are ignored). See
    /// [`default_config_json`] for the shape.
    pub fn with_config_json(json: &str) -> Result<RadSymProcessor, JsValue> {
        let config = parse_config_json(json).map_err(|e| js_error(&e))?;
        Ok(Self {
            config,
            ..Self::new()
        })
    }

    /// Replace the whole configuration, except the ellipse refinement, from a JSON
    /// document.
    ///
    /// Same semantics as [`with_config_json`](Self::with_config_json): missing
    /// fields take their defaults (they do *not* keep the previous values).
    /// On error the current configuration is left unchanged.
    pub fn set_config_json(&mut self, json: &str) -> Result<(), JsValue> {
        self.config = parse_config_json(json).map_err(|e| js_error(&e))?;
        Ok(())
    }

    /// The current configuration as a JSON string, including any changes made
    /// through the `set_*` methods.
    pub fn config_json(&self) -> Result<String, JsValue> {
        config_to_json(&self.config).map_err(|e| js_error(&e))
    }

    /// Replace the configuration of `detect_ellipses` from a JSON document.
    ///
    /// Its `search` part is the configuration that
    /// [`set_config_json`](Self::set_config_json) and the `set_*` methods change, and
    /// is shared with the circle methods. Missing fields take their defaults. On error
    /// the current configuration is left unchanged. See
    /// [`default_ellipse_config_json`] for the shape.
    pub fn set_ellipse_config_json(&mut self, json: &str) -> Result<(), JsValue> {
        let config: DetectEllipsesConfig = parse_config_json(json).map_err(|e| js_error(&e))?;
        self.config = config.search;
        self.ellipse_refinement = config.refinement;
        Ok(())
    }

    /// The current configuration of `detect_ellipses` as a JSON string.
    pub fn ellipse_config_json(&self) -> Result<String, JsValue> {
        config_to_json(&self.ellipse_config()).map_err(|e| js_error(&e))
    }

    // -- Full pipeline methods ----------------------------------------------

    /// Run the full detection pipeline on RGBA pixel data.
    ///
    /// Returns a `Float32Array` with stride 4: `[x, y, radius, score, ...]`.
    /// Returns an empty array if no circles are detected.
    pub fn detect_circles(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let detections = detect_circles(&view, &self.config).map_err(to_js_err)?;

        let mut flat = Vec::with_capacity(detections.len() * 4);
        for d in &detections {
            flat.push(d.hypothesis.center.x);
            flat.push(d.hypothesis.center.y);
            flat.push(d.hypothesis.radius);
            flat.push(d.score.total);
        }
        Ok(js_sys::Float32Array::from(&flat[..]))
    }

    /// Run the full detection pipeline, returning detailed per-detection info.
    ///
    /// Returns a `Float32Array` with stride 9:
    /// `[x, y, radius, total_score, ringness, angular_coverage, status,
    /// center_sigma, radius_sigma, ...]`
    ///
    /// - `status`: `0.0` = Converged, `1.0` = MaxIterations.
    /// - `center_sigma` and `radius_sigma` are the estimated errors in pixels, `NaN`
    ///   if unknown.
    pub fn detect_circles_detailed(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let flat = detect_detailed(&view, &self.config).map_err(to_js_err)?;
        Ok(js_sys::Float32Array::from(&flat[..]))
    }

    /// [`detect_circles_detailed`](Self::detect_circles_detailed) with a proposal
    /// algorithm other than the configured one.
    ///
    /// `algorithm` is one of `"frst"`, `"rsd"`, or `"rsd_fused"`.
    pub fn detect_circles_detailed_with(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        algorithm: &str,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let config = self.config.clone().proposer(parse_proposer(algorithm)?);
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let flat = detect_detailed(&view, &config).map_err(to_js_err)?;
        Ok(js_sys::Float32Array::from(&flat[..]))
    }

    /// Detect ellipses, such as circles seen at an angle.
    ///
    /// Uses the same configuration as [`detect_circles`](Self::detect_circles),
    /// with `radii` as the mean radii; its circle refinement settings are not
    /// used. The ellipse refinement is set with
    /// [`set_ellipse_config_json`](Self::set_ellipse_config_json). `max_axis_ratio`
    /// limits how elongated the ellipses may be, instead of the configured limit
    /// (default 2.5).
    ///
    /// Returns a `Float32Array` with stride 8:
    /// `[x, y, semi_major, semi_minor, angle, score, center_sigma, radius_sigma, ...]`.
    /// The angle of the major axis is in radians. The last two are the estimated
    /// errors of the center (per axis) and the mean radius in pixels, `NaN` if
    /// unknown.
    pub fn detect_ellipses(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        max_axis_ratio: Option<f32>,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let mut config = self.ellipse_config();
        if let Some(ratio) = max_axis_ratio {
            config.refinement.max_axis_ratio = ratio;
        }
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let detections = detect_ellipses(&view, &config).map_err(to_js_err)?;

        let mut flat = Vec::with_capacity(detections.len() * 8);
        for d in &detections {
            let e = &d.hypothesis;
            let (center_sigma, radius_sigma) = sigmas(d.uncertainty);
            flat.extend([e.center.x, e.center.y, e.semi_major, e.semi_minor, e.angle]);
            flat.extend([d.score.total, center_sigma, radius_sigma]);
        }
        Ok(js_sys::Float32Array::from(&flat[..]))
    }

    // -- Proposal algorithm methods -----------------------------------------

    /// Compute the FRST response map (multi-radius, separate accumulators).
    ///
    /// Returns a `Float32Array` of length `width * height` (row-major).
    pub fn frst_response(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let gradient = compute_gradient(&view, self.config.gradient_operator).map_err(to_js_err)?;

        let response = frst_response(&gradient, &self.frst_config()).map_err(to_js_err)?;

        let data = response.response().data();
        Ok(js_sys::Float32Array::from(data))
    }

    /// Compute the RSD response map (multi-radius, magnitude-only voting).
    ///
    /// About as fast as FRST, with lower discrimination. Returns a
    /// `Float32Array` of length `width * height` (row-major).
    pub fn rsd_response(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let gradient = compute_gradient(&view, self.config.gradient_operator).map_err(to_js_err)?;

        let rsd_cfg = self.rsd_config();
        let response = rsd_response(&gradient, &rsd_cfg).map_err(to_js_err)?;

        let data = response.response().data();
        Ok(js_sys::Float32Array::from(data))
    }

    /// Compute the fused RSD response map (single-pass multi-radius voting).
    ///
    /// Returns a `Float32Array` of length `width * height` (row-major).
    pub fn rsd_response_fused(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let gradient = compute_gradient(&view, self.config.gradient_operator).map_err(to_js_err)?;

        let rsd_cfg = self.rsd_config();
        let response = rsd_response_fused(&gradient, &rsd_cfg).map_err(to_js_err)?;

        let data = response.response().data();
        Ok(js_sys::Float32Array::from(data))
    }

    // -- Heatmap methods ----------------------------------------------------

    /// Compute a colorized response heatmap.
    ///
    /// `algorithm` must be one of `"frst"`, `"rsd"`, or `"rsd_fused"`.
    /// `colormap` must be one of `"jet"`, `"hot"`, or `"magma"`.
    ///
    /// Returns a `Uint8Array` of RGBA pixels (length `width * height * 4`).
    pub fn response_heatmap(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        algorithm: &str,
        colormap: &str,
    ) -> Result<Vec<u8>, JsValue> {
        let cmap = parse_colormap(colormap)?;

        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let gradient = compute_gradient(&view, self.config.gradient_operator).map_err(to_js_err)?;

        let response = self.response(&gradient, parse_proposer(algorithm)?)?;

        let heatmap = response_heatmap(response.response(), cmap);
        Ok(heatmap.into_data())
    }

    // -- Proposal extraction ------------------------------------------------

    /// Extract seed proposals via NMS from a response map.
    ///
    /// `algorithm` must be one of `"frst"`, `"rsd"`, or `"rsd_fused"`.
    ///
    /// Returns a `Float32Array` with stride 3: `[x, y, score, ...]` per
    /// proposal, sorted by descending score.
    pub fn extract_proposals(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        algorithm: &str,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let gradient = compute_gradient(&view, self.config.gradient_operator).map_err(to_js_err)?;

        let response = self.response(&gradient, parse_proposer(algorithm)?)?;

        let proposals =
            extract_proposals(&response, &self.config.advanced.nms, self.config.polarity);

        let mut flat = Vec::with_capacity(proposals.len() * 3);
        for p in &proposals {
            flat.push(p.seed.position.x);
            flat.push(p.seed.position.y);
            flat.push(p.seed.score);
        }
        Ok(js_sys::Float32Array::from(&flat[..]))
    }

    // -- Gradient field ------------------------------------------------------

    /// Compute the gradient field from RGBA pixel data.
    ///
    /// Returns a `Float32Array` with stride 2: `[gx, gy, ...]` per pixel,
    /// length `width * height * 2`, row-major order.
    pub fn gradient_field(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Result<js_sys::Float32Array, JsValue> {
        rgba_to_gray(pixels, width, height, &mut self.gray_buf)?;
        let view = ImageView::from_slice(&self.gray_buf, width, height).map_err(to_js_err)?;
        let gradient = compute_gradient(&view, self.config.gradient_operator).map_err(to_js_err)?;

        let gx = gradient.gx();
        let gy = gradient.gy();
        let gx_data = gx.as_slice();
        let gy_data = gy.as_slice();

        let mut flat = Vec::with_capacity(width * height * 2);
        for (gx_val, gy_val) in gx_data.iter().zip(gy_data.iter()) {
            flat.push(*gx_val);
            flat.push(*gy_val);
        }
        Ok(js_sys::Float32Array::from(&flat[..]))
    }

    // -- FrstConfig setters -------------------------------------------------

    /// Set the radii to test (in pixels).
    pub fn set_radii(&mut self, radii: &[u32]) {
        // The top-level `radii` is the single source of truth: both
        // `detect_circles` and the stage helpers (`frst_config`, `rsd_config`)
        // read it.
        self.config.radii = radii.to_vec();
    }

    /// Set the radial strictness exponent (alpha). Default: 2.0.
    ///
    /// Only affects FRST; RSD does not use alpha.
    pub fn set_alpha(&mut self, alpha: f32) {
        self.config.advanced.frst.alpha = alpha;
    }

    /// Set the minimum gradient magnitude for voting. Default: 0.0.
    pub fn set_gradient_threshold(&mut self, threshold: f32) {
        self.config.advanced.frst.gradient_threshold = threshold;
    }

    /// Set the Gaussian smoothing factor (kn). Default: 0.5.
    pub fn set_smoothing_factor(&mut self, factor: f32) {
        self.config.advanced.frst.smoothing_factor = factor;
    }

    // -- NmsConfig setters --------------------------------------------------

    /// Set the NMS suppression radius in pixels. Default: 5.
    pub fn set_nms_radius(&mut self, radius: usize) {
        self.config.advanced.nms.radius = radius;
    }

    /// Set the NMS minimum response threshold. Default: 0.0.
    pub fn set_nms_threshold(&mut self, threshold: f32) {
        self.config.advanced.nms.threshold = threshold;
    }

    /// Set the maximum number of detections. Default: 1000.
    pub fn set_max_detections(&mut self, max: usize) {
        self.config.advanced.nms.max_detections = max;
    }

    // -- ScoringConfig setters ----------------------------------------------

    /// Set the number of points sampled along the circle. Default: 64.
    pub fn set_num_angular_samples(&mut self, n: usize) {
        self.config.advanced.scoring.num_angular_samples = n;
    }

    /// Set the annulus margin as a fraction of radius. Default: 0.3.
    pub fn set_annulus_margin(&mut self, margin: f32) {
        self.config.advanced.scoring.annulus_margin = margin;
    }

    /// Set the minimum number of gradient samples. Default: 8.
    pub fn set_min_samples(&mut self, n: usize) {
        self.config.advanced.scoring.min_samples = n;
    }

    // -- CircleRefineConfig setters -----------------------------------------

    /// Set the maximum refinement iterations. Default: 10.
    pub fn set_max_iterations(&mut self, n: usize) {
        self.config.advanced.refinement.max_iterations = n;
    }

    /// Set the convergence tolerance in pixels. Default: 0.1.
    pub fn set_convergence_tol(&mut self, tol: f32) {
        self.config.advanced.refinement.convergence_tol = tol;
    }

    /// Set the maximum center drift as a fraction of radius. Default: 0.5.
    ///
    /// Refinement stops if the center moves farther than
    /// `max_center_drift * radius` from the initial position.
    pub fn set_max_center_drift(&mut self, drift: f32) {
        self.config.advanced.refinement.max_center_drift = drift;
    }

    // -- Top-level config setters -------------------------------------------

    /// Set polarity: `"bright"`, `"dark"`, or `"both"`. Default: `"both"`.
    pub fn set_polarity(&mut self, polarity: &str) -> Result<(), JsValue> {
        self.config.polarity = match polarity {
            "bright" => Polarity::Bright,
            "dark" => Polarity::Dark,
            "both" => Polarity::Both,
            _ => {
                return Err(JsValue::from_str(&format!(
                    "unknown polarity \"{polarity}\": expected \"bright\", \"dark\", or \"both\""
                )));
            }
        };
        Ok(())
    }

    /// Set the voting algorithm of the detection methods: `"frst"`, `"rsd"`, or
    /// `"rsd_fused"`. Default: `"frst"`.
    pub fn set_proposer(&mut self, algorithm: &str) -> Result<(), JsValue> {
        self.config.proposer = parse_proposer(algorithm)?;
        Ok(())
    }

    /// Set the approximate expected radius. Default: 10.0.
    pub fn set_radius_hint(&mut self, radius: f32) {
        self.config.radius_hint = radius;
    }

    /// Set the minimum support score threshold. Default: 0.5.
    pub fn set_min_score(&mut self, score: f32) {
        self.config.min_score = score;
    }

    /// Set gradient operator: `"sobel"` or `"scharr"`. Default: `"sobel"`.
    pub fn set_gradient_operator(&mut self, op: &str) -> Result<(), JsValue> {
        self.config.gradient_operator = match op {
            "sobel" => GradientOperator::Sobel,
            "scharr" => GradientOperator::Scharr,
            _ => {
                return Err(JsValue::from_str(&format!(
                    "unknown gradient operator \"{op}\": expected \"sobel\" or \"scharr\""
                )));
            }
        };
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

impl RadSymProcessor {
    fn ellipse_config(&self) -> DetectEllipsesConfig {
        let mut config = DetectEllipsesConfig::from(self.config.clone());
        config.refinement = self.ellipse_refinement.clone();
        config
    }

    fn response(
        &self,
        gradient: &GradientField,
        proposer: Proposer,
    ) -> Result<ResponseMap, JsValue> {
        match proposer {
            Proposer::Frst => frst_response(gradient, &self.frst_config()),
            Proposer::Rsd => rsd_response(gradient, &self.rsd_config()),
            Proposer::RsdFused => rsd_response_fused(gradient, &self.rsd_config()),
            _ => unreachable!("`parse_proposer` returns the proposers above"),
        }
        .map_err(to_js_err)
    }

    fn frst_config(&self) -> FrstConfig {
        frst_config(&self.config)
    }

    fn rsd_config(&self) -> RsdConfig {
        rsd_config(&self.config)
    }
}

/// Build a full [`FrstConfig`] from the single-source-of-truth top-level
/// `radii` and `polarity` plus the shared voting tuning (`advanced.frst`).
fn frst_config(config: &DetectCirclesConfig) -> FrstConfig {
    config
        .advanced
        .frst
        .to_frst_config(config.radii.clone(), config.polarity)
}

/// Build an [`RsdConfig`] from the shared FRST config fields.
///
/// RSD uses the same radii, gradient threshold, polarity, and smoothing
/// factor as FRST; it simply omits the alpha exponent.
fn rsd_config(config: &DetectCirclesConfig) -> RsdConfig {
    let mut rsd = RsdConfig::default();
    rsd.radii = config.radii.clone();
    rsd.gradient_threshold = config.advanced.frst.gradient_threshold;
    rsd.polarity = config.polarity;
    rsd.smoothing_factor = config.advanced.frst.smoothing_factor;
    rsd
}

fn parse_proposer(name: &str) -> Result<Proposer, JsValue> {
    match name {
        "frst" => Ok(Proposer::Frst),
        "rsd" => Ok(Proposer::Rsd),
        "rsd_fused" => Ok(Proposer::RsdFused),
        _ => Err(JsValue::from_str(&format!(
            "unknown algorithm \"{name}\": expected \"frst\", \"rsd\", or \"rsd_fused\""
        ))),
    }
}

/// Center and radius sigma, `NaN` if unknown.
fn sigmas(uncertainty: Option<Uncertainty>) -> (f32, f32) {
    uncertainty.map_or((f32::NAN, f32::NAN), |u| (u.center_sigma(), u.radius_sigma))
}

/// Run the pipeline and pack the detections into the row layout of
/// `detect_circles_detailed`.
fn detect_detailed(
    image: &ImageView<'_, u8>,
    config: &DetectCirclesConfig,
) -> radsym::Result<Vec<f32>> {
    let (detections, diagnostics) = detect_circles_with_diagnostics(image, config)?;
    Ok(detections
        .iter()
        .zip(&diagnostics.score_breakdowns)
        .flat_map(|(d, breakdown)| {
            let (center_sigma, radius_sigma) = sigmas(d.uncertainty);
            [
                d.hypothesis.center.x,
                d.hypothesis.center.y,
                d.hypothesis.radius,
                d.score.total,
                breakdown.ringness,
                breakdown.angular_coverage,
                status_code(d.status),
                center_sigma,
                radius_sigma,
            ]
        })
        .collect())
}

/// Numeric refinement status, the `status` column.
fn status_code(status: RefinementStatus) -> f32 {
    match status {
        RefinementStatus::Converged => 0.0,
        RefinementStatus::MaxIterations => 1.0,
        RefinementStatus::Degenerate => 2.0,
        RefinementStatus::OutOfBounds => 3.0,
        _ => -1.0,
    }
}

#[cfg(test)]
mod tests {
    //! Native tests for the JSON config path. The error branches that build a
    //! `JsValue` are not exercised here (they only work on wasm32); the parsing
    //! helpers they wrap are.

    use super::*;

    /// Truncation would lower some gray levels by one.
    #[test]
    fn gray_pixels_keep_their_value() {
        let rgba: Vec<u8> = (0..=255).flat_map(|v| [v, v, v, 255]).collect();
        let mut gray = Vec::new();
        rgba_to_gray(&rgba, 256, 1, &mut gray).unwrap();
        assert_eq!(gray, (0..=255).collect::<Vec<u8>>());
    }

    const PROPOSERS: [Proposer; 3] = [Proposer::Frst, Proposer::Rsd, Proposer::RsdFused];

    /// Two discs of radius 10, at (40, 40) and (120, 60) in a 160x100 image.
    fn two_discs() -> Vec<u8> {
        (0..160 * 100)
            .map(|i| {
                let (x, y) = ((i % 160) as f32, (i / 160) as f32);
                let inside = |cx: f32, cy: f32| (x - cx).hypot(y - cy) <= 10.0;
                if inside(40.0, 40.0) || inside(120.0, 60.0) {
                    200
                } else {
                    0
                }
            })
            .collect()
    }

    #[test]
    fn every_proposer_honors_the_roi() {
        let data = two_discs();
        let image = ImageView::from_slice(&data, 160, 100).unwrap();
        let config = DetectCirclesConfig::for_radii([9, 10, 11]).polarity(Polarity::Bright);
        let near = |flat: &[f32], x: f32, y: f32| {
            flat.chunks(DETAILED_CIRCLE_COLUMNS.len())
                .any(|d| (d[0] - x).hypot(d[1] - y) < 0.5 && (d[2] - 10.0).abs() < 0.5)
        };
        for proposer in PROPOSERS {
            let all = detect_detailed(&image, &config.clone().proposer(proposer)).unwrap();
            assert!(
                near(&all, 40.0, 40.0) && near(&all, 120.0, 60.0),
                "{proposer:?}"
            );
            let cropped = config.clone().roi(radsym::Rect::new(80, 20, 80, 80));
            let some = detect_detailed(&image, &cropped.proposer(proposer)).unwrap();
            assert!(near(&some, 120.0, 60.0), "{proposer:?}: {some:?}");
            assert!(
                some.chunks(DETAILED_CIRCLE_COLUMNS.len())
                    .all(|d| d[0] >= 80.0),
                "{proposer:?}: {some:?}"
            );
        }
    }

    #[test]
    fn every_proposer_reports_invalid_configs() {
        let data = two_discs();
        let image = ImageView::from_slice(&data, 160, 100).unwrap();
        let mut bad_refinement = DetectCirclesConfig::default();
        bad_refinement.advanced.refinement.max_iterations = 0;
        let mut bad_nms = DetectCirclesConfig::default();
        bad_nms.advanced.nms.max_detections = 0;
        for proposer in PROPOSERS {
            for config in [&bad_refinement, &bad_nms] {
                assert!(
                    detect_detailed(&image, &config.clone().proposer(proposer)).is_err(),
                    "{proposer:?}"
                );
            }
        }
    }

    fn as_value(config: &DetectCirclesConfig) -> serde_json::Value {
        serde_json::to_value(config).unwrap()
    }

    #[test]
    fn default_config_json_round_trips() {
        let json = config_to_json(&DetectCirclesConfig::default()).unwrap();
        let parsed: DetectCirclesConfig = parse_config_json(&json).unwrap();
        assert_eq!(as_value(&parsed), as_value(&DetectCirclesConfig::default()));
    }

    #[test]
    fn partial_json_takes_defaults() {
        let parsed: DetectCirclesConfig =
            parse_config_json(r#"{"radii": [4, 6], "polarity": "Bright"}"#).unwrap();
        assert_eq!(parsed.radii, vec![4, 6]);
        assert_eq!(parsed.polarity, Polarity::Bright);
        assert_eq!(
            parsed.radius_hint,
            DetectCirclesConfig::default().radius_hint
        );
    }

    #[test]
    fn invalid_json_reports_a_useful_message() {
        let err = parse_config_json::<DetectCirclesConfig>("{not json").unwrap_err();
        assert!(err.starts_with("invalid config JSON:"), "{err}");
        let err =
            parse_config_json::<DetectCirclesConfig>(r#"{"polarity": "Sideways"}"#).unwrap_err();
        assert!(err.contains("Sideways") || err.contains("variant"), "{err}");
        let err = parse_config_json::<DetectCirclesConfig>(r#"{"radii": "ten"}"#).unwrap_err();
        assert!(err.contains("invalid type"), "{err}");
    }

    #[test]
    fn setters_are_reflected_in_config_json() {
        let mut p = RadSymProcessor::new();
        p.set_radii(&[7, 9]);
        p.set_alpha(3.0);
        p.set_nms_radius(8);
        p.set_polarity("dark")
            .unwrap_or_else(|_| panic!("set_polarity"));
        let value: serde_json::Value = serde_json::from_str(&p.config_json().unwrap()).unwrap();
        assert_eq!(value["radii"], serde_json::json!([7, 9]));
        assert_eq!(value["polarity"], "Dark");
        assert_eq!(value["advanced"]["frst"]["alpha"], 3.0);
        assert_eq!(value["advanced"]["nms"]["radius"], 8);
    }

    #[test]
    fn config_json_drives_the_processor() {
        let json = r#"{"radii": [5], "advanced": {"nms": {"radius": 9}}}"#;
        let p = RadSymProcessor::with_config_json(json).unwrap();
        assert_eq!(p.config.radii, vec![5]);
        assert_eq!(p.config.advanced.nms.radius, 9);
        // Untouched sibling keeps its default.
        assert_eq!(
            p.config.advanced.nms.max_detections,
            DetectCirclesConfig::default().advanced.nms.max_detections
        );
    }

    #[test]
    fn ellipse_config_json_shares_the_search() {
        let mut p = RadSymProcessor::new();
        let json = r#"{"search": {"radii": [6]}, "refinement": {"max_axis_ratio": 4.0}}"#;
        p.set_ellipse_config_json(json).unwrap();
        p.set_radii(&[7]);
        p.set_config_json(r#"{"radii": [8]}"#).unwrap();
        let value: serde_json::Value =
            serde_json::from_str(&p.ellipse_config_json().unwrap()).unwrap();
        assert_eq!(value["search"]["radii"], serde_json::json!([8]));
        assert_eq!(value["refinement"]["max_axis_ratio"], 4.0);
        assert_eq!(value["refinement"]["max_iterations"], 5);
    }
}
