use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

use radsym_wasm::{
    RadSymProcessor, circle_columns, detailed_circle_columns, ellipse_columns, proposal_columns,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Generate a synthetic grayscale image with a grid of dark rings on a bright
/// background (similar to the real ringgrid.png calibration target).
/// Returns (width, height, grayscale_pixels).
fn synthetic_ringgrid() -> (usize, usize, Vec<u8>) {
    let w: usize = 256;
    let h: usize = 256;
    let mut data = vec![220u8; w * h]; // bright background

    // Place dark rings in a 4x4 grid
    let outer_r: f32 = 18.0;
    let inner_r: f32 = 10.0;
    let spacing: f32 = 56.0;
    let x0: f32 = 36.0;
    let y0: f32 = 36.0;

    for row in 0..4 {
        for col in 0..4 {
            let cx = x0 + col as f32 * spacing;
            let cy = y0 + row as f32 * spacing;
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= outer_r && dist >= inner_r {
                        data[y * w + x] = 30; // dark ring
                    }
                }
            }
        }
    }
    (w, h, data)
}

/// Convert grayscale pixels to RGBA (R=G=B=gray, A=255).
fn gray_to_rgba(gray: &[u8]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(gray.len() * 4);
    for &g in gray {
        rgba.push(g);
        rgba.push(g);
        rgba.push(g);
        rgba.push(255);
    }
    rgba
}

/// Generate a synthetic RGBA image with a bright disk.
fn synthetic_disk_rgba(size: usize, cx: f32, cy: f32, radius: f32) -> Vec<u8> {
    let mut pixels = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let v = if (dx * dx + dy * dy).sqrt() <= radius {
                255u8
            } else {
                0u8
            };
            let i = (y * size + x) * 4;
            pixels[i] = v;
            pixels[i + 1] = v;
            pixels[i + 2] = v;
            pixels[i + 3] = 255;
        }
    }
    pixels
}

#[wasm_bindgen_test]
fn test_new() {
    let _processor = RadSymProcessor::new();
}

#[wasm_bindgen_test]
fn test_detect_circles_synthetic() {
    let size = 128;
    let pixels = synthetic_disk_rgba(size, 64.0, 64.0, 18.0);

    let mut processor = RadSymProcessor::new();
    processor.set_radii(&[17, 18, 19]);
    processor.set_polarity("bright").unwrap();
    processor.set_radius_hint(18.0);

    let result = processor
        .detect_circles(&pixels, size, size)
        .expect("detect_circles should succeed");
    assert!(result.length() > 0, "should detect at least one circle");
    assert_eq!(
        result.length() % 4,
        0,
        "result length must be multiple of 4"
    );
}

#[wasm_bindgen_test]
fn test_frst_response_dimensions() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);

    let mut processor = RadSymProcessor::new();
    let response = processor
        .frst_response(&pixels, size, size)
        .expect("frst_response should succeed");
    assert_eq!(
        response.length() as usize,
        size * size,
        "response map must have width*height elements"
    );
}

#[wasm_bindgen_test]
fn test_gradient_field_dimensions() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);

    let mut processor = RadSymProcessor::new();
    let field = processor
        .gradient_field(&pixels, size, size)
        .expect("gradient_field should succeed");
    assert_eq!(
        field.length() as usize,
        size * size * 2,
        "gradient field must have width*height*2 elements"
    );
}

#[wasm_bindgen_test]
fn test_response_heatmap_dimensions() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);

    let mut processor = RadSymProcessor::new();
    let heatmap = processor
        .response_heatmap(&pixels, size, size, "frst", "hot")
        .expect("response_heatmap should succeed");
    assert_eq!(
        heatmap.len(),
        size * size * 4,
        "heatmap must have width*height*4 bytes (RGBA)"
    );
}

#[wasm_bindgen_test]
fn test_invalid_zero_width() {
    let mut processor = RadSymProcessor::new();
    let result = processor.detect_circles(&[], 0, 10);
    assert!(result.is_err(), "zero width should error");
}

#[wasm_bindgen_test]
fn test_invalid_buffer_length() {
    let mut processor = RadSymProcessor::new();
    let result = processor.detect_circles(&[0u8; 10], 4, 4);
    assert!(result.is_err(), "wrong buffer length should error");
}

#[wasm_bindgen_test]
fn test_invalid_polarity() {
    let mut processor = RadSymProcessor::new();
    assert!(processor.set_polarity("invalid").is_err());
}

#[wasm_bindgen_test]
fn test_invalid_colormap() {
    let size = 16;
    let pixels = vec![128u8; size * size * 4];
    let mut processor = RadSymProcessor::new();
    assert!(
        processor
            .response_heatmap(&pixels, size, size, "frst", "invalid")
            .is_err()
    );
}

// ---------------------------------------------------------------------------
// Ringgrid WASM-vs-native comparison tests
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
fn test_gradient_field_matches_native_ringgrid() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    // WASM path
    let mut processor = RadSymProcessor::new();
    let wasm_field = processor.gradient_field(&rgba, w, h).unwrap();
    let wasm_data: Vec<f32> = wasm_field.to_vec();

    // Native path
    let view = radsym::ImageView::from_slice(&gray, w, h).unwrap();
    let gradient = radsym::compute_gradient(&view, radsym::GradientOperator::Sobel).unwrap();
    let gx = gradient.gx().as_slice();
    let gy = gradient.gy().as_slice();
    let mut native_data = Vec::with_capacity(w * h * 2);
    for (&gx_val, &gy_val) in gx.iter().zip(gy.iter()) {
        native_data.push(gx_val);
        native_data.push(gy_val);
    }

    assert_eq!(wasm_data.len(), native_data.len());
    assert_eq!(
        wasm_data, native_data,
        "gradient field must be bitwise identical"
    );
}

#[wasm_bindgen_test]
fn test_frst_response_matches_native_ringgrid() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    // WASM path (uses default config: radii [3,5,7,9,11], polarity Both)
    let mut processor = RadSymProcessor::new();
    let wasm_response = processor.frst_response(&rgba, w, h).unwrap();
    let wasm_data: Vec<f32> = wasm_response.to_vec();

    // Native path — replicate what RadSymProcessor::frst_response does internally
    let view = radsym::ImageView::from_slice(&gray, w, h).unwrap();
    let gradient = radsym::compute_gradient(&view, radsym::GradientOperator::Sobel).unwrap();
    let mut frst_cfg = radsym::FrstConfig::default();
    frst_cfg.polarity = radsym::Polarity::Both;
    let response = radsym::frst_response(&gradient, &frst_cfg).unwrap();
    let native_data: &[f32] = response.response().data();

    assert_eq!(wasm_data.len(), native_data.len());
    assert_eq!(
        wasm_data, native_data,
        "FRST response must be bitwise identical"
    );
}

#[wasm_bindgen_test]
fn test_response_heatmap_matches_native_ringgrid() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    // WASM path
    let mut processor = RadSymProcessor::new();
    let wasm_heatmap = processor
        .response_heatmap(&rgba, w, h, "frst", "hot")
        .unwrap();

    // Native path
    let view = radsym::ImageView::from_slice(&gray, w, h).unwrap();
    let gradient = radsym::compute_gradient(&view, radsym::GradientOperator::Sobel).unwrap();
    let mut frst_cfg = radsym::FrstConfig::default();
    frst_cfg.polarity = radsym::Polarity::Both;
    let response = radsym::frst_response(&gradient, &frst_cfg).unwrap();
    let native_heatmap = radsym::diagnostics::response_heatmap(
        response.response(),
        radsym::diagnostics::Colormap::Hot,
    );
    let native_data = native_heatmap.into_data();

    assert_eq!(wasm_heatmap.len(), native_data.len());
    assert_eq!(wasm_heatmap, native_data, "heatmap must be byte-identical");
}

#[wasm_bindgen_test]
fn test_detect_circles_matches_native_ringgrid() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let radii = vec![9u32, 11, 13, 15, 17];

    // WASM path
    let mut processor = RadSymProcessor::new();
    processor.set_radii(&radii);
    processor.set_polarity("dark").unwrap();
    processor.set_radius_hint(13.0);
    let wasm_result = processor.detect_circles(&rgba, w, h).unwrap();
    let wasm_data: Vec<f32> = wasm_result.to_vec();

    // Native path
    let view = radsym::ImageView::from_slice(&gray, w, h).unwrap();
    let mut config = radsym::DetectCirclesConfig::default();
    config.radii = radii.clone();
    config.polarity = radsym::Polarity::Dark;
    config.radius_hint = 13.0;
    let detections = radsym::detect_circles(&view, &config).unwrap();

    assert_eq!(
        wasm_data.len(),
        detections.len() * 4,
        "detection count mismatch: WASM={} native={}",
        wasm_data.len() / 4,
        detections.len()
    );
    for (i, det) in detections.iter().enumerate() {
        let base = i * 4;
        assert_eq!(
            wasm_data[base], det.hypothesis.center.x,
            "detection {i} x mismatch"
        );
        assert_eq!(
            wasm_data[base + 1],
            det.hypothesis.center.y,
            "detection {i} y mismatch"
        );
        assert_eq!(
            wasm_data[base + 2],
            det.hypothesis.radius,
            "detection {i} radius mismatch"
        );
        assert_eq!(
            wasm_data[base + 3],
            det.score.total,
            "detection {i} score mismatch"
        );
    }
}

#[wasm_bindgen_test]
fn test_detect_circles_detailed_stride_and_values() {
    let size = 128;
    let pixels = synthetic_disk_rgba(size, 64.0, 64.0, 18.0);

    let mut processor = RadSymProcessor::new();
    processor.set_radii(&[17, 18, 19]);
    processor.set_polarity("bright").unwrap();
    processor.set_radius_hint(18.0);

    let result = processor
        .detect_circles_detailed(&pixels, size, size)
        .expect("detect_circles_detailed should succeed");
    assert!(result.length() > 0, "should detect at least one circle");
    assert_eq!(
        result.length() % 9,
        0,
        "result length must be multiple of 9"
    );

    let data: Vec<f32> = result.to_vec();
    let count = data.len() / 9;
    for i in 0..count {
        let base = i * 9;
        let total = data[base + 3];
        let ringness = data[base + 4];
        let coverage = data[base + 5];
        let status = data[base + 6];

        assert!((0.0..=1.0).contains(&total), "total score in [0, 1]");
        assert!((0.0..=1.0).contains(&ringness), "ringness in [0, 1]");
        assert!((0.0..=1.0).contains(&coverage), "coverage in [0, 1]");
        assert!(
            status == 0.0 || status == 1.0 || status == 2.0 || status == 3.0,
            "status must be 0..3"
        );
    }
}

#[wasm_bindgen_test]
fn test_detect_circles_detailed_matches_native_ringgrid() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let radii = vec![9u32, 11, 13, 15, 17];

    // WASM path
    let mut processor = RadSymProcessor::new();
    processor.set_radii(&radii);
    processor.set_polarity("dark").unwrap();
    processor.set_radius_hint(13.0);
    let wasm_result = processor.detect_circles_detailed(&rgba, w, h).unwrap();
    let wasm_data: Vec<f32> = wasm_result.to_vec();

    // Also get stride-4 result to verify count matches
    let wasm_basic = processor.detect_circles(&rgba, w, h).unwrap();
    assert_eq!(
        wasm_data.len() / 9,
        wasm_basic.length() as usize / 4,
        "detailed and basic must have same detection count"
    );

    // Native path
    let view = radsym::ImageView::from_slice(&gray, w, h).unwrap();
    let mut config = radsym::DetectCirclesConfig::default();
    config.radii = radii.clone();
    config.polarity = radsym::Polarity::Dark;
    config.radius_hint = 13.0;
    let (detections, diagnostics) =
        radsym::detect_circles_with_diagnostics(&view, &config).unwrap();

    assert_eq!(
        wasm_data.len(),
        detections.len() * 9,
        "detection count mismatch"
    );
    for (i, (det, breakdown)) in detections
        .iter()
        .zip(&diagnostics.score_breakdowns)
        .enumerate()
    {
        let base = i * 9;
        assert_eq!(wasm_data[base], det.hypothesis.center.x, "det {i} x");
        assert_eq!(wasm_data[base + 1], det.hypothesis.center.y, "det {i} y");
        assert_eq!(wasm_data[base + 2], det.hypothesis.radius, "det {i} r");
        assert_eq!(wasm_data[base + 3], det.score.total, "det {i} total");
        assert_eq!(wasm_data[base + 4], breakdown.ringness, "det {i} ringness");
        assert_eq!(
            wasm_data[base + 5],
            breakdown.angular_coverage,
            "det {i} coverage"
        );
        let expected_status = match det.status {
            radsym::RefinementStatus::Converged => 0.0,
            radsym::RefinementStatus::MaxIterations => 1.0,
            radsym::RefinementStatus::Degenerate => 2.0,
            radsym::RefinementStatus::OutOfBounds => 3.0,
            _ => -1.0,
        };
        assert_eq!(wasm_data[base + 6], expected_status, "det {i} status");
        let uncertainty = det.uncertainty.unwrap();
        assert_eq!(wasm_data[base + 7], uncertainty.center_sigma(), "det {i}");
        assert_eq!(wasm_data[base + 8], uncertainty.radius_sigma, "det {i}");
    }
}

#[wasm_bindgen_test]
fn test_polarity_config_affects_frst_output() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let mut processor = RadSymProcessor::new();

    processor.set_polarity("bright").unwrap();
    let bright: Vec<f32> = processor.frst_response(&rgba, w, h).unwrap().to_vec();

    processor.set_polarity("dark").unwrap();
    let dark: Vec<f32> = processor.frst_response(&rgba, w, h).unwrap().to_vec();

    assert_eq!(bright.len(), dark.len());
    assert_ne!(bright, dark, "bright and dark FRST responses must differ");
}

#[wasm_bindgen_test]
fn test_gradient_operator_config_affects_output() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let mut processor = RadSymProcessor::new();

    processor.set_gradient_operator("sobel").unwrap();
    let sobel: Vec<f32> = processor.gradient_field(&rgba, w, h).unwrap().to_vec();

    processor.set_gradient_operator("scharr").unwrap();
    let scharr: Vec<f32> = processor.gradient_field(&rgba, w, h).unwrap().to_vec();

    assert_eq!(sobel.len(), scharr.len());
    assert_ne!(
        sobel, scharr,
        "Sobel and Scharr gradient fields must differ"
    );
}

// ---------------------------------------------------------------------------
// RSD and fused algorithm tests
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
fn test_rsd_response_dimensions() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);

    let mut processor = RadSymProcessor::new();
    let response = processor
        .rsd_response(&pixels, size, size)
        .expect("rsd_response should succeed");
    assert_eq!(
        response.length() as usize,
        size * size,
        "RSD response must have width*height elements"
    );
}

#[wasm_bindgen_test]
fn test_rsd_response_fused_dimensions() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);

    let mut processor = RadSymProcessor::new();
    let response = processor
        .rsd_response_fused(&pixels, size, size)
        .expect("rsd_response_fused should succeed");
    assert_eq!(response.length() as usize, size * size);
}

#[wasm_bindgen_test]
fn test_rsd_differs_from_frst() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let mut processor = RadSymProcessor::new();
    let frst: Vec<f32> = processor.frst_response(&rgba, w, h).unwrap().to_vec();
    let rsd: Vec<f32> = processor.rsd_response(&rgba, w, h).unwrap().to_vec();

    assert_eq!(frst.len(), rsd.len());
    assert_ne!(frst, rsd, "FRST and RSD responses must differ");
}

#[wasm_bindgen_test]
fn test_extract_proposals_frst() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let mut processor = RadSymProcessor::new();
    processor.set_polarity("dark").unwrap();
    processor.set_radii(&[9, 11, 13, 15, 17]);
    let proposals = processor
        .extract_proposals(&rgba, w, h, "frst")
        .expect("extract_proposals should succeed");
    assert!(proposals.length() > 0, "should find proposals");
    assert_eq!(proposals.length() % 3, 0, "proposals must have stride 3");
}

#[wasm_bindgen_test]
fn test_extract_proposals_rsd() {
    let (w, h, gray) = synthetic_ringgrid();
    let rgba = gray_to_rgba(&gray);

    let mut processor = RadSymProcessor::new();
    processor.set_polarity("dark").unwrap();
    processor.set_radii(&[9, 11, 13, 15, 17]);
    let proposals = processor
        .extract_proposals(&rgba, w, h, "rsd")
        .expect("extract_proposals rsd should succeed");
    assert!(proposals.length() > 0, "RSD should find proposals");
}

#[wasm_bindgen_test]
fn test_response_heatmap_all_algorithms() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);

    let mut processor = RadSymProcessor::new();
    for algo in &["frst", "rsd", "rsd_fused"] {
        let heatmap = processor
            .response_heatmap(&pixels, size, size, algo, "hot")
            .unwrap_or_else(|_| panic!("response_heatmap({algo}) should succeed"));
        assert_eq!(
            heatmap.len(),
            size * size * 4,
            "{algo}: heatmap must have correct size"
        );
    }
}

#[wasm_bindgen_test]
fn test_invalid_algorithm_name() {
    let size = 16;
    let pixels = vec![128u8; size * size * 4];
    let mut processor = RadSymProcessor::new();
    assert!(
        processor
            .response_heatmap(&pixels, size, size, "bogus", "hot")
            .is_err()
    );
    assert!(
        processor
            .extract_proposals(&pixels, size, size, "bogus")
            .is_err()
    );
}

#[wasm_bindgen_test]
fn test_detect_ellipses() {
    let (size, a, b, angle) = (120, 24.0f32, 14.0f32, 0.6f32);
    let (sin, cos) = angle.sin_cos();
    let mut gray = vec![50u8; size * size];
    for (i, pixel) in gray.iter_mut().enumerate() {
        let (dx, dy) = ((i % size) as f32 - 61.3, (i / size) as f32 - 57.8);
        let (u, v) = ((dx * cos + dy * sin) / a, (dy * cos - dx * sin) / b);
        if u * u + v * v <= 1.0 {
            *pixel = 180;
        }
    }
    let rgba = gray_to_rgba(&gray);
    let mut processor = RadSymProcessor::new();
    processor.set_radii(&(12..25).collect::<Vec<u32>>());
    processor.set_polarity("bright").unwrap();
    let found = processor
        .detect_ellipses(&rgba, size, size, None)
        .unwrap()
        .to_vec();
    assert_eq!(found.len(), 8, "one ellipse: {found:?}");
    let expected = [61.3, 57.8, a, b, angle];
    let tolerance = [0.1, 0.1, 0.2, 0.2, 0.02];
    for i in 0..5 {
        assert!((found[i] - expected[i]).abs() < tolerance[i], "{found:?}");
    }
    assert!(found[5] > 0.9 && found[6] < 0.1 && found[7] < 0.1);
    // The axis ratio is 1.7.
    let limited = processor
        .detect_ellipses(&rgba, size, size, Some(1.4))
        .unwrap();
    assert_eq!(limited.length(), 0);
}

#[wasm_bindgen_test]
fn test_columns_name_every_value() {
    let size = 64;
    let pixels = synthetic_disk_rgba(size, 32.0, 32.0, 10.0);
    let mut p = RadSymProcessor::new();
    p.set_radii(&[9, 10, 11]);
    p.set_polarity("bright").unwrap();
    p.set_max_detections(1);

    let rows = [
        (p.detect_circles(&pixels, size, size), circle_columns()),
        (
            p.detect_circles_detailed(&pixels, size, size),
            detailed_circle_columns(),
        ),
        (
            p.detect_ellipses(&pixels, size, size, None),
            ellipse_columns(),
        ),
        (
            p.extract_proposals(&pixels, size, size, "frst"),
            proposal_columns(),
        ),
    ];
    for (row, columns) in rows {
        assert_eq!(row.unwrap().length() as usize, columns.len(), "{columns:?}");
    }
}

#[wasm_bindgen_test]
fn test_ellipse_config_limits_the_axis_ratio() {
    let size = 128;
    let gray: Vec<u8> = (0..size * size)
        .map(|i| {
            let (dx, dy) = ((i % size) as f32 - 61.3, (i / size) as f32 - 57.8);
            if (dx / 24.0).hypot(dy / 14.0) <= 1.0 {
                200
            } else {
                20
            }
        })
        .collect();
    let pixels = gray_to_rgba(&gray);
    let mut p = RadSymProcessor::new();
    let mut found = |ratio: f32| {
        p.set_ellipse_config_json(&format!(
            r#"{{"search": {{"radii": [14, 16, 18, 20, 22], "polarity": "Bright"}},
                "refinement": {{"max_axis_ratio": {ratio}}}}}"#
        ))
        .unwrap();
        p.detect_ellipses(&pixels, size, size, None)
            .unwrap()
            .to_vec()
    };
    let ellipse = found(2.5);
    assert!((ellipse[2] - 24.0).abs() < 0.3 && (ellipse[3] - 14.0).abs() < 0.3);
    assert!(found(1.2).chunks(8).all(|e| e[2] / e[3] <= 1.21));
}
