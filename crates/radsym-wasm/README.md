# radsym

WebAssembly bindings for the [radsym](https://github.com/VitalyVorobyev/radsym)
radial symmetry detection library.

Detect circles and visualize FRST response heatmaps directly in the browser.

## Building

```bash
wasm-pack build crates/radsym-wasm --target web --release
```

## Installation

From the built package:

```bash
npm install ./crates/radsym-wasm/pkg
```

Or from npm:

```bash
npm install @vitavision/radsym
```

## Usage

### Initialization

```js
import init, { RadSymProcessor } from '@vitavision/radsym';

await init();
const processor = new RadSymProcessor();
```

### Detect circles from a canvas

```js
const canvas = document.getElementById('myCanvas');
const ctx = canvas.getContext('2d');
const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

processor.set_radii(new Uint32Array([8, 10, 12]));
processor.set_polarity('bright');
processor.set_radius_hint(10.0);

const result = processor.detect_circles(imageData.data, canvas.width, canvas.height);
// result is Float32Array with stride 4: [x, y, radius, score, ...]
for (let i = 0; i < result.length; i += 4) {
  console.log(`Circle at (${result[i]}, ${result[i+1]}) r=${result[i+2]} score=${result[i+3]}`);
}
```

### Detect circles seen at an angle

```js
// The optional last argument limits the axis ratio (default 3).
const ellipses = processor.detect_ellipses(imageData.data, canvas.width, canvas.height);
// stride 8: [x, y, semi_major, semi_minor, angle, score, center_sigma, radius_sigma, ...]
```

Dense patterns seen at more than about 60° need votes for tilted circles, which
`set_ellipse_config_json` takes as `tilts` together with the `rsd_fused` proposer.

`center_sigma` and `radius_sigma` are the estimated errors in pixels, or `NaN` if
unknown.

### Visualize a response heatmap

```js
// algorithm: 'frst' | 'rsd_fused'
// colormap:  'jet' | 'hot' | 'magma'
const heatmap = processor.response_heatmap(imageData.data, w, h, 'frst', 'hot');
// heatmap is Uint8Array of RGBA pixels (length w * h * 4)
const img = ctx.createImageData(w, h);
img.data.set(new Uint8ClampedArray(heatmap));
ctx.putImageData(img, 0, 0);
```

### Raw response maps

```js
const frst = processor.frst_response(imageData.data, w, h);
// Float32Array of length w * h, row-major

// RSD votes at all radii in one pass and is several times faster:
const rsd = processor.rsd_response_fused(imageData.data, w, h);
```

### Gradient field

```js
const gradient = processor.gradient_field(imageData.data, w, h);
// Float32Array with stride 2: [gx, gy, ...], length w * h * 2
```

## Configuration

All `DetectCirclesConfig` fields are exposed as flat setters:

| Method | Default | Description |
|--------|---------|-------------|
| `set_radii(Uint32Array)` | `[3, 5, 7, 9, 11]` | Radii to test (pixels) |
| `set_alpha(f32)` | `2.0` | Radial strictness exponent |
| `set_gradient_threshold(f32)` | `0.0` | Min gradient magnitude for voting |
| `set_smoothing_factor(f32)` | `0.5` | Gaussian smoothing sigma factor |
| `set_nms_radius(usize)` | `5` | NMS suppression radius |
| `set_nms_threshold(f32)` | `0.0` | NMS minimum response |
| `set_max_detections(usize)` | `1000` | Max detection budget |
| `set_num_angular_samples(usize)` | `64` | Angular samples in annulus |
| `set_annulus_margin(f32)` | `0.3` | Annulus width fraction |
| `set_min_samples(usize)` | `8` | Min gradient samples |
| `set_max_iterations(usize)` | `10` | Max refinement iterations |
| `set_convergence_tol(f32)` | `0.1` | Refinement convergence (px) |
| `set_max_center_drift(f32)` | `0.5` | Max center drift as fraction of radius |
| `set_polarity(str)` | `"both"` | `"bright"`, `"dark"`, `"both"` |
| `set_proposer(str)` | `"frst"` | `"frst"`, `"rsd_fused"` |
| `set_radius_hint(f32)` | `10.0` | Initial radius hypothesis |
| `set_min_score(f32)` | `0.5` | Minimum score threshold |
| `set_gradient_operator(str)` | `"sobel"` | `"sobel"` or `"scharr"` |

### JSON configuration and schema

The whole configuration, including fields that have no setter (such as the
`roi` rectangle), can be edited as JSON. Missing fields take their defaults, so
partial documents are valid.

```js
import { RadSymProcessor, default_config_json } from '@vitavision/radsym';

const config = JSON.parse(default_config_json());   // full default config
config.polarity = 'Bright';                         // enum values keep Rust names
config.advanced.nms.radius = 7;

const processor = RadSymProcessor.with_config_json(JSON.stringify(config));
processor.set_config_json('{"radii": [8, 10, 12]}'); // replaces the whole config
processor.config_json();                             // current config, incl. set_* changes
```

Invalid JSON or ill-typed fields throw an `Error` whose `message` is the serde message;
unknown fields are ignored. Enum values are `"Bright"` / `"Dark"` / `"Both"` and
`"Sobel"` / `"Scharr"` in JSON, unlike the lowercase strings the `set_polarity` /
`set_gradient_operator` setters accept.

The package ships the JSON Schema of this config at
`schemas/detect_circles_config.json` (JSON Schema 2020-12, with `description`,
`default`, `minimum`/`maximum` and an `x-unit: "px"` annotation on pixel-valued
fields), suitable for driving a schema-based form:

```js
import schema from '@vitavision/radsym/schemas/detect_circles_config.json' with { type: 'json' };
```

(The package defines no `exports` map, so the file is also reachable by path in
`node_modules/@vitavision/radsym/schemas/`.) The config's `proposer` selects the
voting algorithm of the detection methods. `response_heatmap` and
`extract_proposals` take it as an argument instead.

The refinement of `detect_ellipses` is set the same way. Its config has the parts
`search`, which is the config above, and `refinement`; the schema is
`schemas/detect_ellipses_config.json`.

```js
const config = JSON.parse(processor.ellipse_config_json());
config.refinement.max_axis_ratio = 4;
processor.set_ellipse_config_json(JSON.stringify(config));
```

## Output formats

`circle_columns()`, `detailed_circle_columns()`, `ellipse_columns()` and
`proposal_columns()` return the names of the fields below. Reading rows by name keeps
working when a later version adds a column:

```js
import { circle_columns } from '@vitavision/radsym';

const columns = circle_columns();
const circles = [];
for (let i = 0; i < result.length; i += columns.length) {
  circles.push(Object.fromEntries(columns.map((name, k) => [name, result[i + k]])));
}
```

| Method | Return type | Stride | Fields |
|--------|------------|--------|--------|
| `detect_circles` | `Float32Array` | 4 | `x, y, radius, score` |
| `detect_circles_detailed` | `Float32Array` | 9 | `x, y, radius, score, ringness, coverage, status, center_sigma, radius_sigma` |
| `detect_ellipses` | `Float32Array` | 8 | `x, y, semi_major, semi_minor, angle, score, center_sigma, radius_sigma` |
| `frst_response` | `Float32Array` | 1 | response value |
| `rsd_response_fused` | `Float32Array` | 1 | response value |
| `response_heatmap` | `Uint8Array` | 4 | R, G, B, A |
| `gradient_field` | `Float32Array` | 2 | gx, gy |
| `extract_proposals` | `Float32Array` | 3 | `x, y, score` |

## Interactive demo

An interactive browser demo is included in the `demo/` directory at the
repository root, and [online](https://vitalyvorobyev.github.io/radsym/demo/). It shows
the gradient, the response, the proposals and the detections while you change the
parameters.

### Prerequisites

- Rust toolchain with the `wasm32-unknown-unknown` target
- [wasm-pack](https://rustwasm.github.io/wasm-pack/installer/)

### Build and run

```bash
# 1. Build the WASM package
wasm-pack build crates/radsym-wasm --target web --release

# 2. Serve from the repository root
python3 -m http.server 8080

# 3. Open in your browser
open http://localhost:8080/demo/
```

Choose one of the samples or upload your own image.

## Testing

Run the WASM test suite in Safari (macOS):

```bash
# One-time setup
sudo safaridriver --enable

# Run tests (--release required for Safari's 10 MB WebDriver response limit)
wasm-pack test --safari --headless --release crates/radsym-wasm
```

The test suite covers basic functionality, error handling, and
WASM-vs-native output comparison on a synthetic ring grid image. The comparison
tests verify bitwise equality between the WASM `RadSymProcessor` API and direct
native `radsym` function calls.

## Cleanup

Call `processor.free()` when done to release WASM memory.
