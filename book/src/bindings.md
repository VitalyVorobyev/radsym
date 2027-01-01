# Python and JavaScript

Both packages contain the compiled library and give the same results as the Rust
crate.

## Python

```bash
pip install radsym
```

Images are two-dimensional NumPy arrays of `uint8`, `uint16` or `float32`.

```python
import numpy as np
import radsym

y, x = np.mgrid[:96, :96]
image = np.where((x - 40) ** 2 + (y - 50) ** 2 <= 14**2, 200, 50).astype(np.uint8)

config = radsym.DetectCirclesConfig(radii=[12, 14, 16], polarity="bright")
for found in radsym.detect_circles(image, config):
    x, y = found.hypothesis.center
    print(f"({x:.2f}, {y:.2f}) r={found.hypothesis.radius:.2f} score={found.score:.2f}")
```

`detect_ellipses` takes the same config, and optionally an `EllipseRefineConfig` and a list
of `Tilt`s for [dense tilted patterns](algorithms/tilted-circles.md#tilted-votes). The
single stages have the names they have in Rust, and type stubs come with the package.
The heavy functions release the GIL.

`load_grayscale` reads PNG and JPEG files. An image with color channels has to be
converted to gray first.

## JavaScript

```bash
npm install @vitavision/radsym
```

Images are RGBA bytes, as a canvas returns them.

```js
import init, { RadSymProcessor } from '@vitavision/radsym';

await init();
const processor = new RadSymProcessor();
processor.set_radii(new Uint32Array([12, 14, 16]));
processor.set_polarity('bright');

const { data, width, height } = context.getImageData(0, 0, canvas.width, canvas.height);
const found = processor.detect_circles(data, width, height);
for (let i = 0; i < found.length; i += 4) {
  const [x, y, radius, score] = found.subarray(i, i + 4);
}
```

`set_ellipse_config_json` sets the `tilts` of `detect_ellipses`. Results are flat
`Float32Array`s. The
[package README](https://www.npmjs.com/package/@vitavision/radsym) lists the columns of
each method and describes the JSON configuration and its schema.
