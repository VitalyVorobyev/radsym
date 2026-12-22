# Voting performance

Per radius, unfused FRST votes into two accumulators, normalizes and combines
them, and blurs the result. These are passes over whole images, so memory
bandwidth limits them, not arithmetic. RSD does the same with one accumulator.
The fused variants vote all radii into one accumulator and blur it once.

Timings are on the
[performance page](https://VitalyVorobyev.github.io/radsym/performance/); how
they are measured is in [performance.md](performance.md).

## Ways to speed it up

| Lever | Effect on results |
|---|---|
| `gradient_threshold > 0` | skips weak pixels; faint targets can be lost |
| `rayon` feature | none, output is bit-identical |
| `unsafe-opt` feature | none, output is bit-identical |
| fewer radii | fewer scales covered |
| `rsd_response` instead of `frst_response` | loses the orientation term, about 1.15x faster |
| `*_response_fused` | a different detector, see below |

`rayon` runs the radii in parallel and sums them in a fixed order, so the gain is
limited by the number of radii: about 3x to 4x with five to seven radii on 12
cores.

## Fused voting is not a drop-in replacement

Fused FRST has no per-radius maps, so it loses the orientation term
$|O_n|^\alpha$ that suppresses structure without radial symmetry. Peaks agree
within a few pixels on clean disks, but not on real images:

| Image | Fused proposals within 2 px of an unfused one |
|---|---|
| `testdata/ringgrid.png` | 3 of 60 |
| surface hole 1 (private) | 0 of 10 |

Use it only after checking it on your own images. RSD has no orientation term to
lose, but its fused peaks move as well.

## Guarantees

The optimized FRST path is compared with a plain reference implementation in
`optimized_frst_is_bit_identical_to_reference`, and the fused paths are pinned by
hashes in `tests/fused_golden.rs`.
