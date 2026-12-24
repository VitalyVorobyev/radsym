# Voting performance

Per radius, FRST votes into two accumulators, normalizes and combines
them, and blurs the result. These are passes over whole images, so memory
bandwidth limits them, not arithmetic. RSD does the same with one accumulator.
Fused RSD votes all radii into one accumulator and blurs it once.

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
| `rsd_response` instead of `frst_response` | loses the orientation term, about 5% faster |
| `rsd_response_fused` | a different detector, see below |

`rayon` runs the radii in parallel and sums them in a fixed order, so the gain is
limited by the number of radii: about 3x to 4x with five to seven radii on 12
cores. On images of at least 512x384 pixels the blur also uses several threads,
which helps most where there is only one: with fused voting or a single radius.

## Fused voting is not a drop-in replacement

Fused voting has no per-radius maps, so it cannot use the orientation term
$|O_n|^\alpha$ of FRST that suppresses structure without radial symmetry. Peaks agree
within a few pixels on clean disks, but not on real images:

| Image | Fused proposals within 2 px of an FRST one |
|---|---|
| `testdata/ringgrid.png` | 3 of 60 |
| surface hole 1 (private) | 0 of 10 |

Use it only after checking it on your own images. RSD has no orientation term to
lose, but its peaks move as well when fused.

## Guarantees

The optimized FRST path is compared with a plain reference implementation in
`optimized_frst_is_bit_identical_to_reference`, and the fused path is pinned by
hashes in `tests/fused_golden.rs`.
