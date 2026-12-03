# Block-scale INT8 base: V100 performance and the defaults it supports

Every number here was measured on the V100-PCIE-32GB (CUDA 12.9, sm_70) on 2026-12-03, one process per
configuration, 3 reps, at m = 8484 (the DiT's 1024x1024 token count). The row INT8 baseline is the shipped per-row
ConvRot path on the same shapes: 7.993 ms qkv, 2.731 ms o, 15.463 ms up_gate (SiTU), 6.431 ms down — 32.618 ms over
the four sites, 61-66 TFLOP/s. The step column projects the project's measured 1880 ms V100 step with the GEMMs at
84 % of it: `step = 1880 * (0.16 + 0.84 * ratio)`.

Nothing below is defaulted. The legacy row INT8, the 125 grid and the pristine merge stay exactly as they are; a
block file is produced only by an explicit `--block-*` option. The GEMM table is reproducible with
`tools/bench-block-gemm.sh` (add `-d <container>` on a docker host; `-a` runs the pre-scale accuracy check first).

## 1. GEMM, m = 8484

Ratio to the row GEMM per site (lower is better), then the four-site sum and the projected step cost.

| block | scale | fold | qkv | o | up_gate | down | sum ms | ratio | step ms | vs row |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | f16 | exact | 1.516 | 1.516 | 1.427 | 1.593 | 48.572 | 1.489 | 2652 | +41.1 % |
| 32 | f16 | pre | 1.388 | 1.399 | 1.336 | 1.488 | 45.141 | 1.384 | 2486 | +32.3 % |
| 32 | rel8 | exact | 1.571 | 1.586 | 1.472 | 1.687 | 50.502 | 1.548 | 2746 | +46.1 % |
| 32 | rel8 | pre | 1.477 | 1.503 | 1.389 | 1.582 | 47.569 | 1.458 | 2604 | +38.5 % |
| 64 | f16 | exact | 1.288 | 1.296 | 1.340 | 1.302 | 42.934 | 1.316 | 2379 | +26.6 % |
| 64 | f16 | pre | 1.205 | 1.220 | 1.212 | 1.277 | 39.923 | 1.224 | 2234 | +18.8 % |
| 64 | rel8 | exact | 1.335 | 1.315 | 1.388 | 1.352 | 44.430 | 1.362 | 2452 | +30.4 % |
| 64 | rel8 | pre | 1.276 | 1.259 | 1.248 | 1.335 | 41.529 | 1.273 | 2311 | +22.9 % |
| 128 | f16 | exact | 1.157 | 1.142 | 1.231 | 1.150 | 38.804 | 1.190 | 2179 | +15.9 % |
| 128 | f16 | pre | 1.135 | 1.134 | 1.172 | 1.192 | 37.957 | 1.164 | 2138 | +13.7 % |
| 128 | rel8 | exact | 1.173 | 1.160 | 1.261 | 1.213 | 39.839 | 1.221 | 2230 | +18.6 % |
| 128 | rel8 | pre | 1.171 | 1.171 | 1.197 | 1.252 | 39.124 | 1.199 | 2195 | +16.8 % |

The 128x128 tile is used at m >= 1024; below that the 64x128 tile is better (`0.96-1.58x` for B64 exact at m = 1..128)
and the pre-scale loses there (its TransformB cost is not hidden by the short mainloop), so the wiring keeps the
exact fold for m < 1024.

## 2. Storage and base error

Base error on a 256x3072 ConvRot matrix (sigma 0.05), packed bytes at k = 3072. The 36-module bf16 measurement gives
the same 0.545 / 0.599 % for B32 / B64 rel8.

| block | scale | B/elem | vs row | base error |
|---|---|---:|---:|---:|
| row | legacy | 1.001 | — | 0.875 % |
| 32 | f16 | 1.0625 | +6.1 % | 0.5345 % |
| 32 | rel8 | 1.0319 | +3.1 % | 0.5459 % |
| 64 | f16 | 1.0312 | +3.0 % | 0.5934 % |
| 64 | rel8 | 1.0163 | +1.5 % | 0.6003 % |
| 128 | f16 | 1.0156 | +1.4 % | 0.6461 % |
| 128 | rel8 | 1.0085 | +0.7 % | 0.6506 % |

f16 is the better scale: 3-5 % faster GEMM, 0.005-0.011 pp better base error, for 0.7-3.0 % more bytes.

## 3. Merge

Timing on the real INT8 DiT plus the real `amionstyle-MOSS` adapter (legacy per-row base, per module; ms):

| scheme | q | k | v | o | up_gate | down | per layer |
|---|---:|---:|---:|---:|---:|---:|---:|
| pristine 125 (current default) | 7.43 | 7.51 | 7.42 | 7.51 | 36.31 | 31.39 | 97.6 |
| total 127 | 3.66 | 3.69 | 3.67 | 3.67 | 16.70 | 8.67 | 40.1 |
| delta 127 | 5.18 | 5.25 | 5.18 | 5.42 | 25.70 | 13.17 | 59.9 |
| delta 125 | 5.19 | 5.29 | 5.19 | 5.22 | 26.01 | 13.21 | 60.1 |
| pristine 127 | 7.44 | 7.47 | 7.41 | 7.46 | 36.46 | 30.15 | 96.4 |

The block base's device merge uses the same read-modify-write kernel pattern on q + step/frac, so these bound its
cost (roughly 2.4x faster than the requantizing merge, ~40 ms/layer). A direct block-base bench needs a block file.

Quality on the real legacy base: pristine 125 keeps alpha 0.989-0.999 at 0.86-0.92 % error; pristine/total at 127
drops to alpha 0.27-0.93 (the coarse grid eats the low-strength part without a dither); delta at 127 realizes only
0.03-0.28 of the requested change; delta-dither at 125 realizes ~0.49 at 1.2-1.3 % error.

Quality on the block base (`quant::merge_block`, B64 rel8, 127, synthetic 3072^2): total and total-dither both
realize alpha 0.9907 at full strength, but at strength 0.004 a plain total dies (alpha 0.0) while total-dither keeps
0.9944. That is why a block base's merge default should be **total-dither on the file's 127 grid**, with no 125 grid
needed. (The synthetic test's relative-error column is dominated by the base's own quantization; it compares
policies, not absolute quality.)

## 4. What the data recommends

- **Scale: f16, not rel8** — faster and slightly more accurate for 0.7-3 % more bytes.
- **Block 128 f16 + pre-scale** is the best speed/size point: 0.646 % base, 1.016 B/elem (+1.4 % VRAM), +13.7 % step.
- **Block 64 f16 + pre-scale** is the previous favourite with a faster scale: 0.593 % base (the 0.6 % target),
  1.031 B/elem (+3.0 %), +18.8 % step.
- **Block 32 f16 + pre-scale** if 0.535 % base matters more than the +32.3 % step and +6.1 % VRAM.
- **Exactness option**: drop the pre-scale (`b_prescale = 0`) for the exact per-block fold; that costs 8-9 pp of step
  at B32/B64 and 2.2 pp at B128, and the pre-scale's own error is below the bf16 store quantum.

Proposed defaults, **not applied** (everything remains opt-in today):

1. `moss-infer quantize`: `--block-size 64 --block-scale f16 --block-range 127` (or `128` for the speed/size point).
2. Block base merge: `total-dither` on the file's grid (alpha 0.99-1.0; ~2.4x the requantizing merge).
3. Pre-scale: on at m >= 1024, exact below (the current wiring).
4. Legacy row INT8: keep 125 + pristine — the 127 grid loses the low-strength alpha without a dither.

## 5. Caveats

- The block model's own end-to-end step was not run: the block converter needs bf16 weights and the remote has only
  the INT8 DiT. The step column is the measured-GEMM projection on the known 1880 ms baseline.
- The block base's merge timings are bounded by the legacy measurements, not directly benched; its quality is from
  `quant::merge_block` and the policy test.
- The earlier full-block analysis's 1.09 % total-dither remerge error is unchanged; re-measuring it needs a block file
  converted from the bf16 DiT.
