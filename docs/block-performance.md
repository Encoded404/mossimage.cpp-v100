# Block-scale INT8 base: V100 performance and the defaults it supports

Every number here was measured on the V100-PCIE-32GB (CUDA 12.9, sm_70) on 2026-12-03, one process per
configuration, 3 reps, at m = 8484 (the DiT's 1024x1024 token count). The row INT8 baseline is the shipped per-row
ConvRot path on the same shapes: 7.86 ms qkv, 2.72 ms o, 15.34 ms up_gate (SiTU), 6.40 ms down — 32.3 ms over the
four sites, 61-66 TFLOP/s. The step column projects the project's measured 1880 ms V100 step with the GEMMs at 84 %
of it: `step = 1880 * (0.16 + 0.84 * ratio)`.

Nothing below is defaulted. The legacy row INT8, the 125 grid and the pristine merge stay exactly as they are; a
block file is produced only by an explicit `--block-*` option. The GEMM table is reproducible with
`tools/bench-block-gemm.sh` (add `-d <container>` on a docker host; `-a` runs the pre-scale accuracy check first).

## 1. GEMM, m = 8484, f16 block step

Four-site sum over qkv/o/up_gate/down, ratio to the row GEMM, and the projected step. `post` is the exact per-block
fold; `pre` is the fp16 pre-scale-B transform.

| block | fold | sum ms | ratio | step ms | vs row |
|---|---|---:|---:|---:|---:|
| 32 | exact | 48.923 | 1.514 | 2692 | +43.2 % |
| 32 | pre | 45.261 | 1.401 | 2513 | +33.7 % |
| 64 | exact | 42.966 | 1.330 | 2401 | +27.7 % |
| 64 | pre | 39.836 | 1.233 | 2248 | +19.6 % |
| 128 | exact | 38.713 | 1.198 | 2193 | +16.6 % |
| 128 | pre | 37.848 | 1.171 | 2150 | +14.4 % |
| 256 | exact | 36.921 | 1.143 | 2105 | +12.0 % |
| 256 | pre | 36.939 | 1.143 | 2106 | +12.0 % |
| 512 | exact | 36.347 | 1.125 | 2077 | +10.5 % |
| 512 | pre | 36.820 | 1.139 | 2100 | +11.7 % |

Per-site ratios (qkv / o / up_gate / down) at m = 8484 for the two new sizes:

| block | fold | qkv | o | up_gate | down |
|---|---|---:|---:|---:|---:|
| 256 | exact | 1.106 | 1.079 | 1.190 | 1.102 |
| 256 | pre | 1.137 | 1.101 | 1.148 | 1.157 |
| 512 | exact | 1.081 | 1.062 | 1.178 | 1.078 |
| 512 | pre | 1.124 | 1.100 | 1.142 | 1.168 |

The SiTU site is the outlier: the pre-scale wins there at every size (1.142 vs 1.178 at B512), while at B256/B512 the
exact fold wins at qkv/o/down. The wiring follows that: pre for up_gate at m >= 1024 always, pre for the other sites
only at B32-B128, exact fold at B256/B512 and below m = 1024. With that per-site split the projected four-site ratio
is **1.123 (+10.2 %) at B256** and **1.108 (+9.1 %) at B512** (computed from the per-site rows above, not a separate
whole-run measurement).

rel8 is 1-3 points slower than f16 on the same block (B64 1.273 vs 1.233, B128 1.199 vs 1.171, B256 1.165 vs 1.143,
B512 1.139 vs 1.125) and saves 1.5-0.4 % of bytes, so f16 remains the recommended scale.

## 2. Storage and base error

Base error on a 256x3072 ConvRot matrix (sigma 0.05), packed bytes at k = 3072. The 36-module bf16 measurement gives
the same 0.545 / 0.599 % for B32 / B64 rel8.

| block | f16 B/elem | vs row | f16 err | rel8 B/elem | rel8 err |
|---|---:|---:|---:|---:|---:|
| row | 1.001 | — | 0.875 % | — | — |
| 32 | 1.0625 | +6.1 % | 0.5345 % | 1.0319 | 0.5459 % |
| 64 | 1.0312 | +3.0 % | 0.5934 % | 1.0163 | 0.6003 % |
| 128 | 1.0156 | +1.4 % | 0.6461 % | 1.0085 | 0.6506 % |
| 256 | 1.0078 | +0.6 % | 0.6945 % | 1.0046 | 0.6971 % |
| 512 | 1.0039 | +0.3 % | 0.7393 % | 1.0026 | 0.7410 % |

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

- **Scale: f16, not rel8** — faster and slightly more accurate for 0.3-3 % more bytes.
- **Quality-first: B64 f16 pre** — 0.593 % base, 1.031 B/elem (+3.0 % VRAM), +19.6 % step (the previous favourite).
- **Balanced: B128 f16 pre** — 0.646 %, 1.016 B/elem (+1.4 %), +14.4 % step.
- **Speed-first: B512 f16 exact with pre on the SiTU site** — 0.739 %, 1.004 B/elem (+0.3 %), +9.1 % step; B256 is
  +10.2 % at 0.695 % and 1.008 B/elem. The block error is still below the row INT8's 0.875 %.
- **Exactness option**: set `b_prescale = 0` for everything; that costs 8-10 pp of step at B32/B64 and 2-3 pp at
  B128, and the pre-scale's own error is below the bf16 store quantum.

Proposed defaults, **not applied** (everything remains opt-in today):

1. `moss-infer quantize`: `--block-size 64 --block-scale f16 --block-range 127` (or `128` / `512` for the other
   points above).
2. Block base merge: `total-dither` on the file's grid (alpha 0.99-1.0; ~2.4x the requantizing merge).
3. Pre-scale: SiTU at m >= 1024 for every block, the other sites at m >= 1024 and B <= 128; exact otherwise.
4. Legacy row INT8: keep 125 + pristine — the 127 grid loses the low-strength alpha without a dither.

## 5. End-to-end on the real DiT (1024x1024, 20 steps)

The bf16 SFT DiT (9.5 GB, OpenMOSS-Team/MOSS-Image-SFT) was downloaded and converted on the V100, then run through
the full pipeline with one bundle/TE/VAE, the same prompt, seed and 20 steps (tier high, op_by_op blocks):

| DiT | mean step s | vs int8 | base error | file | device peak |
|---|---:|---:|---:|---:|---:|
| INT8 per-row (`int8_convrot`) | 2.021 | — | 0.875 % | 5.10 GB | 7.33 GiB |
| block B512 f16 | 2.148 | +6.3 % | 0.739 % | 5.43 GB | 7.35 GiB |
| block B64 f16 | 2.368 | +17.2 % | 0.593 % | 5.56 GB | 7.47 GiB |

The harness projection holds end to end: the four-site ratios 1.108 (B512) and 1.233 (B64) times the step's GEMM
share (~0.67 with the faster banded row GEMMs) predict +7.2 % / +15.6 %; the measured +6.3 % / +17.2 % brackets it
within ~1.5 points. The attention, rotate/quantize and norm kernels are unchanged by the block path, so the whole
difference is the weight GEMMs. The block base is strictly more accurate than the INT8 row at both sizes.

## 6. Caveats
- The block base's merge timings are bounded by the legacy measurements, not directly benched; its quality is from
  `quant::merge_block` and the policy test. The device merge parity is tested at B64 (the kernel's block step is a
  plain `col / block`, exercised at B512 by the exact GEMM parity but not by the merge parity).
- The end-to-end table is one 20-step run per model on one machine (clocks vary a few percent); the block files live
  under `~/moss/models/MOSS-Image/block/` on the V100 and are reproducible with the quantize commands above.
- The earlier full-block analysis's 1.09 % total-dither remerge error is unchanged; re-measuring it needs a block file
  converted from the bf16 DiT.
