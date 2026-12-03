# Block-quantized INT8 base (experimental)

This is the storage, codec and merge contract for the block-scale INT8 base that the V100 LoRA remerge work needs.
It is opt-in: **no existing default changes**. The legacy per-row INT8 ConvRot (`int8_tensorwise`) and every bf16
path stay byte-identical unless a model file selects `int8_block`.

## Why

A per-row scale gives one step for a whole 3072/8192-wide row. A per-32/64 scale follows the weight's local range,
and a row-max plus 8-bit block fraction carries the same information in 1 byte per block:

| scale | storage | B32 | B64 | B128 | B256 | B512 |
|---|---|---:|---:|
| `f16` block step | F16 per block | 1.0625 | 1.0312 | 1.0156 | 1.0078 | 1.0039 |
| `rel8` row max + fraction | F16 per row + U8 per block | 1.0319 | 1.0163 | 1.0085 | 1.0046 | 1.0026 |
| `rel4` row max + fraction | F16 per row + nibble per block | 1.016 | 1.008 | 1.004 | 1.002 | 1.001 |
| `row` legacy | F16/F32 per row | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Measured on bf16 weights (36 module instances, layers 0/20/41): the base error drops from 0.875 % (row int8) to
0.545 % (B32 rel8) / 0.599 % (B64 rel8) / 0.651 % (B128 rel8) / 0.697 / 0.741 % (B256/B512 rel8). The f16
step is 0.535 / 0.593 / 0.646 / 0.695 / 0.739 % at B32/B64/B128/B256/B512. [docs/block-performance.md](block-performance.md) has the full V100 matrix, the merge timings and the
recommended defaults. The total+dither remerge at 127 keeps alpha at 0.99-1.0, where a
non-dithered total loses it at low strength and the old 125 delta-dither costs 1.24-1.42 % error.

## Parameters

| field | values | meaning |
|---|---|---|
| `block` | 32, 64, 128, 256, 512 | values per scale |
| `scale` | `f16`, `rel8`, `rel4`, `row` | how the block step is stored |
| `value_bits` | 8, 6, 5, 4 | code width (8 is the production candidate) |
| `residual_bits` | 0, 2, 4 | optional second plane (experimental) |
| `range` | 127, 125 | the 8-bit grid divisor; 125 only for the legacy 125 comparison |
| `group` | 256 | ConvRot Hadamard group along K |

## Storage

Per linear `<m>` (canonical module name), `nb = k / block`:

```
<m>.weight                  I8 [n, k]                     value_bits 8
                            U8 [n, ceil(k*bits/8)]        packed otherwise
<m>.weight_scale            F16 [nb, n]                   scale f16 (the block step)
                            F16 [n]                       rel8/rel4/row (the row step)
<m>.weight_scale_rel        U8 [nb, n]                    rel8 fraction idx/255
                            U8 [n, ceil(nb/2)]            rel4 nibbles, even block low
<m>.weight_residual         U8 [n, ceil(k*res_bits/8)]    residual codes (optional)
<m>.weight_residual_scale   F16 [nb, n]                   residual block step
<m>.comfy_quant             U8 JSON
```

The block-major scale arrays make a GEMM's per-block read a contiguous 256-byte line for a 128-column tile. The
residual is a sidecar: the base stays decodable without it, and a merge that cannot rewrite it must use a full
re-quantization.

A fused `layers.N.proj.qkv` is the one deviation: its block-major sidecars are stored part-major so each q/k/v
slice is a contiguous byte range — `.weight_scale` (f16) `[3*nb, rows]`, `.weight_scale_rel` (rel8) `[3*nb, rows]`,
`.weight_residual_scale` `[3*nb, rows]` — while the weight `[3n, k]`, the row scale `[3n]`, the rel4 nibbles
`[3n, ceil(nb/2)]` and the residual stay output-row major. The loader refuses a canonical `[nb, 3n]` fused file
rather than silently mis-slicing it; non-fused files are exactly the canonical layout.

Metadata (per module, exact key order):

```json
{"format":"int8_block","block_size":64,"scale":"rel8","value_bits":8,"residual_bits":0,"range":127}
```

The file-level `mossinfer_block` header is informational only; nothing reads it to load.

## Codec

`quantize_block_rows` takes rotated rows. `quantize_convrot_block_rows` rotates with the ConvRot group (256) and
calls it. The step is `block_max / range` (f16), `row_max / range * idx / 255` (rel8), `row_max / range * idx / 15`
(rel4), or `row_max / range` (row); for `value_bits < 8` the symmetric step `2*block_max/(2^bits-1)` is used and
`range` is not consulted. Codes are `round-to-nearest-even`, clamped to the signed grid. The arithmetic is fp32
(strict FP; the reduction is order-independent), and the F16 scale encode/decode is one shared helper.

Reference details the device path must mirror:

- At 8 bits the code clamps symmetrically to `+/-range` (127 or 125), not `[-128, 127]`; below 8 bits it clamps
  to `+/-(2^(bits-1)-1)`.
- The rel8/rel4 row scale at 8 bits is the block step divided by the fraction; below 8 bits it is the symmetric
  `2*row_max/(2^bits-1)` and `range` is not consulted.
- A zero or underflowed block step stores code 0, dequantizes to exactly 0, and the total/delta policies skip that
  block (no representable step) rather than dividing by zero.
- `total`/`total-dither`/`delta`/`delta-dither` reject `residual_bits > 0`; a residual plane requires `full`.
- `full` with `keep` preserves every pristine scale/frac bit; `refit` recomputes them; `headroom` multiplies the
  base scale (not the residual) by `headroom >= 1`.
- The host codec is the oracle: `quant::merge_block` and the device kernels must produce identical code bytes.

## Merge

`merge_block(pristine, cur, rot_delta, options)` implements:

- `full`: `dequant(pristine) + strength*delta`, re-quantized with `refresh` keep / refit / headroom.
- `total`: `q_pristine + rne(strength*delta / step_b)`; `total-dither` adds the fixed `merge_dither(row, col)` to
  the rounding. State-independent; no scale write; no 125 grid requirement.
- `delta`: `q_cur + rne(new*delta/step_b) - rne(old*delta/step_b)`; `delta-dither` likewise.

The clip is the spec's code limit (range for 8 bits, `2^(bits-1)-1` otherwise). The total/delta keep the base scale;
a caller that wants the finer pristine step can use the B32/B64 base directly.

## GEMM contract

`y = (sum_b acc_b * f_b) * x_scale * row_scale (+ bias)`, with `f_b = step_b` and `row_scale = 1` for f16,
`f_b = idx/255` (or `idx/15`) and `row_scale = row_max/range` for rel, and `f_b = 1` for row. The V100 kernel folds
the per-block scale into the exact per-block int32 partial sums before the epilogue; the block-scale path is sm_70
only and refuses to load elsewhere rather than silently ignoring the scale.

## Status

The host codec and merge reference are in `src/weights/quant/block_format.{h,cpp}`. The converter, loader, GEMM and
device merge land next. Defaults are set only after the full path is verified on the V100 (ai-server).

## GEMM implementation (landed)

`src/kernels/sm70/int8_gemm_sm70.cu` and `quant::Int8Operands` implement the contract above:

- One `prologue` for the whole K, then one `gemm_iters` per scale block; no A/B tile is fetched twice. Each block's
  fp32 partial is an exact integer (`<= 128 * 127 * 128 < 2^24`), so the fold is one `fmaf(partial, f_b, accum)` per
  accumulator element. The one numerics change against the per-row path: the legacy path rounds one exact int32 sum
  of the whole K once, a block-scaled operand sums `nb` exact int32 partials each scaled in fp32, so it rounds once
  per block (`kInt8NumericsVersion` = 2).
- The f16/rel8 block-major factor plane is loaded once per block for the tile's 128 columns (one coalesced read, or
  two 64-column runs for SiTU). SiTU stores the factors under their logical GEMM column, so the fold needs no
  permutation arithmetic and reads neighbouring columns as `float2`. The F16 row scale is hoisted to fp32 in shared
  memory once per CTA, not per block.
- Fused qkv part-major sidecars are supported directly: `frac_parts = 3`, `frac_rows = rows per part` (0 = n/3),
  index `(part * nb + b) * frac_rows + row`; a 128-column tile normally sits inside one part, so the stage load stays
  a coalesced contiguous run. rel4 nibbles and the row scale are output-row major in both layouts, and rel4 is passed
  as the stored U8 nibble plane `[n, ceil(nb/2)]` (even nibble low).
- `value_bits < 8` packed codes are refused (the GEMM decodes 8-bit two's-complement codes only).

Measured on the V100 (m = 8484, time ratio to the per-row INT8 GEMM, lower is better; `post` = exact per-block fold,
`pre` = fp16 pre-scaled weights, one extra fp16 rounding per weight element, rms 2.0e-4 relative):

| site | B32 post | B32 pre | B64 post | B64 pre | B128 post | B128 pre |
|---|---:|---:|---:|---:|---:|---:|
| qkv 9216x3072 | 1.54 | 1.43 | 1.31 | 1.23 | 1.16 | 1.16 |
| o 3072x3072 | 1.52 | 1.41 | 1.30 | 1.23 | 1.14 | 1.14 |
| up_gate 16384x3072 (SiTU) | 1.45 | 1.30 | 1.34 | 1.20 | 1.23 | 1.16 |
| down 3072x8192 | 1.62 | 1.47 | 1.30 | 1.27 | 1.16 | 1.19 |
| four-site sum | 1.51 | 1.37 | 1.32 | 1.22 | 1.19 | 1.16 |

The GEMMs are 84% of a 1.88 s DiT step, so the four-site ratio projects to a step of 1.88 * (0.16 + 0.84 * ratio):
B64 post +27%, B64 pre +19%, B128 post +16%, B128 pre +14%. Short shapes (m = 1..128) use the 4-warp 64x128 tile:
B64 post 1.14-1.59 (B128 post 1.11-1.29), while the pre-scale is worse there (1.35-2.11: the small tile's staging path
is dominated by the transform), so a policy that switches on m is possible.

What the floor is: the per-block scale has to be applied to every accumulator element of every block, and on Volta the
tensor core produces those elements faster than the FP32/issue pipeline can scale them. The fold costs ~20 K-elements
of mainloop time per block, i.e. ratio ~= 1 + 20/block: measured 1.50/1.32/1.19 at B32/64/128; the curve flattens to 1.14 (B256) and 1.13 (B512), not the predicted 1.08.
Two ways to remove it were evaluated:
- Interleaving the fold into the next block's k-groups needs the previous partial live alongside the current one and
  the accumulator (three 64-float fragments). A carried third fragment compiles to 255 registers with 112 bytes of
  stack spill (the 64x128 tile already uses 254), so it is slower, not faster.
- Pre-scaling the weight fragment before the MMA removes the fold (160 registers, no spills) and wins at large m,
  but the transform sits in the two-stage staging path: at B64 it is 1.19 vs the fold's 1.30, at B128 they are equal,
  and on the small 64x128 tile it is worse (four runs per thread). It is selected per call with `b_prescale = 1`.
- The 16-warp wide variant and the L2-prefetch knob are not built for the block path; the band is the shipped
  `int8_band(problem, 128)` order, the same as the per-row baseline.

Production recommendation: `b_prescale = 0` (exact) with block 128 gives the best uniform ratio (1.07-1.29 over m =
1..8484, +14% step) and keeps the exact per-block arithmetic; with the format's 32/64 storage, `b_prescale = 1` for
m >= 1024 (1.19 at B64, +16% step) and the exact fold below that (1.14-1.59) is the fastest accurate mix.

The block path always runs its own 32x64-warp tile (128x128 prefill: 238/238/242 registers exact, 160/160/162 pre-scale,
65.5 KiB shared memory, one CTA per SM; 64x128 short-m: 254 exact, 168 pre-scale, 33.5 KiB, two CTAs per SM; no spills).
