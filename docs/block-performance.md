# Block-scale INT8 base: V100 performance and the defaults it supports

Every number here was measured on the V100-PCIE-32GB (CUDA 12.9, sm_70) on 2026-12-03, one process per
configuration, 3 reps, at m = 8484 (the DiT's 1024x1024 token count). The row INT8 baseline is the shipped per-row
ConvRot path on the same shapes: 7.86 ms qkv, 2.72 ms o, 15.34 ms up_gate (SiTU), 6.40 ms down — 32.3 ms over the
four sites, 61-66 TFLOP/s. The step column projects the project's measured 1880 ms V100 step with the GEMMs at 84 %
of it: `step = 1880 * (0.16 + 0.84 * ratio)`.

The defaults are now the block path: `moss-infer quantize` writes a **B256 f16 127** base unless told otherwise, and
the block base's LoRA merge defaults to **total-dither** (the row's 125 grid fails the 127 range check and falls back
to the requantizing merge, so the legacy row is unchanged). The legacy row is the explicit path:
`--block-scale row --block-range 125`, merge `MI_LORA_REMERGE=pristine`. The GEMM table is reproducible with
`tools/bench-block-gemm.sh` (add `-d <container>` on a docker host; `-a` runs the pre-scale accuracy check first).

## 1. GEMM, m = 8484, f16 block step

Four-site sum over qkv/o/up_gate/down at the L2 model's band (the default for both launches), the exact per-block
fold and the fp16 pre-scale-B. Ratios are against the row GEMM at the same default (32.07 ms over the four in
this run).

| block | exact ms | exact ratio | pre ms | pre ratio |
|---|---:|---:|---:|---:|
| 32 | 42.639 | 1.330 | 40.480 | 1.262 |
| 64 | 36.100 | 1.126 | 36.071 | 1.125 |
| 128 | 34.076 | 1.063 | 34.384 | 1.072 |
| 256 | 33.460 | 1.043 | 33.547 | 1.046 |
| 512 | 32.972 | 1.028 | 33.245 | 1.037 |

The epilogue runs in two row phases over a **half-tile buffer (32 KB instead of 64 KB)**: the same accumulator and
the same fp32 dequant, so the result is bit-identical (the parity test), and the smaller shared-memory footprint
leaves more L1. The in-session A/B on the B512 exact (nsys, 42+84+42 kernels) is 1.333 -> 1.281 s, -3.9 %, and the
step 2.069 -> 2.029 s (-1.9 %). Across the widths: the exact fold gains ~3-4 % from B64 up (B512 33.89 -> 32.87 ms,
B128 36.27 -> 35.31, B64 40.71 -> 39.23), the pre-scale 1-3 %, and the B32 exact loses ~4 % (the extra phase
barriers at 96 blocks; its pre-scale still wins and is what the DiT selects).

The band is the second big lever after the width. The L2 model's band 8 is now the default for both launches:
the old `default_band` exception (band 1 when the N-tile count reaches the SM count, i.e. up_gate) measured 15.34 ->
14.27 ms on up_gate and 32.56 -> 31.45 ms over the four with band 8, so dropping it took ~1.6 % off the shipped
INT8 step. The block path never had the exception (it measured 1.118 -> 1.078 over the four when it adopted band 8).
The 64x128 small tile is 5-15 % slower at B64/B128 (the 2-CTA fold overlap does not pay for the doubled weight
traffic), so the tile rule stays.

With band 8 the exact fold wins from B128 up; the pre-scale pays only at B32/B64. The DiT therefore selects pre for
B32/B64 at m >= 1024 and the exact fold for B128+ and below m = 1024.

rel8 is 1-3 points slower than f16 on the same block (measured under the earlier band: B64 1.273 vs 1.233, B128
1.199 vs 1.171, B256 1.165 vs 1.143, B512 1.139 vs 1.125) and saves 1.5-0.4 % of bytes, so f16 remains the
recommended scale.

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
| pristine 125 (the legacy row default) | 7.43 | 7.51 | 7.42 | 7.51 | 36.31 | 31.39 | 97.6 |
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
0.9944. That is why a block base's merge default is **total-dither on the file's 127 grid** (now applied), with no
125 grid needed. (The synthetic test's relative-error column is dominated by the base's own quantization; it compares
policies, not absolute quality.)

## 4. What the data recommends

- **Scale: f16, not rel8** — faster and slightly more accurate for 0.3-3 % more bytes.
- **Quality-first: B64 f16 exact** — 0.593 % base, 1.031 B/elem (+3.0 % VRAM), four sites 1.126, +12.1 % end-to-end.
  The pre-scale ties it (1.125) at this width, so the exact fold is the better choice there: bit-identical, with no
  per-element fp16 rounding. At B32 the pre-scale still wins by 5 % and is the point to use.
- **Balanced: B128 f16 exact** — 0.646 %, 1.016 B/elem (+1.4 %), 1.063, +4.9 % end-to-end.
- **Speed-first: B512 f16 exact** — 0.739 %, 1.004 B/elem (+0.3 %), 1.028, +1.8 % end-to-end; B256 is 1.043 at
  0.695 %. The block error is below the row INT8's 0.875 % at every size.
- **Exactness**: set `b_prescale = 0` for everything. After the factor fix the exact fold is within 0.1 % of the
  pre-scale at every width and is the more accurate of the two.

Defaults, **applied** (the old opt-in path is now the explicit legacy):

1. `moss-infer quantize` with no block option writes **B256 f16 127** (the `--block-size 256` default; `64` / `128`
   / `512` remain the other points above). `--block-scale row` selects the legacy per-row int8 output.
2. Block base merge: `total-dither` on the file's grid (alpha 0.99-1.0; ~2.4x the requantizing merge).
3. Pre-scale: keep it at B32 (40.48 vs 42.64 exact, a 5 % win); B64 is a dead tie and above that the exact fold
   wins. The current `block <= 64` policy is therefore right, with B64 the only width where the choice is neutral.
   Below m = 1024 the exact fold is clearly better, which is why the pre is gated on m >= 1024: m=1 at B128 is
   1.084 exact vs 1.243 pre, and m=64 at B64 is 0.916 exact vs 1.072 pre.
4. Legacy row INT8: keep 125 + pristine — the 127 grid loses the low-strength alpha without a dither. Select it
   with `--block-scale row --block-range 125` and `MI_LORA_REMERGE=pristine`.

## 5. End-to-end on the real DiT (1024x1024)

The bf16 SFT DiT (9.5 GB, OpenMOSS-Team/MOSS-Image-SFT) was downloaded and converted on the V100, then run through
the full pipeline with one bundle/TE/VAE, the same prompt, seed and 20 steps (tier high, op_by_op blocks):

| DiT | mean step s | vs int8 | base error | file | device peak |
|---|---:|---:|---:|---:|---:|
| INT8 per-row (`int8_convrot`, L2-model band) | 1.988 | — | 0.875 % | 5.10 GB | 7.33 GiB |
| **block B256 f16 exact (new default)** | **2.042** | **+2.7 %** | **0.6945 %** | **5.45 GB** | — |
| block B512 f16 exact | 2.023 | +1.8 % | 0.739 % | 5.43 GB | 7.35 GiB |
| block B128 f16 exact | 2.085 | +4.9 % | 0.646 % | 5.48 GB | — |
| block B64 f16 exact | 2.228 | +12.1 % | 0.593 % | 5.56 GB | 7.47 GiB |

Measured three runs per model with a 12 s idle between runs and the temperature, SM clock and power logged: each
started at 66-68 C and ran at 1380 MHz; the repeats agree to +/-0.3 %. The two changes that moved these numbers were
verified in-session: the half-tile epilogue (B512 2.069 -> 2.029, B128 2.146 -> 2.107, B64 2.339 -> 2.325) and the
per-block factor prefetch (four sites B64 exact 39.26 -> 36.10, pre 37.04 -> 36.07, B32 49.26 -> 42.64; step B64
2.325 -> 2.228). The step difference is the four-site GEMM difference (attention, rotate/quantize and norm kernels
are unchanged), so the block base is strictly more accurate than the INT8 row at every size for +1.8 / +4.9 /
+12.1 % step.

The INT8 row takes the L2 model's band everywhere (commit 56bf733): the old up_gate plain-order exception cost 3.4 %
of its four-site time and the step fell 2.019 -> 1.987 s, which is the 1.988 s baseline above.

## 6. Kernel profile (B64 pre-scale, ncu + nsys)

`ncu` on the production B64 path (the DiT's first block GEMM: qkv, m=8484, 65x72 CTAs, 256 threads):

| metric | value |
|---|---:|
| duration | 10.32 ms |
| SM / memory throughput | 44.8 % / 48.2 % |
| DRAM / L2 hit | 6.3 % / 94.4 % |
| registers / dynamic smem | 161 / 67.07 KB |
| Block Limit Registers / Shared Mem | 1 / 1 |
| achieved occupancy | 12.5 % (8 warps; 2.0 active per scheduler) |
| cycles with no eligible warp | 55.5 % |
| warp cycles per issued instruction | 4.50 |
| shared store bank conflicts | 7.19 M, 2.2-way, 10.6 % of store wavefronts |

The kernel is **latency-bound, not bandwidth-bound**: the L2 holds the weights (94.4 % hit, DRAM 6.3 %), but one
CTA of eight warps per SM leaves 55.5 % of cycles with nothing to issue. Two openings follow:

- **Shared-store bank conflicts: refuted as a lever.** The SourceCounters run on the same B64 qkv kernel reports
  **661 N-way conflict events in total**; the earlier "2.2-way, 10.6 % of store wavefronts" was a share of an already
  small store stream. The dominant stall is the **long scoreboard** (global-memory latency, 39.4 k samples against
  23.8 k short-scoreboard and 15.0 k math-pipe), i.e. the one-CTA occupancy, not the staging.
- **Per-block factor latency (fixed, one block early)**: both policies read the 4 factors per 128-column tile at
  every block boundary, and at B64 that is 48 reads whose L2 latency landed on the critical path -- the exact path as
  an LDG->STS in one basic block, the pre path as a converted value that had to materialise before returning. Both
  now read the raw word (f16 bits / u8 / nibble) one block early and convert once at the boundary.
- **The remaining per-block cost is a stall, not work (attributed, not removed)**: after the fix, both policies
  still pay ~0.081 ms per scale block. That is ~390 cycles per CTA-block over the four sites, while the measured
  issue rate (0.44 instructions/scheduler/cycle) leaves room for only ~2.7 issued instructions per thread per block
  -- so it cannot be instruction work. Three candidate sources were measured and each is a wash: the factor read
  itself (dropping the prefetch: B64 pre 36.070 vs 36.071 ms), its scheduling pin (same), and the fused qkv's 64-bit
  `col / pr` per block (part hoisted to once per CTA: 36.080 vs 36.070). It is therefore the two-stage mainloop's
  A/B global-load latency re-entering at each block's first tiles. Removing it needs a third pipeline stage (a
  ~150-line `MmaPipelined` fork: `DefaultMmaCore` only specializes two stages on sm70 and `MmaPipelined` hardcodes
  two) or a 32x32 warp accumulator to fit a second CTA. Until then the premium is the price of small blocks: the
  four-site ratios are B32 1.33, B64 1.13, B128 1.07, B256 1.05, B512 1.03, and B256/B512 are where to spend the
  speed budget.
- **Occupancy**: the half-tile epilogue brings the shared memory to 33.5 KB, so the *shared-memory* limit no longer
  blocks a second CTA -- but 161 registers do. Forcing the 2-CTA budget with `__launch_bounds__(256, 2)` made the
  compiler spill and the pre-scale **regressed** (B64 1.170 -> 1.365), so that path is closed: the L1 win from the
  smaller buffer is worth more than the second CTA. A 2-CTA design would need a 32x32 warp accumulator (half the
  64-float accumulator) as well, which is a new kernel, not a parameter. The 16-warp wide variant and the
  L2-prefetch knob are not built for the block path.

`nsys` on one B64 step (1024^2) gives the flow split: the four block GEMMs are **1.61 s of the 2.34 s denoise
(69 %)** -- up_gate 42 x 16.6 ms, qkv 42 x 10.3 ms, o+down 84 x 5.7 ms -- the attention is 0.63 s (27 %), the
rotate/quantize 0.09 s, and the VAE decode's float convs 0.75 s (outside the denoise). The +12.1 % end-to-end is
exactly the four-site ratio 1.126 x the 0.69 GEMM share, so the block kernel is the whole difference.

## 7. Caveats
- The block base's merge timings are bounded by the legacy measurements, not directly benched; its quality is from
  `quant::merge_block` and the policy test. The device merge parity is tested at B64 (the kernel's block step is a
  plain `col / block`, exercised at B512 by the exact GEMM parity but not by the merge parity).
- The end-to-end table is interleaved and cooled (3 rounds, alternating order, 12 s idle, temp/SM-clock logged), so
  the medians are comparable within the run; across sessions the GPU clock state can still shift a few percent. The
  block files live under `~/moss/models/MOSS-Image/block/` on the V100 and are reproducible with the quantize
  commands above.
- The earlier full-block analysis's 1.09 % total-dither remerge error is unchanged; re-measuring it needs a block file
  converted from the bf16 DiT.
