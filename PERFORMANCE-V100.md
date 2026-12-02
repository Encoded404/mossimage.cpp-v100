# Speed improvements on a single Tesla V100

Every figure on this page was measured on **one** card: a Tesla V100-PCIE-32GB (80 SMs, 6 MiB of L2, 900 GB/s, the
250 W PCIe power cap), driver 580.159.04, CUDA 12.9, built with `-DMOSSINFER_SM70=ON`. Nothing here is multi-GPU, uses
NVLink, or was measured on an SXM2; a second card would change the arithmetic and the clocks both. Where a number is
quoted from an SXM2 it says so.

The workload is MOSS-Image SFT, the Comfy-Org INT8 ConvRot DiT and the Qwen3.5 9B W4A8 text encoder, quality tier `high`,
exact attention, Euler, CFG 3.

What the kernels are and how they work is in [docs/sm70.md](docs/sm70.md); this page is what each change was worth.

## Worth turning on

| Change | Measured on the V100 | Default | Undo |
|---|---|---|---|
| Banded INT8 GEMM tile order, for grids narrower than the device in N tiles | **−2.9 %** over the four DiT GEMMs at 8484 rows | on | `MI_SM70_INT8_BAND=1` |
| 96 query rows per CTA in the text encoder's attention instead of 64 | **1.43×** on that kernel, 65.1 → 45.4 ms over three prompt shapes | on | `MI_SM70_ATTN_TE_ROWS=64` |
| Skipping the output rescale when a tile does not raise the running max | **0.55 %** on the DiT's three sequence sets, and bit-exact | on | not a knob: `x * 1.0f` is the identity, so the multiply is simply not issued |
| A two-tile attention pipeline with the fills staged through registers | **1.027×** on the DiT's three sequence sets: 196.647 → 191.429 ms, and faster on every shape — measured on `c063ad9` and **0.899× on the commit after it**, which added a tail guard to the staging loop (see below) | `MI_SM70_ATTN_DIT_PIPE=1` is off by default | unset |
| `prefetch.global.L2` for the next K/V tile | **1.9 %** at 64 query rows, **0.8 %** on top of the 96-row tile | on | `MI_SM70_ATTN_L2_PREFETCH=0` |

All three are on by default since they were measured, and each can be turned off with the knob in the last column. None of
them changes a result. The band only reorders CTAs, the row count only changes which tile a block of query
rows lands in, and the prefetch is a cache hint: [docs/sm70.md](docs/sm70.md) records the bijection test for the order
and the exact int32 accumulation that all three preserve.

### The INT8 GEMM's tile order

The banded order trades the weight-tile sharing inside a wave, where the plain order's CTAs all read one weight tile,
for activation reuse across waves. Best of five interleaved rounds, milliseconds per site:

| Site | plain order | banded (8) | |
|---|---|---|---|
| `qkv` 9216×3072 | 8.342 | 7.858 | −5.8 % |
| `o` 3072×3072 | 3.358 | 3.050 | −9.2 % |
| `up_gate` 16384×3072 | **15.676** | 15.859 | +1.2 %, left plain |
| `down` 3072×8192 | 7.219 | 6.869 | −4.8 % |
| **total** | **34.595** | **33.636** | **−2.9 %** |

`up_gate` is the shape where it does not pay, and it is the largest of the four, so banding every grid would have turned
three wins into a wash. The default therefore bands only while the grid is narrower than the device in N tiles — 24 and
72 here, not 128 — which is what makes the table read −2.9 % instead of ~0 %. `Sm70Build.BandFollowsTheGridWidth` pins
the four measured widths.

An earlier three-round run had the same change at 5.1 %; the split above is the one that repeated, and the difference
between the two is the measurement, not the kernel — see the error section below.

### Skipping the softmax rescale

Every tile multiplied the whole output accumulator by `alpha`, 64 multiplies per thread at `head_dim 128`, and `alpha` is
`exp2f((m_old - m_new) * log2e)` — exactly `1.0f` whenever the tile did not raise the running max. A tile raises it with
probability `1/t` at tile `t`, so the expected number of rescales over `n` tiles is the harmonic number of `n`: about six
of 387 at 12,377 keys, i.e. 98 % of tiles skip. Best of three rounds, milliseconds:

| | L_8581 | L_12377 | L_12377_8297 | total |
|---|---|---|---|---|
| before | 33.058 | 67.598 | 97.069 | 197.725 |
| after | 32.862 | 67.229 | 96.544 | **196.637** |
| | −0.59 % | −0.55 % | −0.54 % | **−0.55 %** |

Small, consistent, and bit-exact — but its *diagnostic* value is larger than its size. The kernel runs at 22 % of peak with
a serial QK → softmax → PV chain per tile, and removing 64 of that chain's multiplies on 98 % of tiles bought half a
percent. So the ALU in that chain was already fully hidden behind the MMAs; what the SM waits for is memory. That is what
made the fills, not the arithmetic, the thing to pipeline.

### The text encoder's attention tile

The causal `head_dim 256` kernel ran four warps per CTA on a four-scheduler SM, one CTA per SM at 74.5 KiB of the 96 KiB
shared-memory budget. Ninety-six query rows makes it six warps at 93.5 KiB, which is the ceiling in that direction:

| Prompt | 64 rows | 96 rows | |
|---|---|---|---|
| 2048 | 3.212 | 2.438 | 1.32× |
| 8192 | 41.124 | 28.397 | 1.45× |
| 4096 + 4096 | 20.742 | 14.561 | 1.42× |
| **total** | **65.078** | **45.396** | **1.43×** |

Same arithmetic on the same operands, and the gain grows with prompt length, as a kernel with too few warps should.
It is nearly free either way — the encoder runs once per generation, 0.8 ms at 2048 tokens and 13 ms at 8192 — so this
is a win to take rather than one that moves the step.

### The L2 prefetch

The K/V fill is exposed for the same reason Volta has no `cp.async`: the tile is loaded, the block waits, and only then
does the tile compute. At `head_dim 256` a tile is 32 KiB of global traffic against roughly 2,000 cycles of tensor-core
work, so there is something to overlap. `MI_SM70_ATTN_L2_PREFETCH=1` issues `prefetch.global.L2` hints for the next
tile's rows while the current one runs its QK, softmax and PV phases: one 128-byte line per thread per operand, two
instructions per thread per tile, 0–2 registers and no spill (the kernel is instantiated twice, so the shipped path
keeps the registers it was measured at). Best of three interleaved rounds, milliseconds:

| Prompt | 64 rows | + prefetch | 96 rows | + prefetch |
|---|---|---|---|---|
| 2048 | 3.177 | 3.107 (−2.2 %) | 2.433 | 2.410 (−0.9 %) |
| 8192 | 40.911 | 40.072 (−2.1 %) | 28.306 | 28.066 (−0.8 %) |
| 4096 + 4096 | 20.715 | 20.405 (−1.5 %) | 14.558 | 14.460 (−0.7 %) |
| **total** | **64.803** | **63.584 (−1.9 %)** | **45.297** | **44.936 (−0.8 %)** |

Two things are worth reading out of that. The gain is consistent in every shape and both tiles, so it is a real 1–2 %,
not noise — but it halves once the row-count change is in place, because six warps hide more of the fill than four do,
which is also why the longer prompts gain least (their fills are already spread over more rounds). It stays off by
default because a hint competes for L2 with the current tile's own loads, and a 0.8 % effect on a kernel that is a sixth
of the step is not worth taking on trust: the A/B is two processes and a minute.

Both attention kernels carry the hint, all four tile instantiations, so the DiT's `head_dim 128` path has it as well:

```sh
tools/bench-sm70.sh -t attn -n 3 -w 300 -o shipped,rows=96,prefetch=1,prefetch=1+rows=96
tools/bench-sm70.sh -t dit  -n 3 -w 300 -o shipped,prefetch=1
```

The DiT case is the one where it has least to do: a quarter of the text encoder's K/V per token, 12 warps per CTA
already, and a head's K/V at 4096 tokens is 6 MiB against 6 MiB of L2.

## What did not work

| Attempt | Result |
|---|---|
| 16-warp INT8 mainloop (512 threads, folded int32 sums) | **0.86×**, 43.6 against 37.5 ms |
| The 64×128 tile at 8484 rows | 2.4 % slower than the 128×128 tile, in the same sweep |
| Band 16 on every grid | 6.6 % with one round, 1.5 % with three, −0.1 % with five interleaved |
| "INT8 is about twice as slow as bf16 on Volta" | wrong: both tiers run fp16 tensor cores there |
| Split-D across a warp pair, 16 warps at 128 registers | **0.651×**: it doubles the QK work, and the kernel was never short of warps |
| The 64-row GEMM tile for shapes with a fused epilogue | **worse**: it costs the mainloop 5.3 % (36.324 against 34.504 ms) and leaves the epilogue where it was, because two CTAs of four warps put the same eight warps in the epilogue as one CTA of eight |
| The same L2 hint one fold group ahead in the INT8 mainloop | **3–4 % slower**, in both orders it was tried in |
| Two blocks per SM in the DiT's attention kernel | **0.795×**: occupancy is worth 1.35×, and giving up rows to get it costs more |

The 16-warp mainloop is the interesting failure. It halves the registers per thread, 240 down to 111, which is what
lets a 512-thread CTA fit at all, but it pays for that with the whole 96 KiB of shared memory, so the block has no L1,
and it folds 64 KiB of int32 sums through shared memory four times per K. It stays behind `MI_SM70_INT8_WARPS=16` for a
shape where the trade flips. The 64×128 tile measured 39.404 ms against 38.481 ms for the 128×128 one in the same
sweep, so the `M >= 1024` rule stands.

The GEMM hint is the attention hint's idea in the wrong place, and it is the more instructive failure. Two independent
pairs, in one interleaved run of four rounds:

| | qkv | o | up_gate | down | total |
|---|---|---|---|---|---|
| shipped vs `prefetch=1` | +2.8 % | +2.8 % | +2.8 % | +3.7 % | **+3.0 %** |
| plain vs `prefetch=1+plain` | +2.8 % | +2.4 % | +4.1 % | +6.7 % | **+4.1 %** |

Slower on every site in both pairs, which is a stronger statement than the totals: the effect is uniform, and two
independent comparisons agree. The reason is the lead time. A fold group is 32 stages of the pipeline, about 23 µs of
compute, so the lines the hint warms are evicted by the pipeline's own streaming long before the mainloop reaches them,
while the DRAM traffic the hint starts early competes with the stage loads that are about to be consumed. The attention
kernel's fill has no such competitor, which is why the same instruction pays there and costs here. A lead of one stage
would be the thing to try, and that needs a hook inside CUTLASS's iteration rather than at the fold boundary; the knob
stays, off, for whoever wants to try it.

The DiT attention occupancy is the largest negative result here, because it is the one the plan had ranked first. The tile
runs twelve warps in one CTA per SM, so a barrier or a softmax stall idles the whole SM; the fix looked like two blocks of
fewer query rows. Three rounds, best per cell, milliseconds:

| setting | blocks × warps per SM | K/V re-read | L_8581 | L_12377 | L_12377_8297 | total | vs shipped |
|---|---|---|---|---|---|---|---|
| `shipped` (192 rows) | 1 × 12 | 1× | 33.058 | 67.600 | 97.067 | **197.725** | 1.000× |
| `prefetch=0` | 1 × 12 | 1× | 33.497 | 68.494 | 98.335 | 200.326 | 0.987× |
| `rows=64` | 2 × 4 = 8 | 3× | 48.901 | 103.020 | 136.680 | 288.601 | 0.685× |
| `rows=96` | 1 × 6 | 2× | 55.362 | 114.794 | 165.451 | 335.607 | 0.589× |
| `rows=96x16` | 2 × 6 = 12 | 2× | 41.099 | 84.854 | 122.652 | 248.605 | 0.795× |

The occupancy does pay: `96x16` is **1.35× faster than `rows=96`** at the same K/V traffic, and 1.16× faster than `rows=64`
at two thirds of it. It just cannot buy back the rows. Rows per block decide how often a head's K/V is re-read, and that
is the dominant term at these sequence lengths — 12,377 tokens is 6.3 MiB of K/V per head against 6 MiB of L2.

That is not a tuning problem but the register file: one 192-row block is 384 threads × 166 registers = 63,744 of the SM's
65,536, **97 %**, with 120 KiB of its 256 KiB in accumulators. Two such blocks would need 127,488 registers. So the
shipped tile is already at the number of query rows the SM can hold, and any second block must come from halving the rows
— which is exactly what costs the K/V traffic. The occupancy item is therefore closed as a dead end for this kernel, not
deferred: the only variant left with a mechanism is 96 rows with a 32-key tile (the streamed-Q change, 35,840 bytes), which
would match the 192-row tile's warps and rows-in-flight while paying only L2 traffic for the second read of K/V — bounded
above by the 96x16 measurement, i.e. roughly parity.

Laid beside the other tiles, the DiT results say something simpler than warps, and the staged pipeline is what proved it:

| setting | warps per SM | blocks | K/V re-read | fill staged | ms | relative |
|---|---|---|---|---|---|---|
| `rows=96` | 6 | 1 | 2× | no | 335.360 | 0.586× |
| `rows=128` | 8 | 1 | 1.5× | no | 248.292 | 0.792× |
| `pipe=1` | 8 | 1 | 1.5× | **yes** | **191.429** | **1.027×** (0.899× after a regression, see below) |
| `pipe=160` | 10 | 1 | 1.2× | yes, but spilling 312 B | 432.448 | 0.455× |
| `rows=64` | 8 | 2 | 3× | no | 288.601 | 0.681× |
| `rows=96x16` | 12 | 2 | 2× | no | 247.565 | 0.794× |
| `splitd=1` | 16 | 1 | 1.5× | no | 301.948 | 0.651× |
| shipped | 12 | 1 | 1× | no | 196.647 | 1.000× |

Staging the fill is worth **1.30×** against the identical tile — 248.292 → 191.429 ms at the same rows, warps, traffic and
block count — which is larger than everything the warp-count experiments were chasing, and it explains all of them. The
arithmetic of one tile says why: at `head_dim 128` and a 32-key tile the fill is 16,384 bytes against 1,024 SM-cycles of
MMA, and 16 KiB at an SM's share of HBM bandwidth is about **2,010 cycles**. The kernel spends twice as long fetching as
computing, and without `cp.async` the single-tile loop exposes the whole fetch behind its barrier.

So the currency was never warps: it was the exposed fill. Sixteen warps of `splitd` bought nothing (0.651×, its duplicated
QK making the arithmetic heavier without touching the fetch), two blocks bought 1.35× over the same rows and still lost,
and the 96-row tile lost by exactly its extra re-reads. Every one of those results is consistent with a tile that waits
2,010 cycles for 1,024 cycles of work — which is also why the earlier attempts to buy overlap by hinting the L2, or by
reordering the loop without staging, each moved 1 %: neither put the load anywhere but in the way.

One measurement in this file is a cautionary tale with a number attached. The staged kernel measured 1.027× on `c063ad9`,
and the very next commit — which only generalised the staging loops so a 160-row tile could share them — measured **0.899×**
for the identical configuration, twice, to 0.001 ms. The cause was three lines: a `if (e >= kElements) break;` tail guard
inside the `#pragma unroll` staging loops. A `break` is a control-flow edge, and ptxas cannot hoist the eight loads above
it, so the staging stopped staging. It compiles to 254 registers instead of 250 and the whole 14% of overlap disappears.
Guarding it with `if constexpr` on a compile-time `kElements % (2 * kThreads) == 0` puts the branch back in only the tiles
that need it, and the 128-row instantiation returns to 250 registers and no spill.

What that says about every other row on this page: a measured kernel has to be re-measured when anything near it changes,
including a change that is not supposed to do anything. `pipe=160`, the tile that change was for, is 0.455× — the 312 bytes
of spill it needs are worth far more than the traffic it saves.

The pipeline wins by moving it out of the way: each thread loads the next fill's rows into eight packed `bf16` pairs per
operand — 16 registers — at the top of the tile, and converts and stores them only after `qk`, the softmax and `pv`, so the
load is in flight for a whole tile instead of a handful of cycles before a barrier. It runs at 128 rows and therefore pays
1.5× the K/V re-read, and comes out 2.7 % ahead anyway. The tile size is forced rather than chosen: the staged kernel needs
254 of the 256 registers a 256-thread block allows, so 160 rows would need the same 254 against a 204 budget and spills 312
bytes.

The same run also confirms the attention prefetch on the second kernel: `prefetch=0` is 1.3 % slower, which is the sign and
the size the text encoder showed.

Band 16 is the measurement error made visible: 6.6 % ahead in the first single-round sweep, 1.5 % with three rounds,
and −0.1 % once the rounds were interleaved, with `up_gate` 6.9 % slower throughout. The early figure was the drift
between settings, not the band.

## What the card actually does

- INT8 GEMM at 8484 rows: **47.7–59.1 TFLOP/s**, i.e. 38–47 % of the V100's 125 TFLOP/s dense fp16 peak.
- Text encoder attention (causal, `head_dim 256`): **10.7–19.4 TFLOP/s**, i.e. 8.6–15.5 %, after the row-count change.
- The step: 42 blocks of these four GEMMs at the shipped order are 1.58 s, against the 1.88 s step recorded in
  [docs/sm70.md](docs/sm70.md) — but that 1.88 s was measured on a V100-SXM2-32GB, so the two figures come from different
  cards and the ~84 % is indicative rather than a decomposition of one run. What it does say is that the GEMMs, not the
  attention, are where this workload's time goes.
- The bf16 column of the benchmark on this device is the engine's fp16 tier (fp16 weights, rows converted in chunks
  inside the GEMM workspace), not a bare cuBLASLt fp16 GEMM, so "vs bf16" here compares two fp16 tensor-core paths.

## How the numbers were taken, and how big their error is

- [`tools/bench-sm70.sh`](tools/bench-sm70.sh) runs each setting in its own process, because the knobs are read once per
  process: an A/B is two runs, never a `getenv` per launch. `-n` repeats the whole set, interleaved, keeps the best value
  per cell, and reverses the order every second round with two seconds between rounds — a setting measured at the same
  point in the sequence every time inherits the previous one's heat.
- **The error is larger than most of the effects.** A single site can move 20 % between two runs of one setting, and the
  plain order was once seen at 996 MHz where the banded runs stayed at 1233–1377 MHz. The script prints the clock range
  under the table for that reason: a fast row that came with a fast clock is not evidence. Effects under ~5 % need the
  repeats.
- The attention numbers repeat to 0.4 % between sessions; the GEMM totals to about 4 %.
- The cleanest noise reading is a pair that *must* be identical: `up_gate` takes the plain order under both `shipped`
  and `plain`, since its 128 N tiles are wider than the device, and the two measured 19.932 and 18.032 ms — **10.5 %
  apart for the same kernel on the same data**. Any single-site difference below that is not evidence, which is why the
  table above rests on effects of 5–12 % on three sites at once, or on both pairs moving the same way.

Reproducing any row of the first table:

```sh
tools/bench-sm70.sh -n 5 -w 300 -o shipped,plain                          # the GEMM order, the rule against the plain
tools/bench-sm70.sh -n 3 -t attn -o shipped,rows=64,prefetch=0            # the text encoder's tile, and the hint
tools/bench-sm70.sh -n 3 -t dit -o shipped,prefetch=0                     # the DiT's, where the hint does least
```

## The GEMM mainloop is at vendor parity, and the fused epilogues are exactness, not slack

The `[quant perf]` table separates each site's GEMM from its epilogue, and the separation inverts the reading of the `o`
site:

| site | cuBLASLt | INT8, plain epilogue | INT8, fused epilogue | the fusion costs |
|---|---|---|---|---|
| `qkv` (already plain) | 7.940 | 7.831 | — | — |
| `o` (gated residual) | 2.658 | 2.674 | 3.046 | **0.372 ms** |
| `up_gate` (SiTU-GLU) | 19.252 | 15.672 | 15.947 | 0.275 ms |
| `down` (gated residual) | 7.866 | 6.524 | 6.894 | **0.370 ms** |

Against a plain epilogue the kernel is at or above cuBLASLt on every site — `o` included, 2.674 against 2.658. `o`'s 13 %
deficit was never the GEMM: it was the only site whose fusion could be measured apart from the kernel.

The three fusions cost 1.017 ms of a 34.408 ms block, 3.0 % of the GEMM time and 2.3 % of the step. Three probes say what
that is, and each one eliminates a guess:

- **Not traffic.** Pointing the residual at the output buffer, so the read lands on lines the store of the same fragment
  has just written, changes nothing: +0.372 → +0.367 on `o`, +0.370 → +0.383 on `down`. The 52 MB stream is free.
- **Not access width.** `kAlignC` is 8 bf16 — 16 bytes per access, eight per thread — which is far more in flight than a
  saturated stream needs.
- **Not concurrency**, which the 64-row tile was supposed to fix: two CTAs of four warps put the same eight warps into the
  epilogue phase as one CTA of eight, so nothing changed while the mainloop paid 5.3 %.

What it is, is instruction throughput. The fused node adds six instructions per output element over the plain one — a
multiply by the gate, the residual add, and two bf16 round-trips at two instructions each — and the sites write 26.1 M
output elements against an SM instruction rate of 442 G/s:

| what the fusion adds | instructions per element | time |
|---|---|---|
| the gate multiply | 1 | 0.059 ms |
| the residual add | 1 | 0.059 ms |
| `rbf` on the product | 2 | 0.118 ms |
| `rbf` on the dequantized value | 2 | 0.118 ms |
| **sum** | **6** | **0.354 ms against 0.372 measured** |

The two round-trips are four of the six, and the bf16 linear's semantics need both: dropping the outer one changes 26.2 %
of the outputs, the inner one 16.8 %. So the epilogue is not slack in the kernel — it is the cost of reproducing the bf16
path's double rounding exactly, on 26 M elements per site, in a phase that has one CTA's eight warps and cannot have more
because the register file is full of accumulators. The plain epilogue is already minimal for the same reason: `acc * xs`
then `* ws` then `+ bias`, because the row scale and the column scale form an outer product that cannot be precomputed.

`MI_QUANT_EPILOGUE_ROUNDING` turns the first two of those four instructions off: `fused` (the default, and the table
above) leaves the dequantized value and the gate product in fp32 and rounds once at the store, while `exact` reproduces
the reference's arithmetic bit for bit and is what the bit-equality tests ask for. It applies to `o` and `down` only — the
SiTU-GLU epilogue takes its factors from tables indexed by the bf16 bits of its input, so its rounding is structural, and
the other backends run `exact` regardless.

That closes the GEMMs. All four sites are at or above the vendor kernel with the epilogue they need, and the remaining 3.0 %
is the tier's exactness guarantee being paid for in instructions rather than bytes.

## What is still on the table

1. **Split-D for the text encoder's `head_dim 256` kernel.** It holds the whole 256-wide fp32 accumulator per warp
   (245 registers), which is why it can only afford four to six warps; splitting the output dimension across a warp pair
   halves that and buys the warps back. Pays only at long prompts.
2. **A shorter lead for the GEMM hint.** One fold group is 32 stages too early (see above); one or two stages is what
   the pipeline could use, and reaching that means hooking the iteration rather than the fold boundary. Cheap to try once
   there is a hook: the instruction and its addressing are already worth 0 registers.
3. **Split-D at 128 rows** (`MI_SM70_ATTN_DIT_SPLITD=1`), implemented and unmeasured: a warp pair per 16 query rows,
   one half of the 128 output channels each, which is 16 warps at 128 registers with no spill and exactly the register file
   at one block. It buys warps without spending rows by duplicating the QK instead — 50 % more MMA work, affordable at 22 %
   of peak — and pays 1.5× the K/V re-read for running at 128 rows. The per-warp trend above puts it at roughly 1.2× the
   shipped tile at best, which is 2 % of the step.
4. The ceiling is far above where `head_dim 256` sits: 1Cat-vLLM's split-D, GQA-packed operator reaches 47–71 TFLOP/s on
   a V100 against the 10.7–19.4 here, i.e. 38–57 % of peak versus 8.6–15.5 %.
