# Configuration (this fork)

The engine's normal configuration is the C API, the CLI and the per-run options described in
[docs/integration.md](docs/integration.md), [docs/c-api.md](docs/c-api.md) and
[docs/server-protocol.md](docs/server-protocol.md). This page covers what this fork adds on top: the Volta and Turing
builds, the INT8 ConvRot LoRA merge and the environment knobs around them.

The order is API/CLI argument, then environment variable, then the compiled default. Every knob on this page is
read once per process into a function-local static or a one-time parse, so an A/B comparison needs two processes;
a bench that sweeps a value must launch one process per value. The two LoRA knobs are strict: a malformed or
out-of-range value throws `mi::lora::LoraError` on first read. The kernel and benchmark knobs are
lenient, the convention of `MI_QUANT_PERF_WINDOW_MS`: a malformed value is ignored and the shipped behaviour
stays.

## LoRA merge and re-merge

These apply to INT8 ConvRot block GEMMs, host and device alike. bf16, non-ConvRot and DoRA modules take the
requantizing merge and ignore the scheme's integer paths; the host and device
paths both implement the integer schemes.

| Variable | Values | Default | Effect |
|---|---|---|---|
| `MI_LORA_MERGE_RANGE` | `(0, 127]` | `125` | The requantizing merge's `absmax/L`. 127 is the *file* grid and what the converter writes; the merge's default is 125, which coarsens the step by 127/125 = 1.6 % and moves the values already on the 127 grid off the new one, which dithers the rounded delta. Measured on a V100 (layer 20, amionstyle, six modules): mean realized strength 0.735 -> 0.995 and mean weight error 0.729 % -> 0.878 % of ‖W+Δ‖; 120 adds error without strength. |
| `MI_LORA_REMERGE` | `pristine` (`full`), `total`, `total-dither`, `delta`, `delta-dither` | `pristine` | How a re-merge writes the rows. `pristine`: restore the base and requantize at `MI_LORA_MERGE_RANGE` (the accurate path). `total`: restore the base and add the total delta's integer steps on the base scale (one rotation, no scale write). `total-dither`: `total` with the fixed counter dither (the block base's policy; linear strength response). `delta`: add new-minus-old integer steps to the rows as they are, with no pristine read. `delta-dither`: the same with the fixed counter dither. |

`total` is a 127 grid path. It needs the base to be exactly the file's `q*s`, which is true only at 127; at 125 the
result comes from re-estimating the scale over `W+Δ`, so there is no 125 base to add to. It is taken only when
`MI_LORA_MERGE_RANGE=127`; with the 125 default it falls back to `pristine`, and the bench prints
`skipped=127-only`. At 127 it matches `pristine`'s quality (mean α 0.717 vs 0.735, mean err 0.00720 vs 0.00729)
at 2.1 to 3.5 times the kernel speed (q 3.6 ms vs 7.5 ms, ffn_down 8.8 ms vs 30.2 ms on the V100).

`delta` assumes the rows already hold the old delta. At 127 they do not: the merge's deadband means a row at
strength 1.0 holds only 0.27 to 0.93 of its delta, so subtracting the requested old delta overshoots. A 1.0 -> 0.5
change reads α 0.03 to 0.28 with `delta` and −0.23 on a small module with `delta-dither`; both are wrong. At 125
the base holds 0.99, and `delta-dither` is linear (α 0.496 on every module measured), while plain `delta` is still
biased (0.33 to 0.76) by the joint rounding. Use `delta-dither` with 125 when the pristine restore is the cost you
are avoiding; it costs about +0.004 weight error and 1.5 times `total`'s kernel.

With `MI_LORA_MERGE_RANGE=127` and `MI_LORA_REMERGE=pristine` the load and re-merge bits are the pre-change path
exactly. With neither set, the default is 125 and `pristine`, which is deliberately not bit-identical to the old
127 default.

### Host-RAM LoRA paths (this fork)

Three runtime-LoRA paths avoid the two large host allocations a V100 merge normally makes: the pristine base weights
kept for in-place re-merges, and the pinned host copy of streamed blocks that carry merged adapters.

- **Pristine copies follow the host budget across modes.** `--lora-pristine auto|keep|drop` controls them. `auto` is
  the default: `min_memory` starts without pristine copies, while `balanced`, `residency` and `max_speed` keep them when the mode's
  host target allows and drop them automatically under pressure. Dropping them merges the loaded base in place; a
  strength or placement change then reloads the DiT instead of re-merging it. `keep` and `drop` override the automatic
  choice. `lora_notes` says when a drop applied. `LoadOptions::keep_pristine` remains the stack-level switch.
- **A streamed DiT can hold a budgeted partial pinned host cache.** The planner's new mixed source
  (`Capabilities.dit_host_cache` / `dit_host_bytes` / `dit_required_host_blocks`) pins as many streamed
  blocks as fit in the mode's remaining host target and the system's available-memory headroom;
  the rest keep reading the weight files through the normal reader rings. `balanced`,
  `residency` and `max_speed` use it when the files are cold (and `max_speed` even when they are
  warm), `min_memory` adds no optional cache under `auto`, and blocks with merged adapters always use their pinned
  copy. `--dit-host-cache auto|on|off` (server `dit_host_cache`, C ABI `dit_host_cache`, environment
  `MI_DIT_HOST_CACHE`) controls this explicitly: `auto` keeps the mode/page-cache policy, `on` allows
  optional host blocks in every mode and with warm files, and `off` never adds optional host blocks
  (or the all-host pinned source); merged-LoRA blocks still use their pinned copies. Optional pinning
  is disabled for a DiT source after a failed pinned allocation until `release_device_memory(false)` or
  a restart. A fully merged full-DiT LoRA still needs its pinned copy unless one of the other two
  paths applies.
- **A premerged single-file DiT is used under pressure in any mode, or on request.** `--lora-premerge` forces the
  merge into `<cache-dir>/lora/` before planning. Otherwise the planner evaluates an existing cache in every mode and,
  when the runtime-merge plans still exceed the host budget, builds one automatically on a real run if
  `lora_premerge_auto` is on (the default); `--no-lora-premerge` disables that automatic path. Automatic premerge is
  limited to single-file DiTs whose runtime LoRA stack is all merged (no side branches), with no control or edit
  adapter. The cache key covers the base file, every adapter file and strength, and the merge-policy knobs; the file is
  written atomically and then loaded as a normal file-streamed DiT, so the runtime run keeps
  neither pristine weights nor a mandatory pinned merged copy; its streamed blocks follow the same
  optional host-cache policy (`--dit-host-cache`). A cache hit skips the merge entirely. The option is ignored for bundle directories, INT4 /
  NVFP4 bases, edit adapters (whose metadata marks them edit-capable), the control adapter's LoRA part, and a cache
  directory that cannot be used; those keep the normal runtime path. The first run copies the base file once (about the
  5.04 GB INT8 DiT on the V100 workflow), so leave disk space for one cached file per LoRA set and strength. A plan-only
  check never creates the cache and reports a selected premerge as hypothetical.

The premerge cache is also the practical form of the usual fix for a fixed LoRA stack: merge it into the INT8 DiT once
(either with this cache or with `moss-infer quantize ... --lora` from a bf16 source), then run without `--lora`.
Changing strengths needs a different cache entry or a fresh bake.

Callers that cannot set the C ABI fields or CLI flags can use environment defaults: `MI_LORA_PRISTINE=auto|keep|drop`,
`MI_LORA_PREMERGE=auto|force|off`, and `MI_DIT_HOST_CACHE=auto|on|off`. They apply only while the corresponding option
is still the automatic default; an explicit non-AUTO `--lora-pristine keep|drop`, `--lora-premerge`,
`--no-lora-premerge`, `--dit-host-cache on|off`, or C ABI `KEEP`/`DROP`/`FORCE`/`OFF`/`ON`/`OFF` wins.

### Block base (`int8_block`)

A block-quantized INT8 base (`docs/block-format.md`) is merged by the same schemes; its policies live in
`quant::merge_block` and the device block kernels. These are its own knobs (the INT8/legacy knobs above never enter a
block merge, which uses the file's stored grid):

| Variable | Values | Default | Effect |
|---|---|---|---|
| `MI_LORA_BLOCK_CLIP` | `[0, 127]` | `0` | Absolute code limit of a block merge; `0` uses the spec's grid (`range`, 125 or 127). Capped to the storage's range. |
| `MI_LORA_BLOCK_REFRESH` | `keep`, `refit`, `headroom` | `keep` | The requantizing (`pristine`/`full`) policy: keep the pristine block scales, refit them, or multiply the base scale by `headroom`. `refit`/`headroom` run on the host. |
| `MI_LORA_BLOCK_HEADROOM` | `>= 1` | `1` | The scale multiplier of `MI_LORA_BLOCK_REFRESH=headroom`. |

`total`/`total-dither` and `delta`/`delta-dither` are state-independent integer-step policies on the stored block
step (no scale write); they cannot rewrite a residual plane, which falls back to the requantizing policy. A block
base merges additive low-rank adapters only (DoRA, LoHa, LoKr and bias deltas are refused).

The file itself is produced by `moss-infer quantize --format int8 --block-size 64 --block-scale rel8 ...` (any
`--block-*` option enables `int8_block`; bf16 sources only, ConvRot group 256; see `moss-infer quantize --help` and
[docs/block-format.md](docs/block-format.md)). No block base is produced by default.

The bench is `LoraBlock.MergeSchemeBench` in `tests/unit/test_lora_block.cpp`: the real INT8 ConvRot block
(layer 20) and the real adapter, through the engine's device merge, one `[lora-bench]` line per module with ms,
GB/s of the q plane, error against the exact `W + strength*Δ`, realized strength and the fraction of changed int8
values. `MI_LORA_BENCH=1` runs it; `MI_LORA_BENCH_MODEL` names the INT8 DiT (unset: the test fixture's
`/workspace/Models/...`), and `MI_LORA_BENCH_LORA` names a real adapter (unset: the block's synthetic pair). The
wrappers are [tools/bench-lora-merge-quant.sh](tools/bench-lora-merge-quant.sh) and
[tools/bench-lora-remerge.sh](tools/bench-lora-remerge.sh).

## Volta and Turing builds

These are CMake options, not environment variables: passing them is the usual
`cmake -DMOSSINFER_SM70=ON ...`. The `linux-cuda12-sm70` preset sets the Volta pair; the
`windows-msvc-cuda13-sm75` preset sets the Turing one. Volta needs CUDA 12.x, because CUDA 13 removed Volta
compilation and library support.

| Option | Default | Effect |
|---|---|---|
| `MOSSINFER_SM70` | `OFF` | Build the sm_70 kernels and accept compute capability 7.0 (Tesla V100). |
| `MOSSINFER_SM70_WIDE` | `ON` with `MOSSINFER_SM70` | Also build the 16-warp Volta INT8 GEMM variant; needs `MOSSINFER_SM70`. |
| `MOSSINFER_SM75` | `OFF` | Build the sm_75 (Turing) kernels and accept compute capability 7.5. |
| `MOSSINFER_WERROR` | `ON` | Warnings as errors. |
| `MOSSINFER_ASAN` | `OFF` | AddressSanitizer on the host code. |
| `MOSSINFER_TESTS` | `ON` | Build the unit tests. |
| `MOSSINFER_BUILD_API` | `ON` | Build the C API, `libmossinfer` and `moss-server`. |

See [docs/sm70.md](docs/sm70.md) and [docs/sm75.md](docs/sm75.md) for what runs on each and the measured
performance.

## Volta kernel selection

Ten `MI_SM70_*` variables re-select what the Volta kernels launch without a rebuild:
`MI_QUANT_EPILOGUE_ROUNDING`, `MI_SM70_INT8_BAND`, `MI_SM70_INT8_TILE`, `MI_SM70_INT8_WARPS`,
`MI_SM70_INT8_L2_PREFETCH`, `MI_SM70_ATTN_TE_ROWS`, `MI_SM70_ATTN_DIT_ROWS`, `MI_SM70_ATTN_DIT_SPLITD`,
`MI_SM70_ATTN_DIT_PIPE` and `MI_SM70_ATTN_L2_PREFETCH`. Unset keeps the shipped choice, a malformed value is
ignored, and each is read once per process. The table of shipped values and measured alternatives is in
[docs/sm70.md#benchmark-knobs](docs/sm70.md#benchmark-knobs); they reorder CTAs or pick a kernel variant and do not
change a result.

## Benchmark and test harness

These are read by `tests/unit` and `tools/`, not by the product path. They are listed because the benches on this
page use them; the remaining `MOSS_*` and `MOSSINFER_*` variables (vision inputs, VAE dumps, quant-runtime
references, TE and DiT fixtures) are likewise test fixtures and live with the test that reads them.

| Variable | Effect |
|---|---|
| `MI_RUN_PERF` | `1` runs the perf tests; unset skips them. |
| `MI_QUANT_PERF_WINDOW_MS` | Measurement window of the quant bench. |
| `MI_QUANT_SUSTAINED_SECONDS` | Sustained seconds per precision, default 2. |
| `MI_QUANT_BF16_STEP_MS` | The bf16 step the projected step-ms column uses, default 1380 ms. |
| `MI_QUANT4_BLOCKS` | Blocks the INT4 bench measures, default `1,21,41`. |
| `MI_QUANT4_SITES` | Sites the INT4 bench measures, default all (for example `qkv,down`). |
| `MI_QUANT4_GPTQ` | Unset: no GPTQ; `1`: GPTQ at K <= 4096; `all`: also the K = 8192 ffn_down. |
| `MI_NVFP4_PERF_M` | M rows for the NVFP4 bench. |
| `MI_NVFP4_PERF_SITES` | Sites for the NVFP4 bench, default all. |
| `MI_NVFP4_PERF_WINDOW_MS` | Measurement window of the NVFP4 bench. |
| `MI_LORA_BENCH` | `1` runs `LoraBlock.MergeSchemeBench`; unset skips it. |
| `MI_LORA_BENCH_MODEL` | The INT8 ConvRot DiT the LoRA bench merges; unset uses the test fixture path. |
| `MI_LORA_BENCH_LORA` | A real adapter for the LoRA bench; unset uses the block's synthetic pair. |
| `MI_LORA_DORA_FILE` | The DoRA adapter the DoRA tests load. |

[tools/bench-sm70.sh](tools/bench-sm70.sh) drives the Volta kernel and quant benches; the two LoRA benches are
the scripts named in the LoRA section.

## What is not environment configuration

The quality tier, the stored format, the attention kernel, LoRA strength and placement, the steps and the rest of
a run are API or CLI arguments, not environment variables; see [docs/integration.md](docs/integration.md) and
[docs/c-api.md](docs/c-api.md). The two LoRA merge knobs are the exception: there is no API field for them, so they
are set in the environment before the stack loads, and a strength change takes effect through the normal
`remerge_lora` path with whatever they hold.
