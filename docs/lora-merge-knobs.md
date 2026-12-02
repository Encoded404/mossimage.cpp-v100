# LoRA merge knobs (INT8)

| env | values | default | effect |
|---|---|---|---|
| `MI_LORA_MERGE_RANGE` | (0, 127] | 125 | The re-quantizing INT8 merge's `absmax/L`. 127 is the *file* grid (the converter keeps 127); the merge's default is 125, which coarsens the step by 1.6 % and moves the values already on the 127 grid off the new one, dithering the rounded delta. Measured on the V100 (layer 20, amionstyle): mean realized strength 0.735 -> 0.995, mean weight error 0.729 % -> 0.878 % of ‖W+Δ‖; 120 adds error without strength. Host and device merge. |
| `MI_LORA_REMERGE` | `pristine`, `total`, `delta`, `delta-dither` | `pristine` | `pristine`: restore the base and requantize at `MI_LORA_MERGE_RANGE` (the accurate path; the default). `total`: restore the base and add the integer total delta on the base scale (one rotation, no scale write; the deadband remains). **127 only**: it needs a base exactly on the file grid, so with the 125 default it falls back to `pristine`; at 127 it matches `pristine`'s quality at 2.1-3.5x the kernel speed. `delta`: add new-minus-old integer steps to the rows as they are, without reading the pristine (needs the strengths the rows were last merged with). It is biased unless the rows already hold the full old delta and the rounding is dithered; at 127 the base's deadband makes it overshoot (a small module can invert). `delta-dither`: the same with the fixed dither; at 125 it linearizes the strength response (measured alpha 0.496 for a 1.0 -> 0.5 change). bf16, non-ConvRot, DoRA and non-device modules fall back to `pristine`. |

With neither set, the load and re-merge paths are the original ones bit for bit.

The two benches drive the real INT8 ConvRot model and adapter through the engine's own load/remerge
(`LoraBlock.Int8BlockWithLoras`, `LoraBlock.OverheadAt1024`) and report wall time per range/scheme; pass the
adapter with `MI_LORA_BENCH_LORA=<path>` and `-l <path>`.

Bit-exactness: `pristine` with range 127 is unchanged; `total` and `delta` are exact integer identities on the
row's existing scale and agree with the host `merge_total_int8` / `merge_delta_int8` (same rank-sum order,
rotation, rounding, dither hash).
