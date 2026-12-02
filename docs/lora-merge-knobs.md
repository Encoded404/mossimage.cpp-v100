# LoRA merge knobs (INT8)

| env | values | default | effect |
|---|---|---|---|
| `MI_LORA_MERGE_RANGE` | (0, 127] | 127 | The re-quantizing INT8 merge's `absmax/L`. 127 is the file grid; 125 coarsens the step by 1.6 % and moves the values already on the 127 grid off the new one, which dithers the rounded delta. Measured: realized strength 0.71 -> 0.997 on amionstyle, 0.93 -> 0.998 on anima, at ~+0.1 pp weight error. Host and device merge. |
| `MI_LORA_REMERGE` | `pristine`, `total`, `delta`, `delta-dither` | `pristine` | `pristine`: restore the base and requantize (the original path, takes the range). `total`: restore the base and add the integer total delta on the base scale (one rotation, no scale write; the deadband remains). `delta`: add new-minus-old integer steps to the rows as they are, without reading the pristine (needs the strengths the rows were last merged with; no weight upload). `delta-dither`: the same with the fixed dither, which linearizes the strength response. bf16, non-ConvRot, DoRA and non-device modules fall back to `pristine`. |

With neither set, the load and re-merge paths are the original ones bit for bit.

The two benches drive the real INT8 ConvRot model and adapter through the engine's own load/remerge
(`LoraBlock.Int8BlockWithLoras`, `LoraBlock.OverheadAt1024`) and report wall time per range/scheme; pass the
adapter with `MI_LORA_BENCH_LORA=<path>` and `-l <path>`.

Bit-exactness: `pristine` with range 127 is unchanged; `total` and `delta` are exact integer identities on the
row's existing scale and agree with the host `merge_total_int8` / `merge_delta_int8` (same rank-sum order,
rotation, rounding, dither hash).
