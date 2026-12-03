// Device merge of the runtime LoRA stack's low-rank adapters into bf16 or INT8 ConvRot weights (kernels/lora/
// lora_merge.h, lora_merge_int8.h): the same bits as merge_bf16 / merge_requantize_int8 (lora.h), computed on the GPU
// where the weight already is, so a merge at load costs no host round trip (download, host merge, upload) and no host
// merge time.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "models/lora/lora.h"

namespace mi::lora {

// Whether merge_bf16_device takes `module`: every adapter merge_bf16 would add to it is low rank without a bias delta
// (LoHa, LoKr, full deltas and bias deltas stay on the host merge). True when no adapter would be added.
bool device_mergeable(const LoraStack& stack, std::string_view module);

// Device scratch merge_bf16_device needs at least for `module` (its rows then go one row tile at a time); more scratch
// means fewer, larger row chunks. host_weight: the weight is in pinned host memory (its row chunks are staged in the
// scratch too).
std::size_t device_merge_min_scratch(const LoraStack& stack, std::string_view module, bool host_weight);
// Scratch that merges `module` in one chunk.
std::size_t device_merge_full_scratch(const LoraStack& stack, std::string_view module, bool host_weight);
// Rows merge_bf16_device takes per chunk with `scratch_bytes` of scratch (all of the module's rows from
// device_merge_full_scratch on; 0 below device_merge_min_scratch).
std::int64_t device_merge_chunk_rows(const LoraStack& stack, std::string_view module, bool host_weight,
                                     std::size_t scratch_bytes);

// merge_bf16 of `module` into the bf16 weight w [n, k] (rows contiguous) on the GPU, bit for bit: w in device memory
// (merged in place), or with host_weight in pinned host memory (row chunks uploaded, merged and downloaded back). The
// module must be device_mergeable. scratch: device memory, 256-byte aligned, at least device_merge_min_scratch bytes.
// Runs on `stream` and synchronizes it. Returns the number of adapters merged (0: w untouched). Throws LoraError for a
// module that is not device_mergeable, a shape mismatch, too little scratch or a non-finite merged value (w is then
// partially merged and must be discarded, as with merge_bf16); weights::FormatError for a non-finite factor.
// The module's bias is not touched: with no bias delta merge_bf16 only widens it to fp32 and rounds it back, which
// gives the same bits for every finite bias (merge_bf16 also refuses a non-finite bias; this path never reads it).
int merge_bf16_device(const LoraStack& stack, std::string_view module, std::uint16_t* w, std::int64_t n, std::int64_t k,
                      bool host_weight, void* scratch, std::size_t scratch_bytes, cudaStream_t stream);

// ---- INT8 ConvRot ----
// The device merge for an INT8 ConvRot weight (merge_requantize_int8, lora.h): dequantize with the ConvRot
// rotation, add the adapters' rank sums in fp64, rotate again and requantize, all in shared memory per row. Only the
// 256-column ConvRot group is taken (the group real MOSS files use); other groups stay on the host merge.
bool device_mergeable_int8(const LoraStack& stack, std::string_view module, int group);

// Device scratch the INT8 merge needs at least (one row tile), the amount that merges `module` in one chunk, and the
// rows one chunk takes with `scratch_bytes`. host_weight: the weight is in pinned host memory (its rows and scales
// are staged in the scratch too).
std::size_t device_merge_int8_min_scratch(const LoraStack& stack, std::string_view module, bool host_weight);
std::size_t device_merge_int8_full_scratch(const LoraStack& stack, std::string_view module, bool host_weight);
// The same sizing for a delta re-merge, whose plan also carries an adapter whose current coefficient is 0 (the row
// still holds the old one): the plain device_merge_int8_* sizes would be too small for that case.
std::size_t device_merge_int8_delta_min_scratch(const LoraStack& stack, std::string_view module, bool host_weight,
                                                std::span<const float> old_strengths);
std::size_t device_merge_int8_delta_full_scratch(const LoraStack& stack, std::string_view module, bool host_weight,
                                                 std::span<const float> old_strengths);
std::int64_t device_merge_int8_chunk_rows(const LoraStack& stack, std::string_view module, bool host_weight,
                                          std::size_t scratch_bytes);

// merge_requantize_int8 of `module` into the INT8 ConvRot weight q [n, k] and its per-row scale [n] on the GPU, bit
// for bit: q and scale in device memory (merged in place), or with host_weight in pinned host memory (row chunks
// staged). The module must be device_mergeable_int8. scratch: device memory, 256-byte aligned, at least
// device_merge_int8_min_scratch bytes. Runs on `stream` and synchronizes it. Returns the number of adapters merged (0:
// untouched). Throws LoraError for a module the device merge does not take, a shape mismatch, too little scratch or a
// non-finite merged value (q and scale are then partially merged and must be discarded); weights::FormatError for a
// non-finite factor.
int merge_requantize_int8_device(const LoraStack& stack, std::string_view module, std::int8_t* q, float* scale,
                                 std::int64_t n, std::int64_t k, int group, bool host_weight, void* scratch,
                                 std::size_t scratch_bytes, cudaStream_t stream);

// The integer-step re-merges (models/lora MergeScheme kTotal / kDelta) on the device: same scratch sizing and chunking
// as merge_requantize_int8_device (device_merge_int8_*), only integer steps and no scale write. kTotal adds the total
// delta to the row as it is (the caller restores the pristine first); kDelta adds new minus old to the rows as they
// are (old_strengths per file, the strengths those rows were last merged with), without a pristine read. Both throw
// LoraError for DoRA / non-low-rank / bias-delta adapters; the caller falls back to the requantizing merge.
int merge_int8_total_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                            std::int64_t n, std::int64_t k, int group, bool host_weight, void* scratch,
                            std::size_t scratch_bytes, cudaStream_t stream);
int merge_int8_delta_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                            std::int64_t n, std::int64_t k, int group, std::span<const float> old_strengths,
                            bool dither, bool host_weight, void* scratch, std::size_t scratch_bytes,
                            cudaStream_t stream);

// ---- Block base (quant::BlockTensor; block_format.h) ----
// The device merges of the block policies (lora.h merge_total_block / merge_delta_block / merge_requantize_block), bit
// for bit: the block total / total-dither / delta / delta-dither kernels (kernels/lora/lora_merge_int8.h) and, for the
// requantizing policy, its refresh=keep full kernel. Only an 8-bit code plane (value_bits == 8), no residual plane, and
// the 256-column ConvRot group are taken; a packed base, a residual plane, or a full remerge with
// MI_LORA_BLOCK_REFRESH=refit/headroom declines (the caller runs the host merge).
bool device_mergeable_block(const LoraStack& stack, std::string_view module, const quant::BlockSpec& spec);

// Scratch sizing and chunking, as for the INT8 merges. A device target (host_weight false) is merged in one chunk (the
// block-major scale arrays cannot be rebased); a pinned host target stages its rows. delta_*: the plan also carries an
// adapter whose current coefficient is 0 (the row still holds the old one), so use them for a delta remerge.
std::size_t device_merge_block_min_scratch(const LoraStack& stack, std::string_view module, const quant::BlockSpec& spec,
                                           bool host_weight);
std::size_t device_merge_block_full_scratch(const LoraStack& stack, std::string_view module, const quant::BlockSpec& spec,
                                            bool host_weight);
std::size_t device_merge_block_delta_min_scratch(const LoraStack& stack, std::string_view module,
                                                 const quant::BlockSpec& spec, bool host_weight,
                                                 std::span<const float> old_strengths);
std::size_t device_merge_block_delta_full_scratch(const LoraStack& stack, std::string_view module,
                                                  const quant::BlockSpec& spec, bool host_weight,
                                                  std::span<const float> old_strengths);
std::int64_t device_merge_block_chunk_rows(const LoraStack& stack, std::string_view module,
                                           const quant::BlockSpec& spec, bool host_weight, std::size_t scratch_bytes);

// The block merges into q [n, k] (I8), the raw F16 scale bytes and the fraction bytes (rel8/rel4; null otherwise):
// kTotal adds rne(Σ coef·BA / step_b) (+ dither) to the pristine codes; kDelta adds new minus old (old_strengths per
// file); kFull (refresh keep) dequantizes, adds the total delta and requantizes on the stored step. The scale/frac
// planes are never written. Pointer location follows host_weight (pinned host memory, row chunks staged, or device
// memory, merged in place). Returns the adapters merged; throws LoraError as the INT8 paths.
int merge_block_total_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                             const std::uint8_t* frac, const quant::BlockSpec& spec, bool dither, bool host_weight,
                             void* scratch, std::size_t scratch_bytes, cudaStream_t stream);
int merge_block_delta_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                             const std::uint8_t* frac, const quant::BlockSpec& spec, std::span<const float> old_strengths,
                             bool dither, bool host_weight, void* scratch, std::size_t scratch_bytes,
                             cudaStream_t stream);
int merge_block_full_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                            const std::uint8_t* frac, const quant::BlockSpec& spec, bool host_weight, void* scratch,
                            std::size_t scratch_bytes, cudaStream_t stream);

}  // namespace mi::lora
