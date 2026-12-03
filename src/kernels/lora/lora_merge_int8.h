// Device merge of low-rank adapters into an INT8 ConvRot weight (models/lora merge_requantize_int8_device): the host
// merge's arithmetic (models/lora merge_requantize_int8: quant::dequantize_rows, then the fp64 low-rank sum, then
// quant::quantize_convrot_rows) on the GPU, so the requantized bits are the same.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace mi::kernels::lora {

// The ConvRot group this kernel takes. Real MOSS files use 256; other valid groups stay on the host merge.
inline constexpr int kMergeConvRotGroup = 256;
// Largest k whose original-basis and rotated rows fit in shared memory (2 * k * 4 bytes plus the reduction tile,
// within the 96 KiB opt-in limit every supported compute capability has; the DoRA variant adds its row norm's partial
// sums, which the limit above leaves room for at this k).
inline constexpr std::int64_t kMergeConvRotMaxK = 11800;

// q [n, k] and scale [n] of `group == 256`, in place, per row (q and scale are the first rows of the chunk):
//   w = dequantize(q, scale)                 (per 256-column group: (q · scale) · H256, fp32 in i order)
//   w += coef[a] · f32(sum_j f64(up[row, j]) · f64(down[j, c]))   per adapter, j ascending
//   q, scale = quantize_convrot(w)           (w · H256, row absmax / 127, round to nearest even)
// up fp32 [n, rank] (row stride ldu), down fp32 [rank, k] (row stride ldd), bounds int [adapters + 1] and coef
// fp32 [adapters], in device memory. A non-finite merged value sets *bad (device int) to 1; q and scale are written
// all the same (the caller discards the weight). Launches on `stream`; no allocation; synchronizes nothing.
// Throws std::invalid_argument on bad arguments or a k the shared-memory row cannot hold.
void merge_requantize_int8_convrot256(std::int8_t* q, float* scale, std::int64_t n, std::int64_t k, const float* up,
                                      std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds,
                                      const float* coef, int adapters, int* bad, cudaStream_t stream,
                                      float inv_range = 1.0f / 127.0f);

// The same, with DoRA adapters (kernels/lora/lora_merge.h's merge_dora_bf16 rule, on the dequantized row): the row is
// already in shared memory in the original basis, so per row i and adapter a, in order,
//   additive (dora[a] == 0): w = w + coef[a] * f32(acc);
//   DoRA:                    e = w + coef[a] * f32(acc);  s = mag[mag_offset[a] + row0 + i] / f32(sqrt(||e||²));
//                            w = strength[a] == 1 ? f32(s * e) : w + strength[a] * (f32(s * e) - w)
// with the norm summed in the host merge's order (kThreads is its kDoraNormThreads). Then the row is rotated and
// requantized as in the plain kernel. A zero or non-finite row norm sets *bad and leaves the row unwritten.
void merge_requantize_int8_dora_convrot256(std::int8_t* q, float* scale, int row0, std::int64_t n, std::int64_t k,
                                           const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                           const int* bounds, const float* coef, const int* dora,
                                           const float* strength, const float* mag, const int* mag_offset,
                                           int adapters, int* bad, cudaStream_t stream,
                                           float inv_range = 1.0f / 127.0f);

// The integer-step re-merges (models/lora MergeScheme kTotal / kDelta) on the row's existing scale: no dequantizing or
// quantizing rotation and no scale write. One CTA per row, the row processed 256 columns at a time (4 KiB of shared
// memory, so no k limit beyond the ConvRot group). kTotal adds rne(rot(coef B A) / s); kDelta adds that for the new
// coefficients minus the same for `coef_old` (the strength the row was last merged with), which is the integer
// identity q_new = q_old + d(new) - d(old) exactly. `dither` adds the fixed per-element dither of merge_dither() to
// both roundings, making the strength response linear. A non-finite value sets *bad; the row is written all the same.
void merge_total_int8_convrot256(std::int8_t* q, const float* scale, int row0, std::int64_t n, std::int64_t k, const float* up,
                                 std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds,
                                 const float* coef, int adapters, int* bad, cudaStream_t stream);
void merge_delta_int8_convrot256(std::int8_t* q, const float* scale, int row0, std::int64_t n, std::int64_t k, const float* up,
                                 std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds,
                                 const float* coef, const float* coef_old, int adapters, bool dither, int* bad,
                                 cudaStream_t stream);

// Fills the process-wide sign table this kernel reads (one launch of 256 threads). The merge calls it itself; exposed
// only so a caller can warm it outside a capture.
void merge_requantize_int8_init(cudaStream_t stream);

// ---- Block base (quant::BlockTensor, block_format.h) ---------------------------------------------------------------
// The block merges of quant::merge_block, on an 8-bit block base (value_bits == 8; a packed base stays on the host).
// One CTA per row, 256 threads, the same rank-sum order and rotation as merge_delta_int8_kernel, and the step read per
// element from the stored scale: f16 -> scale[b*n + row]; rel8 -> scale[row] * (frac[b*n + row] / 255); rel4 ->
// scale[row] * (nibble / 15); row -> scale[row]. `scale` is the raw F16 array (std::uint16_t bits), nb = k / block.
// The scale/frac/residual planes are never written (no scale write); only q changes.
enum class BlockStepKind : int { kF16 = 0, kRel8 = 1, kRel4 = 2, kRow = 3 };  // quant::BlockScale's order

// kTotal: q = clamp(q + rint(delta / step_b + u)); kDelta: q = clamp(q + rint(new / step_b + u) - rint(old / step_b +
// u)). `dither` adds merge_dither(row0 + row, col) to both roundings. kFull (the requantizing policy, refresh keep): the
// element is dequantized (q * step_b), the total delta added, and re-quantized on the same step: rint(value / step_b).
// A non-finite value sets *bad; the row is written all the same. No allocation; launches on `stream`.
// All arrays are chunk-local: q, scale and frac hold the n rows starting at the caller's row0, and `row0` is only the
// absolute row the dither names (a chunked host copy rebases the arrays; a device target passes one whole chunk).
void merge_block_total_convrot256(std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac, int row0,
                                  std::int64_t n, std::int64_t k, int block, BlockStepKind step_kind, int clip,
                                  const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                  const int* bounds, const float* coef, int adapters, bool dither, int* bad,
                                  cudaStream_t stream);
void merge_block_delta_convrot256(std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac, int row0,
                                  std::int64_t n, std::int64_t k, int block, BlockStepKind step_kind, int clip,
                                  const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                  const int* bounds, const float* coef, const float* coef_old, int adapters, bool dither,
                                  int* bad, cudaStream_t stream);
void merge_block_full_convrot256(std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac, int row0,
                                 std::int64_t n, std::int64_t k, int block, BlockStepKind step_kind, int clip,
                                 const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                 const int* bounds, const float* coef, int adapters, int* bad, cudaStream_t stream);

}  // namespace mi::kernels::lora
