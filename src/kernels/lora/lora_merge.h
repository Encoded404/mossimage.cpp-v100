// Device merge of low-rank adapters into a bf16 weight (models/lora merge_bf16_device): the host merge's arithmetic
// (models/lora merge_bf16, quant::lora_merge_row) on the GPU, so the merged bits are the same.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mi::kernels::lora {

// w [n, k] (row stride ldw), in place, per element (i, c):
//   v = f32(w[i, c]);
//   per adapter a in order: acc = Σ_{j in [bounds[a], bounds[a + 1])} f64(up[i, j]) * f64(down[j, c]), fp64 with j
//     ascending (each product of two fp32 values is exact in fp64, so a fused multiply-add rounds as the host's
//     multiply then add); v = v + coef[a] * f32(acc) (fp32, each operation rounded on its own);
//   w[i, c] = bf16(v), round to nearest even.
// up fp32 [n, R] (row stride ldu), down fp32 [R, k] (row stride ldd), bounds int [adapters + 1] (ascending from 0 to
// R) and coef fp32 [adapters], all in device memory. A non-finite v sets *bad (device int) to 1; the element is
// written all the same (the caller discards the weight). No allocation, no synchronization. Throws
// std::invalid_argument on bad arguments.
void merge_low_rank_bf16(__nv_bfloat16* w, std::int64_t ldw, std::int64_t n, std::int64_t k, const float* up,
                         std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds, const float* coef,
                         int adapters, int* bad, cudaStream_t stream);

// The same, with DoRA adapters (a low-rank adapter plus its magnitude, models/lora/lora.h): one CTA per row, because a
// DoRA adapter's scale needs the row's whole width. Thread `t` of `threads` (the CTA size) owns columns
// [t * chunk, min(k, (t + 1) * chunk)), chunk = ceil(k / threads); within that block the columns are taken in
// ascending order and the per-thread partial sums are added by thread 0 in ascending thread order, so the row's
// squared norm is summed in exactly models/lora dora_row_scale's order, which the host merge uses, so merge_bf16 and
// merge_requantize_int8 give these bits. Per row i, per adapter a in order:
//   additive (dora[a] == 0): v = v + coef[a] * f32(acc), as above;
//   DoRA (dora[a] != 0):     e = v + coef[a] * f32(acc)   (coef = alpha / rank, no strength)
//                            s = mag[mag_offset[a] + row0 + i] / f32(sqrt(norm2))   (norm2 = ||e||²)
//                            v = strength[a] == 1 ? f32(s * e) : v + strength[a] * (f32(s * e) - v)
// `mag` fp32 holds every DoRA adapter's magnitude rows ([n] per adapter, at mag_offset[a]); `dora` int [adapters] is 0
// for an additive adapter; `strength` fp32 [adapters] is read only for DoRA ones. Rows [row0, row0 + n) of mag are the
// ones `w`'s rows are. A zero or non-finite row norm, or a non-finite result, sets *bad and leaves the row's weight
// unwritten (the caller discards the weight). Throws std::invalid_argument for k > 64 * threads: more columns per
// thread than the kernel instantiates.
void merge_dora_bf16(__nv_bfloat16* w, std::int64_t ldw, int row0, std::int64_t n, std::int64_t k, const float* up,
                     std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds, const float* coef,
                     const int* dora, const float* strength, const float* mag, const int* mag_offset, int adapters,
                     int threads, int* bad, cudaStream_t stream);

}  // namespace mi::kernels::lora
