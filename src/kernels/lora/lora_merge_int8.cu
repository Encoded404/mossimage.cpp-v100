// merge_requantize_int8_convrot256 (see lora_merge_int8.h). One CTA per row of the chunk: the row's dequantized
// values and its rotated values live in shared memory, so a row is read and written once and the rank sum is fp64.
#include "kernels/lora/lora_merge_int8.h"
#include "kernels/static_memory.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_check.h"
#include "models/lora/lora_dither.h"

namespace mi::kernels::lora {
namespace {

// Also the row norm's tiling (quant::kDoraNormThreads, models/lora kDoraNormThreads): a DoRA merge's partial sums are
// one per thread, so this count is part of the arithmetic.
constexpr int kThreads = 256;
static_assert(kThreads == 256, "the DoRA row norm is tiled by quant::kDoraNormThreads (256)");
constexpr int kGroup = kMergeConvRotGroup;
constexpr int kGroupWords = kGroup / 32;
constexpr float kInvSqrtGroup = 0.0625f;  // 1 / sqrt(256), exact
constexpr float kMinScale = 1e-30f;

// hadamard_sign(g, i, j) for g = 256: the product over the four base-4 digits of H4[i_d][j_d], negative exactly when
// i_d + j_d == 3. Bit-packed per output column j (the layout the merge kernel reads).
__device__ std::uint32_t g_sign[kGroup * kGroupWords];
static_assert(sizeof(g_sign) == mi::kernels::kLoraMergeSignTableBytes, "the planner ledger counts the merge sign table");

__device__ __forceinline__ int hadamard_sign256(int i, int j) {
  int neg = 0;
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    neg ^= ((i & 3) + (j & 3) == 3) ? 1 : 0;
    i >>= 2;
    j >>= 2;
  }
  return neg ? -1 : 1;
}

__global__ void fill_sign_kernel() {
  const int j = static_cast<int>(threadIdx.x);
  if (j >= kGroup) return;
  std::uint32_t words[kGroupWords] = {};
  for (int i = 0; i < kGroup; ++i) {
    if (hadamard_sign256(i, j) < 0) words[i >> 5] |= 1u << (i & 31);
  }
  for (int w = 0; w < kGroupWords; ++w) g_sign[j * kGroupWords + w] = words[w];
}

// w[c] = sum_i in[i] * sign(i, c) / sqrt(256), summed in i order, with the sign table of output column j = c % 256.
// The dequantize and quantize rotations use the same order, so the result matches quant::rotate_group's dense fp32 sum
// bit for bit.
__device__ __forceinline__ float rotate_group(const float* __restrict__ in,
                                              const std::uint32_t* __restrict__ signs) {
  float acc = 0.0f;
#pragma unroll 4
  for (int i = 0; i < kGroup; ++i) {
    const float v = __fmul_rn(in[i], kInvSqrtGroup);
    const bool neg = ((signs[i >> 5] >> (i & 31)) & 1u) != 0;
    acc = neg ? __fadd_rn(acc, -v) : __fadd_rn(acc, v);
  }
  return acc;
}

// kDora: the adapters may carry DoRA magnitudes (kernels/lora/lora_merge.h), whose scale needs the row's whole width and
// norm: the row is already in shared memory in the original basis, so the decomposition is local. The plain variant
// passes no DoRA arrays and reduces to the additive merge.
template <bool kDora>
__global__ __launch_bounds__(kThreads) void merge_requantize_int8_kernel(
    std::int8_t* __restrict__ q, float* __restrict__ scale, int row0, int n, int k, const float* __restrict__ up,
    std::int64_t ldu, const float* __restrict__ down, std::int64_t ldd, const int* __restrict__ bounds,
    const float* __restrict__ coef, const int* __restrict__ dora, const float* __restrict__ strength,
    const float* __restrict__ mag, const int* __restrict__ mag_offset, int adapters, float inv_range,
    int* __restrict__ bad) {
  extern __shared__ float smem[];
  __shared__ float smax[kThreads];
  float* const w = smem;        // the row in the original basis [k]
  float* const rot = w + k;     // the row rotated for quantization [k]
  const int row = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(threadIdx.x);
  if (row >= n) return;

  std::uint32_t signs[kGroupWords];
#pragma unroll
  for (int i = 0; i < kGroupWords; ++i) signs[i] = g_sign[j * kGroupWords + i];

  const float s = scale[row];
  const std::int8_t* const qr = q + static_cast<std::int64_t>(row) * k;
  // Dequantize group by group: the rotated group's values become the input tile, and each thread writes its output
  // column of the original-basis row. rot is still free here and serves as the tile.
  for (int gb = 0; gb < k; gb += kGroup) {
    rot[gb + j] = __fmul_rn(static_cast<float>(qr[gb + j]), s);
    __syncthreads();
    w[gb + j] = rotate_group(rot + gb, signs);
  }

  // The adapters' rank sums in the original basis, per output column.
  if constexpr (!kDora) {
    for (int c = j; c < k; c += kThreads) {
      float v = w[c];
      for (int a = 0; a < adapters; ++a) {
        const int begin = bounds[a], end = bounds[a + 1];
        double acc = 0.0;
        for (int r = begin; r < end; ++r) {
          const double u = static_cast<double>(up[static_cast<std::int64_t>(row) * ldu + r]);
          const double d = static_cast<double>(down[static_cast<std::int64_t>(r) * ldd + c]);
          acc = __fma_rn(u, d, acc);  // the product of two fp32 values is exact in fp64
        }
        v = __fadd_rn(v, __fmul_rn(coef[a], __double2float_rn(acc)));
      }
      if (!isfinite(v)) atomicExch(bad, 1);
      w[c] = v;
    }
  } else {
    // The row norm's partial sums, one per thread (the host's kDoraNormThreads tiling). Declared here so the additive
    // instantiation keeps the shared memory the plain kernel had (kMergeConvRotMaxK bounds k by it).
    __shared__ double snorm[kThreads];
    __shared__ double snorm_total;
    const int chunk = (k + kThreads - 1) / kThreads;
    for (int a = 0; a < adapters; ++a) {
      const int begin = bounds[a], end = bounds[a + 1];
      if (dora[a] == 0) {
        for (int c = j; c < k; c += kThreads) {
          double acc = 0.0;
          for (int r = begin; r < end; ++r) {
            const double u = static_cast<double>(up[static_cast<std::int64_t>(row) * ldu + r]);
            const double d = static_cast<double>(down[static_cast<std::int64_t>(r) * ldd + c]);
            acc = __fma_rn(u, d, acc);
          }
          w[c] = __fadd_rn(w[c], __fmul_rn(coef[a], __double2float_rn(acc)));
        }
        continue;
      }
      // DoRA: e = W + (alpha / rank) B A, in the original basis, into the rotation scratch (free until the quantize
      // phase); then the row's squared norm in the host merge's tiling and order, then the decomposed row moved toward
      // the base by the strength (strength 1 writes the decomposed row as it is).
      for (int c = j; c < k; c += kThreads) {
        double acc = 0.0;
        for (int r = begin; r < end; ++r) {
          const double u = static_cast<double>(up[static_cast<std::int64_t>(row) * ldu + r]);
          const double d = static_cast<double>(down[static_cast<std::int64_t>(r) * ldd + c]);
          acc = __fma_rn(u, d, acc);
        }
        rot[c] = __fadd_rn(w[c], __fmul_rn(coef[a], __double2float_rn(acc)));
      }
      __syncthreads();
      double part = 0.0;
      for (int i = 0; i < chunk; ++i) {
        const int c = j * chunk + i;
        if (c < k) {
          const double x = static_cast<double>(rot[c]);
          part += x * x;
        }
      }
      snorm[j] = part;
      __syncthreads();
      if (j == 0) {
        double total = 0.0;
        for (int t = 0; t < kThreads; ++t) total += snorm[t];
        snorm_total = total;
      }
      __syncthreads();
      const double norm2 = snorm_total;
      // The verdict is the same in every thread (it reads the row's reduced norm): the loop leaves together, since no
      // thread may exit while others still meet the barrier below. The host merge throws for such a row; the weight
      // stays as it was and the caller discards it.
      if (!(norm2 > 0.0) || !isfinite(norm2)) {
        atomicExch(bad, 1);
        break;
      }
      const float s = __fdiv_rn(mag[mag_offset[a] + row0 + row], __double2float_rn(sqrt(norm2)));
      const float st = strength[a];
      for (int c = j; c < k; c += kThreads) {
        const float e = rot[c];
        w[c] = st == 1.0f ? __fmul_rn(s, e) : __fadd_rn(w[c], __fmul_rn(st, __fsub_rn(__fmul_rn(s, e), w[c])));
      }
      __syncthreads();
    }
  }
  __syncthreads();  // every w[c] is written before the rotation reads across the row

  float amax = 0.0f;
  for (int c = j; c < k; c += kThreads) {
    const float v = rotate_group(w + (c - j), signs);  // c % 256 == j
    rot[c] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  smax[j] = amax;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (j < stride) smax[j] = fmaxf(smax[j], smax[j + stride]);
    __syncthreads();
  }
  const float qscale = fmaxf(__fmul_rn(smax[0], inv_range), kMinScale);
  if (j == 0) scale[row] = qscale;

  std::int8_t* const qw = q + static_cast<std::int64_t>(row) * k;
  for (int c = j; c < k; c += kThreads) {
    float v = __fdiv_rn(rot[c], qscale);
    v = rintf(v);
    v = fminf(fmaxf(v, -128.0f), 127.0f);
    qw[c] = static_cast<std::int8_t>(v);
  }
}


// The integer-step re-merges (MergeScheme kTotal / kDelta): 256 columns per pass through a 4 KiB shared window, so any
// ConvRot-grouped k fits and only the row's int8 steps are written. The rank sums and the rotation use the same
// arithmetic and order as merge_requantize_int8_kernel, so the host merge_total_int8 / merge_delta_int8 agree bit for
// bit with these.
template <bool kDelta>
__global__ __launch_bounds__(kThreads) void merge_delta_int8_kernel(
    std::int8_t* __restrict__ q, const float* __restrict__ scale, int row0, int n, int k,
    const float* __restrict__ up,
    std::int64_t ldu, const float* __restrict__ down, std::int64_t ldd, const int* __restrict__ bounds,
    const float* __restrict__ coef, const float* __restrict__ coef_old, int adapters, int dither,
    int* __restrict__ bad) {
  __shared__ float snew[kGroup];
  __shared__ float sold[kGroup];
  __shared__ float rnew[kGroup];
  __shared__ float rold[kGroup];
  const int row = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(threadIdx.x);
  if (row >= n) return;
  std::uint32_t signs[kGroupWords];
#pragma unroll
  for (int i = 0; i < kGroupWords; ++i) signs[i] = g_sign[j * kGroupWords + i];
  const float s = scale[row];
  const std::int64_t qrow = static_cast<std::int64_t>(row) * k;
  for (int gb = 0; gb < k; gb += kGroup) {
    const int c = gb + j;
    float dn = 0.0f, dold = 0.0f;
    for (int a = 0; a < adapters; ++a) {
      const int begin = bounds[a], end = bounds[a + 1];
      double acc = 0.0;
      for (int r = begin; r < end; ++r) {
        const double u = static_cast<double>(up[static_cast<std::int64_t>(row) * ldu + r]);
        const double d = static_cast<double>(down[static_cast<std::int64_t>(r) * ldd + c]);
        acc = __fma_rn(u, d, acc);
      }
      dn = __fadd_rn(dn, __fmul_rn(coef[a], __double2float_rn(acc)));
      if constexpr (kDelta) dold = __fadd_rn(dold, __fmul_rn(coef_old[a], __double2float_rn(acc)));
    }
    snew[j] = dn;
    if constexpr (kDelta) sold[j] = dold;
    __syncthreads();
    rnew[j] = rotate_group(snew, signs);
    if constexpr (kDelta) rold[j] = rotate_group(sold, signs);
    __syncthreads();
    const float u = dither != 0 ? merge_dither(row0 + row, c) : 0.0f;
    const float zn = __fdiv_rn(rnew[j], s) + u;
    float zo = u;
    if constexpr (kDelta) zo += __fdiv_rn(rold[j], s);
    if (!isfinite(zn) || !isfinite(zo)) atomicExch(bad, 1);
    int v = static_cast<int>(q[qrow + c]) + static_cast<int>(rintf(zn)) - static_cast<int>(rintf(zo));
    v = max(-128, min(127, v));
    q[qrow + c] = static_cast<std::int8_t>(v);
    __syncthreads();
  }
}


// ---- block base (quant::BlockTensor) -----------------------------------------------------------------------------
// The per-element step of the stored block base, in the host reference's order (quant::block_steps): f16 stores the step,
// rel8/rel4 store a row scale and a fraction, row the row scale. `scale_n` is the tensor's row count (a chunk's q holds
// rows [row0, row0 + n) while the block-major scale arrays are strided by the tensor's n).
__device__ __forceinline__ float block_step_at(const std::uint16_t* __restrict__ scale,
                                               const std::uint8_t* __restrict__ frac, int kind, int block, int nb,
                                               int scale_n, int row, int col) {
  const int b = col / block;
  switch (kind) {
    case 1: {  // rel8: row_scale * index / 255
      const float row_scale = __half2float(__ushort_as_half(scale[row]));
      const float index = static_cast<float>(frac[static_cast<std::int64_t>(b) * scale_n + row]);
      return __fmul_rn(row_scale, __fdiv_rn(index, 255.0f));
    }
    case 2: {  // rel4: row_scale * nibble / 15 (even block low)
      const float row_scale = __half2float(__ushort_as_half(scale[row]));
      const int stride = (nb + 1) / 2;
      const std::uint8_t byte = frac[static_cast<std::int64_t>(row) * stride + b / 2];
      const int index = (b & 1) != 0 ? (byte >> 4) & 0x0F : byte & 0x0F;
      return __fmul_rn(row_scale, __fdiv_rn(static_cast<float>(index), 15.0f));
    }
    case 3:  // row
      return __half2float(__ushort_as_half(scale[row]));
    default:  // f16: the stored block step
      return __half2float(__ushort_as_half(scale[static_cast<std::int64_t>(b) * scale_n + row]));
  }
}

// The block remerges of quant::merge_block on an 8-bit code plane: 256 columns per pass through a 4 KiB shared window,
// one CTA per row, the rank sum and rotation exactly merge_delta_int8_kernel's. kMode: 0 total, 1 delta, 2 full (the
// requantizing policy's refresh=keep: dequantize, add the total delta, requantize on the same step).
template <int kMode>
__global__ __launch_bounds__(kThreads) void merge_block_kernel(
    std::int8_t* __restrict__ q, const std::uint16_t* __restrict__ scale, const std::uint8_t* __restrict__ frac,
    int row0, int n, int k, int block, int step_kind, int clip, const float* __restrict__ up,
    std::int64_t ldu, const float* __restrict__ down, std::int64_t ldd, const int* __restrict__ bounds,
    const float* __restrict__ coef, const float* __restrict__ coef_old, int adapters, int dither,
    int* __restrict__ bad) {
  __shared__ float snew[kGroup];
  __shared__ float sold[kGroup];
  __shared__ float rnew[kGroup];
  __shared__ float rold[kGroup];
  const int row = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(threadIdx.x);
  if (row >= n) return;
  std::uint32_t signs[kGroupWords];
#pragma unroll
  for (int i = 0; i < kGroupWords; ++i) signs[i] = g_sign[j * kGroupWords + i];
  const int nb = k / block;
  const std::int64_t qrow = static_cast<std::int64_t>(row) * k;
  const int scale_row = row;  // the arrays are chunk-local; row0 only offsets the dither
  for (int gb = 0; gb < k; gb += kGroup) {
    const int c = gb + j;
    float dn = 0.0f, dold = 0.0f;
    for (int a = 0; a < adapters; ++a) {
      const int begin = bounds[a], end = bounds[a + 1];
      double acc = 0.0;
      for (int r = begin; r < end; ++r) {
        const double u = static_cast<double>(up[static_cast<std::int64_t>(row) * ldu + r]);
        const double d = static_cast<double>(down[static_cast<std::int64_t>(r) * ldd + c]);
        acc = __fma_rn(u, d, acc);
      }
      dn = __fadd_rn(dn, __fmul_rn(coef[a], __double2float_rn(acc)));
      if constexpr (kMode == 1) dold = __fadd_rn(dold, __fmul_rn(coef_old[a], __double2float_rn(acc)));
    }
    snew[j] = dn;
    if constexpr (kMode == 1) sold[j] = dold;
    __syncthreads();
    rnew[j] = rotate_group(snew, signs);
    if constexpr (kMode == 1) rold[j] = rotate_group(sold, signs);
    __syncthreads();
    const float step = block_step_at(scale, frac, step_kind, block, nb, n, scale_row, c);
    const float u = (dither != 0 && kMode != 2) ? merge_dither(row0 + row, c) : 0.0f;
    const int current = static_cast<int>(q[qrow + c]);
    int v = current;
    if constexpr (kMode == 2) {
      const float base = current == 0 ? 0.0f : __fmul_rn(static_cast<float>(current), step);
      const float value = __fadd_rn(base, rnew[j]);
      if (!isfinite(value)) atomicExch(bad, 1);
      if (!(step > 0.0f) || !isfinite(step)) {
        v = 0;
      } else {
        const float rounded = rintf(__fdiv_rn(value, step));
        v = static_cast<int>(fminf(fmaxf(rounded, -static_cast<float>(clip)), static_cast<float>(clip)));
      }
    } else if (step > 0.0f && isfinite(step)) {  // a zero/non-finite step has no representable update: skip the block
      const float zn = __fadd_rn(__fdiv_rn(rnew[j], step), u);
      const float znew = fminf(fmaxf(rintf(zn), -1.0e9f), 1.0e9f);
      float zo = u;
      if constexpr (kMode == 1) zo = __fadd_rn(__fdiv_rn(rold[j], step), u);
      const float zold = fminf(fmaxf(rintf(zo), -1.0e9f), 1.0e9f);
      if (!isfinite(zn) || !isfinite(zo)) atomicExch(bad, 1);
      const int step_code = static_cast<int>(znew) - static_cast<int>(zold);
      v = max(-clip, min(clip, current + step_code));
    } else {
      // No representable update for this block: the codes stay, but a non-finite delta still fails the merge (the host
      // merge_block checks every delta element up front).
      if (!isfinite(rnew[j]) || (kMode == 1 && !isfinite(rold[j]))) atomicExch(bad, 1);
    }
    q[qrow + c] = static_cast<std::int8_t>(v);
    __syncthreads();
  }
}

}  // namespace

void merge_requantize_int8_init(cudaStream_t stream) {
  fill_sign_kernel<<<1, kThreads, 0, stream>>>();
  MI_CUDA_CHECK_LAUNCH();
}

void merge_requantize_int8_convrot256(std::int8_t* q, float* scale, std::int64_t n, std::int64_t k, const float* up,
                                      std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds,
                                      const float* coef, int adapters, int* bad, cudaStream_t stream,
                                      float inv_range) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  const std::size_t smem = static_cast<std::size_t>(k) * 2 * sizeof(float);
  if (q == nullptr || scale == nullptr || up == nullptr || down == nullptr || bounds == nullptr || coef == nullptr ||
      bad == nullptr || n < 0 || k <= 0 || k % kGroup != 0 || adapters < 0 || ldu <= 0 || ldd < k ||
      n > kMaxIndex || k > kMaxIndex || k > kMergeConvRotMaxK ||
      smem + sizeof(float) * kThreads > 96 * 1024) {
    throw std::invalid_argument("mi::kernels::lora::merge_requantize_int8_convrot256: bad arguments (n " +
                                std::to_string(n) + ", k " + std::to_string(k) + ", ldu " + std::to_string(ldu) +
                                ", ldd " + std::to_string(ldd) + ", adapters " + std::to_string(adapters) + ")");
  }
  if (n == 0 || k == 0) return;
  if (smem > 48 * 1024) {
    MI_CUDA_CHECK(cudaFuncSetAttribute(merge_requantize_int8_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(smem)));
  }
  merge_requantize_int8_init(stream);
  merge_requantize_int8_kernel<false><<<static_cast<unsigned>(n), kThreads, smem, stream>>>(
      q, scale, 0, static_cast<int>(n), static_cast<int>(k), up, ldu, down, ldd, bounds, coef, nullptr, nullptr, nullptr,
      nullptr, adapters, inv_range, bad);
  MI_CUDA_CHECK_LAUNCH();
}

void merge_requantize_int8_dora_convrot256(std::int8_t* q, float* scale, int row0, std::int64_t n, std::int64_t k,
                                           const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                           const int* bounds, const float* coef, const int* dora,
                                           const float* strength, const float* mag, const int* mag_offset,
                                           int adapters, int* bad, cudaStream_t stream, float inv_range) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  const std::size_t smem = static_cast<std::size_t>(k) * 2 * sizeof(float);
  if (q == nullptr || scale == nullptr || up == nullptr || down == nullptr || bounds == nullptr || coef == nullptr ||
      dora == nullptr || strength == nullptr || mag == nullptr || mag_offset == nullptr || bad == nullptr || n < 0 ||
      k <= 0 || k % kGroup != 0 || adapters < 0 || ldu <= 0 || ldd < k || row0 < 0 || n > kMaxIndex || k > kMaxIndex ||
      k > kMergeConvRotMaxK || !(std::isfinite(inv_range) && inv_range > 0.0f) ||
      smem + sizeof(float) * kThreads + sizeof(double) * (kThreads + 1) > 96 * 1024) {
    throw std::invalid_argument("mi::kernels::lora::merge_requantize_int8_dora_convrot256: bad arguments (n " +
                                std::to_string(n) + ", k " + std::to_string(k) + ", ldu " + std::to_string(ldu) +
                                ", ldd " + std::to_string(ldd) + ", adapters " + std::to_string(adapters) + ")");
  }
  if (n == 0 || k == 0) return;
  if (smem > 48 * 1024) {
    MI_CUDA_CHECK(cudaFuncSetAttribute(merge_requantize_int8_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(smem)));
  }
  merge_requantize_int8_init(stream);
  merge_requantize_int8_kernel<true><<<static_cast<unsigned>(n), kThreads, smem, stream>>>(
      q, scale, row0, static_cast<int>(n), static_cast<int>(k), up, ldu, down, ldd, bounds, coef, dora, strength, mag,
      mag_offset, adapters, inv_range, bad);
  MI_CUDA_CHECK_LAUNCH();
}


void merge_total_int8_convrot256(std::int8_t* q, const float* scale, int row0, std::int64_t n, std::int64_t k,
                                 const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                 const int* bounds, const float* coef, int adapters, int* bad, cudaStream_t stream) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  if (q == nullptr || scale == nullptr || up == nullptr || down == nullptr || bounds == nullptr || coef == nullptr ||
      bad == nullptr || row0 < 0 || n < 0 || k <= 0 || k % kGroup != 0 || adapters < 0 || ldu <= 0 || ldd < k ||
      n > kMaxIndex || k > kMaxIndex) {
    throw std::invalid_argument("mi::kernels::lora::merge_total_int8_convrot256: bad arguments");
  }
  if (n == 0 || k == 0) return;
  merge_requantize_int8_init(stream);
  merge_delta_int8_kernel<false><<<static_cast<unsigned>(n), kThreads, 0, stream>>>(
      q, scale, row0, static_cast<int>(n), static_cast<int>(k), up, ldu, down, ldd, bounds, coef, nullptr, adapters, 0,
      bad);
  MI_CUDA_CHECK_LAUNCH();
}

void merge_delta_int8_convrot256(std::int8_t* q, const float* scale, int row0, std::int64_t n, std::int64_t k,
                                 const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                 const int* bounds, const float* coef, const float* coef_old, int adapters, bool dither,
                                 int* bad, cudaStream_t stream) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  if (q == nullptr || scale == nullptr || up == nullptr || down == nullptr || bounds == nullptr || coef == nullptr ||
      coef_old == nullptr || bad == nullptr || row0 < 0 || n < 0 || k <= 0 || k % kGroup != 0 || adapters < 0 ||
      ldu <= 0 || ldd < k || n > kMaxIndex || k > kMaxIndex) {
    throw std::invalid_argument("mi::kernels::lora::merge_delta_int8_convrot256: bad arguments");
  }
  if (n == 0 || k == 0) return;
  merge_requantize_int8_init(stream);
  merge_delta_int8_kernel<true><<<static_cast<unsigned>(n), kThreads, 0, stream>>>(
      q, scale, row0, static_cast<int>(n), static_cast<int>(k), up, ldu, down, ldd, bounds, coef, coef_old, adapters,
      dither ? 1 : 0, bad);
  MI_CUDA_CHECK_LAUNCH();
}

namespace {

void check_block_args(const char* who, const std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac,
                      int row0, std::int64_t n, std::int64_t k, int block, int clip, const float* up,
                      std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds, const float* coef,
                      int adapters, const int* bad, bool needs_scale, BlockStepKind step_kind) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  // The fraction plane exists only for rel8/rel4; kF16 stores the block step in `scale` and kRow one row step, so a
  // null `frac` is the correct operand there (block_step_at's default/row cases never read it).
  const bool needs_frac = needs_scale && (step_kind == BlockStepKind::kRel8 || step_kind == BlockStepKind::kRel4);
  if (q == nullptr || (needs_scale && scale == nullptr) || (needs_frac && frac == nullptr) || up == nullptr ||
      down == nullptr || bounds == nullptr || coef == nullptr || bad == nullptr || row0 < 0 || n < 0 || k <= 0 ||
      k % kGroup != 0 || k % block != 0 || block <= 0 || clip < 0 || clip > 127 || adapters < 0 || ldu <= 0 ||
      ldd < k || n > kMaxIndex || k > kMaxIndex || row0 > kMaxIndex) {
    throw std::invalid_argument(std::string("mi::kernels::lora::") + who + ": bad arguments (n " + std::to_string(n) +
                                ", k " + std::to_string(k) + ", block " + std::to_string(block) + ", ldu " +
                                std::to_string(ldu) + ", ldd " + std::to_string(ldd) + ", adapters " +
                                std::to_string(adapters) + ")");
  }
}

}  // namespace

void merge_block_total_convrot256(std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac, int row0,
                                  std::int64_t n, std::int64_t k, int block, BlockStepKind step_kind, int clip,
                                  const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                  const int* bounds, const float* coef, int adapters, bool dither, int* bad,
                                  cudaStream_t stream) {
  check_block_args("merge_block_total_convrot256", q, scale, frac, row0, n, k, block, clip, up, ldu, down, ldd, bounds,
                   coef, adapters, bad, true, step_kind);
  if (n == 0 || k == 0) return;
  merge_requantize_int8_init(stream);
  merge_block_kernel<0><<<static_cast<unsigned>(n), kThreads, 0, stream>>>(
      q, scale, frac, row0, static_cast<int>(n), static_cast<int>(k), block,
      static_cast<int>(step_kind), clip, up, ldu, down, ldd, bounds, coef, nullptr, adapters, dither ? 1 : 0, bad);
  MI_CUDA_CHECK_LAUNCH();
}

void merge_block_delta_convrot256(std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac, int row0,
                                  std::int64_t n, std::int64_t k, int block, BlockStepKind step_kind, int clip,
                                  const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                  const int* bounds, const float* coef, const float* coef_old, int adapters, bool dither,
                                  int* bad, cudaStream_t stream) {
  check_block_args("merge_block_delta_convrot256", q, scale, frac, row0, n, k, block, clip, up, ldu, down, ldd, bounds,
                   coef, adapters, bad, true, step_kind);
  if (coef_old == nullptr) throw std::invalid_argument("mi::kernels::lora::merge_block_delta_convrot256: bad arguments");
  if (n == 0 || k == 0) return;
  merge_requantize_int8_init(stream);
  merge_block_kernel<1><<<static_cast<unsigned>(n), kThreads, 0, stream>>>(
      q, scale, frac, row0, static_cast<int>(n), static_cast<int>(k), block,
      static_cast<int>(step_kind), clip, up, ldu, down, ldd, bounds, coef, coef_old, adapters, dither ? 1 : 0, bad);
  MI_CUDA_CHECK_LAUNCH();
}

void merge_block_full_convrot256(std::int8_t* q, const std::uint16_t* scale, const std::uint8_t* frac, int row0,
                                 std::int64_t n, std::int64_t k, int block, BlockStepKind step_kind, int clip,
                                 const float* up, std::int64_t ldu, const float* down, std::int64_t ldd,
                                 const int* bounds, const float* coef, int adapters, int* bad, cudaStream_t stream) {
  check_block_args("merge_block_full_convrot256", q, scale, frac, row0, n, k, block, clip, up, ldu, down, ldd, bounds,
                   coef, adapters, bad, true, step_kind);
  if (n == 0 || k == 0) return;
  merge_requantize_int8_init(stream);
  merge_block_kernel<2><<<static_cast<unsigned>(n), kThreads, 0, stream>>>(
      q, scale, frac, row0, static_cast<int>(n), static_cast<int>(k), block,
      static_cast<int>(step_kind), clip, up, ldu, down, ldd, bounds, coef, nullptr, adapters, 0, bad);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::lora
