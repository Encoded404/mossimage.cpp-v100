// merge_requantize_int8_convrot256 (see lora_merge_int8.h). One CTA per row of the chunk: the row's dequantized
// values and its rotated values live in shared memory, so a row is read and written once and the rank sum is fp64.
#include "kernels/lora/lora_merge_int8.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_check.h"

namespace mi::kernels::lora {
namespace {

constexpr int kThreads = 256;
constexpr int kGroup = kMergeConvRotGroup;
constexpr int kGroupWords = kGroup / 32;
constexpr float kInvSqrtGroup = 0.0625f;  // 1 / sqrt(256), exact
constexpr float kInv127 = 1.0f / 127.0f;
constexpr float kMinScale = 1e-30f;

// hadamard_sign(g, i, j) for g = 256: the product over the four base-4 digits of H4[i_d][j_d], negative exactly when
// i_d + j_d == 3. Bit-packed per output column j (the layout the merge kernel reads).
__device__ std::uint32_t g_sign[kGroup * kGroupWords];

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

__global__ __launch_bounds__(kThreads) void merge_requantize_int8_kernel(
    std::int8_t* __restrict__ q, float* __restrict__ scale, int n, int k, const float* __restrict__ up,
    std::int64_t ldu, const float* __restrict__ down, std::int64_t ldd, const int* __restrict__ bounds,
    const float* __restrict__ coef, int adapters, int* __restrict__ bad) {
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
  const float qscale = fmaxf(__fmul_rn(smax[0], kInv127), kMinScale);
  if (j == 0) scale[row] = qscale;

  std::int8_t* const qw = q + static_cast<std::int64_t>(row) * k;
  for (int c = j; c < k; c += kThreads) {
    float v = __fdiv_rn(rot[c], qscale);
    v = rintf(v);
    v = fminf(fmaxf(v, -128.0f), 127.0f);
    qw[c] = static_cast<std::int8_t>(v);
  }
}

}  // namespace

void merge_requantize_int8_init(cudaStream_t stream) {
  fill_sign_kernel<<<1, kThreads, 0, stream>>>();
  MI_CUDA_CHECK_LAUNCH();
}

void merge_requantize_int8_convrot256(std::int8_t* q, float* scale, std::int64_t n, std::int64_t k, const float* up,
                                      std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds,
                                      const float* coef, int adapters, int* bad, cudaStream_t stream) {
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
    MI_CUDA_CHECK(cudaFuncSetAttribute(merge_requantize_int8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(smem)));
  }
  merge_requantize_int8_init(stream);
  merge_requantize_int8_kernel<<<static_cast<unsigned>(n), kThreads, smem, stream>>>(
      q, scale, static_cast<int>(n), static_cast<int>(k), up, ldu, down, ldd, bounds, coef, adapters, bad);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::lora
