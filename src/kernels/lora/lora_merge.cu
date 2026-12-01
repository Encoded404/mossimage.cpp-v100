#include "kernels/lora/lora_merge.h"

#include <stdexcept>
#include <string>

#include "core/cuda_check.h"

namespace mi::kernels::lora {
namespace {

// A CTA merges a kRows x kCols tile of w; each thread kMicro rows x kMicro columns (columns kThreadsX apart, so the
// warp's shared-memory reads of a down row are consecutive). Rank columns go through shared memory kRankStep at a
// time, widened to fp64 once there. fp64 throughput bounds the kernel (each element costs R fused multiply-adds).
constexpr int kMicro = 4;
constexpr int kThreadsX = 32;
constexpr int kThreadsY = 8;
constexpr int kRows = kThreadsY * kMicro;   // 32
constexpr int kCols = kThreadsX * kMicro;   // 128
constexpr int kRankStep = 32;
constexpr int kThreads = kThreadsX * kThreadsY;

__device__ __forceinline__ float bf16_bits_to_float(std::uint16_t b) { return __uint_as_float(static_cast<std::uint32_t>(b) << 16); }

// quant::float_to_bf16 for a finite value (round to nearest even on the bits; subnormals kept).
__device__ __forceinline__ std::uint16_t float_to_bf16_bits(float v) {
  const std::uint32_t u = __float_as_uint(v);
  if (v != v) return static_cast<std::uint16_t>((u >> 16) | 0x40);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__global__ void __launch_bounds__(kThreads) merge_low_rank_kernel(std::uint16_t* __restrict__ w, std::int64_t ldw,
                                                                  int n, int k, const float* __restrict__ up,
                                                                  std::int64_t ldu, const float* __restrict__ down,
                                                                  std::int64_t ldd, const int* __restrict__ bounds,
                                                                  const float* __restrict__ coef, int adapters,
                                                                  int* __restrict__ bad) {
  __shared__ double su[kRows][kRankStep];
  __shared__ double sd[kRankStep][kCols];
  const int tx = static_cast<int>(threadIdx.x) % kThreadsX, ty = static_cast<int>(threadIdx.x) / kThreadsX;
  const int row0 = static_cast<int>(blockIdx.y) * kRows, col0 = static_cast<int>(blockIdx.x) * kCols;

  float v[kMicro][kMicro];
#pragma unroll
  for (int i = 0; i < kMicro; ++i) {
    const int r = row0 + ty * kMicro + i;
#pragma unroll
    for (int j = 0; j < kMicro; ++j) {
      const int c = col0 + tx + j * kThreadsX;
      v[i][j] = r < n && c < k ? bf16_bits_to_float(w[r * ldw + c]) : 0.0f;
    }
  }

  for (int a = 0; a < adapters; ++a) {
    const int begin = bounds[a], end = bounds[a + 1];
    double acc[kMicro][kMicro];
#pragma unroll
    for (int i = 0; i < kMicro; ++i) {
#pragma unroll
      for (int j = 0; j < kMicro; ++j) acc[i][j] = 0.0;
    }
    for (int j0 = begin; j0 < end; j0 += kRankStep) {
      const int steps = min(kRankStep, end - j0);
      __syncthreads();  // the previous step's tiles are no longer read
      for (int e = static_cast<int>(threadIdx.x); e < kRows * kRankStep; e += kThreads) {
        const int rr = e / kRankStep, jj = e % kRankStep, r = row0 + rr;
        su[rr][jj] = r < n && jj < steps ? static_cast<double>(up[r * ldu + j0 + jj]) : 0.0;
      }
      for (int e = static_cast<int>(threadIdx.x); e < kRankStep * kCols; e += kThreads) {
        const int jj = e / kCols, cc = e % kCols, c = col0 + cc;
        sd[jj][cc] = c < k && jj < steps ? static_cast<double>(down[(j0 + jj) * ldd + c]) : 0.0;
      }
      __syncthreads();
      for (int jj = 0; jj < steps; ++jj) {
        double d[kMicro];
#pragma unroll
        for (int j = 0; j < kMicro; ++j) d[j] = sd[jj][tx + j * kThreadsX];
#pragma unroll
        for (int i = 0; i < kMicro; ++i) {
          const double u = su[ty * kMicro + i][jj];
#pragma unroll
          for (int j = 0; j < kMicro; ++j) acc[i][j] = __fma_rn(u, d[j], acc[i][j]);
        }
      }
    }
    const float s = coef[a];
#pragma unroll
    for (int i = 0; i < kMicro; ++i) {
#pragma unroll
      for (int j = 0; j < kMicro; ++j) v[i][j] = __fadd_rn(v[i][j], __fmul_rn(s, __double2float_rn(acc[i][j])));
    }
  }

  bool finite = true;
#pragma unroll
  for (int i = 0; i < kMicro; ++i) {
    const int r = row0 + ty * kMicro + i;
#pragma unroll
    for (int j = 0; j < kMicro; ++j) {
      const int c = col0 + tx + j * kThreadsX;
      if (r < n && c < k) {
        finite = finite && isfinite(v[i][j]);
        w[r * ldw + c] = float_to_bf16_bits(v[i][j]);
      }
    }
  }
  if (!finite) atomicExch(bad, 1);
}

// DoRA (see merge_dora_bf16 in lora_merge.h): one CTA per row, thread t owning chunk = ceil(k / threads) columns.
// A row's columns [c0, c0 + kChunk) are kept in registers (kChunk a compile-time instantiation of the chunk, the tail
// padded with zeros that no memory access touches), so every loop over them unrolls; the rank loop of each column
// runs in fp64 like the plain merge's.
constexpr int kDoraMaxChunk = 64;

template <int kChunk>
__global__ void merge_dora_kernel(std::uint16_t* __restrict__ w, std::int64_t ldw, int row0, int n, int k,
                                  const float* __restrict__ up, std::int64_t ldu, const float* __restrict__ down,
                                  std::int64_t ldd, const int* __restrict__ bounds, const float* __restrict__ coef,
                                  const int* __restrict__ dora, const float* __restrict__ strength,
                                  const float* __restrict__ mag, const int* __restrict__ mag_offset, int adapters,
                                  int* __restrict__ bad) {
  __shared__ double s_part[1024];  // one partial per thread (the CTA is at most 1024 threads)
  __shared__ double s_total;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= n) return;
  const int tid = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x);
  const int chunk = (k + threads - 1) / threads;
  const int c0 = tid * chunk;
  const int cols = c0 >= k ? 0 : (k - c0 < chunk ? k - c0 : chunk);
  std::uint16_t* const wr = w + static_cast<std::int64_t>(row) * ldw;
  const float* const ur = up + static_cast<std::int64_t>(row) * ldu;

  float v[kChunk];
#pragma unroll
  for (int i = 0; i < kChunk; ++i) v[i] = i < cols ? bf16_bits_to_float(wr[c0 + i]) : 0.0f;

  for (int a = 0; a < adapters; ++a) {
    const int begin = bounds[a], end = bounds[a + 1];
    if (dora[a] == 0) {
#pragma unroll
      for (int i = 0; i < kChunk; ++i) {
        if (i < cols) {
          double acc = 0.0;
          for (int j = begin; j < end; ++j) {
            const double d = static_cast<double>(down[static_cast<std::int64_t>(j) * ldd + c0 + i]);
            acc = __fma_rn(static_cast<double>(ur[j]), d, acc);
          }
          v[i] = __fadd_rn(v[i], __fmul_rn(coef[a], __double2float_rn(acc)));
        }
      }
      continue;
    }
    float e[kChunk];
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      double acc = 0.0;
      if (i < cols) {
        for (int j = begin; j < end; ++j) {
          const double d = static_cast<double>(down[static_cast<std::int64_t>(j) * ldd + c0 + i]);
          acc = __fma_rn(static_cast<double>(ur[j]), d, acc);
        }
      }
      e[i] = i < cols ? __fadd_rn(v[i], __fmul_rn(coef[a], __double2float_rn(acc))) : 0.0f;
    }
    // The row's squared norm, in the host merge's order: each thread's block ascending, the blocks in ascending thread
    // order. Padding columns hold 0 and add exactly nothing.
    double part = 0.0;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      const double x = static_cast<double>(e[i]);
      part += x * x;
    }
    s_part[tid] = part;
    __syncthreads();
    if (tid == 0) {
      double total = 0.0;
      for (int t = 0; t < threads; ++t) total += s_part[t];
      s_total = total;
    }
    __syncthreads();
    const double norm2 = s_total;
    // The verdict is the same in every thread (it reads the row's reduced norm), so the loop leaves together: no
    // thread may exit while others still meet a barrier. The host merge throws for such a row; the weight stays as it
    // was and the caller discards it.
    if (!(norm2 > 0.0) || !isfinite(norm2)) {
      atomicExch(bad, 1);
      break;
    }
    const float s = __fdiv_rn(mag[mag_offset[a] + row0 + row], __double2float_rn(sqrt(norm2)));
    const float st = strength[a];
    if (st == 1.0f) {
#pragma unroll
      for (int i = 0; i < kChunk; ++i) v[i] = __fmul_rn(s, e[i]);
    } else {
#pragma unroll
      for (int i = 0; i < kChunk; ++i) v[i] = __fadd_rn(v[i], __fmul_rn(st, __fsub_rn(__fmul_rn(s, e[i]), v[i])));
    }
  }

  bool finite = true;
#pragma unroll
  for (int i = 0; i < kChunk; ++i) {
    if (i < cols) {
      finite = finite && isfinite(v[i]);
      wr[c0 + i] = float_to_bf16_bits(v[i]);
    }
  }
  if (!finite) atomicExch(bad, 1);
}

}  // namespace

void merge_low_rank_bf16(__nv_bfloat16* w, std::int64_t ldw, std::int64_t n, std::int64_t k, const float* up,
                         std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds, const float* coef,
                         int adapters, int* bad, cudaStream_t stream) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  if (w == nullptr || up == nullptr || down == nullptr || bounds == nullptr || coef == nullptr || bad == nullptr ||
      n < 0 || k < 0 || adapters < 0 || ldw < k || ldd < k || ldu < 0 || n > kMaxIndex || k > kMaxIndex) {
    throw std::invalid_argument("mi::kernels::lora::merge_low_rank_bf16: bad arguments (n " + std::to_string(n) +
                                ", k " + std::to_string(k) + ", ldw " + std::to_string(ldw) + ", ldu " +
                                std::to_string(ldu) + ", ldd " + std::to_string(ldd) + ", adapters " +
                                std::to_string(adapters) + ")");
  }
  if (n == 0 || k == 0 || adapters == 0) return;
  const dim3 grid(static_cast<unsigned>((k + kCols - 1) / kCols), static_cast<unsigned>((n + kRows - 1) / kRows));
  if (grid.y > 65535) throw std::invalid_argument("mi::kernels::lora::merge_low_rank_bf16: too many rows per call");
  std::uint16_t* const wb = reinterpret_cast<std::uint16_t*>(w);
  merge_low_rank_kernel<<<grid, kThreads, 0, stream>>>(wb, ldw, static_cast<int>(n), static_cast<int>(k), up, ldu, down,
                                                        ldd, bounds, coef, adapters, bad);
  MI_CUDA_CHECK_LAUNCH();
}

void merge_dora_bf16(__nv_bfloat16* w, std::int64_t ldw, int row0, std::int64_t n, std::int64_t k, const float* up,
                     std::int64_t ldu, const float* down, std::int64_t ldd, const int* bounds, const float* coef,
                     const int* dora, const float* strength, const float* mag, const int* mag_offset, int adapters,
                     int threads, int* bad, cudaStream_t stream) {
  constexpr std::int64_t kMaxIndex = 0x7FFFFFFF;
  if (w == nullptr || up == nullptr || down == nullptr || bounds == nullptr || coef == nullptr || dora == nullptr ||
      strength == nullptr || mag == nullptr || mag_offset == nullptr || bad == nullptr || n < 0 || k < 0 ||
      adapters < 0 || ldw < k || ldd < k || ldu < 0 || row0 < 0 || n > kMaxIndex || k > kMaxIndex || threads <= 0 ||
      threads > 1024) {
    throw std::invalid_argument("mi::kernels::lora::merge_dora_bf16: bad arguments (n " + std::to_string(n) +
                                ", k " + std::to_string(k) + ", ldw " + std::to_string(ldw) + ", ldu " +
                                std::to_string(ldu) + ", ldd " + std::to_string(ldd) + ", adapters " +
                                std::to_string(adapters) + ", threads " + std::to_string(threads) + ")");
  }
  if (n == 0 || k == 0 || adapters == 0) return;
  const std::int64_t chunk = (k + threads - 1) / threads;
  if (chunk > kDoraMaxChunk) {
    throw std::invalid_argument("mi::kernels::lora::merge_dora_bf16: k " + std::to_string(k) + " with " +
                                std::to_string(threads) + " threads needs " + std::to_string(chunk) +
                                " columns per thread (at most " + std::to_string(kDoraMaxChunk) + ")");
  }
  if (n > 65535) throw std::invalid_argument("mi::kernels::lora::merge_dora_bf16: too many rows per call");
  std::uint16_t* const wb = reinterpret_cast<std::uint16_t*>(w);
  const dim3 grid(static_cast<unsigned>(n));
  const auto launch = [&](auto kernel) {
    kernel<<<grid, static_cast<unsigned>(threads), 0, stream>>>(wb, ldw, row0, static_cast<int>(n), static_cast<int>(k),
                                                                 up, ldu, down, ldd, bounds, coef, dora, strength, mag,
                                                                 mag_offset, adapters, bad);
  };
  // The chunk is the same for every thread, so the kernel is instantiated for the smallest size that holds it and a
  // row's columns stay in registers (the tail columns are padded, never indexed).
  int size = kDoraMaxChunk;
  for (const int c : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64}) {
    if (c >= chunk) {
      size = c;
      break;
    }
  }
  switch (size) {
    case 1: launch(merge_dora_kernel<1>); break;
    case 2: launch(merge_dora_kernel<2>); break;
    case 3: launch(merge_dora_kernel<3>); break;
    case 4: launch(merge_dora_kernel<4>); break;
    case 6: launch(merge_dora_kernel<6>); break;
    case 8: launch(merge_dora_kernel<8>); break;
    case 12: launch(merge_dora_kernel<12>); break;
    case 16: launch(merge_dora_kernel<16>); break;
    case 24: launch(merge_dora_kernel<24>); break;
    case 32: launch(merge_dora_kernel<32>); break;
    case 48: launch(merge_dora_kernel<48>); break;
    default: launch(merge_dora_kernel<64>); break;
  }
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::lora
