// Exact varlen/GQA attention on Volta: fp16 WMMA with fp32 scores, online softmax and accumulation. Q/K/V stay
// bf16 in global memory; only shared-memory tiles are converted. No quadratic score buffer or hidden allocation.
// A warp owns 16 query rows. The sm_70 accumulator row groups use lane XOR 2/8 (unlike Turing's XOR 1/2);
// coordinates are loaded through WMMA itself, so output stores follow its fragment layout.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <stdexcept>

#include "core/cuda_check.h"
#include "kernels/sm70/bench_env.h"
#include "kernels/sm70/prefetch.h"
#include "kernels/sm70/sm70.h"

namespace mi::kernels::sm70 {
namespace {

namespace wmma = nvcuda::wmma;
constexpr float kLog2e = 1.4426950408889634f;

// Volta has no cp.async, so a tile's global K/V fetch cannot overlap the previous tile's compute except by hinting the
// L2 and letting the loads run ahead (prefetch.h). The fetch is not small next to the work: at D 256 / BN 32 a tile is
// 32 KiB of global traffic against roughly 2,000 cycles of tensor-core work, which is why MI_SM70_ATTN_L2_PREFETCH is
// worth measuring.

struct Params {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  __nv_bfloat16* o = nullptr;
  float* lse = nullptr;
  std::int64_t q_row = 0, q_head = 0;
  std::int64_t k_row = 0, k_head = 0;
  std::int64_t v_row = 0, v_head = 0;
  std::int64_t o_row = 0, o_head = 0;
  const int* cu_q = nullptr;
  const int* cu_k = nullptr;
  int heads = 0, kv_heads = 0, total_q = 0;
  float scale = 1.f;
  bool causal = false;
};

// kPrefetch is a template parameter, not a runtime flag: as a branch, ptxas keeps the prefetch's addressing live on the
// shipped path too (measured: 7 registers per thread more, and a 16-byte spill in the 192-row tile). Compiled
// separately, the off instantiation is the kernel that was measured.
template <int D, int BN, int kBM, bool kPrefetch, bool kStaged = false>
__global__ __launch_bounds__(kBM * 2) void attention_kernel(const Params p) {
  constexpr int kThreads = kBM * 2;
  constexpr int kQStride = D + 8, kVStride = BN + 8;
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  using A = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
  using B = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
  extern __shared__ __align__(32) char storage[];
  __half* qs = reinterpret_cast<__half*>(storage);
  __half* ks = qs + kBM * kQStride;
  __half* vt = ks + BN * kQStride;
  __half* ps = vt + D * kVStride;
  const int tid = threadIdx.x, warp = tid / 32;
  const int batch = blockIdx.y, head = blockIdx.z;
  const int q_start = p.cu_q[batch], k_start = p.cu_k[batch];
  const int len_q = p.cu_q[batch + 1] - q_start, len_k = p.cu_k[batch + 1] - k_start;
  const int row_base = blockIdx.x * kBM;
  if (row_base >= len_q) return;
  const int rows = min(kBM, len_q - row_base);
  const int kv_head = head / (p.heads / p.kv_heads), shift = len_k - len_q;

  // ps is scratch until the first P tile. Encode coordinates into an accumulator fragment once.
  float* coords = reinterpret_cast<float*>(ps);
  for (int i = tid; i < 256; i += kThreads) coords[i] = static_cast<float>(i);
  __syncthreads();
  Acc positions;
  wmma::load_matrix_sync(positions, coords, 16, wmma::mem_row_major);
  int rr[Acc::num_elements], cc[Acc::num_elements];
#pragma unroll
  for (int e = 0; e < Acc::num_elements; ++e) {
    rr[e] = static_cast<int>(positions.x[e]) / 16;
    cc[e] = static_cast<int>(positions.x[e]) % 16;
  }
  for (int i = tid; i < kBM * D; i += kThreads) {
    const int r = i / D, d = i % D;
    qs[r * kQStride + d] = __float2half_rn(r < rows
        ? __bfloat162float(p.q[(q_start + row_base + r) * p.q_row + head * p.q_head + d]) : 0.f);
  }
  __syncthreads();
  Acc o[D / 16];
#pragma unroll
  for (int d = 0; d < D / 16; ++d) wmma::fill_fragment(o[d], 0.f);
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
  const int end = p.causal ? min(len_k, max(0, row_base + rows + shift)) : len_k;
  // The staged fill (kStaged): a Volta fill is an LDG followed by an STS in the same threads, so a fill issued at the top
  // of a tile makes those threads wait for the load before they reach the compute. Parking the loaded rows in registers
  // and deferring the store until after qk, the softmax and pv leaves the load in flight for a whole tile, which is what
  // the DiT's kernel gained 1.30x from. Each operand is BN * D / kThreads elements per thread -- 43 here, 21 packed bf16
  // registers -- and the single K and V slots still hold the tile being computed, so no shared memory is added. The
  // guards on the staging loops are `if constexpr`: a `break` there is a control-flow edge that stops ptxas hoisting the
  // loads, which cost the DiT pipeline 14% when it was unconditional.
  constexpr int kElements = BN * D;
  constexpr int kPairs = (kElements / 2 + kThreads - 1) / kThreads;
  constexpr bool kExactStage = kElements % (2 * kThreads) == 0;
  __nv_bfloat162 rk[kPairs], rv[kPairs];
  auto stage = [&](const __nv_bfloat16* base, std::int64_t row_stride, std::int64_t head_off, int j0, __nv_bfloat162* dst) {
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int e = 2 * (tid + i * kThreads);
      if constexpr (!kExactStage) {
        if (e >= kElements) break;
      }
      const int j = e / D, d = e % D;
      const int token = k_start + j0 + j;
      dst[i] = j0 + j < len_k
          ? *reinterpret_cast<const __nv_bfloat162*>(base + static_cast<std::int64_t>(token) * row_stride + head_off + d)
          : __nv_bfloat162{};
    }
  };
  auto commit = [&] {
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int e = 2 * (tid + i * kThreads);
      if constexpr (!kExactStage) {
        if (e >= kElements) break;
      }
      const int j = e / D, d = e % D;
      *reinterpret_cast<__half2*>(ks + j * kQStride + d) =
          __floats2half2_rn(__bfloat162float(rk[i].x), __bfloat162float(rk[i].y));
      vt[d * kVStride + j] = __float2half_rn(__bfloat162float(rv[i].x));
      vt[(d + 1) * kVStride + j] = __float2half_rn(__bfloat162float(rv[i].y));
    }
  };
  if constexpr (kStaged) {
    if (end > 0) {  // tile zero has nothing to hide behind
      for (int i = tid; i < BN * D; i += kThreads) {
        const int j = i / D, d = i % D, token = k_start + j;
        const bool valid = j < len_k;
        ks[j * kQStride + d] = __float2half_rn(valid ? __bfloat162float(p.k[token * p.k_row + kv_head * p.k_head + d]) : 0.f);
        vt[d * kVStride + j] = __float2half_rn(valid ? __bfloat162float(p.v[token * p.v_row + kv_head * p.v_head + d]) : 0.f);
      }
      __syncthreads();
    }
  }
  for (int j0 = 0; j0 < end; j0 += BN) {
    if constexpr (kStaged) {
      if (j0 + BN < end) {
        stage(p.k, p.k_row, kv_head * p.k_head, j0 + BN, rk);
        stage(p.v, p.v_row, kv_head * p.v_head, j0 + BN, rv);
      }
    } else {
      for (int i = tid; i < BN * D; i += kThreads) {
        const int j = i / D, d = i % D, token = k_start + j0 + j;
        const bool valid = j0 + j < len_k;
        ks[j * kQStride + d] = __float2half_rn(valid ? __bfloat162float(p.k[token * p.k_row + kv_head * p.k_head + d]) : 0.f);
        vt[d * kVStride + j] = __float2half_rn(valid ? __bfloat162float(p.v[token * p.v_row + kv_head * p.v_head + d]) : 0.f);
      }
    }
    if constexpr (kPrefetch) {
      // Pull the next tile's K/V rows into L2 while the QK, softmax and PV phases of this one run: the tile is
      // BN * D * 2 bytes, i.e. one 128-byte line per thread at these tile sizes, so each thread issues at most one
      // hint per pointer and there is no loop to keep live across the barrier.
      constexpr int kLineElems = 128 / static_cast<int>(sizeof(__nv_bfloat16));  // one cache line
      constexpr int kLines = BN * D / kLineElems;                                // the tile is a whole number of them
      static_assert(BN * D % kLineElems == 0);
      static_assert(kLines <= kThreads);  // one line per thread, no loop
      const int next = j0 + BN;
      if (next < end && tid < kLines) {
        const int j = tid * kLineElems / D, d = tid * kLineElems % D;
        if (next + j < len_k) {
          prefetch_l2(p.k + static_cast<std::int64_t>(k_start + next + j) * p.k_row + kv_head * p.k_head + d);
          prefetch_l2(p.v + static_cast<std::int64_t>(k_start + next + j) * p.v_row + kv_head * p.v_head + d);
        }
      }
    }
    __syncthreads();
    Acc s[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) wmma::fill_fragment(s[j], 0.f);
#pragma unroll
    for (int d = 0; d < D; d += 16) {
      A a;
      wmma::load_matrix_sync(a, qs + warp * 16 * kQStride + d, kQStride);
#pragma unroll
      for (int j = 0; j < BN / 16; ++j) {
        B b;
        wmma::load_matrix_sync(b, ks + j * 16 * kQStride + d, kQStride);
        wmma::mma_sync(s[j], a, b, s[j]);
      }
    }
    float mx[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
      for (int e = 0; e < Acc::num_elements; ++e) {
        const int key = j0 + j * 16 + cc[e], row = row_base + warp * 16 + rr[e];
        float value = s[j].x[e] * p.scale;
        if (key >= len_k || (p.causal && key > row + shift)) value = -1e30f;
        s[j].x[e] = value;
        mx[(e & 2) / 2] = fmaxf(mx[(e & 2) / 2], value);
      }
    }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 8));
      mx[r] = fmaxf(mx[r], m[r]);
      alpha[r] = m[r] <= -1e29f ? 0.f : exp2f((m[r] - mx[r]) * kLog2e);
      m[r] = mx[r];
    }
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
      for (int e = 0; e < Acc::num_elements; ++e) {
        const int r = (e & 2) / 2;
        const float value = s[j].x[e] <= -1e29f ? 0.f : exp2f((s[j].x[e] - m[r]) * kLog2e);
        sum[r] += value;
        ps[(warp * 16 + rr[e]) * kVStride + j * 16 + cc[e]] = __float2half_rn(value);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 8);
    }
    // Rescale the output and the running sum only when this tile raised the running max. A tile does that with
    // probability 1/t at tile t, so the expected number of rescales is the harmonic number of the tile count: about six of
    // 387 tiles at 12,377 keys, i.e. 98% of them skip D/16 * Acc::num_elements = 64 multiplies per thread here.
    // alpha is exp2f(0) == 1.f exactly when the max did not move, and a multiply by 1.f is the identity in IEEE
    // arithmetic, so the skip cannot change a result. The vote keeps the whole warp on one path: the max is shared
    // across a row group's lanes, not across the warp.
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
      for (int r = 0; r < 2; ++r) l[r] = l[r] * alpha[r] + sum[r];
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
#pragma unroll
        for (int e = 0; e < Acc::num_elements; ++e) o[d].x[e] *= alpha[(e & 2) / 2];
      }
    } else {
      l[0] += sum[0];
      l[1] += sum[1];
    }
    __syncwarp();  // this warp alone writes and reads its P rows
#pragma unroll
    for (int j = 0; j < BN; j += 16) {
      A a;
      wmma::load_matrix_sync(a, ps + warp * 16 * kVStride + j, kVStride);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B b;
        wmma::load_matrix_sync(b, vt + d * 16 * kVStride + j, kVStride);
        wmma::mma_sync(o[d], a, b, o[d]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int e = 0; e < Acc::num_elements; ++e) {
    const int r = (e & 2) / 2, row = warp * 16 + rr[e];
    if (row < rows) {
      const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        p.o[(q_start + row_base + row) * p.o_row + head * p.o_head + d * 16 + cc[e]] = __float2bfloat16_rn(o[d].x[e] * inv);
      }
      if (cc[e] == 0 && p.lse) p.lse[static_cast<std::int64_t>(head) * p.total_q + q_start + row_base + row] =
          l[r] > 0.f ? m[r] + logf(l[r]) : INFINITY;
    }
  }
}

// Split-D, head_dim 128 only: MI_SM70_ATTN_DIT_SPLITD=1. A warp pair owns one group of 16 query rows and splits the 128 output
// channels between them, so each keeps four of the eight output fragments -- half the accumulator that caps the warp count.
// Sixteen warps of 512 threads then fit in one block at ~130 registers, against twelve warps at 166.
//
// The cost is the QK: the scores do not depend on the output channels, so both warps of a pair compute the same 16x32 tile.
// That is 50% more MMA work in total (QK duplicated, PV split), which this kernel can afford -- it runs at 22% of peak with
// the tensor cores idle most of the time -- and there is no cross-warp reduction, no shared score tile, no extra shared
// memory. P is written by the even warp of each pair and read by both after a barrier: one more barrier per tile than the
// single-warp-per-group kernel.
template <int D, int BN, int kBM>
__global__ __launch_bounds__(kBM * 4) void attention_splitd_kernel(const Params p) {
  constexpr int kThreads = kBM * 4;                      // two warps per 16 rows
  constexpr int kHalf = D / 2;                          // output channels per warp
  constexpr int kQFrag = kHalf / 16;                    // output fragments per warp
  constexpr int kQStride = D + 8, kVStride = BN + 8;
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  using A = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
  using B = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
  extern __shared__ __align__(32) char storage[];
  __half* qs = reinterpret_cast<__half*>(storage);
  __half* ks = qs + kBM * kQStride;
  __half* vt = ks + BN * kQStride;
  __half* ps = vt + D * kVStride;
  const int tid = threadIdx.x, warp = tid / 32;
  const int pair = warp / 2, half = warp % 2;           // 16 rows and half the output channels per warp
  const int batch = blockIdx.y, head = blockIdx.z;
  const int q_start = p.cu_q[batch], k_start = p.cu_k[batch];
  const int len_q = p.cu_q[batch + 1] - q_start, len_k = p.cu_k[batch + 1] - k_start;
  const int row_base = blockIdx.x * kBM;
  if (row_base >= len_q) return;
  const int rows = min(kBM, len_q - row_base);
  const int kv_head = head / (p.heads / p.kv_heads), shift = len_k - len_q;

  float* coords = reinterpret_cast<float*>(ps);
  for (int i = tid; i < 256; i += kThreads) coords[i] = static_cast<float>(i);
  __syncthreads();
  Acc positions;
  wmma::load_matrix_sync(positions, coords, 16, wmma::mem_row_major);
  int rr[Acc::num_elements], cc[Acc::num_elements];
#pragma unroll
  for (int e = 0; e < Acc::num_elements; ++e) {
    rr[e] = static_cast<int>(positions.x[e]) / 16;
    cc[e] = static_cast<int>(positions.x[e]) % 16;
  }
  for (int i = tid; i < kBM * D; i += kThreads) {
    const int r = i / D, d = i % D;
    qs[r * kQStride + d] = __float2half_rn(r < rows
        ? __bfloat162float(p.q[(q_start + row_base + r) * p.q_row + head * p.q_head + d]) : 0.f);
  }
  __syncthreads();
  Acc o[kQFrag];
#pragma unroll
  for (int d = 0; d < kQFrag; ++d) wmma::fill_fragment(o[d], 0.f);
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
  const int end = p.causal ? min(len_k, max(0, row_base + rows + shift)) : len_k;
  for (int j0 = 0; j0 < end; j0 += BN) {
    for (int i = tid; i < BN * D; i += kThreads) {
      const int j = i / D, d = i % D, token = k_start + j0 + j;
      const bool valid = j0 + j < len_k;
      ks[j * kQStride + d] = __float2half_rn(valid ? __bfloat162float(p.k[token * p.k_row + kv_head * p.k_head + d]) : 0.f);
      vt[d * kVStride + j] = __float2half_rn(valid ? __bfloat162float(p.v[token * p.v_row + kv_head * p.v_head + d]) : 0.f);
    }
    __syncthreads();
    // Both warps of the pair compute the full score tile: it depends on all D channels of Q and K, not on the output split.
    Acc s[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) wmma::fill_fragment(s[j], 0.f);
#pragma unroll
    for (int d = 0; d < D; d += 16) {
      A a;
      wmma::load_matrix_sync(a, qs + pair * 16 * kQStride + d, kQStride);
#pragma unroll
      for (int j = 0; j < BN / 16; ++j) {
        B b;
        wmma::load_matrix_sync(b, ks + j * 16 * kQStride + d, kQStride);
        wmma::mma_sync(s[j], a, b, s[j]);
      }
    }
    float mx[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
      for (int e = 0; e < Acc::num_elements; ++e) {
        const int key = j0 + j * 16 + cc[e], row = row_base + pair * 16 + rr[e];
        float value = s[j].x[e] * p.scale;
        if (key >= len_k || (p.causal && key > row + shift)) value = -1e30f;
        s[j].x[e] = value;
        mx[(e & 2) / 2] = fmaxf(mx[(e & 2) / 2], value);
      }
    }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 8));
      mx[r] = fmaxf(mx[r], m[r]);
      alpha[r] = m[r] <= -1e29f ? 0.f : exp2f((m[r] - mx[r]) * kLog2e);
      m[r] = mx[r];
    }
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
      for (int e = 0; e < Acc::num_elements; ++e) {
        const int r = (e & 2) / 2;
        const float value = s[j].x[e] <= -1e29f ? 0.f : exp2f((s[j].x[e] - m[r]) * kLog2e);
        sum[r] += value;
        // One writer per pair: both halves would store identical values, which is a race the memory model does not bless.
        if (half == 0) ps[(pair * 16 + rr[e]) * kVStride + j * 16 + cc[e]] = __float2half_rn(value);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 8);
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
      for (int r = 0; r < 2; ++r) l[r] = l[r] * alpha[r] + sum[r];
#pragma unroll
      for (int d = 0; d < kQFrag; ++d) {
#pragma unroll
        for (int e = 0; e < Acc::num_elements; ++e) o[d].x[e] *= alpha[(e & 2) / 2];
      }
    } else {
      l[0] += sum[0];
      l[1] += sum[1];
    }
    __syncthreads();  // P is visible to the odd warp of the pair, and this tile's K/V reads are done
#pragma unroll
    for (int j = 0; j < BN; j += 16) {
      A a;
      wmma::load_matrix_sync(a, ps + pair * 16 * kVStride + j, kVStride);
#pragma unroll
      for (int d = 0; d < kQFrag; ++d) {
        B b;
        wmma::load_matrix_sync(b, vt + (half * kHalf + d * 16) * kVStride + j, kVStride);
        wmma::mma_sync(o[d], a, b, o[d]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int e = 0; e < Acc::num_elements; ++e) {
    const int r = (e & 2) / 2, row = pair * 16 + rr[e];
    if (row < rows) {
      const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
#pragma unroll
      for (int d = 0; d < kQFrag; ++d) {
        p.o[(q_start + row_base + row) * p.o_row + head * p.o_head + half * kHalf + d * 16 + cc[e]] =
            __float2bfloat16_rn(o[d].x[e] * inv);
      }
      if (half == 0 && cc[e] == 0 && p.lse)
        p.lse[static_cast<std::int64_t>(head) * p.total_q + q_start + row_base + row] =
            l[r] > 0.f ? m[r] + logf(l[r]) : INFINITY;
    }
  }
}

// The two-tile pipeline, head_dim 128 only: MI_SM70_ATTN_DIT_PIPE=1. The single-tile kernel above spends every tile in a
// chain of QK -> softmax -> PV with one fill in front of it, and at 22% of peak the SM has nothing else to issue while it
// waits. Here the work of tile t overlaps the work of its neighbours: the K the QK of t+1 needs was filled an iteration
// earlier, so that QK issues its MMAs and then tile t's softmax runs its ALU on the other score set; the fills of K(t+2)
// and V(t+1) are issued before any of it and land before the single barrier at the end of the tile. K therefore holds
// three slots (t, t+1, filling t+2) and V two, since V(t+1) is only read by PV(t+1).
//
// It is a separate kernel rather than a mode inside the one above, for the same reason the prefetch is a second
// instantiation: the kernel that was measured must not change shape underneath the numbers taken from it.
template <int D, int BN, int kBM, int kKSlots = 3, int kVSlots = 2>
__global__ __launch_bounds__(kBM * 2) void attention_pipe_kernel(const Params p) {
  constexpr int kThreads = kBM * 2;
  constexpr int kQStride = D + 8, kVStride = BN + 8;
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  using A = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
  using B = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
  extern __shared__ __align__(32) char storage[];
  __half* qs = reinterpret_cast<__half*>(storage);
  __half* ks = qs + kBM * kQStride;                 // kKSlots * BN * kQStride
  __half* vt = ks + kKSlots * BN * kQStride;       // kVSlots * D * kVStride
  __half* ps = vt + kVSlots * D * kVStride;        // kBM * kVStride
  const int tid = threadIdx.x, warp = tid / 32;
  const int batch = blockIdx.y, head = blockIdx.z;
  const int q_start = p.cu_q[batch], k_start = p.cu_k[batch];
  const int len_q = p.cu_q[batch + 1] - q_start, len_k = p.cu_k[batch + 1] - k_start;
  const int row_base = blockIdx.x * kBM;
  if (row_base >= len_q) return;
  const int rows = min(kBM, len_q - row_base);
  const int kv_head = head / (p.heads / p.kv_heads), shift = len_k - len_q;

  // ps is scratch until the first P tile. Encode coordinates into an accumulator fragment once.
  float* coords = reinterpret_cast<float*>(ps);
  for (int i = tid; i < 256; i += kThreads) coords[i] = static_cast<float>(i);
  __syncthreads();
  Acc positions;
  wmma::load_matrix_sync(positions, coords, 16, wmma::mem_row_major);
  int rr[Acc::num_elements], cc[Acc::num_elements];
#pragma unroll
  for (int e = 0; e < Acc::num_elements; ++e) {
    rr[e] = static_cast<int>(positions.x[e]) / 16;
    cc[e] = static_cast<int>(positions.x[e]) % 16;
  }
  for (int i = tid; i < kBM * D; i += kThreads) {
    const int r = i / D, d = i % D;
    qs[r * kQStride + d] = __float2half_rn(r < rows
        ? __bfloat162float(p.q[(q_start + row_base + r) * p.q_row + head * p.q_head + d]) : 0.f);
  }
  __syncthreads();

  auto fill_k = [&](int slot, int j0) {
    __half* dst = ks + slot * BN * kQStride;
    for (int i = tid; i < BN * D; i += kThreads) {
      const int j = i / D, d = i % D, token = k_start + j0 + j;
      dst[j * kQStride + d] = __float2half_rn(j0 + j < len_k
          ? __bfloat162float(p.k[token * p.k_row + kv_head * p.k_head + d]) : 0.f);
    }
  };
  auto fill_v = [&](int slot, int j0) {
    __half* dst = vt + slot * D * kVStride;
    for (int i = tid; i < BN * D; i += kThreads) {
      const int j = i / D, d = i % D, token = k_start + j0 + j;
      dst[d * kVStride + j] = __float2half_rn(j0 + j < len_k
          ? __bfloat162float(p.v[token * p.v_row + kv_head * p.v_head + d]) : 0.f);
    }
  };
  // The fills above are LDG-then-STS in the same threads, so issuing one early makes those threads wait on the spot: that
  // is why the first version of this kernel was 14% slower than the tile without it. The load has to be parked in registers
  // and the store deferred past the tile's compute for there to be anything to overlap. Eight packed bf16 pairs per thread
  // per operand, i.e. 16 registers, which is affordable at one block.
  // Ceil, not divide: 160 rows is 320 threads, and BN * D / 2 is 2048 pairs, which does not divide by 320. Where it does
  // divide -- every tile of 128 rows or more at these widths -- the tail guard is compiled out rather than predicated: a
  // `break` inside these unrolled loops is a control-flow edge, and ptxas cannot hoist the eight loads above it, which cost
  // 14% on the 128-row tile when the guard was unconditional.
  constexpr int kElements = BN * D;
  constexpr int kPairs = (kElements / 2 + kThreads - 1) / kThreads;
  constexpr bool kExactStage = kElements % (2 * kThreads) == 0;
  __nv_bfloat162 rk[kPairs], rv[kPairs];
  auto stage = [&](const __nv_bfloat16* base, std::int64_t row_stride, std::int64_t head_off, int j0, __nv_bfloat162* dst) {
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int e = 2 * (tid + i * kThreads);
      if constexpr (!kExactStage) {
        if (e >= kElements) break;
      }
      const int j = e / D, d = e % D;
      const int token = k_start + j0 + j;
      dst[i] = j0 + j < len_k
          ? *reinterpret_cast<const __nv_bfloat162*>(base + static_cast<std::int64_t>(token) * row_stride + head_off + d)
          : __nv_bfloat162{};
    }
  };
  auto commit_k = [&](int slot) {
    __half* dst = ks + slot * BN * kQStride;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int e = 2 * (tid + i * kThreads);
      if constexpr (!kExactStage) {
        if (e >= kElements) break;
      }
      const int j = e / D, d = e % D;
      *reinterpret_cast<__half2*>(dst + j * kQStride + d) =
          __floats2half2_rn(__bfloat162float(rk[i].x), __bfloat162float(rk[i].y));
    }
  };
  auto commit_v = [&](int slot) {
    __half* dst = vt + slot * D * kVStride;
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int e = 2 * (tid + i * kThreads);
      if constexpr (!kExactStage) {
        if (e >= kElements) break;
      }
      const int j = e / D, d = e % D;
      dst[d * kVStride + j] = __float2half_rn(__bfloat162float(rv[i].x));
      dst[(d + 1) * kVStride + j] = __float2half_rn(__bfloat162float(rv[i].y));
    }
  };
  // One score set per tile in flight: QK writes the set of the tile it computes.
  auto qk = [&](Acc (&s)[BN / 16], int slot) {
    const __half* src = ks + slot * BN * kQStride;
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) wmma::fill_fragment(s[j], 0.f);
#pragma unroll
    for (int d = 0; d < D; d += 16) {
      A a;
      wmma::load_matrix_sync(a, qs + warp * 16 * kQStride + d, kQStride);
#pragma unroll
      for (int j = 0; j < BN / 16; ++j) {
        B b;
        wmma::load_matrix_sync(b, src + j * 16 * kQStride + d, kQStride);
        wmma::mma_sync(s[j], a, b, s[j]);
      }
    }
  };
  Acc o[D / 16];
#pragma unroll
  for (int d = 0; d < D / 16; ++d) wmma::fill_fragment(o[d], 0.f);
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
  const int end = p.causal ? min(len_k, max(0, row_base + rows + shift)) : len_k;
  const int ntiles = (end + BN - 1) / BN;

  // softmax of one tile: masks, the running max, P into ps, the running sum and the output rescale.
  auto softmax_tile = [&](Acc (&s)[BN / 16], int j0) {
    float mx[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
      for (int e = 0; e < Acc::num_elements; ++e) {
        const int key = j0 + j * 16 + cc[e], row = row_base + warp * 16 + rr[e];
        float value = s[j].x[e] * p.scale;
        if (key >= len_k || (p.causal && key > row + shift)) value = -1e30f;
        s[j].x[e] = value;
        mx[(e & 2) / 2] = fmaxf(mx[(e & 2) / 2], value);
      }
    }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 8));
      mx[r] = fmaxf(mx[r], m[r]);
      alpha[r] = m[r] <= -1e29f ? 0.f : exp2f((m[r] - mx[r]) * kLog2e);
      m[r] = mx[r];
    }
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
      for (int e = 0; e < Acc::num_elements; ++e) {
        const int r = (e & 2) / 2;
        const float value = s[j].x[e] <= -1e29f ? 0.f : exp2f((s[j].x[e] - m[r]) * kLog2e);
        sum[r] += value;
        ps[(warp * 16 + rr[e]) * kVStride + j * 16 + cc[e]] = __float2half_rn(value);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 8);
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
      for (int r = 0; r < 2; ++r) l[r] = l[r] * alpha[r] + sum[r];
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
#pragma unroll
        for (int e = 0; e < Acc::num_elements; ++e) o[d].x[e] *= alpha[(e & 2) / 2];
      }
    } else {
      l[0] += sum[0];
      l[1] += sum[1];
    }
  };
  auto pv = [&](int slot) {
    const __half* src = vt + slot * D * kVStride;
    __syncwarp();  // this warp alone writes and reads its P rows
#pragma unroll
    for (int j = 0; j < BN; j += 16) {
      A a;
      wmma::load_matrix_sync(a, ps + warp * 16 * kVStride + j, kVStride);
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        B b;
        wmma::load_matrix_sync(b, src + d * 16 * kVStride + j, kVStride);
        wmma::mma_sync(o[d], a, b, o[d]);
      }
    }
  };

  // Two score sets, named rather than indexed: an array of fragments subscripted by a runtime parity lands in local memory
  // (it cost 128 bytes of spill per thread), so the loop is unrolled in pairs and the parity is a compile-time choice.
  Acc s0[BN / 16], s1[BN / 16];
  auto tile = [&](Acc (&cur)[BN / 16], Acc (&nxt)[BN / 16], int t) {
    const int j0 = t * BN;
    // Issue the next fills' loads into registers, then do this tile's work, then store: the loads are in flight for the
    // whole of qk + softmax + pv rather than for the handful of cycles before the barrier.
    if (t + 1 < ntiles) stage(p.v, p.v_row, kv_head * p.v_head, j0 + BN, rv);
    if (t + 2 < ntiles) stage(p.k, p.k_row, kv_head * p.k_head, j0 + 2 * BN, rk);
    if (t + 1 < ntiles) qk(nxt, (t + 1) % kKSlots);
    softmax_tile(cur, j0);
    pv(t % kVSlots);
    __syncthreads();  // this tile's reads are done, so the slots about to be written are free
    if (t + 1 < ntiles) commit_v((t + 1) % kVSlots);
    if (t + 2 < ntiles) commit_k((t + 2) % kKSlots);
    __syncthreads();  // and the stores are visible to the next iteration's qk and pv
  };
  int t = 0;
  if (ntiles > 0) {
    fill_k(0, 0);
    fill_v(0, 0);
    __syncthreads();
    if (ntiles > 1) fill_k(1, BN);
    __syncthreads();
    qk(s0, 0);
  }
  for (; t + 1 < ntiles; t += 2) {
    tile(s0, s1, t);
    tile(s1, s0, t + 1);
  }
  if (t < ntiles) tile(s0, s1, t);
#pragma unroll
  for (int e = 0; e < Acc::num_elements; ++e) {
    const int r = (e & 2) / 2, row = warp * 16 + rr[e];
    if (row < rows) {
      const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
#pragma unroll
      for (int d = 0; d < D / 16; ++d) {
        p.o[(q_start + row_base + row) * p.o_row + head * p.o_head + d * 16 + cc[e]] = __float2bfloat16_rn(o[d].x[e] * inv);
      }
      if (cc[e] == 0 && p.lse) p.lse[static_cast<std::int64_t>(head) * p.total_q + q_start + row_base + row] =
          l[r] > 0.f ? m[r] + logf(l[r]) : INFINITY;
    }
  }
}

// The pipeline's shared memory: Q rows, three K slots, two V slots and the padded P tile.
template <int kKSlots = 3, int kVSlots = 2>
constexpr int smem_bytes_pipe(int D, int BN, int kBM) {
  return ((kBM + kKSlots * BN) * (D + 8) + (kVSlots * D + kBM) * (BN + 8)) * static_cast<int>(sizeof(__half));
}

// The dynamic shared memory of one tile: Q rows, the K tile, the transposed V tile and the padded P tile.
constexpr int smem_bytes(int D, int BN, int kBM) {
  return ((kBM + BN) * (D + 8) + (D + kBM) * (BN + 8)) * static_cast<int>(sizeof(__half));
}

// The same tile as `launch` below, with the fill staged through registers instead of issued in front of the compute.
template <int D, int BN, int kBM, bool kStaged>
void launch_staged(const Params& p, int max_seqlen, int batch, cudaStream_t stream) {
  constexpr int kThreads = kBM * 2;
  constexpr int bytes = smem_bytes(D, BN, kBM);
  static_assert(bytes <= 96 * 1024);
  auto kernel = &attention_kernel<D, BN, kBM, false, kStaged>;
  set_max_dynamic_smem<bytes>(kernel);
  const dim3 grid(static_cast<unsigned>((max_seqlen + kBM - 1) / kBM), static_cast<unsigned>(batch),
                  static_cast<unsigned>(p.heads));
  kernel<<<grid, kThreads, bytes, stream>>>(p);
  MI_CUDA_CHECK_LAUNCH();
}

template <int D, int BN, int kBM>
void launch(const Params& p, int max_seqlen, int batch, bool prefetch, cudaStream_t stream) {
  constexpr int kThreads = kBM * 2;
  constexpr int bytes = smem_bytes(D, BN, kBM);
  static_assert(bytes <= 96 * 1024);
  auto kernel = prefetch ? &attention_kernel<D, BN, kBM, true> : &attention_kernel<D, BN, kBM, false>;
  set_max_dynamic_smem<bytes>(kernel);
  const dim3 grid(static_cast<unsigned>((max_seqlen + kBM - 1) / kBM), static_cast<unsigned>(batch),
                  static_cast<unsigned>(p.heads));
  kernel<<<grid, kThreads, bytes, stream>>>(p);
  MI_CUDA_CHECK_LAUNCH();
}

// MI_SM70_ATTN_DIT_SPLITD=1 runs the head_dim-128 kernel with the output split across a warp pair: 128 rows, 16 warps.
bool dit_splitd() {
  static const bool on = bench::is("MI_SM70_ATTN_DIT_SPLITD", "1");
  return on;
}

void launch_splitd(const Params& p, int max_seqlen, int batch, cudaStream_t stream) {
  constexpr int kBM = 128, BN = 32;
  constexpr int bytes = smem_bytes(128, BN, kBM);
  auto kernel = &attention_splitd_kernel<128, BN, kBM>;
  set_max_dynamic_smem<bytes>(kernel);
  const dim3 grid(static_cast<unsigned>((max_seqlen + kBM - 1) / kBM), static_cast<unsigned>(batch),
                  static_cast<unsigned>(p.heads));
  kernel<<<grid, kBM * 4, bytes, stream>>>(p);
  MI_CUDA_CHECK_LAUNCH();
}

// MI_SM70_ATTN_DIT_PIPE runs the head_dim-128 kernel as the two-tile pipeline above instead of the single-tile loop: 128
// rows (three K slots and two V slots) for =1, or 160 rows (two and two) for =160, which trades two warps for the smaller
// K/V re-read that a taller tile buys. 176 rows does not fit shared memory at two slots and 192 does not fit registers.
enum class PipeRows { kOff, k128, k160 };
PipeRows dit_pipe_rows() {
  static const PipeRows rows = [] {
    if (bench::is("MI_SM70_ATTN_DIT_PIPE", "1")) return PipeRows::k128;
    if (bench::is("MI_SM70_ATTN_DIT_PIPE", "160")) return PipeRows::k160;
    return PipeRows::kOff;
  }();
  return rows;
}

template <int kBM, int kKSlots, int kVSlots>
void launch_pipe(const Params& p, int max_seqlen, int batch, cudaStream_t stream) {
  constexpr int kBN = 32;
  constexpr int bytes = smem_bytes_pipe<kKSlots, kVSlots>(128, kBN, kBM);
  static_assert(bytes <= 96 * 1024);
  auto kernel = &attention_pipe_kernel<128, kBN, kBM, kKSlots, kVSlots>;
  set_max_dynamic_smem<bytes>(kernel);
  const dim3 grid(static_cast<unsigned>((max_seqlen + kBM - 1) / kBM), static_cast<unsigned>(batch),
                  static_cast<unsigned>(p.heads));
  kernel<<<grid, kBM * 2, bytes, stream>>>(p);
  MI_CUDA_CHECK_LAUNCH();
}

bool head_dim_supported(int d) { return d == 128 || d == 256; }

// The head_dim-256 tile is six warps (96 query rows) unless MI_SM70_ATTN_TE_ROWS=64 asks for the four-warp tile it was
// first shipped as; once per process, like the INT8 knobs (bench_env.h). 96 rows measured 1.43x on a V100 over the three
// long-prompt shapes (docs/sm70.md).
// MI_SM70_ATTN_TE_STAGED=1 stages the head_dim-256 fill through registers: the load is issued a tile early and the store
// deferred past the compute, which is the change that returned 1.30x on the DiT's kernel. This one is fill-bound at 1.31:1
// (32 KiB of K/V against 3,072 cycles of MMA in a 96-row tile), so it is the same problem; it is off by default until it
// has been measured.
bool te_staged() {
  static const bool on = bench::is("MI_SM70_ATTN_TE_STAGED", "1");
  return on;
}

bool te_rows_wide() {
  static const bool narrow = bench::is("MI_SM70_ATTN_TE_ROWS", "64");
  return !narrow;
}

// The head_dim-128 tile's query rows (MI_SM70_ATTN_DIT_ROWS): 192 whenever the sequence is long enough to reuse the K/V
// it re-reads, 128 below that, and 64 to ask for the tile that fits two CTAs on an SM. The 64-row tile is the occupancy
// experiment: 128 threads and 40 KiB of shared memory, so two blocks of four warps run independently where the 192-row
// block runs twelve warps behind one barrier, at the cost of re-reading the head's K/V three times.
enum class DitRows { kAuto, k64, k96, k96x16, k128, k192 };
DitRows dit_rows() {
  static const DitRows rows = [] {
    if (bench::is("MI_SM70_ATTN_DIT_ROWS", "64")) return DitRows::k64;
    if (bench::is("MI_SM70_ATTN_DIT_ROWS", "96")) return DitRows::k96;
    if (bench::is("MI_SM70_ATTN_DIT_ROWS", "96x16")) return DitRows::k96x16;
    if (bench::is("MI_SM70_ATTN_DIT_ROWS", "128")) return DitRows::k128;
    if (bench::is("MI_SM70_ATTN_DIT_ROWS", "192")) return DitRows::k192;
    return DitRows::kAuto;
  }();
  return rows;
}

}  // namespace

void flash_fwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out, const Tensor& cu_seqlens_q,
               const Tensor& cu_seqlens_k, int max_seqlen, bool causal, float scale, void* workspace,
               std::size_t workspace_bytes, cudaStream_t stream) {
  const std::int64_t total_q = q.dim(0);
  if (total_q == 0) return;
  const std::int64_t heads = q.dim(1);
  const std::int64_t head_dim = q.dim(2);
  const std::int64_t kv_heads = k.dim(1);
  if (!head_dim_supported(static_cast<int>(head_dim))) {
    throw std::invalid_argument("sm70::flash_fwd: head_dim must be 128 or 256");
  }
  if ((head_dim == 128 && causal) || (head_dim == 256 && !causal)) {
    throw std::invalid_argument("sm70::flash_fwd: head_dim 128 is non-causal, 256 is causal");
  }
  if (workspace_bytes < static_cast<std::size_t>(total_q) * heads * sizeof(float)) {
    throw std::invalid_argument("sm70::flash_fwd: workspace too small for the log-sum-exp");
  }

  Params p;
  p.q = static_cast<const __nv_bfloat16*>(q.data);
  p.k = static_cast<const __nv_bfloat16*>(k.data);
  p.v = static_cast<const __nv_bfloat16*>(v.data);
  p.o = static_cast<__nv_bfloat16*>(out.data);
  p.lse = static_cast<float*>(workspace);
  p.q_row = q.stride[0];
  p.q_head = q.stride[1];
  p.k_row = k.stride[0];
  p.k_head = k.stride[1];
  p.v_row = v.stride[0];
  p.v_head = v.stride[1];
  p.o_row = out.stride[0];
  p.o_head = out.stride[1];
  p.cu_q = cu_seqlens_q.ptr<int>();
  p.cu_k = cu_seqlens_k.ptr<int>();
  p.heads = static_cast<int>(heads);
  p.kv_heads = static_cast<int>(kv_heads);
  p.total_q = static_cast<int>(total_q);
  p.scale = scale;
  p.causal = causal;
  const int batch = static_cast<int>(cu_seqlens_q.dim(0) - 1);

  // The next K/V tile is hinted into L2 from inside the kernel (prefetch.h), the only overlap Volta offers without
  // cp.async, so that is the default; MI_SM70_ATTN_L2_PREFETCH=0 turns it off and gets back the kernel without the hint.
  // Read once per process like the other knobs (bench_env.h).
  static const bool prefetch = !bench::is("MI_SM70_ATTN_L2_PREFETCH", "0");
  if (head_dim == 128 && dit_splitd()) {
    launch_splitd(p, max_seqlen, batch, stream);
  } else if (head_dim == 128 && dit_pipe_rows() == PipeRows::k128) {
    launch_pipe<128, 3, 2>(p, max_seqlen, batch, stream);
  } else if (head_dim == 128 && dit_pipe_rows() == PipeRows::k160) {
    launch_pipe<160, 2, 2>(p, max_seqlen, batch, stream);
  } else if (head_dim == 128) {
    const DitRows rows = dit_rows();
    const bool long_enough = max_seqlen >= 1024;
    if (rows == DitRows::k64) launch<128, 32, 64>(p, max_seqlen, batch, prefetch, stream);
    else if (rows == DitRows::k96) launch<128, 32, 96>(p, max_seqlen, batch, prefetch, stream);
    // 96 rows with a 16-key tile is the second configuration that fits two blocks per SM, and the only one that needs no
    // register work: 166 of the 170 the register file allows. It halves the K/V tile, so it doubles the barriers and the
    // rescales of the output accumulator per prompt.
    else if (rows == DitRows::k96x16) launch<128, 16, 96>(p, max_seqlen, batch, prefetch, stream);
    else if (rows == DitRows::k128 || (!long_enough && rows == DitRows::kAuto))
      launch<128, 32, 128>(p, max_seqlen, batch, prefetch, stream);
    else launch<128, 32, 192>(p, max_seqlen, batch, prefetch, stream);
  } else if (te_rows_wide()) {
    // Six warps instead of four at 95,744 of Volta's 98,304 bytes of shared memory, and a third less K/V re-read per
    // query row: 1.43x on the text encoder's long prompts, so this is the default and four warps is the fallback.
    if (te_staged()) launch_staged<256, 32, 96, true>(p, max_seqlen, batch, stream);
    else launch<256, 32, 96>(p, max_seqlen, batch, prefetch, stream);
  } else {
    if (te_staged()) launch_staged<256, 32, 64, true>(p, max_seqlen, batch, stream);
    else launch<256, 32, 64>(p, max_seqlen, batch, prefetch, stream);
  }
}

namespace {

// The four attention tiles the dispatcher above can pick, for GpuSm70Resources.
void append_attention_facts(std::vector<KernelFacts>& out) {
  const auto add = [&out](const char* name, const void* kernel, int threads, int bytes) {
    cudaFuncAttributes a{};
    MI_CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
    out.push_back({name, threads, a.numRegs, static_cast<int>(a.localSizeBytes), bytes});
  };
  add("attn D128 192x32", reinterpret_cast<const void*>(&attention_kernel<128, 32, 192, false>), 192 * 2,
      smem_bytes(128, 32, 192));
  add("attn D128 128x32", reinterpret_cast<const void*>(&attention_kernel<128, 32, 128, false>), 128 * 2,
      smem_bytes(128, 32, 128));
  add("attn D256 96x32", reinterpret_cast<const void*>(&attention_kernel<256, 32, 96, false>), 96 * 2,
      smem_bytes(256, 32, 96));
  add("attn D256 64x32", reinterpret_cast<const void*>(&attention_kernel<256, 32, 64, false>), 64 * 2,
      smem_bytes(256, 32, 64));
  // The hinting instantiations, which is what the shipped default launches; the four above are MI_SM70_ATTN_L2_PREFETCH=0.
  add("attn D128 64x32", reinterpret_cast<const void*>(&attention_kernel<128, 32, 64, false>), 64 * 2,
      smem_bytes(128, 32, 64));
  add("attn D128 96x32", reinterpret_cast<const void*>(&attention_kernel<128, 32, 96, false>), 96 * 2,
      smem_bytes(128, 32, 96));
  add("attn D128 192x32 pf", reinterpret_cast<const void*>(&attention_kernel<128, 32, 192, true>), 192 * 2,
      smem_bytes(128, 32, 192));
  add("attn D128 96x32 pf", reinterpret_cast<const void*>(&attention_kernel<128, 32, 96, true>), 96 * 2,
      smem_bytes(128, 32, 96));
  add("attn D128 96x16", reinterpret_cast<const void*>(&attention_kernel<128, 16, 96, false>), 96 * 2,
      smem_bytes(128, 16, 96));
  add("attn D128 96x16 pf", reinterpret_cast<const void*>(&attention_kernel<128, 16, 96, true>), 96 * 2,
      smem_bytes(128, 16, 96));
  add("attn D128 128x32 pipe", reinterpret_cast<const void*>(&attention_pipe_kernel<128, 32, 128, 3, 2>), 128 * 2,
      smem_bytes_pipe<3, 2>(128, 32, 128));
  add("attn D128 160x32 pipe", reinterpret_cast<const void*>(&attention_pipe_kernel<128, 32, 160, 2, 2>), 160 * 2,
      smem_bytes_pipe<2, 2>(128, 32, 160));
  add("attn D128 128x32 splitd", reinterpret_cast<const void*>(&attention_splitd_kernel<128, 32, 128>), 128 * 4,
      smem_bytes(128, 32, 128));
  add("attn D256 96x32 staged", reinterpret_cast<const void*>(&attention_kernel<256, 32, 96, false, true>), 96 * 2,
      smem_bytes(256, 32, 96));
  add("attn D256 64x32 staged", reinterpret_cast<const void*>(&attention_kernel<256, 32, 64, false, true>), 64 * 2,
      smem_bytes(256, 32, 64));
  add("attn D128 64x32 pf", reinterpret_cast<const void*>(&attention_kernel<128, 32, 64, true>), 64 * 2,
      smem_bytes(128, 32, 64));
  add("attn D128 128x32 pf", reinterpret_cast<const void*>(&attention_kernel<128, 32, 128, true>), 128 * 2,
      smem_bytes(128, 32, 128));
  add("attn D256 96x32 pf", reinterpret_cast<const void*>(&attention_kernel<256, 32, 96, true>), 96 * 2,
      smem_bytes(256, 32, 96));
  add("attn D256 64x32 pf", reinterpret_cast<const void*>(&attention_kernel<256, 32, 64, true>), 64 * 2,
      smem_bytes(256, 32, 64));
}

}  // namespace

std::vector<KernelFacts> attention_kernel_facts() {
  std::vector<KernelFacts> out;
  if (!volta()) return out;
  append_attention_facts(out);
  return out;
}

}  // namespace mi::kernels::sm70
