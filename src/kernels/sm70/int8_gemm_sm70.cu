// Volta INT8 ConvRot GEMMs: fp16 tensor-core partials, exact int32 sums and the existing quant epilogues.
#include "kernels/sm70/prefetch.h"
#include "kernels/sm70/sm70.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cuda_fp16.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernels/quant/int8_gemm_impl.cuh"
#include "kernels/static_memory.h"
#include "kernels/sm70/banded_tile.h"
#include "kernels/sm70/bench_env.h"

// Set by cmake/modules/sm70.cmake from MOSSINFER_SM70_WIDE (on in a Volta build): the 16-warp mainloop below.
#ifndef MOSSINFER_SM70_WIDE
#define MOSSINFER_SM70_WIDE 0
#endif

namespace mi::kernels::sm70 {
namespace qd = quant::detail;

namespace {

// The SiTU factor tables of the quantized epilogue: the sm_80 tables (int8_gemm_situ.cu) are filled by a kernel built for
// sm_80+ only, so the sm_70 path keeps its own 256 KiB copy, filled once per device by a kernel built for 70. The
// factors are the same functions, so a lookup is bit-identical to the sm_80 table's value.
constexpr int kBf16Values = 1 << 16;
__device__ std::uint16_t g_situ_gate[kBf16Values];
__device__ std::uint16_t g_situ_hidden[kBf16Values];
static_assert(sizeof(g_situ_gate) + sizeof(g_situ_hidden) == mi::kernels::kSituFactorTableBytes,
              "the planner ledger counts one SiTU table pair");

__global__ void situ_tables_sm70_kernel() {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const float x = __uint_as_float(static_cast<std::uint32_t>(i) << 16);
  g_situ_gate[i] = __bfloat16_as_ushort(__float2bfloat16_rn(qd::situ_gate_factor(x)));
  g_situ_hidden[i] = __bfloat16_as_ushort(__float2bfloat16_rn(qd::situ_hidden_factor(x)));
}

// Fill once per device (see quant::detail::situ_factor_tables; the same lock and capture handling).
qd::SituFactorTables situ_tables(cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  struct Device {
    std::atomic<bool> filled{false};
    std::atomic<const std::uint16_t*> gate{nullptr}, hidden{nullptr};
  };
  static Device devices[kMaxDevices];
  static std::mutex fill_mutex;
  int dev = 0;
  MI_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= kMaxDevices) throw std::runtime_error("mi::kernels::sm70: device ordinal out of range");
  Device& d = devices[dev];
  const auto fill = [&] {
    constexpr int kThreads = 256;
    situ_tables_sm70_kernel<<<kBf16Values / kThreads, kThreads, 0, stream>>>();
    MI_CUDA_CHECK_LAUNCH();
  };
  if (!d.filled.load(std::memory_order_acquire)) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    MI_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      fill();
    } else {
      const std::lock_guard<std::mutex> lock(fill_mutex);
      if (!d.filled.load(std::memory_order_relaxed)) {
        fill();
        MI_CUDA_CHECK(cudaStreamSynchronize(stream));
        d.filled.store(true, std::memory_order_release);
      }
    }
  }
  if (d.gate.load(std::memory_order_acquire) == nullptr) {
    void *gate = nullptr, *hidden = nullptr;
    MI_CUDA_CHECK(cudaGetSymbolAddress(&gate, g_situ_gate));
    MI_CUDA_CHECK(cudaGetSymbolAddress(&hidden, g_situ_hidden));
    d.hidden.store(static_cast<const std::uint16_t*>(hidden), std::memory_order_release);
    d.gate.store(static_cast<const std::uint16_t*>(gate), std::memory_order_release);
  }
  return {d.gate.load(std::memory_order_acquire), d.hidden.load(std::memory_order_acquire)};
}

// Benchmark knobs (docs/sm70.md, "Benchmark knobs"). Every default is the shipped behaviour: the plain launch
// order, the m >= 1024 tile rule, the 8-warp kernel and (in attention_sm70.cu) 64 query rows for head_dim 256.
struct Knobs {
  enum class Band { kWave, kAuto, kFixed };  // MI_SM70_INT8_BAND: the wave rule, the L2 model everywhere, or N
  enum class Tile { kAuto, kLarge, kSmall };  // MI_SM70_INT8_TILE
  Band band = Band::kWave;
  int band_tiles = 1;
  Tile tile = Tile::kAuto;
  bool wide_warps = false;    // MI_SM70_INT8_WARPS=16
  bool l2_prefetch = false;   // MI_SM70_INT8_L2_PREFETCH=1: a second kernel instantiation carries the hint
};

Knobs read_knobs() {
  Knobs k;
  if (bench::is("MI_SM70_INT8_BAND", "auto")) {
    k.band = Knobs::Band::kAuto;
  } else {
    const int tiles = bench::integer("MI_SM70_INT8_BAND", 0, 1, 1 << 20);
    if (tiles > 0) {
      k.band = Knobs::Band::kFixed;
      k.band_tiles = tiles;
    }
  }
  if (bench::is("MI_SM70_INT8_TILE", "large")) k.tile = Knobs::Tile::kLarge;
  else if (bench::is("MI_SM70_INT8_TILE", "small")) k.tile = Knobs::Tile::kSmall;
  k.wide_warps = bench::is("MI_SM70_INT8_WARPS", "16");
  k.l2_prefetch = bench::is("MI_SM70_INT8_L2_PREFETCH", "1");
  return k;
}

const Knobs& knobs() {
  static const Knobs k = read_knobs();  // once per process: an A/B is two processes, never a getenv per launch
  return k;
}

// Every tile here is 128 columns wide, so one band serves both of them and the wide kernel.
constexpr int kBandN = 128;

// The output tile this CTA computes, in the banded order of quant::detail::BandedSwizzle (int8_gemm_impl.cuh, and
// banded_tile.h): the linear id covers bands of `band` adjacent N tiles, M fastest within a band, so the resident CTAs
// of a band share those tiles' weights in L2 while the activation rows stream through once per band. band = 1 is
// exactly the plain x-fastest order the kernel shipped with (tile (blockIdx.x, blockIdx.y)); the order never changes a
// result.
__device__ __forceinline__ void tile_origin(int band, int bm, int bn, int& m0, int& n0) {
  int mt = 0, nt = 0;
  banded_tile(band, static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), static_cast<int>(blockIdx.x),
              static_cast<int>(blockIdx.y), mt, nt);
  m0 = mt * bm;
  n0 = nt * bn;
}

enum class Epilogue { kPlain, kResidual, kSitu };
using qd::add;
using qd::mul;
using qd::rbf;
using qd::dequant;

// The three epilogues, shared by the shipped 8-warp kernel (`buffer` holds fp32 partial sums) and the optional 16-warp
// one (`buffer` holds the int32 bits of the folded sums, in the same [kBM][kBN] accumulator layout). The arithmetic, the
// bounds checks and the rounding order are the shipped ones either way.
template <Epilogue E, bool kIntSums, int kBM, int kBN, bool kExact = true>
__device__ __forceinline__ void run_epilogue(const float* buffer, quant::Int8Operands p, const __nv_bfloat16* bias,
                                             const __nv_bfloat16* gate, __nv_bfloat16* out, std::int64_t ldo,
                                             qd::SituFactorTables tables, int m0, int n0, int tid, int kThreads) {
  constexpr int kOutN = E == Epilogue::kSitu ? kBN / 2 : kBN;
  const auto acc = [buffer](int idx) -> float {
    if constexpr (kIntSums) return __int2float_rn(__float_as_int(buffer[idx]));
    else return buffer[idx];
  };
  for (int i = tid; i < kBM * kOutN; i += kThreads) {
    const int row = i / kOutN, c = i % kOutN;
    const int r = m0 + row, col = (E == Epilogue::kSitu ? n0 / 2 : n0) + c;
    if (r >= p.m || col >= (E == Epilogue::kSitu ? p.n / 2 : p.n)) continue;
    const float xs = p.x_scale[r];
    float value;
    if constexpr (E == Epilogue::kSitu) {
      constexpr int g = fused::detail::kUpGateGroup;
      const int hc = (c / g) * (2 * g) + c % g;
      const float h = rbf(dequant(acc(row * kBN + hc), xs, p.w_scale[col], 0.f));
      const float gt = rbf(dequant(acc(row * kBN + hc + g), xs, p.w_scale[col + p.n / 2], 0.f));
      value = qd::mul(qd::bf16_entry(tables.hidden, qd::bf16_index(h)),
                      qd::bf16_entry(tables.gate, qd::bf16_index(gt)));
    } else {
      value = dequant(acc(row * kBN + c), xs, p.w_scale[col], bias ? __bfloat162float(bias[col]) : 0.f);
      if constexpr (E == Epilogue::kResidual) {
        // kExact is the two-kernel reference: the bf16 GEMM output and the gate product are each rounded to bf16 before
        // they are summed. kFused keeps both in fp32 and lets the store round once, which is more precise and four
        // instructions cheaper per output (MI_QUANT_EPILOGUE_ROUNDING, see quant.h).
        if constexpr (kExact) {
          value = add(__bfloat162float(out[r * ldo + col]), rbf(mul(rbf(value), __bfloat162float(gate[col]))));
        } else {
          value = add(__bfloat162float(out[r * ldo + col]), mul(value, __bfloat162float(gate[col])));
        }
      }
    }
    out[r * ldo + col] = __float2bfloat16_rn(value);
  }
}

using Sm70SmallTile = qd::TileCfg<64, 128, 32, 32, 64, 2>;
using Sm70LargeTile = qd::TileCfg<128, 128, 32, 32, 64, 2>;
// The block-scaled GEMM's tiles: separate instantiations so the shipped kernel's register allocation is untouched.
// 128x128x32 is the 8-warp prefill tile; 64x128x32 is the 4-warp short-m tile (the per-row path's same m >= 1024
// cutoff). Both use 32x64 warps, which is what col_of below is written for.
using Sm70BlockTile = qd::TileCfg<128, 128, 32, 32, 64, 2>;
using Sm70BlockSmallTile = qd::TileCfg<64, 128, 32, 32, 64, 2>;
using Sm70Instr = cutlass::gemm::GemmShape<8, 8, 4>;

// The shipped mainloop. It uses CUTLASS's Volta shared-memory swizzle and pipelined register loads. Global iterators
// still read INT8; MmaPipelined's NumericArrayConverter stages exact fp16 integers. Fold every 1024 products into
// int32: each fp32 partial is bounded by 2^24, preserving integer sums even with cancellation at the maximum supported
// K. The two accumulator-sized fragments it keeps live (the folded sums and the final accumulator) are why this kernel
// is one CTA of eight warps per SM; FoldedMma below trades them for a wider CTA.
// kPrefetch is the MI_SM70_INT8_L2_PREFETCH instantiation: a second copy of the kernel, because as a runtime branch the
// hint's addressing stays live on the shipped path too (the lesson the attention prefetch taught: 7 registers per thread
// and a 16-byte spill there, and this mainloop has less headroom to give).
template <class Base, bool kPrefetch>
struct ExactMma : Base {
  using typename Base::FragmentC;
  using typename Base::IteratorA;
  using typename Base::IteratorB;
  using typename Base::SharedStorage;
  SharedStorage& storage;
  int thread, warp, lane;
  quant::Int8Operands p;  // the same values the epilogue reads, so the hint needs no state of its own
  int threads, m0, n0;    // this CTA's tile origin: the rows to hint are the tile's, not the tensor's
  CUTLASS_DEVICE ExactMma(SharedStorage& s, int t, int w, int l, quant::Int8Operands operands, int block_threads,
                          int tile_m, int tile_n)
      : Base(s, t, w, l), storage(s), thread(t), warp(w), lane(l), p(operands), threads(block_threads), m0(tile_m),
        n0(tile_n) {}

  // One fold group of K steps ahead of the pipeline: the group is what the two-stage mainloop cannot hide by itself, its
  // loads taking about as long as its MMAs. A group is 1 KiB per operand row and the tile has kM + kN rows, so thread t
  // hints row t of the activation tile or of the weight tile, one 128-byte line per instruction.
  CUTLASS_DEVICE void prefetch_group(int first_step, int iterations) const {
    constexpr int kK = Base::Shape::kK;
    constexpr int kBM = Base::Shape::kM, kBN = Base::Shape::kN;
    constexpr int kLine = 128;
    constexpr int kGroupBytes = (1024 / kK) * kK;
    const int steps = iterations - first_step;
    if (steps <= 0) return;
    const int bytes = steps * kK < kGroupBytes ? steps * kK : kGroupBytes;
    for (int r = thread; r < kBM + kBN; r += threads) {
      const bool a_side = r < kBM;
      const std::int64_t row = (a_side ? m0 : n0) + (r < kBM ? r : r - kBM);
      const std::int64_t stride = a_side ? p.ldx : p.k;
      const std::int8_t* base = (a_side ? p.x_q : p.w) + row * stride + static_cast<std::int64_t>(first_step) * kK;
      for (int off = 0; off < bytes; off += kLine) prefetch_l2(base + off);
    }
  }

  CUTLASS_DEVICE void operator()(int iterations, FragmentC& accum, IteratorA a, IteratorB b, const FragmentC& src) {
    cutlass::Array<int, FragmentC::kElements> sums;
    sums.clear();
    constexpr int kIterations = 1024 / Base::Shape::kK;
    for (int start = 0; start < iterations; start += kIterations) {
      if constexpr (kPrefetch) prefetch_group(start + kIterations, iterations);
      FragmentC partial, zero;
      zero.clear();
      Base mma(storage, thread, warp, lane);
      mma(min(kIterations, iterations - start), partial, a, b, zero);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < FragmentC::kElements; ++i) sums[i] += __float2int_rn(partial[i]);
      __syncthreads();
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kIterations; ++j) {
        ++a;
        ++b;
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < FragmentC::kElements; ++i) accum[i] = __int2float_rn(sums[i]) + src[i];
  }
};

// The block-scaled mainloop: the shipped ExactMma's exact-int fold, split at the scale-block boundaries. One
// `prologue()` fetches the first tile of the whole K; every scale block then calls `gemm_iters(steps, ...)` with
// steps = block / kK (1, 2 or 4). A block's fp32 MMA partial is an exact integer (32 values of at most 128 * 127, so
// |partial| <= 2^21 << 2^24), so it is folded straight into the float accumulator with one FMA per element:
// accum += partial * f_b. The reference's separate int32 conversion would cost two extra converts and a multiply per
// element per block; the value is identical because the partial is already integral, and the FMA is strictly more
// accurate than the separate multiply and add.
//
// The pipeline needs one structural adjustment because a call can end in the middle of K: MmaPipelined::gemm_iters
// primes two warp-level k-groups in registers, and its trailing `++` leaves the shared-memory read iterators one
// k-group past the end of the iteration (the shipped single call never re-enters). Here a call ends at the last
// k-group of the block's last tile, so the last warp-fragment load and its increment are dropped: the next call's
// priming load then finds k-group 0 of the next block's first tile exactly where a continuous single loop would leave
// it. That keeps A/B global traffic identical to the unsplit loop (no tile is fetched twice), and the two-stage
// shared-memory ring is advanced exactly once per iteration.
template <class Base>
struct BlockMma : Base {
  using typename Base::FragmentC;
  using typename Base::IteratorA;
  using typename Base::IteratorB;
  CUTLASS_DEVICE BlockMma(typename Base::SharedStorage& s, int t, int w, int l)
      : Base(s, t, w, l) {}

  CUTLASS_DEVICE void gemm_iters(int steps, FragmentC& accum, IteratorA& a, IteratorB& b, bool tail) {
    using WarpFragmentA = typename Base::Operator::FragmentA;
    using WarpFragmentB = typename Base::Operator::FragmentB;

    WarpFragmentA warp_frag_A[2];
    WarpFragmentB warp_frag_B[2];

    // Priming: k-group 0 of the tile this block starts on (the prologue wrote it for the first block, the previous
    // call's prefetch for the others).
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(warp_frag_A[0]);
    ++this->warp_tile_iterator_A_;
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(warp_frag_B[0]);
    ++this->warp_tile_iterator_B_;

    typename Base::FragmentA tb_frag_A;
    typename Base::FragmentB tb_frag_B;

    CUTLASS_GEMM_LOOP
    for (; steps > 0; --steps) {
      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k) {
        const bool block_end = steps == 1 && warp_mma_k == Base::kWarpGemmIterations - 1;
        if (warp_mma_k == Base::kWarpGemmIterations - 1) {
          // Write fragments to shared memory, wait for the prefetch, advance the ring.
          this->smem_iterator_A_.store(this->transform_A_(tb_frag_A));
          this->smem_iterator_B_.store(this->transform_B_(tb_frag_B));
          this->gmem_wait();
          this->advance_smem_stages();
        }
        if (!block_end) {
          this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
          this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
          this->warp_tile_iterator_A_.load(warp_frag_A[(warp_mma_k + 1) % 2]);
          this->warp_tile_iterator_B_.load(warp_frag_B[(warp_mma_k + 1) % 2]);
          ++this->warp_tile_iterator_A_;
          ++this->warp_tile_iterator_B_;
        }
        if (warp_mma_k == 0) {
          tb_frag_A.clear();
          tb_frag_B.clear();
          // Only the last prefetch of the whole K is out of bounds. The shipped loop clears the predicate mask for
          // that one load; a block boundary in the middle of K prefetches the next block's first tile instead.
          if (tail && steps == 1) {
            a.clear_mask();
            b.clear_mask();
          }
          a.load(tb_frag_A);
          ++a;
          b.load(tb_frag_B);
          ++b;
        }
        this->warp_mma(accum, warp_frag_A[warp_mma_k % 2], warp_frag_B[warp_mma_k % 2], accum);
      }
    }
  }
};

// The 16-warp mainloop: the folded int32 sums are read back, added and written through the accumulator tile iterator,
// so no accumulator-sized fragment is live across the pipelined MMA. The values are exactly the shipped ones (an int32
// sum of 1024-product partials, rounded once by the epilogue), stored as int bits in a float buffer because that is the
// iterator's element type. Each lane reads back only what it wrote, so the fold needs no barrier of its own.
template <class Base, class SumsIterator>
struct FoldedMma : Base {
  using typename Base::FragmentC;
  using typename Base::IteratorA;
  using typename Base::IteratorB;
  using typename Base::SharedStorage;
  SharedStorage& storage;
  SumsIterator sums;
  int thread, warp, lane;
  CUTLASS_DEVICE FoldedMma(SharedStorage& s, int t, int w, int l, SumsIterator it)
      : Base(s, t, w, l), storage(s), sums(it), thread(t), warp(w), lane(l) {}

  CUTLASS_DEVICE void run(int iterations, IteratorA a, IteratorB b) {
    constexpr int kIterations = 1024 / Base::Shape::kK;
    using Folded = cutlass::Array<float, FragmentC::kElements>;  // int32 bits
    for (int start = 0; start < iterations; start += kIterations) {
      FragmentC partial, zero;
      zero.clear();
      Base mma(storage, thread, warp, lane);
      mma(min(kIterations, iterations - start), partial, a, b, zero);
      Folded folded;
      if (start == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < FragmentC::kElements; ++i) folded[i] = __int_as_float(__float2int_rn(partial[i]));
      } else {
        sums.load(folded);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < FragmentC::kElements; ++i)
          folded[i] = __int_as_float(__float_as_int(folded[i]) + __float2int_rn(partial[i]));
      }
      sums.store(folded);
      __syncthreads();
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kIterations; ++j) {
        ++a;
        ++b;
      }
    }
  }
};

// The staging buffers of the two mainloops. The shipped one is a union: the fp32 accumulators are only read once the
// mainloop's shared memory is dead. The folded one is a struct: its int32 sums are live while the mainloop runs.
template <class Mma, typename Tile>
union RegistersStorage {
  typename Mma::SharedStorage mainloop;
  float result[Tile::Threadblock::kM * Tile::Threadblock::kN];
};

template <class Mma, typename Tile>
struct FoldedStorage {
  typename Mma::SharedStorage mainloop;
  float sums[Tile::Threadblock::kM * Tile::Threadblock::kN];  // int32 bits
};

// The block-scaled kernel's shared memory: the mainloop stages unioned with the epilogue's float tile (the mainloop's
// shared memory is dead once its last barrier has passed), plus the per-block factors. The factors are double
// buffered so block b+1's stage load can overlap block b's mainloop without a barrier: the mainloop's own stage
// barrier publishes it before the fold reads it, and buffer b&1 was last read two blocks ago, before a barrier every
// thread has since passed. `row_scale` is the F16 row scale of the tile's columns in fp32, loaded once per CTA after
// the mainloop; for SiTU its layout is [hidden 64 | gate 64] (the tile's weight rows, not the permuted GEMM columns).
template <class Mma, typename Tile>
struct BlockStorage {
  union Data {
    typename Mma::SharedStorage mainloop;
    // Half the tile at a time: the epilogue runs in two row phases, so the buffer is kM/2 x kN and the kernel fits in
    // 48 KB of shared memory -- the prerequisite for a second CTA on an SM (the register budget is the other one).
    float result[Tile::Threadblock::kM / 2 * Tile::Threadblock::kN];
  } data;
  float block_scale[2][Tile::Threadblock::kN];
  float row_scale[Tile::Threadblock::kN];
};

enum class Mainloop { kRegisters, kShared };

// One tile of the GEMM: the CUTLASS mainloop's types, its shared-memory layout and the epilogue's staging buffer.
template <Epilogue E, typename Tile, Mainloop kMode = Mainloop::kRegisters, bool kPrefetch = false>
struct Kernel {
  using Core = cutlass::gemm::threadblock::DefaultMmaCore<
      typename Tile::Threadblock, typename Tile::Warp, Sm70Instr, cutlass::half_t, qd::RowMajor,
      cutlass::half_t, qd::ColumnMajor, float, qd::RowMajor, cutlass::arch::OpClassTensorOp, 2>;
  using IteratorA = cutlass::transform::threadblock::PredicatedTileIterator<
      cutlass::MatrixShape<Core::Shape::kM, Core::Shape::kK>, std::int8_t, qd::RowMajor, 1,
      typename Core::IteratorThreadMapA, 8>;
  using PermuteB = std::conditional_t<E == Epilogue::kSitu, qd::UpGatePermuteB, cutlass::layout::NoPermute>;
  using IteratorB = cutlass::transform::threadblock::PredicatedTileIterator<
      cutlass::MatrixShape<Core::Shape::kK, Core::Shape::kN>, std::int8_t, qd::ColumnMajor, 0,
      typename Core::IteratorThreadMapB, 8, false, PermuteB>;
  using Pipelined = cutlass::gemm::threadblock::MmaPipelined<
      typename Core::Shape, IteratorA, typename Core::SmemIteratorA, IteratorB, typename Core::SmemIteratorB,
      float, qd::RowMajor, typename Core::MmaPolicy>;
  using IteratorC = typename Core::MmaTensorOp::IteratorC;
  using Mma = std::conditional_t<kMode == Mainloop::kShared, FoldedMma<Pipelined, IteratorC>,
                                 ExactMma<Pipelined, kPrefetch>>;
  using SharedStorage = std::conditional_t<kMode == Mainloop::kShared, FoldedStorage<Mma, Tile>,
                                           RegistersStorage<Mma, Tile>>;
  static constexpr int kThreads = (Tile::Threadblock::kM / Tile::Warp::kM) * (Tile::Threadblock::kN / Tile::Warp::kN) * 32;
};

constexpr int kBlockBM = Sm70BlockTile::Threadblock::kM;
constexpr int kBlockBN = Sm70BlockTile::Threadblock::kN;
constexpr int kBlockK = Sm70BlockTile::Threadblock::kK;
constexpr int kBlockWarpM = Sm70BlockTile::Warp::kM;
constexpr int kBlockWarpN = Sm70BlockTile::Warp::kN;
constexpr int kBlockWarps = (kBlockBM / kBlockWarpM) * (kBlockBN / kBlockWarpN);
constexpr int kBlockThreads = kBlockWarps * 32;
static_assert(kBlockBM == kInt8BlockTileM && kBlockBN == kInt8BlockTileN, "the block tile's shape is published in sm70.h");
static_assert(kBlockThreads == kInt8BlockThreads, "the block kernel is the 8-warp 128x128x32 tile");

template <class IteratorB, Epilogue E>
struct PreScaleB;  // defined below; BlockKernel needs its name for the pre-scale pipelined type

// The block-scaled kernel's types: the shipped mainloop's CUTLASS types with the BlockMma mainloop and BlockStorage.
template <Epilogue E, typename Tile>
struct BlockKernel {
  using Core = typename Kernel<E, Tile>::Core;
  using IteratorA = typename Kernel<E, Tile>::IteratorA;
  using IteratorB = typename Kernel<E, Tile>::IteratorB;
  using Pipelined = typename Kernel<E, Tile>::Pipelined;
  using IteratorC = typename Core::MmaTensorOp::IteratorC;
  // The same mainloop with the fp16 pre-scale transform in place of the int8 -> half converter (p.b_prescale).
  using PipelinedPre = cutlass::gemm::threadblock::MmaPipelined<
      typename Core::Shape, IteratorA, typename Core::SmemIteratorA, IteratorB, typename Core::SmemIteratorB,
      float, qd::RowMajor, typename Core::MmaPolicy, typename Pipelined::TransformA, PreScaleB<IteratorB, E>>;
  using Mma = BlockMma<Pipelined>;
  using SharedStorage = BlockStorage<Mma, Tile>;
  static constexpr int kThreads = (Tile::Threadblock::kM / Tile::Warp::kM) * (Tile::Threadblock::kN / Tile::Warp::kN) * 32;
};

using BlockIteratorC = typename BlockKernel<Epilogue::kPlain, Sm70BlockTile>::IteratorC;

// Column, in the (BN-wide) block tile, of accumulator fragment element `idx` of `lane` in block warp `warp`: warp_n *
// kWarpN + the lane's base column + the fragment's (tile_n, mma_n, p, n) offsets. This mirrors the
// MmaVoltaTensorOpAccumulatorTileIterator layout exactly (mma_tensor_op_tile_iterator_sm70.h): the lane base is
// quad[1]*8 + lane_in_quad[1] and the fragment walks (tile_n, mma_n, mma_m, p, m, n) from its innermost index, with
// columns tile_n*32 + mma_n*4 + p*16 + n. tests/unit/test_quant_block_gemm.cpp proves the 128x128 instantiation
// against the iterator's own store of a ramp fragment (int8_block_col_map).
template <class IteratorC, int kBM, int kBN, int kWarpM, int kWarpN>
__device__ __forceinline__ int col_of_impl(int idx, int lane, int warp) {
  static_assert(kBN == 128 && kWarpM == 32 && kWarpN == 64 && (kBM == 64 || kBM == 128),
                "col_of is written for the 32x64-warp block tiles (64x128 and 128x128)");
  static_assert(IteratorC::Shape::kRow == kWarpM && IteratorC::Shape::kColumn == kWarpN,
                "the accumulator iterator must be the warp tile");
  static_assert(IteratorC::Fragment::kElements == 64, "one lane holds 64 accumulator elements");
  static_assert(IteratorC::InstructionShape::kM == 16 && IteratorC::InstructionShape::kN == 16,
                "Volta's accumulator iterator assumes the 16x16x4 (four 8x8x4) instruction");
  static_assert(IteratorC::Policy::MmaIterations::kRow == 2 && IteratorC::Policy::MmaIterations::kColumn == 2,
                "two 16x16 instructions per 32x32 interleaved tile");
  static_assert(IteratorC::Policy::TileIterations::kRow == 1 && IteratorC::Policy::TileIterations::kColumn == 2,
                "a 32x64 warp is two interleaved tiles along N");
  constexpr int kMmaN = IteratorC::Policy::MmaIterations::kColumn;
  constexpr int kTileM = IteratorC::Policy::TileIterations::kRow;
  int rest = idx >> 3;  // kElementsPerMma: p, m, n then mma_m, mma_n, tile_m, tile_n
  rest /= IteratorC::Policy::MmaIterations::kRow;
  const int mma_n = rest % kMmaN;
  rest /= kMmaN;
  const int tile_n = rest / kTileM;
  const int p = (idx >> 2) & 1;
  const int n = idx & 1;
  const int quad = lane >> 2, lane_in_quad = lane & 3;
  const int n_base = ((quad >> 1) & 1) * 8 + (lane_in_quad & 2);
  const int warp_n = warp / (kBM / kWarpM);
  return warp_n * kWarpN + tile_n * 32 + mma_n * 4 + p * 16 + n_base + n;
}

// The 128x128 instantiation (the debug map and the large-tile kernel).
__device__ __forceinline__ int col_of(int idx, int lane, int warp) {
  return col_of_impl<BlockIteratorC, kBlockBM, kBlockBN, kBlockWarpM, kBlockWarpN>(idx, lane, warp);
}

// f_b of a weight row for block b: the F16 block step, the rel8 fraction / 255, or the rel4 nibble / 15. Compact form
// so the pre-scale transform can hold it in a few registers. `col` is the weight row (SiTU's permuted GEMM columns
// pass through up_gate_row first).
struct BlockFactors {
  const void* frac = nullptr;
  int kind = 0, block = 32, parts = 1, rows = 0, n = 0, nb = 0;

  // The raw word a factor is read from: kind 0's f16 bits, kind 1's U8 code, or rel4's byte (two nibbles, even block
  // in the low). Keeping it in a register across a block lets the read's latency land under that block's MMA; at() is
  // the same read plus the conversion, which is what the fold uses.
  __device__ __forceinline__ std::uint32_t raw(int b, int col) const {
    if (kind == 0 || kind == 1) {
      std::int64_t idx;
      if (parts == 1) {
        idx = static_cast<std::int64_t>(b) * n + col;
      } else {
        // A fused qkv's sidecars are part-major ([parts * nb, rows]); a 128-column tile normally sits inside one part,
        // so the stage load stays a contiguous run.
        const std::int64_t pr = rows > 0 ? rows : n / parts;
        const std::int64_t part = col / pr;
        idx = (part * nb + b) * pr + (col - part * pr);
      }
      if (kind == 0) return static_cast<const std::uint16_t*>(frac)[idx];
      return static_cast<const std::uint8_t*>(frac)[idx];
    }
    // rel4: U8 [n, ceil(nb/2)] nibbles, even block in the low nibble, output-row major.
    const std::int64_t stride = (nb + 1) / 2;
    return static_cast<const std::uint8_t*>(frac)[static_cast<std::int64_t>(col) * stride + (b >> 1)];
  }

  __device__ __forceinline__ float from_raw(std::uint32_t r, int b) const {
    if (kind == 0) return __half2float(__ushort_as_half(static_cast<std::uint16_t>(r)));
    if (kind == 1) return __fdiv_rn(static_cast<float>(static_cast<std::uint8_t>(r)), 255.0f);
    return __fdiv_rn(static_cast<float>((r >> ((b & 1) * 4)) & 0xF), 15.0f);
  }

  // The fp16 block step as the half2 the transform multiplies by; kind 0 needs no round trip through fp32.
  __device__ __forceinline__ __half2 factor_half2(std::uint32_t r, int b) const {
    if (kind == 0) return __half2half2(__ushort_as_half(static_cast<std::uint16_t>(r)));
    return __half2half2(__float2half_rn(from_raw(r, b)));
  }

  __device__ __forceinline__ float at(int b, int col) const { return from_raw(raw(b, col), b); }
};

__device__ __forceinline__ BlockFactors block_factors(const quant::Int8Operands& p) {
  BlockFactors f;
  f.frac = p.w_frac;
  f.kind = p.frac_kind;
  f.block = p.block;
  f.parts = p.frac_parts;
  f.rows = p.frac_rows;
  f.n = static_cast<int>(p.n);
  f.nb = static_cast<int>(p.k / p.block);
  return f;
}

// One block's factor for a tile column, as raw bits (the caller stores it one block later, so the read's latency is
// covered by the intervening MMA). Threads 0..127 each own one column; an out-of-range column reads as 0, which
// converts to 0.0f for every kind.
template <Epilogue E>
__device__ __forceinline__ std::uint32_t block_scale_raw(const BlockFactors& f, int b, int n0, int tid) {
  if (tid >= kBlockBN) return 0;
  int col = n0 + tid;
  if constexpr (E == Epilogue::kSitu) {
    // The tile load reads the weight-row halves contiguously (two coalesced 64-value runs); the factor is then stored
    // under its *logical GEMM column* (the inverse of up_gate_row's half/row split), so the fold indexes the array
    // directly and can load neighbouring columns as one float2.
    constexpr int kHalf = kBlockBN / 2;
    const int half = tid < kHalf ? 0 : 1;
    const int h = tid - half * kHalf;
    col = (half == 0 ? n0 / 2 : n0 / 2 + f.n / 2) + h;
  }
  return col < f.n ? f.raw(b, col) : 0;
}

// One block's factors into the double-buffered shared array, converted once here rather than per accumulator element.
template <Epilogue E>
__device__ __forceinline__ void store_block_scale(const BlockFactors& f, float* scale, int b, int tid,
                                                  std::uint32_t raw) {
  if (tid >= kBlockBN) return;
  if constexpr (E == Epilogue::kSitu) {
    constexpr int kHalf = kBlockBN / 2;
    const int half = tid < kHalf ? 0 : 1;
    const int h = tid - half * kHalf;
    const int logical = (h / 4) * 8 + (h % 4) + 4 * half;
    scale[logical] = f.from_raw(raw, b);
  } else {
    scale[tid] = f.from_raw(raw, b);
  }
}

// The tile's F16 row scale in fp32, once per CTA (the epilogue would otherwise re-read and re-convert it per output
// row). Layout matches load_block_scale: [hidden 64 | gate 64] for SiTU, the 128 weight rows otherwise.
template <Epilogue E>
__device__ __forceinline__ void load_row_scale(const quant::Int8Operands& p, float* row_scale, int n0, int tid) {
  if (tid >= kBlockBN) return;
  if (p.w_row_scale == nullptr) {  // f16 block steps: row_scale = 1
    row_scale[tid] = 1.0f;
    return;
  }
  if constexpr (E == Epilogue::kSitu) {
    constexpr int kHalf = kBlockBN / 2;
    const int half = tid < kHalf ? 0 : 1;
    const int h = tid - half * kHalf;
    const int col = (half == 0 ? n0 / 2 : n0 / 2 + int(p.n / 2)) + h;
    row_scale[tid] = col < p.n ? __half2float(__ushort_as_half(p.w_row_scale[col])) : 0.0f;
  } else {
    const int col = n0 + tid;
    row_scale[tid] = col < p.n ? __half2float(__ushort_as_half(p.w_row_scale[col])) : 0.0f;
  }
}

// The shipped epilogue with the block path's row scale (F16, already fp32 in shared memory) and the accumulator
// already carrying sum_b acc_b * f_b. Everything else is run_epilogue's arithmetic, bit for bit (the same dequant
// order, the same kExact/kFused gated-residual choice, the same SiTU tables).
template <Epilogue E, int kBM, int kBN, bool kExact = true>
__device__ __forceinline__ void run_block_epilogue(const float* buffer, const float* row_scale, quant::Int8Operands p,
                                                   const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                                                   __nv_bfloat16* out, std::int64_t ldo,
                                                   qd::SituFactorTables tables, int m0, int n0, int tid, int kThreads) {
  constexpr int kOutN = E == Epilogue::kSitu ? kBN / 2 : kBN;
  for (int i = tid; i < kBM * kOutN; i += kThreads) {
    const int row = i / kOutN, c = i % kOutN;
    const int r = m0 + row, col = (E == Epilogue::kSitu ? n0 / 2 : n0) + c;
    if (r >= p.m || col >= (E == Epilogue::kSitu ? p.n / 2 : p.n)) continue;
    const float xs = p.x_scale[r];
    float value;
    if constexpr (E == Epilogue::kSitu) {
      constexpr int g = fused::detail::kUpGateGroup;
      const int hc = (c / g) * (2 * g) + c % g;
      const float h = rbf(dequant(buffer[row * kBN + hc], xs, row_scale[c], 0.f));
      const float gt = rbf(dequant(buffer[row * kBN + hc + g], xs, row_scale[kBN / 2 + c], 0.f));
      value = qd::mul(qd::bf16_entry(tables.hidden, qd::bf16_index(h)),
                      qd::bf16_entry(tables.gate, qd::bf16_index(gt)));
    } else {
      value = dequant(buffer[row * kBN + c], xs, row_scale[c], bias ? __bfloat162float(bias[col]) : 0.f);
      if constexpr (E == Epilogue::kResidual) {
        if constexpr (kExact) {
          value = add(__bfloat162float(out[r * ldo + col]), rbf(mul(rbf(value), __bfloat162float(gate[col]))));
        } else {
          value = add(__bfloat162float(out[r * ldo + col]), mul(value, __bfloat162float(gate[col])));
        }
      }
    }
    out[r * ldo + col] = __float2bfloat16_rn(value);
  }
}

// The epilogue in two row phases: half the warps write their 32-row fragment to the kM/2 x kN buffer, the whole CTA
// runs the epilogue over those rows, then the other half writes and runs. Same accumulator, same fp32 dequant, so the
// result is bit-identical to the full-tile epilogue; the buffer halves, which is what lets two CTAs fit.
template <Epilogue E, typename Tile, bool kExact, class K>
__device__ __forceinline__ void store_half_and_epilogue(typename K::SharedStorage& storage,
                                                        const typename K::Mma::FragmentC& accum,
                                                        quant::Int8Operands p, const __nv_bfloat16* bias,
                                                        const __nv_bfloat16* gate, __nv_bfloat16* out, std::int64_t ldo,
                                                        qd::SituFactorTables tables, int m0, int n0, int tid, int warp,
                                                        int lane, int kThreads) {
  constexpr int BM = Tile::Threadblock::kM, BN = Tile::Threadblock::kN;
  constexpr int kHalfM = BM / 2;
  constexpr int kMmaM = BM / Tile::Warp::kM;
  const int warp_row = warp % kMmaM;
  CUTLASS_PRAGMA_UNROLL
  for (int half = 0; half < 2; ++half) {
    if (warp_row / (kHalfM / Tile::Warp::kM) == half) {
      typename K::IteratorC c({storage.data.result, qd::RowMajor(BN)}, lane);
      c.add_tile_offset({warp_row % (kHalfM / Tile::Warp::kM), warp / kMmaM});
      c.store(accum);
    }
    __syncthreads();
    run_block_epilogue<E, kHalfM, BN, kExact>(storage.data.result, storage.row_scale, p, bias, gate, out, ldo, tables,
                                              m0 + half * kHalfM, n0, tid, kThreads);
    __syncthreads();
  }
}

// The block-scaled kernel: one prologue for the whole K, then one gemm_iters per scale block, the exact per-block
// partial folded with one FMA per element, and the shipped epilogue. The block factor loads double-buffer into
// shared memory, so the mainloop's own stage barrier publishes them and no per-block __syncthreads is added.
template <Epilogue E, typename Tile = Sm70BlockTile, bool kExact = true>
__global__ void int8_block_kernel(quant::Int8Operands p,
                                  typename BlockKernel<E, Tile>::IteratorA::Params pa,
                                  typename BlockKernel<E, Tile>::IteratorB::Params pb,
                                  const __nv_bfloat16* bias, const __nv_bfloat16* gate, __nv_bfloat16* out,
                                  std::int64_t ldo, qd::SituFactorTables tables, int band) {
  using K = BlockKernel<E, Tile>;
  using FragmentC = typename K::Mma::FragmentC;
  constexpr int BM = Tile::Threadblock::kM, BN = Tile::Threadblock::kN, kThreads = K::kThreads;
  static_assert(BN == kBlockBN && Tile::Warp::kM == kBlockWarpM && Tile::Warp::kN == kBlockWarpN,
                "the block path's factor/row-scale stages are BN = 128 wide with 32x64 warps");
  extern __shared__ __align__(16) char buffer[];
  auto& storage = *reinterpret_cast<typename K::SharedStorage*>(buffer);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int m0 = 0, n0 = 0;
  tile_origin(band, BM, BN, m0, n0);
  typename K::IteratorA a(pa, const_cast<std::int8_t*>(p.x_q), {int(p.m), int(p.k)}, tid, {m0, 0});
  typename K::IteratorB b(pb, const_cast<std::int8_t*>(p.w), {int(p.k), int(p.n)}, tid, {0, n0});
  typename K::Mma mma(storage.data.mainloop, tid, warp, lane);
  const int steps = int(p.block) / Tile::Threadblock::kK;  // 32 -> 1, 64 -> 2, 128 -> 4
  const int nb = int(p.k / p.block);
  FragmentC accum;
  accum.clear();
  int total = nb * steps;
  const BlockFactors factors = block_factors(p);
  // Block 0's factor is read here so its latency sits under the prologue's first tile fetch; each later block's is
  // read one block early, under that block's MMA. The store still happens before the mainloop's stage barrier, which
  // is what publishes it to the fold (see BlockStorage).
  std::uint32_t raw_next = block_scale_raw<E>(factors, 0, n0, tid);
  mma.prologue(a, b, total);
  mma.gmem_wait();
  for (int blk = 0; blk < nb; ++blk) {
    float* scale = storage.block_scale[blk & 1];
    store_block_scale<E>(factors, scale, blk, tid, raw_next);
    raw_next = block_scale_raw<E>(factors, blk + 1 < nb ? blk + 1 : blk, n0, tid);
    FragmentC partial;
    partial.clear();
    mma.gemm_iters(steps, partial, a, b, blk + 1 == nb);
    CUTLASS_PRAGMA_UNROLL
    for (int chunk = 0; chunk < FragmentC::kElements; chunk += 8) {
      CUTLASS_PRAGMA_UNROLL
      for (int p2 = 0; p2 < 2; ++p2) {
        // Columns n = 0 and n = 1 are adjacent and both even-aligned; one 64-bit shared-memory load feeds the four
        // FMAs of an (m, n) 2x2 group, and the m = 0/m = 1 partners share their column's factor.
        const int i0 = chunk + (p2 << 2);
        const float2 f = *reinterpret_cast<const float2*>(
            scale + col_of_impl<typename K::IteratorC, BM, BN, Tile::Warp::kM, Tile::Warp::kN>(i0, lane, warp));
        accum[i0] = __fmaf_rn(partial[i0], f.x, accum[i0]);
        accum[i0 + 2] = __fmaf_rn(partial[i0 + 2], f.x, accum[i0 + 2]);
        accum[i0 + 1] = __fmaf_rn(partial[i0 + 1], f.y, accum[i0 + 1]);
        accum[i0 + 3] = __fmaf_rn(partial[i0 + 3], f.y, accum[i0 + 3]);
      }
    }
  }
  // Every shared-memory access of the mainloop is behind its last barrier by the time the loop returns; the result
  // buffer can therefore take the union's storage, and the row scale loads alongside it.
  load_row_scale<E>(p, storage.row_scale, n0, tid);
  store_half_and_epilogue<E, Tile, kExact, K>(storage, accum, p, bias, gate, out, ldo, tables, m0, n0, tid, warp,
                                              lane, kThreads);
}

// This thread's first B-tile column, from the global B iterator's thread map (the map's warps tile the strided/N
// dimension first, then the contiguous/K one; see PitchLinearWarpRakedThreadMap::initial_offset).
template <class IteratorB>
__device__ __forceinline__ int prescale_n_base(int tid) {
  using Map = typename IteratorB::ThreadMap;
  using Arrangement = typename Map::Detail::WarpThreadArrangement;
  constexpr int kWarpSize = Map::Detail::kWarpSize;
  constexpr int kWarpsContiguous = Map::Detail::kWarpsContiguous;
  constexpr int kStridedPerWarp = Arrangement::kStrided * Map::Iterations::kStrided;
  return kStridedPerWarp * ((tid / kWarpSize) / kWarpsContiguous) + (tid % kWarpSize) / Arrangement::kContiguous;
}

// The pre-scale-B mainloop transform: the int8 -> half conversion of the staged weight fragment is multiplied by the
// block's f_b in fp16, so the tensor-core accumulator already holds sum_b f_b * dot_b and no per-block fold is needed.
// Each thread's fragment covers ThreadMap::Iterations::kCount * kElementsPerAccess elements in kElementsPerAccess-long
// contiguous K runs; run `s` sits at tile column n_base + s * Delta::kStrided (the global iterator's own thread map, so
// this follows the fused-qkv PermuteB too: the factor is looked up by weight row up_gate_row(n0 + col, F) for SiTU).
// One fp16 rounding per weight element replaces the exact fold; tests/unit/test_quant_block_gemm.cpp measures it.
template <class IteratorB, Epilogue E>
struct PreScaleB {
  using Fragment = typename IteratorB::Fragment;
  using Output = cutlass::Array<cutlass::half_t, Fragment::kElements>;
  using ThreadMap = typename IteratorB::ThreadMap;
  static constexpr int kEPA = ThreadMap::kElementsPerAccess;
  static constexpr int kRuns = ThreadMap::Iterations::kCount;
  static_assert(ThreadMap::Iterations::kContiguous == 1,
                "the fragment's run order is s * kElementsPerAccess; this map has one contiguous iteration");

  BlockFactors factors;
  int n0 = 0;
  int steps = 1;    // k-tiles per scale block
  int n_base = 0;   // this thread's first tile column, from the global B iterator's thread map
  int blk = 0;      // the scale block the next staged tile belongs to
  int in_block = 0; // k-tiles staged in that block; a counter, not calls / steps
  bool have = false;
  __half2 f2[4] = {};
  std::uint32_t fnext[4] = {0, 0, 0, 0};

  CUTLASS_DEVICE Output operator()(Fragment const& src) {
    if (in_block == 0) {
      // A block boundary. Convert the raw factor read during the previous block (block 0 reads directly), then start
      // block b+1's read here so its latency lands under this block's MMA. The empty asm pins that read to this point:
      // its value is only used at the next boundary, so without it the compiler may sink the load to that use and get
      // no overlap at all. The exact path gets the same overlap from its double-buffered shared block_scale.
      // MmaPipelined stages one extra masked tile that is never consumed; the b clamp keeps it inside the plane.
      const int b = blk < factors.nb ? blk : factors.nb - 1;
      const int next = b + 1 < factors.nb ? b + 1 : b;
      CUTLASS_PRAGMA_UNROLL
      for (int s = 0; s < kRuns; ++s) {
        const int col = n_base + ThreadMap::Delta::kStrided * s;
        const int logical = n0 + col;
        int row = logical;
        if constexpr (E == Epilogue::kSitu) row = qd::up_gate_row(logical, factors.n / 2);
        const bool in_range = logical < factors.n;
        const std::uint32_t cur = in_range ? (have ? fnext[s] : factors.raw(b, row)) : 0;
        f2[s] = factors.factor_half2(cur, b);
        // Plain load, consumed at the next boundary: the block's MMA covers it, the same structure the exact path uses.
        // An asm pin here made the read synchronous at this boundary (no cover at all), which is why it is gone.
        fnext[s] = in_range ? factors.raw(next, row) : 0;
      }
      have = true;
    }
    if (++in_block == steps) {
      in_block = 0;
      ++blk;
    }
    // The int8 -> half conversion is the shipped transform; the block step is one half2 multiply per element pair, and
    // f2 is built once per block instead of re-converted from fp32 on every k-tile.
    using Converter = cutlass::NumericArrayConverter<cutlass::half_t, std::int8_t, Fragment::kElements>;
    const cutlass::Array<cutlass::half_t, Fragment::kElements> converted = Converter()(src);
    Output dst;
    CUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < kRuns; ++s) {
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kEPA; j += 2) {
        const cutlass::half_t h0 = converted[s * kEPA + j];
        const cutlass::half_t h1 = converted[s * kEPA + j + 1];
        const __half2 pair = __hmul2(__halves2half2(reinterpret_cast<const __half&>(h0),
                                                    reinterpret_cast<const __half&>(h1)), f2[s]);
        dst[s * kEPA + j] = cutlass::half_t(__low2half(pair));
        dst[s * kEPA + j + 1] = cutlass::half_t(__high2half(pair));
      }
    }
    return dst;
  }
};

// The pre-scale kernel: the shipped mainloop (one prologue + gemm_iters for the whole K, one accumulator, no fold)
// with the transform above. Everything after the mainloop is the exact path's epilogue.
template <Epilogue E, typename Tile = Sm70BlockTile, bool kExact = true>
__global__ void int8_block_prescale_kernel(quant::Int8Operands p,
                                           typename BlockKernel<E, Tile>::IteratorA::Params pa,
                                           typename BlockKernel<E, Tile>::IteratorB::Params pb,
                                           const __nv_bfloat16* bias, const __nv_bfloat16* gate, __nv_bfloat16* out,
                                           std::int64_t ldo, qd::SituFactorTables tables, int band) {
  using K = BlockKernel<E, Tile>;
  using FragmentC = typename K::Mma::FragmentC;
  constexpr int BM = Tile::Threadblock::kM, BN = Tile::Threadblock::kN, kThreads = K::kThreads;
  static_assert(BN == kBlockBN && Tile::Warp::kM == kBlockWarpM && Tile::Warp::kN == kBlockWarpN,
                "the block path's row-scale stage is BN = 128 wide with 32x64 warps");
  extern __shared__ __align__(16) char buffer[];
  auto& storage = *reinterpret_cast<typename K::SharedStorage*>(buffer);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int m0 = 0, n0 = 0;
  tile_origin(band, BM, BN, m0, n0);
  typename K::IteratorA a(pa, const_cast<std::int8_t*>(p.x_q), {int(p.m), int(p.k)}, tid, {m0, 0});
  typename K::IteratorB b(pb, const_cast<std::int8_t*>(p.w), {int(p.k), int(p.n)}, tid, {0, n0});
  typename K::PipelinedPre mma(storage.data.mainloop, tid, warp, lane, typename K::PipelinedPre::TransformA(),
                               PreScaleB<typename K::IteratorB, E>{block_factors(p), n0,
                                                                   int(p.block) / Tile::Threadblock::kK,
                                                                   prescale_n_base<typename K::IteratorB>(tid)});
  FragmentC accum, zero;
  zero.clear();
  mma((int(p.k) + Tile::Threadblock::kK - 1) / Tile::Threadblock::kK, accum, a, b, zero);
  __syncthreads();
  load_row_scale<E>(p, storage.row_scale, n0, tid);
  store_half_and_epilogue<E, Tile, kExact, K>(storage, accum, p, bias, gate, out, ldo, tables, m0, n0, tid, warp,
                                              lane, kThreads);
}

// The shipped kernel: 8 warps (or 4, for the 64-row tile), fp32 partial sums in the union's result buffer.
template <Epilogue E, typename Tile, bool kPrefetch, bool kExact = true>
__global__ void int8_kernel(quant::Int8Operands p,
                            typename Kernel<E, Tile, Mainloop::kRegisters, kPrefetch>::IteratorA::Params pa,
                            typename Kernel<E, Tile, Mainloop::kRegisters, kPrefetch>::IteratorB::Params pb,
                            const __nv_bfloat16* bias, const __nv_bfloat16* gate, __nv_bfloat16* out,
                            std::int64_t ldo, qd::SituFactorTables tables, int band) {
  using K = Kernel<E, Tile, Mainloop::kRegisters, kPrefetch>;
  constexpr int BM = Tile::Threadblock::kM, BN = Tile::Threadblock::kN, kThreads = K::kThreads;
  extern __shared__ __align__(16) char buffer[];
  auto& storage = *reinterpret_cast<typename K::SharedStorage*>(buffer);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int m0 = 0, n0 = 0;
  tile_origin(band, BM, BN, m0, n0);
  typename K::IteratorA a(pa, const_cast<std::int8_t*>(p.x_q), {int(p.m), int(p.k)}, tid, {m0, 0});
  typename K::IteratorB b(pb, const_cast<std::int8_t*>(p.w), {int(p.k), int(p.n)}, tid, {0, n0});
  typename K::Mma mma(storage.mainloop, tid, warp, lane, p, kThreads, m0, n0);
  typename K::Mma::FragmentC accum, zero;
  zero.clear();
  mma((p.k + Tile::Threadblock::kK - 1) / Tile::Threadblock::kK, accum, a, b, zero);
  __syncthreads();
  typename K::IteratorC c({storage.result, qd::RowMajor(BN)}, lane);
  c.add_tile_offset({warp % (BM / Tile::Warp::kM), warp / (BM / Tile::Warp::kM)});
  c.store(accum);
  __syncthreads();
  run_epilogue<E, false, BM, BN, kExact>(storage.result, p, bias, gate, out, ldo, tables, m0, n0, tid, kThreads);
}

#if MOSSINFER_SM70_WIDE
// The optional 16-warp kernel (MI_SM70_INT8_WARPS=16): a 128x128 tile of 4x4 warps of 32x32, 512 threads, one CTA per
// SM. Its 64 KiB of int32 sums are a second allocation next to the 32 KiB mainloop, so the kernel asks for exactly
// Volta's 96 KiB. Built unless -DMOSSINFER_SM70_WIDE=OFF; it is an unvalidated shape until it has been measured.
using Sm70WideTile = qd::TileCfg<128, 128, 32, 32, 32, 2>;

template <Epilogue E, bool kExact = true>
__global__ __launch_bounds__(512) void int8_kernel_wide(
    quant::Int8Operands p, typename Kernel<E, Sm70WideTile, Mainloop::kShared>::IteratorA::Params pa,
    typename Kernel<E, Sm70WideTile, Mainloop::kShared>::IteratorB::Params pb, const __nv_bfloat16* bias,
    const __nv_bfloat16* gate, __nv_bfloat16* out, std::int64_t ldo, qd::SituFactorTables tables, int band) {
  using K = Kernel<E, Sm70WideTile, Mainloop::kShared>;
  constexpr int BM = Sm70WideTile::Threadblock::kM, BN = Sm70WideTile::Threadblock::kN;
  static_assert(K::kThreads == 512, "the wide kernel is sized for 16 warps");
  static_assert(sizeof(typename K::SharedStorage) <= 96 * 1024, "the 16-warp INT8 kernel exceeds Volta's 96 KiB");
  extern __shared__ __align__(16) char buffer[];
  auto& storage = *reinterpret_cast<typename K::SharedStorage*>(buffer);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int m0 = 0, n0 = 0;
  tile_origin(band, BM, BN, m0, n0);
  typename K::IteratorA a(pa, const_cast<std::int8_t*>(p.x_q), {int(p.m), int(p.k)}, tid, {m0, 0});
  typename K::IteratorB b(pb, const_cast<std::int8_t*>(p.w), {int(p.k), int(p.n)}, tid, {0, n0});
  typename K::IteratorC sums({storage.sums, qd::RowMajor(BN)}, lane);
  sums.add_tile_offset({warp % (BM / Sm70WideTile::Warp::kM), warp / (BM / Sm70WideTile::Warp::kM)});
  typename K::Mma mma(storage.mainloop, tid, warp, lane, sums);
  mma.run((p.k + Sm70WideTile::Threadblock::kK - 1) / Sm70WideTile::Threadblock::kK, a, b);
  __syncthreads();
  run_epilogue<E, true, BM, BN, kExact>(storage.sums, p, bias, gate, out, ldo, tables, m0, n0, tid, K::kThreads);
}
#endif

template <Epilogue E, typename Tile, bool kExact = true>
void launch_tile(const quant::Int8Operands& p, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                 __nv_bfloat16* out, std::int64_t ldo, int band, bool prefetch, cudaStream_t stream) {
  using K = Kernel<E, Tile>;
  constexpr int kBM = Tile::Threadblock::kM, kBN = Tile::Threadblock::kN;
  const dim3 grid(static_cast<unsigned>((p.m + kBM - 1) / kBM), static_cast<unsigned>((p.n + kBN - 1) / kBN));
  const typename K::IteratorA::Params pa{qd::RowMajor(p.ldx)};
  const typename K::IteratorB::Params pb{qd::ColumnMajor(p.k)};
  qd::SituFactorTables tables{};
  if constexpr (E == Epilogue::kSitu) tables = situ_tables(stream);
  constexpr int bytes = sizeof(typename K::SharedStorage);
  auto kernel = prefetch ? &int8_kernel<E, Tile, true, kExact> : &int8_kernel<E, Tile, false, kExact>;
  set_max_dynamic_smem<bytes>(kernel);
  kernel<<<grid, K::kThreads, bytes, stream>>>(p, pa, pb, bias, gate, out, ldo, tables, band);
  MI_CUDA_CHECK_LAUNCH();
}

#if MOSSINFER_SM70_WIDE
template <Epilogue E, bool kExact = true>
void launch_wide(const quant::Int8Operands& p, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                 __nv_bfloat16* out, std::int64_t ldo, int band, cudaStream_t stream) {
  using K = Kernel<E, Sm70WideTile, Mainloop::kShared>;
  constexpr int kBM = Sm70WideTile::Threadblock::kM, kBN = Sm70WideTile::Threadblock::kN;
  const dim3 grid(static_cast<unsigned>((p.m + kBM - 1) / kBM), static_cast<unsigned>((p.n + kBN - 1) / kBN));
  const typename K::IteratorA::Params pa{qd::RowMajor(p.ldx)};
  const typename K::IteratorB::Params pb{qd::ColumnMajor(p.k)};
  qd::SituFactorTables tables{};
  if constexpr (E == Epilogue::kSitu) tables = situ_tables(stream);
  constexpr int bytes = sizeof(typename K::SharedStorage);
  // The 16-warp variant needs all of Volta's shared memory (a 128x128 tile's int32 sums next to the mainloop's two
  // stages). Where the driver keeps part of it for itself, say so instead of failing the launch with an opaque error.
  int device = 0, optin = 0, reserved = 0;
  MI_CUDA_CHECK(cudaGetDevice(&device));
  MI_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  MI_CUDA_CHECK(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device));
  if (bytes + reserved > optin) {
    throw std::runtime_error("sm70::int8_gemm: the 16-warp kernel needs " + std::to_string(bytes) +
                             " bytes of shared memory per block, this device offers " + std::to_string(optin) + " (" +
                             std::to_string(reserved) + " reserved); unset MI_SM70_INT8_WARPS for the shipped kernel");
  }
  auto kernel = &int8_kernel_wide<E>;
  set_max_dynamic_smem<bytes>(kernel);
  kernel<<<grid, K::kThreads, bytes, stream>>>(p, pa, pb, bias, gate, out, ldo, tables, band);
  MI_CUDA_CHECK_LAUNCH();
}
#endif

template <Epilogue E, bool kExact = true>
void launch(const quant::Int8Operands& p, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
            __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  const Knobs& k = knobs();
  const int n_tiles = static_cast<int>((p.n + kBandN - 1) / kBandN);
  const qd::Problem problem{int(p.m), int(p.n), int(p.k), p.ldx};
  int band_tiles = 1;
  // The L2 model's band everywhere: the old `n_tiles >= SM count -> 1` exception was meant to keep up_gate on the
  // plain order, but on the V100 band 8 measured up_gate 15.34 -> 14.27 ms and the four sites 32.56 -> 31.45 ms, so
  // the exception cost the row path ~3.4 %. MI_SM70_INT8_BAND=1 still selects the plain order.
  if (k.band == Knobs::Band::kWave || k.band == Knobs::Band::kAuto) {
    band_tiles = qd::int8_band(problem, kBandN);
  } else if (k.band == Knobs::Band::kFixed) {
    band_tiles = k.band_tiles;
  }
  const int band = std::max(1, std::min(band_tiles, n_tiles));  // band 1 is the plain x-fastest order
  // More rows reuse each weight tile during DiT prefill; short text/boundary shapes retain the smaller tile.
  const bool large = k.tile == Knobs::Tile::kLarge || (k.tile == Knobs::Tile::kAuto && p.m >= 1024);
  if (!large) {
    launch_tile<E, Sm70SmallTile, kExact>(p, bias, gate, out, ldo, band, k.l2_prefetch, stream);
    return;
  }
#if MOSSINFER_SM70_WIDE
  if (k.wide_warps) {
    launch_wide<E, kExact>(p, bias, gate, out, ldo, band, stream);
    return;
  }
#endif
  launch_tile<E, Sm70LargeTile, kExact>(p, bias, gate, out, ldo, band, k.l2_prefetch, stream);
}

// One block-path tile launch: the exact per-block fold or the fp16 pre-scale mainloop, same epilogue.
template <Epilogue E, typename Tile, bool kExact = true>
void launch_block_tile(const quant::Int8Operands& p, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                       __nv_bfloat16* out, std::int64_t ldo, int band, cudaStream_t stream) {
  using K = BlockKernel<E, Tile>;
  constexpr int kBM = Tile::Threadblock::kM, kBN = Tile::Threadblock::kN;
  const dim3 grid(static_cast<unsigned>((p.m + kBM - 1) / kBM), static_cast<unsigned>((p.n + kBN - 1) / kBN));
  const typename K::IteratorA::Params pa{qd::RowMajor(p.ldx)};
  const typename K::IteratorB::Params pb{qd::ColumnMajor(p.k)};
  qd::SituFactorTables tables{};
  if constexpr (E == Epilogue::kSitu) tables = situ_tables(stream);
  constexpr int bytes = sizeof(typename K::SharedStorage);
  auto kernel = p.b_prescale ? &int8_block_prescale_kernel<E, Tile, kExact> : &int8_block_kernel<E, Tile, kExact>;
  set_max_dynamic_smem<bytes>(kernel);
  kernel<<<grid, K::kThreads, bytes, stream>>>(p, pa, pb, bias, gate, out, ldo, tables, band);
  MI_CUDA_CHECK_LAUNCH();
}

// The block-scaled GEMM's band (the shipped L2 model) and its tile rule: the same m >= 1024 cutoff as the per-row path
// (MI_SM70_INT8_TILE overrides it), so short text/boundary shapes get the 4-warp 64x128 tile and prefill the 8-warp
// 128x128 one. The 16-warp wide variant and the L2-prefetch knob are not built for the block path.
template <Epilogue E, bool kExact = true>
void launch_block(const quant::Int8Operands& p, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                  __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  const Knobs& k = knobs();
  const int n_tiles = static_cast<int>((p.n + kBandN - 1) / kBandN);
  const qd::Problem problem{int(p.m), int(p.n), int(p.k), p.ldx};
  int band_tiles = 1;
  // The block path takes the model band everywhere, including up_gate: the row path's `n_tiles >= SM count -> 1`
  // exception was measured for the row kernel, and the block kernel's slower per-tile rate makes the band's weight
  // reuse pay even there (B512 at m=8484: four sites 1.118 -> 1.078; up_gate alone 1.178 -> 1.080).
  if (k.band == Knobs::Band::kWave || k.band == Knobs::Band::kAuto) {
    band_tiles = qd::int8_band(problem, kBandN);
  } else if (k.band == Knobs::Band::kFixed) {
    band_tiles = k.band_tiles;
  }
  const int band = std::max(1, std::min(band_tiles, n_tiles));
  const bool large = k.tile == Knobs::Tile::kLarge || (k.tile == Knobs::Tile::kAuto && p.m >= 1024);
  if (!large) {
    launch_block_tile<E, Sm70BlockSmallTile, kExact>(p, bias, gate, out, ldo, band, stream);
    return;
  }
  launch_block_tile<E, Sm70BlockTile, kExact>(p, bias, gate, out, ldo, band, stream);
}

// --- Test support: the accumulator layout proof ---------------------------------------------------------------

__global__ void int8_block_col_map_kernel(int* cols, float* stored, std::int64_t lds) {
  using K = BlockKernel<Epilogue::kPlain, Sm70BlockTile>;
  using FragmentC = typename K::Mma::FragmentC;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  FragmentC fragment;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < FragmentC::kElements; ++i) {
    // A per-element tag, unique and exactly representable: (warp * 32 + lane) * kElements + i.
    fragment[i] = static_cast<float>((warp * 32 + lane) * FragmentC::kElements + i);
    cols[(warp * 32 + lane) * FragmentC::kElements + i] = col_of(i, lane, warp);
  }
  typename K::IteratorC c({stored, qd::RowMajor(lds)}, lane);
  c.add_tile_offset({warp % (kBlockBM / kBlockWarpM), warp / (kBlockBM / kBlockWarpM)});
  c.store(fragment);
}

// Test support: the per-block MMA partials of the (0,0) tile, before any factor. The same mainloop the kernel uses,
// so a mismatch with the host int dot locates a block-boundary bug in the pipeline directly.
__global__ void int8_block_partials_kernel(quant::Int8Operands p,
                                           typename BlockKernel<Epilogue::kPlain, Sm70BlockTile>::IteratorA::Params pa,
                                           typename BlockKernel<Epilogue::kPlain, Sm70BlockTile>::IteratorB::Params pb,
                                           float* partials, std::int64_t lds) {
  using K = BlockKernel<Epilogue::kPlain, Sm70BlockTile>;
  using FragmentC = typename K::Mma::FragmentC;
  extern __shared__ __align__(16) char buffer[];
  auto& storage = *reinterpret_cast<typename K::SharedStorage*>(buffer);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  typename K::IteratorA a(pa, const_cast<std::int8_t*>(p.x_q), {int(p.m), int(p.k)}, tid, {0, 0});
  typename K::IteratorB b(pb, const_cast<std::int8_t*>(p.w), {int(p.k), int(p.n)}, tid, {0, 0});
  typename K::Mma mma(storage.data.mainloop, tid, warp, lane);
  const int steps = int(p.block) / kBlockK;
  const int nb = int(p.k / p.block);
  int total = nb * steps;
  mma.prologue(a, b, total);
  mma.gmem_wait();
  typename K::IteratorC c({partials, qd::RowMajor(lds)}, lane);
  c.add_tile_offset({warp % (kBlockBM / kBlockWarpM), warp / (kBlockBM / kBlockWarpM)});
  for (int blk = 0; blk < nb; ++blk) {
    FragmentC partial;
    partial.clear();
    mma.gemm_iters(steps, partial, a, b, blk + 1 == nb);
    c.store(partial);
    c.add_pointer_offset(kBlockBM * lds);
  }
}

}  // namespace

const char* int8_tile_name(std::int64_t m) {
  const Knobs k = knobs();
  const bool large = k.tile == Knobs::Tile::kLarge || (k.tile == Knobs::Tile::kAuto && m >= 1024);
  return large ? "128x128x32" : "64x128x32";
}

void int8_gemm(const quant::Int8Operands& op, const __nv_bfloat16* bias, __nv_bfloat16* out, std::int64_t ldo,
               cudaStream_t stream) {
  constexpr const char* name = "sm70::int8_gemm";
  const qd::Problem p = qd::check_operands(name, op);
  qd::check_output(name, "out", out, ldo, p.n);
  qd::check_vector(name, "bias", bias, /*optional=*/true);
  if (p.m == 0) return;
  if (op.w_frac != nullptr) {
    launch_block<Epilogue::kPlain>(op, bias, nullptr, out, ldo, stream);
    return;
  }
  launch<Epilogue::kPlain>(op, bias, nullptr, out, ldo, stream);
}

void int8_gemm_gated_residual(const quant::Int8Operands& op, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                              __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream,
                              quant::EpilogueRounding rounding) {
  constexpr const char* name = "sm70::int8_gemm_gated_residual";
  const qd::Problem p = qd::check_operands(name, op);
  qd::check_output(name, "residual", residual, ldr, p.n);
  qd::check_vector(name, "bias", bias, /*optional=*/true);
  qd::check_vector(name, "gate", gate, /*optional=*/false);
  if (p.m == 0) return;
  if (op.w_frac != nullptr) {
    if (quant::resolved_rounding(rounding) == quant::EpilogueRounding::kExact) {
      launch_block<Epilogue::kResidual, true>(op, bias, gate, residual, ldr, stream);
    } else {
      launch_block<Epilogue::kResidual, false>(op, bias, gate, residual, ldr, stream);
    }
    return;
  }
  if (quant::resolved_rounding(rounding) == quant::EpilogueRounding::kExact) {
    launch<Epilogue::kResidual, true>(op, bias, gate, residual, ldr, stream);
  } else {
    launch<Epilogue::kResidual, false>(op, bias, gate, residual, ldr, stream);
  }
}

void int8_gemm_situ_glu(const quant::Int8Operands& op, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  constexpr const char* name = "sm70::int8_gemm_situ_glu";
  if (op.n % (2 * qd::kUpGateGroup) != 0) {
    kernels::detail::fail(name, "n = 2F needs F % 4 == 0, got n " + std::to_string(op.n));
  }
  const qd::Problem p = qd::check_operands(name, op);
  if (out == nullptr || reinterpret_cast<std::uintptr_t>(out) % 8 != 0 || ldo < p.n / 2 || ldo % 4 != 0) {
    kernels::detail::fail(name, "out must be 8-byte aligned with a row stride >= F and a multiple of 4, got " +
                                    std::to_string(ldo));
  }
  if (p.m == 0) return;
  if (op.w_frac != nullptr) {
    if (op.frac_parts != 1) {
      kernels::detail::fail(name, "the SiTU block path needs canonical [nb, n] sidecars (frac_parts = 1)");
    }
    launch_block<Epilogue::kSitu>(op, nullptr, nullptr, out, ldo, stream);
    return;
  }
  launch<Epilogue::kSitu>(op, nullptr, nullptr, out, ldo, stream);
}

void int8_block_col_map(int* cols, float* stored, std::int64_t lds, cudaStream_t stream) {
  if (cols == nullptr || stored == nullptr || lds < kInt8BlockTileN) {
    kernels::detail::fail("sm70::int8_block_col_map",
                          "needs non-null cols and stored buffers and lds >= " + std::to_string(kInt8BlockTileN));
  }
  int8_block_col_map_kernel<<<1, kInt8BlockThreads, 0, stream>>>(cols, stored, lds);
  MI_CUDA_CHECK_LAUNCH();
}

void int8_block_partials(const quant::Int8Operands& op, float* partials, std::int64_t lds, cudaStream_t stream) {
  if (partials == nullptr || lds < kInt8BlockTileN) {
    kernels::detail::fail("sm70::int8_block_partials",
                          "needs a non-null buffer and lds >= " + std::to_string(kInt8BlockTileN));
  }
  using K = BlockKernel<Epilogue::kPlain, Sm70BlockTile>;
  const typename K::IteratorA::Params pa{qd::RowMajor(op.ldx)};
  const typename K::IteratorB::Params pb{qd::ColumnMajor(op.k)};
  constexpr int bytes = sizeof(typename K::SharedStorage);
  auto kernel = &int8_block_partials_kernel;
  set_max_dynamic_smem<bytes>(kernel);
  kernel<<<1, K::kThreads, bytes, stream>>>(op, pa, pb, partials, lds);
  MI_CUDA_CHECK_LAUNCH();
}

namespace {

// Every tile and epilogue kernel the dispatcher can pick, for GpuSm70Resources, named for the MI_SM70_INT8_TILE and
// MI_SM70_INT8_WARPS values that select them.
template <Epilogue E, typename Tile, bool kPrefetch = false>
void append_int8_facts(std::vector<KernelFacts>& out, const char* name) {
  cudaFuncAttributes a{};
  MI_CUDA_CHECK(cudaFuncGetAttributes(&a, &int8_kernel<E, Tile, kPrefetch>));
  out.push_back({name, Kernel<E, Tile>::kThreads, a.numRegs, static_cast<int>(a.localSizeBytes),
                 static_cast<int>(sizeof(typename Kernel<E, Tile>::SharedStorage))});
}

// The block-scaled instantiations: two tiles x two fold policies, one kernel per epilogue.
template <Epilogue E, typename Tile, bool kPreScale>
void append_int8_block_facts(std::vector<KernelFacts>& out, const char* name) {
  cudaFuncAttributes a{};
  auto kernel = kPreScale ? &int8_block_prescale_kernel<E, Tile> : &int8_block_kernel<E, Tile>;
  MI_CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
  out.push_back({name, BlockKernel<E, Tile>::kThreads, a.numRegs, static_cast<int>(a.localSizeBytes),
                 static_cast<int>(sizeof(typename BlockKernel<E, Tile>::SharedStorage))});
}

}  // namespace

std::vector<KernelFacts> int8_kernel_facts() {
  std::vector<KernelFacts> out;
  if (!volta()) return out;
  append_int8_block_facts<Epilogue::kPlain, Sm70BlockTile, false>(out, "int8 block plain 128x128");
  append_int8_block_facts<Epilogue::kResidual, Sm70BlockTile, false>(out, "int8 block residual 128x128");
  append_int8_block_facts<Epilogue::kSitu, Sm70BlockTile, false>(out, "int8 block situ 128x128");
  append_int8_block_facts<Epilogue::kPlain, Sm70BlockTile, true>(out, "int8 block pre plain 128x128");
  append_int8_block_facts<Epilogue::kResidual, Sm70BlockTile, true>(out, "int8 block pre residual 128x128");
  append_int8_block_facts<Epilogue::kSitu, Sm70BlockTile, true>(out, "int8 block pre situ 128x128");
  append_int8_block_facts<Epilogue::kPlain, Sm70BlockSmallTile, false>(out, "int8 block plain 64x128");
  append_int8_block_facts<Epilogue::kResidual, Sm70BlockSmallTile, false>(out, "int8 block residual 64x128");
  append_int8_block_facts<Epilogue::kSitu, Sm70BlockSmallTile, false>(out, "int8 block situ 64x128");
  append_int8_block_facts<Epilogue::kPlain, Sm70BlockSmallTile, true>(out, "int8 block pre plain 64x128");
  append_int8_block_facts<Epilogue::kResidual, Sm70BlockSmallTile, true>(out, "int8 block pre residual 64x128");
  append_int8_block_facts<Epilogue::kSitu, Sm70BlockSmallTile, true>(out, "int8 block pre situ 64x128");
  append_int8_facts<Epilogue::kPlain, Sm70LargeTile>(out, "int8 plain 128x128");
  append_int8_facts<Epilogue::kResidual, Sm70LargeTile>(out, "int8 residual 128x128");
  append_int8_facts<Epilogue::kSitu, Sm70LargeTile>(out, "int8 situ 128x128");
  append_int8_facts<Epilogue::kPlain, Sm70SmallTile>(out, "int8 plain 64x128");
  append_int8_facts<Epilogue::kResidual, Sm70SmallTile>(out, "int8 residual 64x128");
  append_int8_facts<Epilogue::kSitu, Sm70SmallTile>(out, "int8 situ 64x128");
  // The MI_SM70_INT8_L2_PREFETCH=1 instantiations, which are what the knob selects.
  append_int8_facts<Epilogue::kPlain, Sm70LargeTile, true>(out, "int8 plain 128x128 pf");
  append_int8_facts<Epilogue::kResidual, Sm70LargeTile, true>(out, "int8 residual 128x128 pf");
  append_int8_facts<Epilogue::kSitu, Sm70LargeTile, true>(out, "int8 situ 128x128 pf");
  append_int8_facts<Epilogue::kPlain, Sm70SmallTile, true>(out, "int8 plain 64x128 pf");
  append_int8_facts<Epilogue::kResidual, Sm70SmallTile, true>(out, "int8 residual 64x128 pf");
  append_int8_facts<Epilogue::kSitu, Sm70SmallTile, true>(out, "int8 situ 64x128 pf");
#if MOSSINFER_SM70_WIDE
  append_int8_facts<Epilogue::kPlain, Sm70WideTile>(out, "int8 plain 128x128 w16");
  append_int8_facts<Epilogue::kResidual, Sm70WideTile>(out, "int8 residual 128x128 w16");
  append_int8_facts<Epilogue::kSitu, Sm70WideTile>(out, "int8 situ 128x128 w16");
#endif
  return out;
}

}  // namespace mi::kernels::sm70
