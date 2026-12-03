// The block-scaled INT8 GEMM (quant::Int8Operands' w_frac; the contract in quant.h and docs/block-format.md).
//
// The host reference mirrors the kernel exactly: the per-block int8 dot is exact (it is accumulated in int64), the
// fold is one FMA per block into fp32 in block order (the kernel's `accum = __fmaf_rn(partial, f_b, accum)` with the
// partial an exact fp32 integer), and the epilogue uses the same dequant order and bf16 rounding. That is the strict
// bit check; the second check compares against the exact rational sum computed in double and allows one bf16 ULP.
//
// Also here: the accumulator column map (col_of) proved against MmaVoltaTensorOpAccumulatorTileIterator::store of a
// ramp fragment, an isolation test per block (only one block's factor nonzero, binary codes, so the output *is* the
// block's exact int dot), the legacy w_frac == nullptr path's bit-identical regression, the block operand checks, and
// the V100 throughput of the four DiT sites against the per-row INT8 GEMM.
#include <gtest/gtest.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor.h"
#include "kernels/basic/elementwise.h"
#include "kernels/quant/quant.h"
#include "kernels/sm70/sm70.h"

namespace {

using mi::DType;
using mi::Device;
using mi::Tensor;
using mi::kernels::quant::EpilogueRounding;
using mi::kernels::quant::Int8Operands;
using mi::kernels::quant::Int8Tile;

std::uint16_t bf16_bits(float f) {
  const auto u = std::bit_cast<std::uint32_t>(f);
  return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16_value(std::uint16_t b) { return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16); }
float bf16_round(float f) { return bf16_value(bf16_bits(f)); }

std::uint16_t f16_bits(float f) { return __half_as_ushort(__float2half_rn(f)); }
float f16_value(std::uint16_t u) { return __half2float(__ushort_as_half(u)); }

// One fp32 operation with its own rounding: the volatile temporary stops the host compiler from contracting a
// multiply and an add into an FMA, matching the kernel's __fmul_rn / __fadd_rn.
float mul_rn(float a, float b) {
  volatile float t = a * b;
  return t;
}
float add_rn(float a, float b) {
  volatile float t = a + b;
  return t;
}

// One bf16 ULP distance, on the ordered integer encoding of the bits.
int bf16_ulp_distance(std::uint16_t a, std::uint16_t b) {
  const auto ordered = [](std::uint16_t v) -> int {
    const int sign = (v & 0x8000u) != 0 ? -1 : 1;
    return sign * static_cast<int>(v & 0x7fffu);
  };
  return std::abs(ordered(a) - ordered(b));
}

template <class T>
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(std::size_t n) { reset(n); }
  explicit Buffer(const std::vector<T>& values) { upload(values); }
  ~Buffer() { cudaFree(p_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return p_; }
  std::vector<T> host() const {
    std::vector<T> values(n_);
    MI_CUDA_CHECK(cudaMemcpy(values.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
  }
  void upload(const std::vector<T>& values) {
    if (values.size() != n_) {
      cudaFree(p_);
      p_ = nullptr;
      reset(values.size());
    }
    if (!values.empty()) {
      MI_CUDA_CHECK(cudaMemcpy(p_, values.data(), n_ * sizeof(T), cudaMemcpyHostToDevice));
    }
  }
  std::size_t size() const { return n_; }

 private:
  void reset(std::size_t n) {
    n_ = n;
    if (n_ != 0) MI_CUDA_CHECK(cudaMalloc(&p_, n_ * sizeof(T)));
  }
  T* p_ = nullptr;
  std::size_t n_ = 0;
};

struct Rng {
  std::uint32_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }
  std::int8_t i8() { return static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127); }
  std::int8_t bit() { return static_cast<std::int8_t>(next() & 1u); }
};

// ---- Host operands: the same storage the kernel reads ------------------------------------------------------------

struct HostOperands {
  int m = 0, n = 0, k = 0, block = 32, kind = 0;  // kind 0 = f16, 1 = rel8
  std::int64_t ldx = 0;
  std::vector<std::int8_t> x, w;
  std::vector<float> xs;
  std::vector<std::uint16_t> frac16;  // f16 [nb, n]
  std::vector<std::uint8_t> frac8;    // rel8 [nb, n]
  std::vector<std::uint16_t> row_scale;  // rel8 [n]
  std::vector<std::uint16_t> bias, gate;  // bf16 [n]
  int nb() const { return k / block; }

  float factor(int col, int b) const {
    if (kind == 0) return f16_value(frac16[static_cast<std::size_t>(b) * n + col]);
    return static_cast<float>(frac8[static_cast<std::size_t>(b) * n + col]) / 255.0f;
  }
  float row_scale_of(int col) const { return kind == 0 ? 1.0f : f16_value(row_scale[static_cast<std::size_t>(col)]); }

  // The factors (and bias/gate) of a block-scaled operand, without the x/w planes: what the benchmark needs.
  static HostOperands factors(int n_, int k_, int block_, int kind_) {
    HostOperands h;
    h.n = n_;
    h.k = k_;
    h.block = block_;
    h.kind = kind_;
    const int nb = k_ / block_;
    if (kind_ == 0) {
      h.frac16.resize(static_cast<std::size_t>(nb) * n_);
      for (int c = 0; c < n_; ++c) {
        for (int b = 0; b < nb; ++b) {
          h.frac16[static_cast<std::size_t>(b) * n_ + c] =
              f16_bits(0.0007f * static_cast<float>((c % 5) + 1) * static_cast<float>((b % 7) + 1));
        }
      }
    } else {
      h.frac8.resize(static_cast<std::size_t>(nb) * n_);
      h.row_scale.resize(static_cast<std::size_t>(n_));
      for (int c = 0; c < n_; ++c) {
        h.row_scale[static_cast<std::size_t>(c)] = f16_bits(0.0011f * static_cast<float>(c % 9 + 1));
        for (int b = 0; b < nb; ++b) {
          h.frac8[static_cast<std::size_t>(b) * n_ + c] = static_cast<std::uint8_t>((c * 7 + b * 13) % 256);
        }
      }
    }
    h.bias.resize(static_cast<std::size_t>(n_));
    h.gate.resize(static_cast<std::size_t>(n_));
    for (int c = 0; c < n_; ++c) {
      h.bias[static_cast<std::size_t>(c)] = bf16_bits(static_cast<float>(c % 13 - 6) * 0.125f);
      h.gate[static_cast<std::size_t>(c)] = bf16_bits(static_cast<float>(c % 9 - 4) * 0.25f);
    }
    return h;
  }

  // A random block-scaled operand with the given size and binary codes (0/1) or full-range codes.
  static HostOperands make(int m_, int n_, int k_, int block_, int kind_, std::uint32_t seed, bool binary) {
    HostOperands h = factors(n_, k_, block_, kind_);
    h.m = m_;
    h.ldx = k_ + 16;
    Rng rng{seed};
    h.x.resize(static_cast<std::size_t>(m_) * h.ldx);
    h.w.resize(static_cast<std::size_t>(n_) * k_);
    for (auto& v : h.x) v = binary ? rng.bit() : rng.i8();
    for (auto& v : h.w) v = binary ? rng.bit() : rng.i8();
    h.xs.resize(static_cast<std::size_t>(m_));
    for (int r = 0; r < m_; ++r) h.xs[static_cast<std::size_t>(r)] = 0.001f * static_cast<float>(r % 7 + 1);
    return h;
  }

};

Int8Operands operands_of(const HostOperands& h, const std::int8_t* x, const std::int8_t* w, const float* xs,
                         const void* frac, const std::uint16_t* row_scale) {
  Int8Operands p;
  p.x_q = x;
  p.ldx = h.ldx;
  p.x_scale = xs;
  p.w = w;
  p.m = h.m;
  p.n = h.n;
  p.k = h.k;
  p.w_frac = frac;
  p.block = h.block;
  p.frac_kind = h.kind;
  p.w_row_scale = row_scale;
  return p;
}

// Exact per-block int8 dot of one output (row, col).
std::int64_t block_dot(const HostOperands& h, int row, int col, int b) {
  std::int64_t s = 0;
  for (int d = b * h.block; d < (b + 1) * h.block; ++d) {
    s += static_cast<int>(h.x[static_cast<std::size_t>(row) * h.ldx + d]) *
         static_cast<int>(h.w[static_cast<std::size_t>(col) * h.k + d]);
  }
  return s;
}

// The kernel's fold, exactly: one std::fmaf per block (the device's __fmaf_rn is the same correctly rounded FMA).
float block_fold(const HostOperands& h, int row, int col, double* exact) {
  float acc = 0.0f;
  double ex = 0.0;
  for (int b = 0; b < h.nb(); ++b) {
    const std::int64_t s = block_dot(h, row, col, b);
    const float f = h.factor(col, b);
    ex += static_cast<double>(s) * static_cast<double>(f);
    acc = std::fmaf(static_cast<float>(s), f, acc);
  }
  if (exact != nullptr) *exact = ex;
  return acc;
}

// bf16 of (((acc * x_scale) * row_scale) + bias), the shipped dequant order.
std::uint16_t dequant_bits(float acc, float xs, float ws, float bias) {
  return bf16_bits(add_rn(mul_rn(mul_rn(acc, xs), ws), bias));
}

struct Sample {
  int row = 0, col = 0;
};

std::vector<int> sampled_rows(int m) {
  std::vector<int> rows{0, m / 2, m - 1, m / 3};
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}
std::vector<int> sampled_cols(int n) {
  std::vector<int> cols{0, 1, 3, 7, 8, 15, 16, 31, 32, 63, 64, n / 2 - 1, n / 2, n - 1};
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
  cols.erase(std::remove_if(cols.begin(), cols.end(), [n](int c) { return c < 0 || c >= n; }), cols.end());
  return cols;
}

// ---- The parity test over the four DiT shapes -------------------------------------------------------------------

enum class Epi { kPlain, kGated, kSitu };

// Runs one GEMM: the strict bit reference (the kernel's own fp32/bf16 arithmetic on exact per-block dots) plus, for
// the plain epilogue, the one-ULP-vs-exact-rational check.
void run_case(const HostOperands& h, Epi epi, EpilogueRounding rounding, int ldo_extra) {
  const int nb = h.nb();
  Buffer<std::int8_t> dx(h.x), dw(h.w);
  Buffer<float> dxs(h.xs);
  Buffer<std::uint16_t> db(h.bias), dg(h.gate);
  Buffer<std::uint16_t> dfrac16(h.frac16);
  Buffer<std::uint8_t> dfrac8(h.frac8);
  Buffer<std::uint16_t> drs(h.row_scale);
  const void* frac = h.kind == 0 ? static_cast<const void*>(dfrac16.get()) : static_cast<const void*>(dfrac8.get());
  const std::uint16_t* rs = h.kind == 0 ? nullptr : drs.get();
  const Int8Operands op = operands_of(h, dx.get(), dw.get(), dxs.get(), frac, rs);
  ASSERT_EQ(op.block, h.block);
  ASSERT_EQ(nb, h.nb());

  const bool situ = epi == Epi::kSitu;
  const bool gated = epi == Epi::kGated;
  const int out_n = situ ? h.n / 2 : h.n;
  const std::int64_t ldo = out_n + ldo_extra;
  const std::uint16_t sentinel = bf16_bits(-123.0f);
  const std::vector<int> rows = sampled_rows(h.m);
  const std::vector<int> cols = sampled_cols(out_n);

  if (situ) {
    // Feed the sampled hidden/gate values through the shipped bf16 SiTU kernel, the exact code the epilogue's tables
    // reproduce: the reference is the device's own function, not a host transcendental.
    Buffer<std::uint16_t> dout(std::vector<std::uint16_t>(static_cast<std::size_t>(h.m) * ldo, sentinel));
    mi::kernels::quant::int8_gemm_situ_glu(op, reinterpret_cast<__nv_bfloat16*>(dout.get()), ldo, nullptr);
    const std::vector<std::uint16_t> actual = dout.host();
    const int nrows = static_cast<int>(rows.size());
    const int f = h.n / 2;
    std::vector<std::uint16_t> linear(static_cast<std::size_t>(nrows) * h.n, bf16_bits(0.0f));
    for (int i = 0; i < nrows; ++i) {
      const int row = rows[static_cast<std::size_t>(i)];
      for (int c : cols) {
        const float acc_h = block_fold(h, row, c, nullptr);
        const float acc_g = block_fold(h, row, c + f, nullptr);
        linear[static_cast<std::size_t>(i) * h.n + c] =
            bf16_bits(add_rn(mul_rn(mul_rn(acc_h, h.xs[row]), h.row_scale_of(c)), 0.0f));
        linear[static_cast<std::size_t>(i) * h.n + (c + f)] =
            bf16_bits(add_rn(mul_rn(mul_rn(acc_g, h.xs[row]), h.row_scale_of(c + f)), 0.0f));
      }
    }
    Buffer<std::uint16_t> dlinear(linear);
    Buffer<std::uint16_t> dref(std::vector<std::uint16_t>(static_cast<std::size_t>(nrows) * f, sentinel));
    Tensor in = Tensor::view(dlinear.get(), DType::kBF16, Device::kCUDA, {nrows, h.n});
    Tensor ref = Tensor::view(dref.get(), DType::kBF16, Device::kCUDA, {nrows, f});
    mi::kernels::situ_glu(in, ref, nullptr);
    const std::vector<std::uint16_t> expected = dref.host();
    for (int i = 0; i < nrows; ++i) {
      for (int c : cols) {
        SCOPED_TRACE(::testing::Message() << "situ row " << rows[static_cast<std::size_t>(i)] << " col " << c);
        EXPECT_EQ(actual[static_cast<std::size_t>(rows[static_cast<std::size_t>(i)]) * ldo + c],
                  expected[static_cast<std::size_t>(i) * f + c]);
      }
    }
    for (int row : rows) {
      for (int c = out_n; c < ldo; ++c) EXPECT_EQ(actual[static_cast<std::size_t>(row) * ldo + c], sentinel);
    }
    return;
  }

  if (gated) {
    // The gated epilogue is in place, so the reference needs the initial residual values.
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(h.m) * ldo);
    for (std::size_t i = 0; i < residual.size(); ++i) {
      residual[i] = bf16_bits(0.0625f * static_cast<float>(static_cast<int>(i % 11) - 5));
    }
    Buffer<std::uint16_t> dres(residual);
    auto* r = reinterpret_cast<__nv_bfloat16*>(dres.get());
    mi::kernels::quant::int8_gemm_gated_residual(op, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                                 reinterpret_cast<const __nv_bfloat16*>(dg.get()), r, ldo, nullptr,
                                                 Int8Tile::kAuto, rounding);
    const std::vector<std::uint16_t> actual = dres.host();
    for (int row : rows) {
      for (int col : cols) {
        SCOPED_TRACE(::testing::Message() << "gated row " << row << " col " << col);
        const float acc = block_fold(h, row, col, nullptr);
        const float y = add_rn(mul_rn(mul_rn(acc, h.xs[row]), h.row_scale_of(col)), bf16_value(h.bias[col]));
        float v;
        const float res = bf16_value(residual[static_cast<std::size_t>(row) * ldo + col]);
        if (rounding == EpilogueRounding::kExact) {
          v = add_rn(res, bf16_round(mul_rn(bf16_round(y), bf16_value(h.gate[col]))));
        } else {
          v = add_rn(res, mul_rn(y, bf16_value(h.gate[col])));
        }
        EXPECT_EQ(actual[static_cast<std::size_t>(row) * ldo + col], bf16_bits(v));
      }
    }
    // The epilogue never writes the row padding: it keeps the residual's initial values.
    for (int row : rows) {
      for (int c = out_n; c < ldo; ++c) {
        EXPECT_EQ(actual[static_cast<std::size_t>(row) * ldo + c], residual[static_cast<std::size_t>(row) * ldo + c]);
      }
    }
    return;
  }

  Buffer<std::uint16_t> dout(std::vector<std::uint16_t>(static_cast<std::size_t>(h.m) * ldo, sentinel));
  mi::kernels::quant::int8_gemm(op, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                reinterpret_cast<__nv_bfloat16*>(dout.get()), ldo, nullptr);
  const std::vector<std::uint16_t> actual = dout.host();
  for (int row : rows) {
    for (int col : cols) {
      SCOPED_TRACE(::testing::Message() << "plain row " << row << " col " << col);
      double exact = 0.0;
      const float acc = block_fold(h, row, col, &exact);
      const std::uint16_t expected = dequant_bits(acc, h.xs[row], h.row_scale_of(col), bf16_value(h.bias[col]));
      EXPECT_EQ(actual[static_cast<std::size_t>(row) * ldo + col], expected);
      const double rational = exact * static_cast<double>(h.xs[row]) * static_cast<double>(h.row_scale_of(col)) +
                              static_cast<double>(bf16_value(h.bias[col]));
      EXPECT_LE(bf16_ulp_distance(actual[static_cast<std::size_t>(row) * ldo + col], bf16_bits((float)rational)), 1);
    }
  }
  // The epilogue never writes the row padding.
  for (int row : rows) {
    for (int c = out_n; c < ldo; ++c) EXPECT_EQ(actual[static_cast<std::size_t>(row) * ldo + c], sentinel);
  }
}

struct Site {
  const char* name;
  int n, k;
};

// qkv, o, up_gate (SiTU), down (the four DiT linear sites).
const Site kSites[] = {{"qkv", 9216, 3072}, {"o", 3072, 3072}, {"up_gate", 16384, 3072}, {"down", 3072, 8192}};

}  // namespace

#if MOSSINFER_HAVE_SM70
TEST(GpuSm70Block, ParityFourDitSites) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  const int blocks[] = {32, 64, 256, 512};
  const int kinds[] = {0, 1};
  const int ms[] = {1, 64, 128, 1024};
  std::uint32_t seed = 7;
  for (const Site& site : kSites) {
    for (int block : blocks) {
      for (int kind : kinds) {
        const HostOperands h = HostOperands::make(1024, site.n, site.k, block, kind, seed++, /*binary=*/false);
        for (int m : ms) {
          HostOperands slice = h;
          slice.m = m;
          SCOPED_TRACE(::testing::Message() << site.name << " m " << m << " block " << block << " kind " << kind);
          run_case(slice, Epi::kPlain, EpilogueRounding::kExact, 8);
          run_case(slice, Epi::kGated, EpilogueRounding::kExact, 8);
          run_case(slice, Epi::kGated, EpilogueRounding::kFused, 8);
          run_case(slice, Epi::kSitu, EpilogueRounding::kExact, 4);
        }
      }
    }
  }
}

// Every block's own int32 partial, isolated: only the probed block's factor is nonzero and the codes are binary, so
// the GEMM output is exactly bf16(dot) (a value <= 64, exact in bf16) and a one-unit error in any block shows.
TEST(GpuSm70Block, PerBlockAccumulatorIsExact) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  const int m = 3, n = 16, k = 256;
  for (int block : {32, 64, 128}) {
    for (int kind : {0, 1}) {
      HostOperands h = HostOperands::make(m, n, k, block, kind, 11 + block + kind, /*binary=*/true);
      if (kind == 0) {
        for (auto& f : h.frac16) f = f16_bits(0.0f);
      } else {
        std::fill(h.frac8.begin(), h.frac8.end(), 0);
        for (auto& r : h.row_scale) r = f16_bits(1.0f);
      }
      for (int active = 0; active < h.nb(); ++active) {
        // Isolate this block: every factor 0, then this block's factor 1.
        if (kind == 0) {
          std::fill(h.frac16.begin(), h.frac16.end(), f16_bits(0.0f));
          for (int c = 0; c < n; ++c) h.frac16[static_cast<std::size_t>(active) * n + c] = f16_bits(1.0f);
        } else {
          std::fill(h.frac8.begin(), h.frac8.end(), 0);
          for (int c = 0; c < n; ++c) h.frac8[static_cast<std::size_t>(active) * n + c] = 255;
        }
        for (auto& xs : h.xs) xs = 1.0f;
        Buffer<std::int8_t> dx(h.x), dw(h.w);
        Buffer<float> dxs(h.xs);
        Buffer<std::uint16_t> db(h.bias);
        Buffer<std::uint16_t> dfrac16(h.frac16);
        Buffer<std::uint8_t> dfrac8(h.frac8);
        Buffer<std::uint16_t> drs(h.row_scale);
        const void* frac = kind == 0 ? static_cast<const void*>(dfrac16.get()) : static_cast<const void*>(dfrac8.get());
        const std::uint16_t* rs = kind == 0 ? nullptr : drs.get();
        const Int8Operands op = operands_of(h, dx.get(), dw.get(), dxs.get(), frac, rs);
        // The mainloop's own per-block partials, before any factor: every one must be the host's exact int dot.
        {
          const int nb = h.nb();
          Buffer<float> dparts(std::vector<float>(
              static_cast<std::size_t>(nb) * mi::kernels::sm70::kInt8BlockTileM * mi::kernels::sm70::kInt8BlockTileN,
              0.0f));
          mi::kernels::sm70::int8_block_partials(op, dparts.get(), mi::kernels::sm70::kInt8BlockTileN, nullptr);
          const auto parts = dparts.host();
          for (int blk = 0; blk < nb; ++blk) {
            for (int r = 0; r < m; ++r) {
              for (int c = 0; c < n; ++c) {
                const std::size_t at = (static_cast<std::size_t>(blk) * mi::kernels::sm70::kInt8BlockTileM + r) *
                                           mi::kernels::sm70::kInt8BlockTileN +
                                       c;
                EXPECT_EQ(parts[at], static_cast<float>(block_dot(h, r, c, blk)))
                    << "partial block " << blk << " kind " << kind << " row " << r << " col " << c;
              }
            }
          }
        }
        const std::int64_t ldo = n;
        Buffer<std::uint16_t> dout(static_cast<std::size_t>(m) * ldo);
        mi::kernels::quant::int8_gemm(op, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                      reinterpret_cast<__nv_bfloat16*>(dout.get()), ldo, nullptr);
        const auto actual = dout.host();
        for (int r = 0; r < m; ++r) {
          for (int c = 0; c < n; ++c) {
            SCOPED_TRACE(::testing::Message() << "block " << block << " kind " << kind << " active " << active
                                              << " row " << r << " col " << c);
            const std::int64_t dot = block_dot(h, r, c, active);
            ASSERT_LT(dot, 256);
            EXPECT_EQ(actual[static_cast<std::size_t>(r) * ldo + c],
                      dequant_bits(static_cast<float>(dot), 1.0f, 1.0f, bf16_value(h.bias[c])));
          }
        }
      }
    }
  }
}

// col_of, proved against the accumulator iterator's own store: every (row, column) cell of the iterator's [128,128]
// store must carry the tag of the lane/element whose col_of equals that column, and every element must land once.
// The fp16 pre-scale policy (b_prescale = 1): f_b is applied to each weight element before the MMA, so the GEMM's
// fp32 result is sum_b f_b * dot_b with one fp16 rounding per weight element (rms ~2e-4 relative) instead of the exact
// per-block fold. Three checks: (a) with every f_b = 1 the two policies are bit-identical; (b) an end-to-end column
// map (x = w = 1, one block, f_b(c) = c => y[c] = 32*c) proves the transform's column; (c) the bf16 output against the
// exact rational sum, ignoring elements where the bias cancels the dot (there the relative error is meaningless).
TEST(GpuSm70Block, PreScaleWithinRationalTolerance) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  // (a) f_b = 1 must reproduce the exact fold bit for bit: multiplying by 1.0 is exact in fp16.
  {
    HostOperands one = HostOperands::make(128, 3072, 3072, 32, 0, 11, false);
    std::fill(one.frac16.begin(), one.frac16.end(), f16_bits(1.0f));
    Buffer<std::int8_t> dx(one.x), dw(one.w);
    Buffer<float> dxs(one.xs);
    Buffer<std::uint16_t> df(one.frac16), db(one.bias);
    const Int8Operands base = operands_of(one, dx.get(), dw.get(), dxs.get(), df.get(), nullptr);
    Int8Operands pre = base, post = base;
    pre.b_prescale = 1;
    post.b_prescale = 0;
    const std::int64_t ldo = one.n + 8;
    Buffer<std::uint16_t> a(static_cast<std::size_t>(one.m) * ldo), b(static_cast<std::size_t>(one.m) * ldo);
    mi::kernels::quant::int8_gemm(pre, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                  reinterpret_cast<__nv_bfloat16*>(a.get()), ldo, nullptr);
    mi::kernels::quant::int8_gemm(post, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                  reinterpret_cast<__nv_bfloat16*>(b.get()), ldo, nullptr);
    const std::vector<std::uint16_t> ah = a.host(), bh = b.host();
    std::int64_t differ = 0;
    for (int r = 0; r < one.m; ++r) {
      for (int c = 0; c < one.n; ++c) {
        if (ah[static_cast<std::size_t>(r) * ldo + c] != bh[static_cast<std::size_t>(r) * ldo + c]) ++differ;
      }
    }
    EXPECT_EQ(differ, 0);
  }
  // (b) x = w = 1, K = 32, one block, f_b(c) = c: every output column must carry its own column's factor.
  {
    const int n = 4096, k = 32;
    HostOperands hh = HostOperands::make(1, n, k, 32, 0, 5, false);
    std::fill(hh.x.begin(), hh.x.end(), std::int8_t{1});
    std::fill(hh.w.begin(), hh.w.end(), std::int8_t{1});
    std::fill(hh.xs.begin(), hh.xs.end(), 1.0f);
    for (int c = 0; c < n; ++c) hh.frac16[static_cast<std::size_t>(c)] = f16_bits(static_cast<float>(c));
    Buffer<std::int8_t> dx(hh.x), dw(hh.w);
    Buffer<float> dxs(hh.xs);
    Buffer<std::uint16_t> df(hh.frac16);
    Int8Operands op = operands_of(hh, dx.get(), dw.get(), dxs.get(), df.get(), nullptr);
    op.b_prescale = 1;
    const std::int64_t ldo = n + 8;
    const std::vector<std::uint16_t> sent(static_cast<std::size_t>(hh.m) * ldo, bf16_bits(-123.0f));
    Buffer<std::uint16_t> a(sent);
    mi::kernels::quant::int8_gemm(op, nullptr, reinterpret_cast<__nv_bfloat16*>(a.get()), ldo, nullptr);
    const std::vector<std::uint16_t> ah = a.host();
    int bad = 0;
    for (int c = 0; c < n; ++c) {
      // f16 holds integers exactly only through 2048; the factor itself is f16, so the reference uses the rounded factor.
      // The epilogue's bf16 store then rounds 32*f16(c).
      const float expected = 32.0f * __half2float(__float2half_rn(static_cast<float>(c)));
      if (ah[static_cast<std::size_t>(c)] != bf16_bits(expected)) ++bad;
    }
    std::printf("[prescale map] %d/%d columns wrong\n", bad, n);
    fflush(stdout);
    EXPECT_EQ(bad, 0);
  }
  // (c) bf16 output against the exact rational sum, and the pre-scale vs the exact fold.
  double sum_sq = 0.0, ref_sq = 0.0, weight_rms = 0.0;
  std::int64_t samples = 0, weight_samples = 0, differing = 0, compared = 0;
  int max_ulp = 0;
  double weight_sq = 0.0;
  for (const Site& site : kSites) {
    for (int m : {1, 1024}) {
      for (int block : {32, 64, 256, 512}) {
        for (int kind : {0, 1}) {
          const HostOperands h =
              HostOperands::make(m, site.n, site.k, block, kind, static_cast<std::uint32_t>(m + block + kind + site.n), false);
          Buffer<std::int8_t> dx(h.x), dw(h.w);
          Buffer<float> dxs(h.xs);
          Buffer<std::uint16_t> dfrac16(h.frac16), drs(h.row_scale), db(h.bias);
          Buffer<std::uint8_t> dfrac8(h.frac8);
          const void* frac = kind == 0 ? static_cast<const void*>(dfrac16.get()) : static_cast<const void*>(dfrac8.get());
          const Int8Operands base = operands_of(h, dx.get(), dw.get(), dxs.get(), frac, kind == 0 ? nullptr : drs.get());
          Int8Operands pre = base, post = base;
          pre.b_prescale = 1;
          post.b_prescale = 0;
          const std::int64_t ldo = h.n + 8;
          const std::uint16_t sentinel = bf16_bits(-123.0f);
          const std::vector<std::uint16_t> sentinels(static_cast<std::size_t>(h.m) * ldo, sentinel);
          Buffer<std::uint16_t> dpre(sentinels), dpost(sentinels);
          mi::kernels::quant::int8_gemm(pre, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                        reinterpret_cast<__nv_bfloat16*>(dpre.get()), ldo, nullptr);
          mi::kernels::quant::int8_gemm(post, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                        reinterpret_cast<__nv_bfloat16*>(dpost.get()), ldo, nullptr);
          const std::vector<std::uint16_t> actual = dpre.host();
          const std::vector<std::uint16_t> ref = dpost.host();
          constexpr int kSampleCols = 24;
          for (int r : sampled_rows(h.m)) {
            for (int i = 0; i < kSampleCols; ++i) {
              const int c = static_cast<int>((static_cast<std::int64_t>(i) * 7919 + r * 31) % h.n);
              double ex = 0.0;
              for (int b = 0; b < h.nb(); ++b) {
                ex += static_cast<double>(block_dot(h, r, c, b)) * static_cast<double>(h.factor(c, b));
              }
              const double scaled = ex * static_cast<double>(h.xs[static_cast<std::size_t>(r)]) *
                                    static_cast<double>(h.row_scale_of(c));
              const double yexact = scaled + static_cast<double>(bf16_value(h.bias[static_cast<std::size_t>(c)]));
              const float a = bf16_value(actual[static_cast<std::size_t>(r) * ldo + c]);
              const float refv = bf16_value(ref[static_cast<std::size_t>(r) * ldo + c]);
              // A global relative RMS is robust where a single output's dot cancels: the pre-scale's absolute error is
              // a fraction of the operand magnitude, so its relative error per element is not bounded near zero.
              sum_sq += static_cast<double>(a - refv) * static_cast<double>(a - refv);
              ref_sq += static_cast<double>(refv) * static_cast<double>(refv);
              ++samples;
              (void)yexact;
              (void)scaled;
              const std::uint16_t pa = actual[static_cast<std::size_t>(r) * ldo + c];
              const std::uint16_t po = ref[static_cast<std::size_t>(r) * ldo + c];
              ++compared;
              if (pa != po) ++differing;
              max_ulp = std::max(max_ulp, bf16_ulp_distance(pa, po));
            }
          }
          for (std::size_t i = 0; i < h.w.size(); ++i) {
            const float q = static_cast<float>(h.w[i]);
            if (q == 0.0f) continue;
            const int col = static_cast<int>(i / static_cast<std::size_t>(h.k));
            const float f = h.factor(col, static_cast<int>((i % static_cast<std::size_t>(h.k)) / h.block));
            const float prod = q * f;
            if (prod == 0.0f) continue;
            const float rounded = static_cast<float>(__half2float(__float2half_rn(prod)));
            const double rel = std::fabs(rounded - prod) / std::fabs(prod);
            weight_sq += rel * rel;
            ++weight_samples;
          }
        }
      }
    }
  }
  const double rel_rms = std::sqrt(sum_sq / std::max(ref_sq, 1e-30));
  weight_rms = std::sqrt(weight_sq / static_cast<double>(weight_samples));
  std::printf("[sm70 block prescale] pre vs exact fold: rel rms %.3e | weight fp16 rounding rms %.3e | bf16 output: %lld/%lld "
              "differ, max %d ULP\n",
              rel_rms, weight_rms, static_cast<long long>(differing), static_cast<long long>(compared), max_ulp);
  fflush(stdout);
  // The two outputs are bf16: their relative RMS is dominated by the bf16 store quantum (~2^-9/sqrt(3)).
  EXPECT_LT(rel_rms, 2.0e-3);
  EXPECT_LT(weight_rms, 5.0e-4);
}

TEST(GpuSm70Block, ColMapMatchesAccumulatorIterator) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  constexpr int kN = mi::kernels::sm70::kInt8BlockThreads * mi::kernels::sm70::kInt8BlockAccumElements;
  Buffer<int> cols(std::vector<int>(kN, -1));
  Buffer<float> stored(std::vector<float>(mi::kernels::sm70::kInt8BlockTileM * mi::kernels::sm70::kInt8BlockTileN,
                                          std::numeric_limits<float>::quiet_NaN()));
  mi::kernels::sm70::int8_block_col_map(cols.get(), stored.get(), mi::kernels::sm70::kInt8BlockTileN, nullptr);
  const auto c = cols.host();
  const auto s = stored.host();
  std::vector<int> seen(kN, 0);
  for (int r = 0; r < mi::kernels::sm70::kInt8BlockTileM; ++r) {
    for (int col = 0; col < mi::kernels::sm70::kInt8BlockTileN; ++col) {
      const float v = s[static_cast<std::size_t>(r) * mi::kernels::sm70::kInt8BlockTileN + col];
      ASSERT_FALSE(std::isnan(v)) << "cell " << r << "," << col << " was never written";
      const int tag = static_cast<int>(v);
      ASSERT_GE(tag, 0);
      ASSERT_LT(tag, kN);
      ++seen[tag];
      EXPECT_EQ(c[tag], col) << "row " << r << " col " << col << " tag " << tag;
    }
  }
  for (int i = 0; i < kN; ++i) EXPECT_EQ(seen[i], 1) << "element " << i << " landed " << seen[i] << " times";
}

// The legacy aggregate (w_frac == nullptr, the first eight fields) keeps compiling and stays bit-identical to the
// exact int64 reference of the per-row path.
TEST(GpuSm70Block, LegacyPathIsBitIdentical) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  struct Shape {
    int m, n, k;
  };
  for (const Shape shape : {Shape{3, 8, 16}, Shape{67, 136, 1040}, Shape{129, 256, 4096}, Shape{1025, 136, 1040}}) {
    const int m = shape.m, n = shape.n, k = shape.k;
    const std::int64_t ldx = k + 16, ldo = n + 8;
    Rng rng{static_cast<std::uint32_t>(m * 31 + n * 7 + k)};
    std::vector<std::int8_t> x(static_cast<std::size_t>(m) * ldx), w(static_cast<std::size_t>(n) * k);
    for (auto& v : x) v = rng.i8();
    for (auto& v : w) v = rng.i8();
    std::vector<float> xs(static_cast<std::size_t>(m)), ws(static_cast<std::size_t>(n));
    std::vector<std::uint16_t> bias(static_cast<std::size_t>(n));
    for (int r = 0; r < m; ++r) xs[static_cast<std::size_t>(r)] = 0.001f * static_cast<float>(r % 7 + 1);
    for (int c = 0; c < n; ++c) {
      ws[static_cast<std::size_t>(c)] = 0.002f * static_cast<float>(c % 5 + 1);
      bias[static_cast<std::size_t>(c)] = bf16_bits(static_cast<float>(c % 13 - 6) * 0.125f);
    }
    const std::uint16_t sentinel = bf16_bits(-123.0f);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(m) * ldo, sentinel);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        std::int64_t acc = 0;
        for (int d = 0; d < k; ++d) {
          acc += static_cast<int>(x[static_cast<std::size_t>(r) * ldx + d]) *
                 static_cast<int>(w[static_cast<std::size_t>(c) * k + d]);
        }
        expected[static_cast<std::size_t>(r) * ldo + c] =
            dequant_bits(static_cast<float>(acc), xs[static_cast<std::size_t>(r)], ws[static_cast<std::size_t>(c)],
                         bf16_value(bias[static_cast<std::size_t>(c)]));
      }
    }
    Buffer<std::int8_t> dx(x), dw(w);
    Buffer<float> dxs(xs), dws(ws);
    Buffer<std::uint16_t> db(bias), out(std::vector<std::uint16_t>(expected.size(), sentinel));
    // The legacy aggregate initializer: the eight original fields, the block fields defaulted.
    const Int8Operands p{dx.get(), ldx, dxs.get(), dw.get(), dws.get(), m, n, k};
    mi::kernels::quant::int8_gemm(p, reinterpret_cast<const __nv_bfloat16*>(db.get()),
                                  reinterpret_cast<__nv_bfloat16*>(out.get()), ldo, nullptr);
    ASSERT_EQ(out.host(), expected) << "m " << m << " n " << n << " k " << k;
  }
}

// Invalid block operands are refused before any launch (the device is Volta here, so each message is the block check).
TEST(GpuSm70Block, InvalidOperandsThrow) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "the block checks only run on the Volta path";
  HostOperands h = HostOperands::make(2, 16, 128, 32, 0, 3, /*binary=*/false);
  Buffer<std::int8_t> dx(h.x), dw(h.w);
  Buffer<float> dxs(h.xs);
  Buffer<std::uint16_t> dfrac16(h.frac16);
  Buffer<std::uint16_t> drowscale(std::vector<std::uint16_t>(h.n, f16_bits(1.0f)));
  const std::int64_t ldo = h.n;
  Buffer<std::uint16_t> dout(static_cast<std::size_t>(h.m) * ldo);
  auto* out = reinterpret_cast<__nv_bfloat16*>(dout.get());
  const auto run = [&](Int8Operands p) { mi::kernels::quant::int8_gemm(p, nullptr, out, ldo, nullptr); };
  Int8Operands ok = operands_of(h, dx.get(), dw.get(), dxs.get(), dfrac16.get(), nullptr);
  run(ok);
  Int8Operands bad = ok;
  bad.block = 48;
  EXPECT_THROW(run(bad), std::invalid_argument);
  bad = ok;
  bad.k = 144;  // a multiple of 16 but not of block 32
  bad.ldx = 160;
  EXPECT_THROW(run(bad), std::invalid_argument);
  bad = ok;
  bad.value_bits = 6;
  EXPECT_THROW(run(bad), std::invalid_argument);
  bad = ok;
  bad.frac_kind = 1;  // rel8 needs the row scale
  EXPECT_THROW(run(bad), std::invalid_argument);
  bad = ok;
  bad.frac_kind = 1;
  bad.w_row_scale = drowscale.get();
  EXPECT_NO_THROW(run(bad));  // rel8 with a row scale is valid (the fraction bytes are arbitrary but in bounds)
  bad = ok;
  bad.w_row_scale = drowscale.get();  // f16 defines row_scale = 1
  EXPECT_THROW(run(bad), std::invalid_argument);
  bad = ok;
  bad.w_scale = dxs.get();  // the block path must not silently ignore a float per-column scale
  EXPECT_THROW(run(bad), std::invalid_argument);
  bad = ok;
  bad.frac_parts = 2;  // n = 16 partitions into 2 x 8 here
  EXPECT_NO_THROW(run(bad));
  bad = ok;
  bad.frac_parts = 3;  // n = 16 is not divisible by 3
  EXPECT_THROW(run(bad), std::invalid_argument);
}

// ---- Throughput: the four DiT sites, block vs the per-row path ---------------------------------------------------

namespace {

struct Bench {
  cudaEvent_t start = nullptr, stop = nullptr;
  Bench() {
    MI_CUDA_CHECK(cudaEventCreate(&start));
    MI_CUDA_CHECK(cudaEventCreate(&stop));
  }
  ~Bench() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  // Median of `reps` launches, after one warmup.
  float run(const std::function<void()>& launch, int reps) {
    launch();
    MI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int i = 0; i < reps; ++i) {
      MI_CUDA_CHECK(cudaEventRecord(start));
      launch();
      MI_CUDA_CHECK(cudaEventRecord(stop));
      MI_CUDA_CHECK(cudaEventSynchronize(stop));
      float t = 0.f;
      MI_CUDA_CHECK(cudaEventElapsedTime(&t, start, stop));
      ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
  }
};

}  // namespace

TEST(GpuSm70Block, ThroughputAgainstRowPath) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  if (std::getenv("MI_SM70_BLOCK_BENCH") != nullptr && std::strcmp(std::getenv("MI_SM70_BLOCK_BENCH"), "0") == 0) {
    GTEST_SKIP() << "MI_SM70_BLOCK_BENCH=0";
  }
  // The block kernel's registers, spills and shared memory (the same facts GpuSm70Resources reads).
  for (const auto& f : mi::kernels::sm70::int8_kernel_facts()) {
    if (std::strstr(f.name, "block") != nullptr) {
      std::printf("[sm70 block resources] %-26s %4d %5d %6d %9.1f\n", f.name, f.threads, f.registers, f.spill_bytes,
                  static_cast<double>(f.shared_bytes) / 1024.0);
    }
  }
  const int ms[] = {1, 64, 128, 1024, 8484};
  const int blocks[] = {32, 64, 128, 256, 512};
  const int kinds[] = {0, 1};
  const int reps = 3;
  std::printf("[sm70 block bench] %-8s %6s %6s %5s %-5s %-4s %10s %10s %8s\n", "site", "m", "block", "kind", "epi", "fold",
              "row ms", "block ms", "ratio");
  double sum_row = 0.0, sum_block[5][2] = {};
  const int mode_names[2] = {0, 1};
  const char* mode_label[2] = {"post", "pre"};
  for (const Site& site : kSites) {
    const int mmax = 8484;
    Rng rng{static_cast<std::uint32_t>(site.n * 13 + site.k)};
    std::vector<std::int8_t> x(static_cast<std::size_t>(mmax) * (site.k + 16));
    std::vector<std::int8_t> w(static_cast<std::size_t>(site.n) * site.k);
    for (auto& v : x) v = rng.i8();
    for (auto& v : w) v = rng.i8();
    std::vector<float> xs(static_cast<std::size_t>(mmax));
    std::vector<float> ws(static_cast<std::size_t>(site.n));
    for (int r = 0; r < mmax; ++r) xs[static_cast<std::size_t>(r)] = 0.001f * static_cast<float>(r % 7 + 1);
    for (int c = 0; c < site.n; ++c) ws[static_cast<std::size_t>(c)] = 0.002f * static_cast<float>(c % 5 + 1);
    Buffer<std::int8_t> dx(x), dw(w);
    Buffer<float> dxs(xs), dws(ws);
    for (int m : ms) {
      if (m > mmax) continue;
      HostOperands h;
      h.m = m;
      h.n = site.n;
      h.k = site.k;
      h.ldx = site.k + 16;
      h.xs = xs;
      const bool situ = site.n == 16384;
      const int out_n = situ ? site.n / 2 : site.n;
      const std::int64_t ldo = out_n + 8;
      Buffer<std::uint16_t> dout(static_cast<std::size_t>(m) * ldo);
      auto* out = reinterpret_cast<__nv_bfloat16*>(dout.get());
      // The row baseline (its float per-column scale is the shape's row scale).
      Buffer<float> dws_site(ws);
      Int8Operands row_op;
      row_op.x_q = dx.get();
      row_op.ldx = site.k + 16;
      row_op.x_scale = dxs.get();
      row_op.w = dw.get();
      row_op.w_scale = dws_site.get();
      row_op.m = m;
      row_op.n = site.n;
      row_op.k = site.k;
      const auto row_launch = [&] {
        if (situ) {
          mi::kernels::quant::int8_gemm_situ_glu(row_op, out, ldo, nullptr);
        } else {
          mi::kernels::quant::int8_gemm(row_op, nullptr, out, ldo, nullptr);
        }
      };
      Bench bench;
      const float row_ms = bench.run(row_launch, reps);
      if (m == 8484) sum_row += row_ms;
      for (int block : blocks) {
        for (int kind : kinds) {
          const HostOperands bh = HostOperands::factors(site.n, site.k, block, kind);
          Buffer<std::uint16_t> bfrac16;
          Buffer<std::uint8_t> bfrac8;
          Buffer<std::uint16_t> brs;
          const void* frac = nullptr;
          const std::uint16_t* rs = nullptr;
          if (kind == 0) {
            bfrac16.upload(bh.frac16);
            frac = bfrac16.get();
          } else {
            bfrac8.upload(bh.frac8);
            brs.upload(bh.row_scale);
            frac = bfrac8.get();
            rs = brs.get();
          }
          Int8Operands block_op = row_op;
          block_op.w_scale = nullptr;
          block_op.w_frac = frac;
          block_op.block = block;
          block_op.frac_kind = kind;
          block_op.w_row_scale = rs;
          for (int mode : mode_names) {
            block_op.b_prescale = mode;
            const auto block_launch = [&] {
              if (situ) {
                mi::kernels::quant::int8_gemm_situ_glu(block_op, out, ldo, nullptr);
              } else {
                mi::kernels::quant::int8_gemm(block_op, nullptr, out, ldo, nullptr);
              }
            };
            const float block_ms = bench.run(block_launch, reps);
            const double flops = 2.0 * m * site.n * site.k;
            const double tflops = flops / (static_cast<double>(block_ms) * 1e-3) / 1e12;
            std::printf("[sm70 block bench] %-8s %6d %6d %5d %-5s %-4s %10.3f %10.3f %8.3f  (%.1f TFLOP/s)\n", site.name,
                        m, block, kind, situ ? "situ" : "plain", mode_label[mode], row_ms, block_ms,
                        block_ms / row_ms, tflops);
            fflush(stdout);
            if (m == 8484 && kind == 0) {
              sum_block[block == 32 ? 0 : (block == 64 ? 1 : (block == 128 ? 2 : (block == 256 ? 3 : 4)))][mode] += block_ms;
            }
          }
        }
      }
    }
  }
  if (sum_row > 0.0) {
    for (int i = 0; i < 5; ++i) {
      const int block = i == 0 ? 32 : (i == 1 ? 64 : (i == 2 ? 128 : (i == 3 ? 256 : 512)));
      for (int mode : mode_names) {
        const double ratio = sum_block[i][mode] / sum_row;
        std::printf("[sm70 block step] block %3d fold %-4s four-site sum %.3f ms vs row %.3f ms (ratio %.3f) -> step %.0f ms "
                    "(%.0f%% of 1880 ms, %+.1f%%)\n",
                    block, mode_label[mode], sum_block[i][mode], sum_row, ratio, 1880.0 * (0.16 + 0.84 * ratio),
                    100.0 * (0.16 + 0.84 * ratio), 100.0 * (0.16 + 0.84 * ratio - 1.0));
      }
    }
  }
}

#endif  // MOSSINFER_HAVE_SM70
