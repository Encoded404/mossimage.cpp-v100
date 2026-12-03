// Host tests of the experimental block-quantized INT8 format: parameter validation, the codec (every scale mode /
// value width / residual width), the rel8/rel4 fractions, the total/delta/full merges against a straightforward scalar
// reference, determinism and refusals. No CUDA: block_format.cpp is pure host code.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "models/lora/lora_dither.h"
#include "weights/quant/block_format.h"
#include "weights/quant/quant_codec.h"

namespace {

namespace q = mi::quant;
using q::BlockScale;
using q::BlockSpec;
using q::BlockTensor;
using q::MergeOptions;

constexpr int64_t kRows = 48;
constexpr int64_t kCols = 256;

BlockSpec make_spec(int block, BlockScale scale, int bits, int residual, float range = 127.0f, int group = 256) {
  BlockSpec s;
  s.block = block;
  s.scale = scale;
  s.value_bits = bits;
  s.residual_bits = residual;
  s.range = range;
  s.group = group;
  return s;
}

std::vector<float> random_matrix(int64_t n, int64_t k, std::uint32_t seed, float sigma) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, sigma);
  std::vector<float> out(static_cast<std::size_t>(n * k));
  for (float& v : out) v = dist(rng);
  return out;
}

double relative_error(const std::vector<float>& want, const std::vector<float>& got) {
  double error = 0.0;
  double magnitude = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = static_cast<double>(want[i]) - static_cast<double>(got[i]);
    error += d * d;
    magnitude += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  if (magnitude == 0.0) return error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
  return std::sqrt(error / magnitude);
}

int64_t code_limit(const BlockSpec& s) {
  return s.value_bits == 8 ? static_cast<int64_t>(s.range)
                           : (static_cast<int64_t>(1) << (s.value_bits - 1)) - 1;
}

int unpack_code(const BlockTensor& t, int64_t row, int64_t col) {
  if (t.spec.value_bits == 8) return static_cast<int>(t.q[static_cast<std::size_t>(row * t.k + col)]);
  const std::int64_t row_bytes = (t.k * t.spec.value_bits + 7) / 8;
  const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(t.q.data()) + row * row_bytes;
  const int64_t bit = col * t.spec.value_bits;
  const int shift = static_cast<int>(bit & 7);
  std::uint32_t value = bytes[bit >> 3];
  if (shift + t.spec.value_bits > 8) value |= static_cast<std::uint32_t>(bytes[(bit >> 3) + 1]) << 8;
  const std::uint32_t raw = (value >> static_cast<unsigned>(shift)) & ((1u << t.spec.value_bits) - 1u);
  const std::uint32_t sign = 1u << (t.spec.value_bits - 1);
  return (raw & sign) != 0 ? static_cast<int>(raw) - (1 << t.spec.value_bits) : static_cast<int>(raw);
}

int unpack_residual(const BlockTensor& t, int64_t row, int64_t col) {
  if (t.spec.residual_bits == 0) return 0;
  const std::int64_t row_bytes = (t.k * t.spec.residual_bits + 7) / 8;
  const std::uint8_t* bytes = t.residual.data() + row * row_bytes;
  const int64_t bit = col * t.spec.residual_bits;
  const int shift = static_cast<int>(bit & 7);
  std::uint32_t value = bytes[bit >> 3];
  if (shift + t.spec.residual_bits > 8) value |= static_cast<std::uint32_t>(bytes[(bit >> 3) + 1]) << 8;
  const std::uint32_t raw = (value >> static_cast<unsigned>(shift)) & ((1u << t.spec.residual_bits) - 1u);
  const std::uint32_t sign = 1u << (t.spec.residual_bits - 1);
  return (raw & sign) != 0 ? static_cast<int>(raw) - (1 << t.spec.residual_bits) : static_cast<int>(raw);
}

void expect_same_tensor(const BlockTensor& a, const BlockTensor& b) {
  EXPECT_EQ(a.spec, b.spec);
  EXPECT_EQ(a.n, b.n);
  EXPECT_EQ(a.k, b.k);
  EXPECT_EQ(a.nb, b.nb);
  EXPECT_TRUE(a.q == b.q);
  EXPECT_TRUE(a.scale == b.scale);
  EXPECT_TRUE(a.frac == b.frac);
  EXPECT_TRUE(a.residual == b.residual);
  EXPECT_TRUE(a.residual_scale == b.residual_scale);
}

// The reference of a full re-quantization at the requested code limit (used to check refresh=kKeep / kHeadroom).
int reference_quantize(float value, float step, int64_t limit) {
  if (!(step > 0.0f) || !std::isfinite(step)) return 0;
  const float bound = static_cast<float>(limit);
  return static_cast<int>(std::clamp(std::nearbyint(value / step), -bound, bound));
}

std::vector<int> reference_total(const BlockTensor& pristine, const float* delta, float strength, bool dither,
                                 int64_t limit) {
  const int64_t n = pristine.n;
  const int64_t k = pristine.k;
  std::vector<float> steps;
  q::block_steps(pristine, steps);
  std::vector<int> out(static_cast<std::size_t>(n * k));
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t b = 0; b < pristine.nb; ++b) {
      const float step = steps[static_cast<std::size_t>(b * n + r)];
      for (int64_t c = b * pristine.spec.block; c < (b + 1) * pristine.spec.block; ++c) {
        const int64_t at = r * k + c;
        const float u = dither ? merge_dither(static_cast<int>(r), static_cast<int>(c)) : 0.0f;
        const float scaled = (strength * delta[at]) / step;
        const float rounded = std::nearbyint(scaled + u);
        const int base = unpack_code(pristine, r, c);
        out[static_cast<std::size_t>(at)] = std::clamp(base + static_cast<int>(rounded),
                                                       -static_cast<int>(limit), static_cast<int>(limit));
      }
    }
  }
  return out;
}

std::vector<int> reference_delta(const BlockTensor& pristine, const BlockTensor& cur, const float* delta, float strength,
                                 float old_strength, bool dither, int64_t limit) {
  const int64_t n = pristine.n;
  const int64_t k = pristine.k;
  std::vector<float> steps;
  q::block_steps(pristine, steps);
  std::vector<int> out(static_cast<std::size_t>(n * k));
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t b = 0; b < pristine.nb; ++b) {
      const float step = steps[static_cast<std::size_t>(b * n + r)];
      for (int64_t c = b * pristine.spec.block; c < (b + 1) * pristine.spec.block; ++c) {
        const int64_t at = r * k + c;
        const float u = dither ? merge_dither(static_cast<int>(r), static_cast<int>(c)) : 0.0f;
        const float new_scaled = (strength * delta[at]) / step;
        const float old_scaled = (old_strength * delta[at]) / step;
        const int step_code = static_cast<int>(std::clamp(std::nearbyint(new_scaled + u), -1.0e9f, 1.0e9f)) -
                              static_cast<int>(std::clamp(std::nearbyint(old_scaled + u), -1.0e9f, 1.0e9f));
        const int base = unpack_code(cur, r, c);
        out[static_cast<std::size_t>(at)] = std::clamp(base + step_code, -static_cast<int>(limit),
                                                       static_cast<int>(limit));
      }
    }
  }
  return out;
}

std::vector<int> codes_of(const BlockTensor& t) {
  std::vector<int> out(static_cast<std::size_t>(t.n * t.k));
  for (int64_t r = 0; r < t.n; ++r) {
    for (int64_t c = 0; c < t.k; ++c) out[static_cast<std::size_t>(r * t.k + c)] = unpack_code(t, r, c);
  }
  return out;
}

std::vector<float> merged_reference_values(const BlockTensor& pristine, const float* delta, float strength) {
  std::vector<float> base(static_cast<std::size_t>(pristine.n * pristine.k));
  q::dequantize_block_rows(pristine, 0, pristine.n, base.data());
  std::vector<float> merged(base.size());
  for (std::size_t i = 0; i < base.size(); ++i) {
    volatile float scaled = strength * delta[i];  // volatile: keep the reference's add uncontracted
    merged[i] = base[i] + scaled;
  }
  return merged;
}

double alpha_of(const BlockTensor& before, const BlockTensor& after, const float* delta, float strength) {
  const std::size_t count = static_cast<std::size_t>(before.n * before.k);
  std::vector<float> a(count);
  std::vector<float> b(count);
  q::dequantize_block_rows(before, 0, before.n, a.data());
  q::dequantize_block_rows(after, 0, after.n, b.data());
  double dot = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double target = static_cast<double>(strength) * static_cast<double>(delta[i]);
    const double applied = static_cast<double>(b[i]) - static_cast<double>(a[i]);
    dot += applied * target;
    norm += target * target;
  }
  return norm > 0.0 ? dot / norm : 1.0;
}

int64_t changed_count(const BlockTensor& before, const BlockTensor& after) {
  const std::vector<int> a = codes_of(before);
  const std::vector<int> b = codes_of(after);
  int64_t changed = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++changed;
  }
  return changed;
}

BlockTensor quantize_or_fail(const std::vector<float>& w, int64_t n, int64_t k, const BlockSpec& spec) {
  BlockTensor t;
  std::string why;
  EXPECT_TRUE(q::quantize_block_rows(w.data(), n, k, spec, t, &why)) << why;
  return t;
}

// ---- validation / metadata -------------------------------------------------------------------------------------

TEST(BlockFormat, SpecValidationAndMetadata) {
  const int blocks[] = {32, 64, 128};
  const BlockScale scales[] = {BlockScale::kF16, BlockScale::kRel8, BlockScale::kRel4, BlockScale::kRow};
  const int bits[] = {8, 6, 5, 4};
  const int residuals[] = {0, 2, 4};
  for (int block : blocks) {
    for (BlockScale scale : scales) {
      for (int value_bits : bits) {
        for (int residual_bits : residuals) {
          for (float range : {127.0f, 125.0f}) {
            const BlockSpec spec = make_spec(block, scale, value_bits, residual_bits, range);
            std::string why;
            const bool expected = !(range == 125.0f && value_bits != 8);
            EXPECT_EQ(q::valid_block_spec(spec, &why), expected)
                << q::describe(spec) << " why=" << why;
            if (!expected) {
              EXPECT_FALSE(why.empty());
              continue;
            }
            const std::string text = q::describe(spec);
            const auto parsed = q::parse_block_spec(text);
            ASSERT_TRUE(parsed.has_value()) << text;
            EXPECT_EQ(*parsed, spec);
            EXPECT_EQ(q::describe(*parsed), text);
          }
        }
      }
    }
  }

  BlockSpec spec = make_spec(64, BlockScale::kRel8, 8, 0);
  EXPECT_EQ(q::describe(spec), "int8_block:b64:rel8:8:r0:127:g256");
  spec = make_spec(32, BlockScale::kRel4, 8, 4, 125.0f, 64);
  EXPECT_EQ(q::describe(spec), "int8_block:b32:rel4:8:r4:125:g64");
  spec = make_spec(128, BlockScale::kRow, 4, 2, 127.0f, 1024);
  EXPECT_EQ(q::describe(spec), "int8_block:b128:row:4:r2:127:g1024");

  EXPECT_STREQ(q::block_scale_name(BlockScale::kF16), "f16");
  EXPECT_STREQ(q::block_scale_name(BlockScale::kRel8), "rel8");
  EXPECT_STREQ(q::block_scale_name(BlockScale::kRel4), "rel4");
  EXPECT_STREQ(q::block_scale_name(BlockScale::kRow), "row");
  EXPECT_EQ(q::parse_block_scale("rel8"), BlockScale::kRel8);
  EXPECT_EQ(q::parse_block_scale("row"), BlockScale::kRow);
  EXPECT_FALSE(q::parse_block_scale("int8").has_value());

  auto invalid = [](BlockSpec s, const std::string& field) {
    std::string why;
    EXPECT_FALSE(q::valid_block_spec(s, &why)) << q::describe(s);
    EXPECT_NE(why.find(field), std::string::npos) << "why=" << why;
    EXPECT_FALSE(q::parse_block_spec(q::describe(s)).has_value()) << q::describe(s);
  };
  BlockSpec bad = make_spec(64, BlockScale::kF16, 8, 0);
  bad.block = 48;
  invalid(bad, "block");
  bad = make_spec(64, BlockScale::kF16, 8, 0);
  bad.scale = static_cast<BlockScale>(9);
  invalid(bad, "scale");
  bad = make_spec(64, BlockScale::kF16, 7, 0);
  invalid(bad, "value_bits");
  bad = make_spec(64, BlockScale::kF16, 8, 1);
  invalid(bad, "residual_bits");
  bad = make_spec(64, BlockScale::kF16, 8, 0, 126.0f);
  invalid(bad, "range");
  bad = make_spec(64, BlockScale::kRel8, 4, 0, 125.0f);
  invalid(bad, "range 125");
  bad = make_spec(64, BlockScale::kF16, 8, 0, 127.0f, 128);
  invalid(bad, "group");
  bad = make_spec(64, BlockScale::kF16, 8, 0, 127.0f, 0);
  invalid(bad, "group");

  EXPECT_FALSE(q::parse_block_spec("").has_value());
  EXPECT_FALSE(q::parse_block_spec("int8_block:b64:rel8:8:r0:127").has_value());
  EXPECT_FALSE(q::parse_block_spec("int8_block:b64:rel8:8:r0:127:g256:extra").has_value());
  EXPECT_FALSE(q::parse_block_spec("int8_block:b64:rel8:8:r0:127:g256x").has_value());
  EXPECT_FALSE(q::parse_block_spec("int8_block:b64:rel8:6:r0:125:g256").has_value());
  EXPECT_FALSE(q::parse_block_spec("int9_block:b64:rel8:8:r0:127:g256").has_value());
  EXPECT_FALSE(q::parse_block_spec("int8_block:x64:rel8:8:r0:127:g256").has_value());

  BlockTensor counts;
  counts.spec = make_spec(32, BlockScale::kRel8, 8, 0);
  counts.n = 5;
  counts.k = 128;
  counts.nb = 4;
  EXPECT_EQ(counts.q_bytes(), 5 * 128);
  EXPECT_EQ(counts.scale_count(), 5);
  EXPECT_EQ(counts.frac_bytes(), 5 * 4);
  counts.spec = make_spec(64, BlockScale::kRel4, 8, 0);
  counts.nb = 2;
  EXPECT_EQ(counts.frac_bytes(), 5 * 1);
  counts.spec = make_spec(64, BlockScale::kF16, 8, 0);
  EXPECT_EQ(counts.scale_count(), 5 * 2);
  counts.spec = make_spec(32, BlockScale::kF16, 6, 2);
  counts.nb = 4;
  EXPECT_EQ(counts.q_bytes(), 5 * ((128 * 6 + 7) / 8));
  EXPECT_EQ(counts.frac_bytes(), 0);
}

// ---- codec -----------------------------------------------------------------------------------------------------

TEST(BlockFormat, QuantizeDequantizeRoundTrip) {
  const std::vector<float> w = random_matrix(kRows, kCols, 0x5EED1234u, 0.05f);
  for (int block : {32, 64}) {
    for (BlockScale scale : {BlockScale::kF16, BlockScale::kRel8, BlockScale::kRel4, BlockScale::kRow}) {
      for (int bits : {8, 6, 5, 4}) {
        for (int residual : {0, 2, 4}) {
          SCOPED_TRACE("block=" + std::to_string(block) + " scale=" + q::block_scale_name(scale) +
                       " bits=" + std::to_string(bits) + " res=" + std::to_string(residual));
          const BlockSpec spec = make_spec(block, scale, bits, residual);
          BlockTensor t;
          std::string why;
          ASSERT_TRUE(q::quantize_block_rows(w.data(), kRows, kCols, spec, t, &why)) << why;
          ASSERT_EQ(t.q.size(), static_cast<std::size_t>(t.q_bytes()));
          ASSERT_EQ(t.scale.size(), static_cast<std::size_t>(t.scale_count()));
          ASSERT_EQ(t.frac.size(), static_cast<std::size_t>(t.frac_bytes()));
          if (residual != 0) {
            ASSERT_EQ(t.residual.size(), static_cast<std::size_t>(kRows * ((kCols * residual + 7) / 8)));
            ASSERT_EQ(t.residual_scale.size(), static_cast<std::size_t>(t.nb * kRows));
          }

          std::vector<float> back(static_cast<std::size_t>(kRows * kCols));
          q::dequantize_block_rows(t, 0, kRows, back.data());
          for (float v : back) ASSERT_TRUE(std::isfinite(v));

          const double error = relative_error(w, back);
          const double bound = bits == 8 ? 0.02 : bits == 6 ? 0.06 : bits == 5 ? 0.10 : 0.22;
          EXPECT_LT(error, bound) << "relative error " << error;

          const int64_t limit = code_limit(spec);
          std::vector<float> steps;
          q::block_steps(t, steps);
          ASSERT_EQ(steps.size(), static_cast<std::size_t>(t.nb * kRows));
          for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = 0; c < kCols; ++c) {
              EXPECT_LE(std::abs(unpack_code(t, r, c)), limit);
              if (residual != 0) {
                EXPECT_LE(std::abs(unpack_residual(t, r, c)), (1 << (residual - 1)) - 1);
              }
            }
            for (int64_t b = 0; b < t.nb; ++b) {
              EXPECT_TRUE(std::isfinite(steps[static_cast<std::size_t>(b * kRows + r)]));
              EXPECT_GE(steps[static_cast<std::size_t>(b * kRows + r)], 0.0f);
            }
          }
        }
      }
    }
  }
}

TEST(BlockFormat, ResidualPlaneLowersError) {
  const std::vector<float> w = random_matrix(kRows, kCols, 77u, 0.05f);
  for (BlockScale scale : {BlockScale::kF16, BlockScale::kRel8}) {
    const BlockTensor base = quantize_or_fail(w, kRows, kCols, make_spec(64, scale, 8, 0));
    std::vector<float> back(static_cast<std::size_t>(kRows * kCols));
    q::dequantize_block_rows(base, 0, kRows, back.data());
    const double error0 = relative_error(w, back);
    for (int residual : {2, 4}) {
      const BlockTensor t = quantize_or_fail(w, kRows, kCols, make_spec(64, scale, 8, residual));
      std::vector<float> with(static_cast<std::size_t>(kRows * kCols));
      q::dequantize_block_rows(t, 0, kRows, with.data());
      const double error = relative_error(w, with);
      EXPECT_LT(error, error0) << q::block_scale_name(scale) << " residual " << residual << ": " << error << " vs "
                               << error0;
    }
  }
}

TEST(BlockFormat, F16ScaleSubnormalValues) {
  // block_max/127 ~ 2e-7: an f16 subnormal scale, the one place the shared f16 codec is load-bearing.
  const std::vector<float> w = random_matrix(16, 64, 9u, 1.0e-5f);
  const BlockSpec spec = make_spec(32, BlockScale::kF16, 8, 0);
  BlockTensor t = quantize_or_fail(w, 16, 64, spec);
  std::vector<float> back(static_cast<std::size_t>(16 * 64));
  q::dequantize_block_rows(t, 0, 16, back.data());
  for (float v : back) ASSERT_TRUE(std::isfinite(v));
  EXPECT_LT(relative_error(w, back), 0.05);
  std::vector<float> steps;
  q::block_steps(t, steps);
  for (float s : steps) EXPECT_GE(s, 0.0f);
}

TEST(BlockFormat, ConvrotMatchesRotateThenQuantize) {
  const std::vector<float> w = random_matrix(32, 256, 123u, 0.05f);
  for (int group : {16, 64, 256}) {
    SCOPED_TRACE("group=" + std::to_string(group));
    const BlockSpec spec = make_spec(64, BlockScale::kRel8, 8, 0, 127.0f, group);
    std::vector<float> rotated(static_cast<std::size_t>(32 * 256));
    q::convrot_rows(w.data(), 32, 256, group, rotated.data());
    BlockTensor expected;
    ASSERT_TRUE(q::quantize_block_rows(rotated.data(), 32, 256, spec, expected));
    for (int threads : {0, 4}) {
      BlockTensor got;
      ASSERT_TRUE(q::quantize_convrot_block_rows(w.data(), 32, 256, spec, got, threads));
      expect_same_tensor(expected, got);
    }
  }
}

// ---- rel8 / rel4 fractions -------------------------------------------------------------------------------------

TEST(BlockFormat, RelFractionEdgeCases) {
  const int64_t n = 3;
  const int64_t k = 64;  // block 32 -> 2 blocks
  std::vector<float> w(static_cast<std::size_t>(n * k), 0.0f);
  // Row 0: block 0 is all zero, block 1 reaches 2.0 (the row max).
  w[32] = 2.0f;
  // Row 1: both blocks reach the row max (2.0).
  w[k + 0] = 2.0f;
  w[k + 32] = -2.0f;
  // Row 2: block 1 is the row max (100.0), block 0 is 0.001 -> idx = ceil(0.001 * 255 / 100) = 1.
  w[2 * k + 0] = 0.001f;
  w[2 * k + 32] = 100.0f;

  const BlockSpec rel8 = make_spec(32, BlockScale::kRel8, 8, 0);
  BlockTensor t = quantize_or_fail(w, n, k, rel8);
  const std::uint8_t* frac = t.frac.data();
  EXPECT_EQ(frac[0 * n + 0], 1);      // zero block: clipped to 1, never 0
  EXPECT_EQ(frac[1 * n + 0], 255);    // block == row max
  EXPECT_EQ(frac[0 * n + 1], 255);
  EXPECT_EQ(frac[1 * n + 1], 255);
  EXPECT_EQ(frac[0 * n + 2], 1);      // clipped at the bottom
  EXPECT_EQ(frac[1 * n + 2], 255);
  for (int64_t b = 0; b < 2; ++b) EXPECT_GE(frac[b * n + 0], 1);
  for (int64_t c = 0; c < 32; ++c) EXPECT_EQ(unpack_code(t, 0, c), 0);  // row 0's zero block
  std::vector<float> back(static_cast<std::size_t>(n * k));
  q::dequantize_block_rows(t, 0, n, back.data());
  for (int64_t c = 0; c < 32; ++c) EXPECT_EQ(back[c], 0.0f);
  EXPECT_NEAR(back[32], 2.0f, 0.02f);

  const BlockSpec rel4 = make_spec(32, BlockScale::kRel4, 8, 0);
  BlockTensor t4 = quantize_or_fail(w, n, k, rel4);
  ASSERT_EQ(t4.frac.size(), static_cast<std::size_t>(n));
  // One byte per row: even block in the low nibble, odd block in the high nibble.
  for (int64_t r = 0; r < n; ++r) {
    const int low = static_cast<int>(t4.frac[static_cast<std::size_t>(r)] & 0x0Fu);
    const int high = static_cast<int>((t4.frac[static_cast<std::size_t>(r)] >> 4) & 0x0Fu);
    EXPECT_GE(low, 1);
    EXPECT_LE(low, 15);
    EXPECT_GE(high, 1);
    EXPECT_LE(high, 15);
  }
  EXPECT_EQ(t4.frac[0] & 0x0Fu, 1);        // row 0 block 0 zero
  EXPECT_EQ((t4.frac[0] >> 4) & 0x0Fu, 15);  // row 0 block 1 == row max
  EXPECT_EQ(t4.frac[2] & 0x0Fu, 1);        // row 2 block 0 clipped
  EXPECT_EQ((t4.frac[2] >> 4) & 0x0Fu, 15);

  // Zero rows / zero blocks are representable for every scale mode.
  std::vector<float> zeros(static_cast<std::size_t>(n * k), 0.0f);
  for (BlockScale scale : {BlockScale::kF16, BlockScale::kRel8, BlockScale::kRel4, BlockScale::kRow}) {
    const BlockTensor z = quantize_or_fail(zeros, n, k, make_spec(32, scale, 8, 0));
    std::vector<float> zback(static_cast<std::size_t>(n * k));
    q::dequantize_block_rows(z, 0, n, zback.data());
    for (float v : zback) EXPECT_EQ(v, 0.0f);
    for (std::uint16_t s : z.scale) EXPECT_EQ(s, 0);
    if (scale == BlockScale::kRel8) {
      for (std::uint8_t f : z.frac) EXPECT_EQ(f, 1);
    }
  }
}

// ---- merge -----------------------------------------------------------------------------------------------------

TEST(BlockFormat, MergeTotalMatchesReference) {
  const std::vector<float> w = random_matrix(16, 128, 4242u, 0.05f);
  const std::vector<float> delta = random_matrix(16, 128, 777u, 0.01f);
  const BlockSpec spec = make_spec(32, BlockScale::kRel8, 8, 0);
  const BlockTensor pristine = quantize_or_fail(w, 16, 128, spec);

  for (bool dither : {false, true}) {
    MergeOptions options;
    options.mode = dither ? MergeOptions::Mode::kTotalDither : MergeOptions::Mode::kTotal;
    options.strength = 1.0f;
    options.clip = 127;
    BlockTensor cur = pristine;
    bool ok = false;
    const std::int64_t changed = q::merge_block(pristine, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    const std::vector<int> want = reference_total(pristine, delta.data(), 1.0f, dither, 127);
    EXPECT_EQ(codes_of(cur), want);
    EXPECT_EQ(changed, changed_count(pristine, cur));
    EXPECT_NEAR(alpha_of(pristine, cur, delta.data(), 1.0f), 1.0, 0.05)
        << "dither=" << dither;

    BlockTensor again = pristine;
    bool ok2 = false;
    q::merge_block(pristine, again, delta.data(), options, &ok2);
    ASSERT_TRUE(ok2);
    expect_same_tensor(cur, again);
  }

  // A controlled low-strength case: every block's step is 1/127 and the applied delta is 0.19 step, so a plain total
  // rounds to unchanged codes while the fixed dither recovers the target in an unbiased way. The single 1.0 per
  // block keeps the step fixed without parking every code at the clipping limit.
  std::vector<float> flat(static_cast<std::size_t>(16 * 128), 0.5f);
  for (int64_t r = 0; r < 16; ++r) {
    for (int64_t b = 0; b < 4; ++b) flat[static_cast<std::size_t>(r * 128 + b * 32)] = 1.0f;
  }
  const std::vector<float> flat_delta(static_cast<std::size_t>(16 * 128), 0.03f);
  const BlockTensor flat_pristine = quantize_or_fail(flat, 16, 128, spec);
  const float weak = 0.05f;
  MergeOptions plain;
  plain.mode = MergeOptions::Mode::kTotal;
  plain.strength = weak;
  plain.clip = 127;
  MergeOptions dithered = plain;
  dithered.mode = MergeOptions::Mode::kTotalDither;
  BlockTensor plain_tensor = flat_pristine;
  BlockTensor dithered_tensor = flat_pristine;
  bool ok_plain = false;
  bool ok_dither = false;
  q::merge_block(flat_pristine, plain_tensor, flat_delta.data(), plain, &ok_plain);
  q::merge_block(flat_pristine, dithered_tensor, flat_delta.data(), dithered, &ok_dither);
  ASSERT_TRUE(ok_plain);
  ASSERT_TRUE(ok_dither);
  const double plain_alpha = alpha_of(flat_pristine, plain_tensor, flat_delta.data(), weak);
  const double dither_alpha = alpha_of(flat_pristine, dithered_tensor, flat_delta.data(), weak);
  EXPECT_LT(plain_alpha, 0.05);
  EXPECT_NEAR(dither_alpha, 1.0, 0.12);
}

TEST(BlockFormat, MergeDeltaMatchesReference) {
  const std::vector<float> w = random_matrix(16, 128, 555u, 0.05f);
  const std::vector<float> delta = random_matrix(16, 128, 888u, 0.01f);
  const BlockSpec spec = make_spec(32, BlockScale::kF16, 8, 0);
  const BlockTensor pristine = quantize_or_fail(w, 16, 128, spec);

  for (bool dither : {false, true}) {
    // cur holds the old strength's merge, as the re-merge contract requires.
    MergeOptions old_options;
    old_options.mode = dither ? MergeOptions::Mode::kTotalDither : MergeOptions::Mode::kTotal;
    old_options.strength = 0.3f;
    old_options.clip = 127;
    BlockTensor cur = pristine;
    bool ok_old = false;
    q::merge_block(pristine, cur, delta.data(), old_options, &ok_old);
    ASSERT_TRUE(ok_old);
    const BlockTensor before = cur;

    MergeOptions options;
    options.mode = dither ? MergeOptions::Mode::kDeltaDither : MergeOptions::Mode::kDelta;
    options.strength = 0.9f;
    options.old_strength = 0.3f;
    options.clip = 127;
    bool ok = false;
    const std::int64_t changed = q::merge_block(pristine, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    const std::vector<int> want =
        reference_delta(pristine, before, delta.data(), 0.9f, 0.3f, dither, 127);
    EXPECT_EQ(codes_of(cur), want);
    EXPECT_EQ(changed, changed_count(before, cur));
    EXPECT_NEAR(alpha_of(before, cur, delta.data(), 0.6f), 1.0, 0.03) << "dither=" << dither;
    // scale/frac are untouched by the delta merge.
    EXPECT_TRUE(cur.scale == pristine.scale);
    EXPECT_TRUE(cur.frac == pristine.frac);
  }
}

TEST(BlockFormat, MergeClip127Versus125) {
  const std::vector<float> w = random_matrix(16, 128, 31u, 0.05f);
  const std::vector<float> delta = random_matrix(16, 128, 32u, 0.5f);  // large: every code clips
  const BlockSpec spec = make_spec(32, BlockScale::kF16, 8, 0, 125.0f);
  const BlockTensor pristine = quantize_or_fail(w, 16, 128, spec);
  for (int clip : {127, 125}) {
    MergeOptions options;
    options.mode = MergeOptions::Mode::kTotal;
    options.strength = 1.0f;
    options.clip = clip;
    BlockTensor cur = pristine;
    bool ok = false;
    q::merge_block(pristine, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    EXPECT_EQ(codes_of(cur), reference_total(pristine, delta.data(), 1.0f, false, clip));
    int maximum = 0;
    for (int code : codes_of(cur)) maximum = std::max(maximum, std::abs(code));
    EXPECT_LE(maximum, clip);
    EXPECT_EQ(maximum, clip);
  }

  // The lower-bit symmetric clamp (2^(bits-1)-1) caps an explicit 127 clip too.
  const BlockSpec narrow = make_spec(32, BlockScale::kF16, 4, 0);
  const BlockTensor narrow_pristine = quantize_or_fail(w, 16, 128, narrow);
  MergeOptions options;
  options.mode = MergeOptions::Mode::kTotal;
  options.strength = 1.0f;
  options.clip = 127;
  BlockTensor narrow_cur = narrow_pristine;
  bool ok = false;
  q::merge_block(narrow_pristine, narrow_cur, delta.data(), options, &ok);
  ASSERT_TRUE(ok);
  for (int code : codes_of(narrow_cur)) EXPECT_LE(std::abs(code), 7);
}

TEST(BlockFormat, MergeFullRefreshModes) {
  const std::vector<float> w = random_matrix(16, 128, 606u, 0.05f);
  const std::vector<float> delta = random_matrix(16, 128, 707u, 0.01f);
  const BlockSpec spec = make_spec(32, BlockScale::kRel8, 8, 0);
  const BlockTensor pristine = quantize_or_fail(w, 16, 128, spec);
  const std::vector<float> merged = merged_reference_values(pristine, delta.data(), 0.7f);

  // keep: the pristine scale bits are kept and only the codes are re-quantized.
  {
    MergeOptions options;
    options.mode = MergeOptions::Mode::kFull;
    options.refresh = MergeOptions::Refresh::kKeep;
    options.strength = 0.7f;
    options.clip = 127;
    BlockTensor cur = pristine;
    bool ok = false;
    q::merge_block(pristine, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    EXPECT_TRUE(cur.scale == pristine.scale);
    EXPECT_TRUE(cur.frac == pristine.frac);
    std::vector<float> steps;
    q::block_steps(pristine, steps);
    std::vector<int> want(static_cast<std::size_t>(16 * 128));
    for (int64_t r = 0; r < 16; ++r) {
      for (int64_t c = 0; c < 128; ++c) {
        const int64_t b = c / 32;
        want[static_cast<std::size_t>(r * 128 + c)] =
            reference_quantize(merged[static_cast<std::size_t>(r * 128 + c)], steps[static_cast<std::size_t>(b * 16 + r)],
                               127);
      }
    }
    EXPECT_EQ(codes_of(cur), want);
    EXPECT_NEAR(alpha_of(pristine, cur, delta.data(), 0.7f), 1.0, 0.05);
  }

  // refit: equivalent to quantizing the merged values from scratch.
  {
    MergeOptions options;
    options.mode = MergeOptions::Mode::kFull;
    options.refresh = MergeOptions::Refresh::kRefit;
    options.strength = 0.7f;
    options.clip = 127;
    BlockTensor cur = pristine;
    bool ok = false;
    q::merge_block(pristine, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    const BlockTensor fresh = quantize_or_fail(merged, 16, 128, spec);
    expect_same_tensor(cur, fresh);

    BlockTensor again = pristine;
    bool ok2 = false;
    q::merge_block(pristine, again, delta.data(), options, &ok2);
    ASSERT_TRUE(ok2);
    expect_same_tensor(cur, again);
  }

  // headroom: the refit steps scaled by 1.25, with codes rounded against the stored (scaled) steps.
  {
    MergeOptions options;
    options.mode = MergeOptions::Mode::kFull;
    options.refresh = MergeOptions::Refresh::kHeadroom;
    options.strength = 0.7f;
    options.clip = 127;
    options.headroom = 1.25f;
    BlockTensor cur = pristine;
    bool ok = false;
    q::merge_block(pristine, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    const BlockTensor fresh = quantize_or_fail(merged, 16, 128, spec);
    std::vector<float> head_steps;
    std::vector<float> base_steps;
    q::block_steps(cur, head_steps);
    q::block_steps(fresh, base_steps);
    ASSERT_EQ(head_steps.size(), base_steps.size());
    for (std::size_t i = 0; i < head_steps.size(); ++i) {
      if (base_steps[i] > 0.0f) {
        EXPECT_NEAR(head_steps[i] / base_steps[i], 1.25f, 0.01f);
      }
    }
    std::vector<int> want(static_cast<std::size_t>(16 * 128));
    for (int64_t r = 0; r < 16; ++r) {
      for (int64_t c = 0; c < 128; ++c) {
        const int64_t b = c / 32;
        want[static_cast<std::size_t>(r * 128 + c)] =
            reference_quantize(merged[static_cast<std::size_t>(r * 128 + c)], head_steps[static_cast<std::size_t>(b * 16 + r)],
                               127);
      }
    }
    EXPECT_EQ(codes_of(cur), want);
  }

  // full with a residual plane: refit re-quantizes both planes and lowers the error against the merged values.
  {
    const BlockSpec residual_spec = make_spec(32, BlockScale::kRel8, 8, 2);
    const BlockTensor pristine_res = quantize_or_fail(w, 16, 128, residual_spec);
    const std::vector<float> merged_res = merged_reference_values(pristine_res, delta.data(), 0.7f);
    MergeOptions options;
    options.mode = MergeOptions::Mode::kFull;
    options.refresh = MergeOptions::Refresh::kRefit;
    options.strength = 0.7f;
    options.clip = 127;
    BlockTensor cur = pristine_res;
    bool ok = false;
    q::merge_block(pristine_res, cur, delta.data(), options, &ok);
    ASSERT_TRUE(ok);
    const BlockTensor fresh = quantize_or_fail(merged_res, 16, 128, residual_spec);
    expect_same_tensor(cur, fresh);
  }
}

// ---- refusals / determinism ------------------------------------------------------------------------------------

TEST(BlockFormat, RefusalsAndDeterminism) {
  const std::vector<float> w = random_matrix(8, 128, 2024u, 0.05f);
  const BlockSpec spec = make_spec(32, BlockScale::kRel8, 8, 0);

  BlockTensor a;
  BlockTensor b;
  ASSERT_TRUE(q::quantize_block_rows(w.data(), 8, 128, spec, a));
  ASSERT_TRUE(q::quantize_block_rows(w.data(), 8, 128, spec, b));
  expect_same_tensor(a, b);

  {
    BlockTensor bad;
    std::string why;
    EXPECT_FALSE(q::quantize_block_rows(w.data(), 8, 96, make_spec(64, BlockScale::kF16, 8, 0), bad, &why));
    EXPECT_NE(why.find("multiple"), std::string::npos) << why;
  }
  {
    BlockTensor bad;
    std::string why;
    BlockSpec invalid = spec;
    invalid.block = 48;
    EXPECT_FALSE(q::quantize_block_rows(w.data(), 8, 128, invalid, bad, &why));
    EXPECT_NE(why.find("block"), std::string::npos) << why;
  }
  {
    std::vector<float> nan = w;
    nan[17] = std::numeric_limits<float>::quiet_NaN();
    BlockTensor bad;
    std::string why;
    EXPECT_FALSE(q::quantize_block_rows(nan.data(), 8, 128, spec, bad, &why));
    EXPECT_NE(why.find("non-finite"), std::string::npos) << why;
    nan[17] = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(q::quantize_block_rows(nan.data(), 8, 128, spec, bad, &why));
    EXPECT_NE(why.find("non-finite"), std::string::npos) << why;
  }
  {
    // k is a multiple of block but not of the ConvRot group.
    std::string why;
    BlockTensor bad;
    EXPECT_FALSE(q::quantize_convrot_block_rows(w.data(), 8, 128, make_spec(32, BlockScale::kF16, 8, 0, 127.0f, 256),
                                                bad, 0, &why));
    EXPECT_NE(why.find("group"), std::string::npos) << why;
  }
  {
    BlockTensor empty;
    std::string why;
    EXPECT_TRUE(q::quantize_block_rows(nullptr, 0, 128, spec, empty, &why)) << why;
    EXPECT_EQ(empty.n, 0);
    EXPECT_EQ(empty.nb, 4);
    EXPECT_TRUE(empty.q.empty());
    EXPECT_TRUE(empty.scale.empty());
    EXPECT_TRUE(empty.frac.empty());
    q::dequantize_block_rows(empty, 0, 0, nullptr);

    BlockTensor empty_rot;
    EXPECT_TRUE(q::quantize_convrot_block_rows(nullptr, 0, 256, make_spec(32, BlockScale::kF16, 8, 0, 127.0f, 256),
                                               empty_rot, 4, &why))
        << why;
    EXPECT_EQ(empty_rot.n, 0);
    EXPECT_EQ(empty_rot.nb, 8);
    EXPECT_TRUE(empty_rot.q.empty());
  }
  {
    std::vector<float> out(static_cast<std::size_t>(8 * 128));
    EXPECT_THROW(q::dequantize_block_rows(a, 7, 2, out.data()), std::invalid_argument);
    EXPECT_THROW(q::dequantize_block_rows(a, -1, 1, out.data()), std::invalid_argument);
  }
  {
    const std::vector<float> delta = random_matrix(8, 128, 3u, 0.01f);
    BlockTensor cur = a;
    const BlockTensor before = a;
    std::vector<float> bad_delta = delta;
    bad_delta[5] = std::numeric_limits<float>::quiet_NaN();
    MergeOptions options;
    options.mode = MergeOptions::Mode::kTotal;
    bool ok = true;
    EXPECT_EQ(q::merge_block(a, cur, bad_delta.data(), options, &ok), 0);
    EXPECT_FALSE(ok);
    expect_same_tensor(before, cur);  // the caller's tensor is untouched

    bad_delta[5] = std::numeric_limits<float>::infinity();
    ok = true;
    EXPECT_EQ(q::merge_block(a, cur, bad_delta.data(), options, &ok), 0);
    EXPECT_FALSE(ok);

    BlockTensor mismatched = a;
    mismatched.k = 64;
    mismatched.nb = 2;
    mismatched.q.resize(static_cast<std::size_t>(8 * 64));
    EXPECT_THROW(q::merge_block(a, mismatched, delta.data(), options, nullptr), std::invalid_argument);

    BlockTensor residual = quantize_or_fail(w, 8, 128, make_spec(32, BlockScale::kF16, 8, 2));
    BlockTensor residual_cur = residual;
    EXPECT_THROW(q::merge_block(residual, residual_cur, delta.data(), options, nullptr), std::invalid_argument);
  }
}

}  // namespace

// The measured bf16 base error of the recommended rel8 storage at each block size, with its packed bytes per element.
// (docs/block-performance.md quotes these; the round-trip test above only bounds them.)
TEST(BlockFormat, BaseErrorByBlock) {
  constexpr std::int64_t kR = 256, kC = 3072;
  const std::vector<float> w = random_matrix(kR, kC, 0x00B10C4Bu, 0.05f);
  for (int block : {32, 64, 128, 256, 512}) {
    for (BlockScale scale : {BlockScale::kF16, BlockScale::kRel8}) {
    const BlockSpec spec = make_spec(block, scale, 8, 0);
    BlockTensor t;
    std::string why;
    ASSERT_TRUE(q::quantize_block_rows(w.data(), kR, kC, spec, t, &why)) << why;
    std::vector<float> back(static_cast<std::size_t>(kR * kC));
    q::dequantize_block_rows(t, 0, kR, back.data());
    const double bytes = static_cast<double>(t.q.size() + 2 * t.scale.size() + t.frac.size() + t.residual.size() +
                                             2 * t.residual_scale.size());
    const double err = relative_error(w, back);
    std::printf("[block base error] b%d %s: %.4f%% %.4f B/elem\n", block, q::block_scale_name(scale), 100.0 * err,
                bytes / static_cast<double>(kR * kC));
    EXPECT_LT(err, 0.02);
    }
  }
}
