// Host reference codec and merge policies for the experimental block-quantized INT8 format (block_format.h).
// Compiled with strict FP (MOSSINFER_STRICT_FP_SOURCES): no FMA contraction, no fast-math.
#include "weights/quant/block_format.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/lora/lora_dither.h"  // merge_dither(row, col): the fixed host/device dither of the *-dither modes
#include "weights/quant/quant_codec.h"

namespace mi::quant {
namespace {

// ---- small helpers ---------------------------------------------------------------------------------------------

bool set_why(std::string* why, std::string text) {
  if (why != nullptr) *why = std::move(text);
  return false;
}

bool valid_scale_enum(BlockScale s) {
  switch (s) {
    case BlockScale::kF16:
    case BlockScale::kRel8:
    case BlockScale::kRel4:
    case BlockScale::kRow: return true;
  }
  return false;
}

std::int64_t packed_row_bytes(std::int64_t k, int bits) { return (k * static_cast<std::int64_t>(bits) + 7) / 8; }

int64_t spec_limit(const BlockSpec& s) {
  if (s.value_bits == 8) return static_cast<std::int64_t>(s.range);
  return (static_cast<std::int64_t>(1) << (s.value_bits - 1)) - 1;
}

int64_t residual_limit(const BlockSpec& s) {
  return (static_cast<std::int64_t>(1) << (s.residual_bits - 1)) - 1;
}

std::int64_t q_byte_count(const BlockSpec& s, std::int64_t n, std::int64_t k) {
  const std::int64_t row = s.value_bits == 8 ? k : packed_row_bytes(k, s.value_bits);
  return n * row;
}

std::int64_t residual_byte_count(const BlockSpec& s, std::int64_t n, std::int64_t k) {
  if (s.residual_bits == 0) return 0;
  return n * packed_row_bytes(k, s.residual_bits);
}

std::int64_t scale_count(const BlockSpec& s, std::int64_t n, std::int64_t nb) {
  return s.scale == BlockScale::kF16 ? nb * n : n;
}

std::int64_t frac_byte_count(const BlockSpec& s, std::int64_t n, std::int64_t nb) {
  switch (s.scale) {
    case BlockScale::kRel8: return nb * n;
    case BlockScale::kRel4: return ((nb + 1) / 2) * n;
    case BlockScale::kF16:
    case BlockScale::kRow: return 0;
  }
  return 0;
}

// ---- IEEE binary16, round-to-nearest-even (the shared scale/residual-scale codec) -------------------------------

std::uint32_t round_shift_rne(std::uint32_t value, int shift) {
  if (shift <= 0) return value << static_cast<unsigned>(-shift);
  if (shift >= 32) return 0;  // every such value is below half of the smallest f16 subnormal
  const std::uint32_t quotient = value >> static_cast<unsigned>(shift);
  const std::uint32_t remainder = value & ((static_cast<std::uint32_t>(1) << static_cast<unsigned>(shift)) - 1u);
  const std::uint32_t halfway = static_cast<std::uint32_t>(1) << static_cast<unsigned>(shift - 1);
  if (remainder > halfway || (remainder == halfway && (quotient & 1u) != 0)) return quotient + 1u;
  return quotient;
}

std::uint16_t f16_from_f32(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t exponent = (bits >> 23) & 0xFFu;
  const std::uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent == 0xFFu) {
    if (mantissa != 0) return static_cast<std::uint16_t>(sign | 0x7E00u);  // NaN stays NaN
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  if (exponent == 0) return sign;  // a float subnormal is far below the f16 subnormal range: signed zero
  int half_exponent = static_cast<int>(exponent) - 112;  // exponent - 127 + 15
  if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  if (half_exponent >= 1) {
    std::uint32_t m = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (m & 1u) != 0)) ++m;
    if (m == 0x400u) {
      m = 0;
      ++half_exponent;
      if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint16_t>(half_exponent) << 10) | static_cast<std::uint16_t>(m));
  }
  // Subnormal: value / 2^-24 = (2^23 + mantissa) / 2^(14 - half_exponent).
  const int shift = 14 - half_exponent;
  const std::uint32_t m = round_shift_rne(0x800000u | mantissa, shift);
  if (m >= 0x400u) return static_cast<std::uint16_t>(sign | 0x0400u);  // rounded up to the smallest normal
  return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(m));
}

float f16_to_f32(std::uint16_t value) {
  const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
  const std::uint32_t exponent = (value >> 10) & 0x1Fu;
  const std::uint32_t mantissa = value & 0x3FFu;
  if (exponent == 0) {
    if (mantissa == 0) return std::bit_cast<float>(sign);
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return (value & 0x8000u) != 0 ? -magnitude : magnitude;
  }
  if (exponent == 31) {
    if (mantissa == 0) return std::bit_cast<float>(sign | 0x7F800000u);
    return std::numeric_limits<float>::quiet_NaN();
  }
  return std::bit_cast<float>(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

// ---- packed codes (value_bits < 8, residual_bits 2/4): low-bit-first in K order, two's complement --------------

std::uint8_t* q_bytes(BlockTensor& t) { return reinterpret_cast<std::uint8_t*>(t.q.data()); }
const std::uint8_t* q_bytes(const BlockTensor& t) { return reinterpret_cast<const std::uint8_t*>(t.q.data()); }

std::uint32_t read_bits(const std::uint8_t* row, std::int64_t bit, int bits) {
  const std::int64_t byte = bit >> 3;
  const int shift = static_cast<int>(bit & 7);
  std::uint32_t value = row[byte];
  if (shift + bits > 8) value |= static_cast<std::uint32_t>(row[byte + 1]) << 8;
  return (value >> static_cast<unsigned>(shift)) & ((1u << static_cast<unsigned>(bits)) - 1u);
}

void write_bits(std::uint8_t* row, std::int64_t bit, int bits, std::uint32_t raw) {
  const std::int64_t byte = bit >> 3;
  const int shift = static_cast<int>(bit & 7);
  const std::uint32_t mask = ((1u << static_cast<unsigned>(bits)) - 1u) << static_cast<unsigned>(shift);
  std::uint32_t value = row[byte];
  if (shift + bits > 8) value |= static_cast<std::uint32_t>(row[byte + 1]) << 8;
  value = (value & ~mask) | ((raw << static_cast<unsigned>(shift)) & mask);
  row[byte] = static_cast<std::uint8_t>(value & 0xFFu);
  if (shift + bits > 8) row[byte + 1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
}

int sign_extend(std::uint32_t raw, int bits) {
  const std::uint32_t sign_bit = 1u << static_cast<unsigned>(bits - 1);
  return raw & sign_bit ? static_cast<int>(raw) - (1 << bits) : static_cast<int>(raw);
}

int base_code_at(const BlockTensor& t, std::int64_t row, std::int64_t col) {
  if (t.spec.value_bits == 8) return static_cast<int>(t.q[static_cast<std::size_t>(row * t.k + col)]);
  const std::int64_t row_bytes = packed_row_bytes(t.k, t.spec.value_bits);
  const std::uint8_t* r = q_bytes(t) + row * row_bytes;
  return sign_extend(read_bits(r, col * t.spec.value_bits, t.spec.value_bits), t.spec.value_bits);
}

void set_base_code(BlockTensor& t, std::int64_t row, std::int64_t col, int code) {
  if (t.spec.value_bits == 8) {
    t.q[static_cast<std::size_t>(row * t.k + col)] = static_cast<std::int8_t>(code);
    return;
  }
  const std::int64_t row_bytes = packed_row_bytes(t.k, t.spec.value_bits);
  std::uint8_t* r = q_bytes(t) + row * row_bytes;
  const unsigned mask = (1u << static_cast<unsigned>(t.spec.value_bits)) - 1u;
  write_bits(r, col * t.spec.value_bits, t.spec.value_bits, static_cast<std::uint32_t>(code) & mask);
}

int residual_code_at(const BlockTensor& t, std::int64_t row, std::int64_t col) {
  if (t.spec.residual_bits == 0) return 0;
  const std::int64_t row_bytes = packed_row_bytes(t.k, t.spec.residual_bits);
  const std::uint8_t* r = t.residual.data() + row * row_bytes;
  return sign_extend(read_bits(r, col * t.spec.residual_bits, t.spec.residual_bits), t.spec.residual_bits);
}

void set_residual_code(BlockTensor& t, std::int64_t row, std::int64_t col, int code) {
  const std::int64_t row_bytes = packed_row_bytes(t.k, t.spec.residual_bits);
  std::uint8_t* r = t.residual.data() + row * row_bytes;
  const unsigned mask = (1u << static_cast<unsigned>(t.spec.residual_bits)) - 1u;
  write_bits(r, col * t.spec.residual_bits, t.spec.residual_bits, static_cast<std::uint32_t>(code) & mask);
}

// ---- tensor validation / allocation ----------------------------------------------------------------------------

void require_tensor(const BlockTensor& t, const char* who) {
  std::string why;
  if (!valid_block_spec(t.spec, &why)) throw std::invalid_argument(std::string(who) + ": " + why);
  if (t.n < 0 || t.k <= 0) {
    throw std::invalid_argument(std::string(who) + ": n must be >= 0 and k > 0 (got n=" + std::to_string(t.n) +
                                ", k=" + std::to_string(t.k) + ")");
  }
  if (t.k % t.spec.block != 0) {
    throw std::invalid_argument(std::string(who) + ": k=" + std::to_string(t.k) + " is not a multiple of block " +
                                std::to_string(t.spec.block));
  }
  const std::int64_t nb = t.k / t.spec.block;
  if (t.nb != nb) {
    throw std::invalid_argument(std::string(who) + ": nb must be k/block=" + std::to_string(nb) + " (got " +
                                std::to_string(t.nb) + ")");
  }
  const std::int64_t want_q = q_byte_count(t.spec, t.n, t.k);
  const std::int64_t want_scale = scale_count(t.spec, t.n, nb);
  const std::int64_t want_frac = frac_byte_count(t.spec, t.n, nb);
  const std::int64_t want_res = residual_byte_count(t.spec, t.n, t.k);
  const std::int64_t want_res_scale = t.spec.residual_bits == 0 ? 0 : nb * t.n;
  if (static_cast<std::int64_t>(t.q.size()) != want_q || static_cast<std::int64_t>(t.scale.size()) != want_scale ||
      static_cast<std::int64_t>(t.frac.size()) != want_frac ||
      static_cast<std::int64_t>(t.residual.size()) != want_res ||
      static_cast<std::int64_t>(t.residual_scale.size()) != want_res_scale) {
    throw std::invalid_argument(std::string(who) + ": storage arrays do not match the spec's layout");
  }
}

void resize_tensor(BlockTensor& t, const BlockSpec& spec, std::int64_t n, std::int64_t k) {
  const std::int64_t nb = k / spec.block;
  t.spec = spec;
  t.n = n;
  t.k = k;
  t.nb = nb;
  t.q.assign(static_cast<std::size_t>(q_byte_count(spec, n, k)), 0);
  t.scale.assign(static_cast<std::size_t>(scale_count(spec, n, nb)), 0);
  t.frac.assign(static_cast<std::size_t>(frac_byte_count(spec, n, nb)), 0);
  t.residual.assign(static_cast<std::size_t>(residual_byte_count(spec, n, k)), 0);
  t.residual_scale.assign(static_cast<std::size_t>(spec.residual_bits == 0 ? 0 : nb * n), 0);
}

// The effective step of every block of one row (the stored f16 values, not the pre-encoding fp32 ones).
void fill_row_steps(const BlockTensor& t, std::int64_t row, float* steps) {
  const std::int64_t nb = t.nb;
  switch (t.spec.scale) {
    case BlockScale::kF16:
      for (std::int64_t b = 0; b < nb; ++b) steps[b] = f16_to_f32(t.scale[static_cast<std::size_t>(b * t.n + row)]);
      break;
    case BlockScale::kRel8: {
      const float row_scale = f16_to_f32(t.scale[static_cast<std::size_t>(row)]);
      for (std::int64_t b = 0; b < nb; ++b) {
        const int index = t.frac[static_cast<std::size_t>(b * t.n + row)];
        steps[b] = row_scale * (static_cast<float>(index) / 255.0f);
      }
      break;
    }
    case BlockScale::kRel4: {
      const float row_scale = f16_to_f32(t.scale[static_cast<std::size_t>(row)]);
      const std::int64_t stride = (nb + 1) / 2;
      const std::uint8_t* packed = t.frac.data() + row * stride;
      for (std::int64_t b = 0; b < nb; ++b) {
        const std::uint8_t byte = packed[b / 2];
        const int index = (b & 1) != 0 ? static_cast<int>((byte >> 4) & 0x0Fu) : static_cast<int>(byte & 0x0Fu);
        steps[b] = row_scale * (static_cast<float>(index) / 15.0f);
      }
      break;
    }
    case BlockScale::kRow: {
      const float row_scale = f16_to_f32(t.scale[static_cast<std::size_t>(row)]);
      for (std::int64_t b = 0; b < nb; ++b) steps[b] = row_scale;
      break;
    }
  }
}

// The pre-F16 scale a block/row would ideally get (range is the 8-bit grid divisor only).
float ideal_scale(float maximum, const BlockSpec& spec, int bits) {
  if (bits == 8) return maximum / spec.range;
  return (2.0f * maximum) / static_cast<float>((1 << bits) - 1);
}

int quantize_value(float value, float step, std::int64_t limit) {
  if (!(step > 0.0f) || !std::isfinite(step)) return 0;  // an all-zero (or unrepresentable) block stores zero
  const float bound = static_cast<float>(limit);
  const float rounded = std::nearbyint(value / step);
  return static_cast<int>(std::clamp(rounded, -bound, bound));
}

// The per-row scratch reused by every row of a chunk (no allocation inside the element loops).
struct RowWorkspace {
  std::vector<float> block_max;
  std::vector<float> step;
  std::vector<float> residual_max;
  std::vector<float> residual_step;
  std::vector<int> code;

  void resize(std::int64_t nb, std::int64_t k) {
    block_max.resize(static_cast<std::size_t>(nb));
    step.resize(static_cast<std::size_t>(nb));
    residual_max.resize(static_cast<std::size_t>(nb));
    residual_step.resize(static_cast<std::size_t>(nb));
    code.resize(static_cast<std::size_t>(k));
  }
};

void quantize_one_row(const float* x, std::int64_t row, BlockTensor& out, RowWorkspace& work, float headroom,
                      std::int64_t limit) {
  const BlockSpec& spec = out.spec;
  const std::int64_t nb = out.nb;
  const int bits = spec.value_bits;

  for (std::int64_t b = 0; b < nb; ++b) {
    float maximum = 0.0f;
    const float* block = x + b * spec.block;
    for (int c = 0; c < spec.block; ++c) maximum = std::max(maximum, std::fabs(block[c]));
    work.block_max[static_cast<std::size_t>(b)] = maximum;
  }

  if (spec.scale == BlockScale::kF16) {
    for (std::int64_t b = 0; b < nb; ++b) {
      const float scale = ideal_scale(work.block_max[static_cast<std::size_t>(b)], spec, bits) * headroom;
      out.scale[static_cast<std::size_t>(b * out.n + row)] = f16_from_f32(scale);
    }
  } else {
    float row_max = 0.0f;
    for (std::int64_t b = 0; b < nb; ++b) row_max = std::max(row_max, work.block_max[static_cast<std::size_t>(b)]);
    const float row_scale = ideal_scale(row_max, spec, bits) * headroom;
    out.scale[static_cast<std::size_t>(row)] = f16_from_f32(row_scale);
    if (spec.scale == BlockScale::kRel8 || spec.scale == BlockScale::kRel4) {
      const int levels = spec.scale == BlockScale::kRel8 ? 255 : 15;
      const float levels_f = static_cast<float>(levels);
      for (std::int64_t b = 0; b < nb; ++b) {
        int index = 1;
        if (row_max > 0.0f) {
          const float ratio = std::ceil((work.block_max[static_cast<std::size_t>(b)] * levels_f) / row_max);
          index = static_cast<int>(std::clamp(ratio, 1.0f, levels_f));
        }
        if (spec.scale == BlockScale::kRel8) {
          out.frac[static_cast<std::size_t>(b * out.n + row)] = static_cast<std::uint8_t>(index);
        } else {
          const std::int64_t stride = (nb + 1) / 2;
          std::uint8_t* packed = out.frac.data() + row * stride;
          std::uint8_t& byte = packed[b / 2];
          byte = (b & 1) != 0 ? static_cast<std::uint8_t>((byte & 0x0Fu) | (static_cast<std::uint8_t>(index) << 4))
                              : static_cast<std::uint8_t>((byte & 0xF0u) | static_cast<std::uint8_t>(index));
        }
      }
    }
  }

  // Effective steps come from the stored f16 values + frac bytes, exactly what a reader will use.
  if (spec.scale == BlockScale::kF16) {
    for (std::int64_t b = 0; b < nb; ++b) {
      work.step[static_cast<std::size_t>(b)] =
          f16_to_f32(out.scale[static_cast<std::size_t>(b * out.n + row)]);
    }
  } else {
    const float row_scale = f16_to_f32(out.scale[static_cast<std::size_t>(row)]);
    for (std::int64_t b = 0; b < nb; ++b) {
      float fraction = 1.0f;
      if (spec.scale == BlockScale::kRel8) {
        fraction = static_cast<float>(out.frac[static_cast<std::size_t>(b * out.n + row)]) / 255.0f;
      } else if (spec.scale == BlockScale::kRel4) {
        const std::int64_t stride = (nb + 1) / 2;
        const std::uint8_t byte = out.frac[static_cast<std::size_t>(row * stride + b / 2)];
        const int index = (b & 1) != 0 ? static_cast<int>((byte >> 4) & 0x0Fu) : static_cast<int>(byte & 0x0Fu);
        fraction = static_cast<float>(index) / 15.0f;
      }
      work.step[static_cast<std::size_t>(b)] = row_scale * fraction;
    }
  }

  for (std::int64_t b = 0; b < nb; ++b) {
    const std::int64_t begin = b * spec.block;
    const std::int64_t end = begin + spec.block;
    const float step = work.step[static_cast<std::size_t>(b)];
    for (std::int64_t c = begin; c < end; ++c) {
      const int code = quantize_value(x[c], step, limit);
      work.code[static_cast<std::size_t>(c)] = code;
      set_base_code(out, row, c, code);
    }
  }

  if (spec.residual_bits > 0) {
    const std::int64_t res_limit = residual_limit(spec);
    for (std::int64_t b = 0; b < nb; ++b) {
      const std::int64_t begin = b * spec.block;
      const std::int64_t end = begin + spec.block;
      const float step = work.step[static_cast<std::size_t>(b)];
      float maximum = 0.0f;
      for (std::int64_t c = begin; c < end; ++c) {
        const float base = static_cast<float>(work.code[static_cast<std::size_t>(c)]) * step;
        maximum = std::max(maximum, std::fabs(x[c] - base));
      }
      work.residual_max[static_cast<std::size_t>(b)] = maximum;
      const float res_scale = ideal_scale(maximum, spec, spec.residual_bits);
      out.residual_scale[static_cast<std::size_t>(b * out.n + row)] = f16_from_f32(res_scale);
      work.residual_step[static_cast<std::size_t>(b)] =
          f16_to_f32(out.residual_scale[static_cast<std::size_t>(b * out.n + row)]);
      const float res_step = work.residual_step[static_cast<std::size_t>(b)];
      for (std::int64_t c = begin; c < end; ++c) {
        const float base = static_cast<float>(work.code[static_cast<std::size_t>(c)]) * step;
        set_residual_code(out, row, c, quantize_value(x[c] - base, res_step, res_limit));
      }
    }
  }
}

void quantize_rows_range(const float* w_rot, std::int64_t begin, std::int64_t end, BlockTensor& out, float headroom,
                         std::int64_t limit, RowWorkspace& work) {
  for (std::int64_t row = begin; row < end; ++row) {
    quantize_one_row(w_rot + row * out.k, row, out, work, headroom, limit);
  }
}

bool quantize_impl(const float* w_rot, std::int64_t rows, std::int64_t k, const BlockSpec& spec, float headroom,
                   std::int64_t limit, BlockTensor& out, std::string* why) {
  std::string reason;
  if (!valid_block_spec(spec, &reason)) return set_why(why, reason);
  if (rows < 0) return set_why(why, "rows must be >= 0 (got " + std::to_string(rows) + ")");
  if (k <= 0) return set_why(why, "k must be > 0 (got " + std::to_string(k) + ")");
  if (k % spec.block != 0) {
    return set_why(why, "k=" + std::to_string(k) + " is not a multiple of block " + std::to_string(spec.block));
  }
  if (rows > 0 && w_rot == nullptr) return set_why(why, "w_rot is null for a non-empty matrix");
  for (std::int64_t i = 0; i < rows * k; ++i) {
    if (!std::isfinite(w_rot[i])) {
      return set_why(why, "input holds a non-finite value at row " + std::to_string(i / k) + ", column " +
                              std::to_string(i % k));
    }
  }
  resize_tensor(out, spec, rows, k);
  if (rows > 0) {
    RowWorkspace work;
    work.resize(out.nb, k);
    quantize_rows_range(w_rot, 0, rows, out, headroom, limit == 0 ? spec_limit(spec) : limit, work);
  }
  return true;
}

// Number of base codes that differ between `before` and `after` (the merge's return value).
std::int64_t changed_codes(const BlockTensor& before, const BlockTensor& after) {
  std::int64_t changed = 0;
  for (std::int64_t r = 0; r < before.n; ++r) {
    for (std::int64_t c = 0; c < before.k; ++c) {
      if (base_code_at(before, r, c) != base_code_at(after, r, c)) ++changed;
    }
  }
  return changed;
}

// Bounds the rounded quotient before the int conversion: every |r| above this already clips at the code limit.
constexpr float kMergeRoundingBound = 1.0e9f;

int rounded_step(float scaled) {
  const float rounded = std::nearbyint(scaled);
  return static_cast<int>(std::clamp(rounded, -kMergeRoundingBound, kMergeRoundingBound));
}

int merge_clip_limit(const BlockSpec& spec, int clip, const char* who) {
  if (clip < 0) {
    throw std::invalid_argument(std::string(who) + ": clip must be >= 0 (0 means the spec's limit), got " +
                                std::to_string(clip));
  }
  const std::int64_t storage_max =
      spec.value_bits == 8 ? 127 : ((static_cast<std::int64_t>(1) << (spec.value_bits - 1)) - 1);
  const std::int64_t requested = clip == 0 ? spec_limit(spec) : clip;
  return static_cast<int>(std::min(requested, storage_max));
}

bool same_scale_and_frac(const BlockTensor& a, const BlockTensor& b) {
  return a.scale == b.scale && a.frac == b.frac && a.residual_scale == b.residual_scale;
}

}  // namespace

// ---- public spec metadata --------------------------------------------------------------------------------------

const char* block_scale_name(BlockScale s) {
  switch (s) {
    case BlockScale::kF16: return "f16";
    case BlockScale::kRel8: return "rel8";
    case BlockScale::kRel4: return "rel4";
    case BlockScale::kRow: return "row";
  }
  return "?";
}

std::optional<BlockScale> parse_block_scale(std::string_view text) {
  if (text == "f16") return BlockScale::kF16;
  if (text == "rel8") return BlockScale::kRel8;
  if (text == "rel4") return BlockScale::kRel4;
  if (text == "row") return BlockScale::kRow;
  return std::nullopt;
}

bool valid_block_spec(const BlockSpec& s, std::string* why) {
  if (s.block != 32 && s.block != 64 && s.block != 128 && s.block != 256 && s.block != 512) {
    return set_why(why, "block must be 32, 64, 128, 256 or 512 (got " + std::to_string(s.block) + ")");
  }
  if (!valid_scale_enum(s.scale)) {
    return set_why(why, "scale is not one of f16, rel8, rel4, row (got " +
                            std::to_string(static_cast<int>(s.scale)) + ")");
  }
  if (s.value_bits != 8 && s.value_bits != 6 && s.value_bits != 5 && s.value_bits != 4) {
    return set_why(why, "value_bits must be 8, 6, 5 or 4 (got " + std::to_string(s.value_bits) + ")");
  }
  if (s.residual_bits != 0 && s.residual_bits != 2 && s.residual_bits != 4) {
    return set_why(why, "residual_bits must be 0, 2 or 4 (got " + std::to_string(s.residual_bits) + ")");
  }
  if (s.range != 127.0f && s.range != 125.0f) {
    return set_why(why, "range must be 127 or 125 (got " + std::to_string(s.range) + ")");
  }
  if (s.range == 125.0f && s.value_bits != 8) {
    return set_why(why, "range 125 is only valid with value_bits 8 (got " + std::to_string(s.value_bits) + ")");
  }
  if (!valid_convrot_group(s.group)) {
    return set_why(why, "group must be a ConvRot Hadamard size (a power of 4 in [4, 1024]) (got " +
                            std::to_string(s.group) + ")");
  }
  return true;
}

std::string describe(const BlockSpec& s) {
  char range[32];
  std::snprintf(range, sizeof(range), "%g", static_cast<double>(s.range));
  return "int8_block:b" + std::to_string(s.block) + ":" + block_scale_name(s.scale) + ":" +
         std::to_string(s.value_bits) + ":r" + std::to_string(s.residual_bits) + ":" + range + ":g" +
         std::to_string(s.group);
}

std::optional<BlockSpec> parse_block_spec(std::string_view text) {
  std::vector<std::string_view> fields;
  while (true) {
    const std::size_t colon = text.find(':');
    fields.push_back(text.substr(0, colon));
    if (colon == std::string_view::npos) break;
    text.remove_prefix(colon + 1);
  }
  if (fields.size() != 7 || fields[0] != "int8_block") return std::nullopt;

  auto parse_int = [](std::string_view field, char prefix, int& out) {
    if (field.empty()) return false;
    if (prefix != '\0') {
      if (field.front() != prefix) return false;
      field.remove_prefix(1);
      if (field.empty()) return false;
    }
    int value = 0;
    const char* begin = field.data();
    const char* end = field.data() + field.size();
    const auto result = std::from_chars(begin, end, value);
    if (result.ec != std::errc() || result.ptr != end) return false;
    out = value;
    return true;
  };

  BlockSpec spec;
  if (!parse_int(fields[1], 'b', spec.block)) return std::nullopt;
  const std::optional<BlockScale> scale = parse_block_scale(fields[2]);
  if (!scale.has_value()) return std::nullopt;
  spec.scale = *scale;
  {
    int bits = 0;
    int residual = 0;
    if (!parse_int(fields[3], '\0', bits)) return std::nullopt;
    if (!parse_int(fields[4], 'r', residual)) return std::nullopt;
    spec.value_bits = bits;
    spec.residual_bits = residual;
  }
  {
    if (fields[5].empty()) return std::nullopt;
    const std::string range(fields[5]);
    char* end = nullptr;
    const double value = std::strtod(range.c_str(), &end);
    if (end == range.c_str() || *end != '\0' || !std::isfinite(value)) return std::nullopt;
    spec.range = static_cast<float>(value);
  }
  if (!parse_int(fields[6], 'g', spec.group)) return std::nullopt;
  if (!valid_block_spec(spec, nullptr)) return std::nullopt;
  return spec;
}

// ---- BlockTensor byte counts -----------------------------------------------------------------------------------

std::int64_t BlockTensor::q_bytes() const {
  return spec.value_bits == 8 ? n * k : n * packed_row_bytes(k, spec.value_bits);
}

std::int64_t BlockTensor::scale_count() const {
  return spec.scale == BlockScale::kF16 ? nb * n : n;
}

std::int64_t BlockTensor::frac_bytes() const {
  switch (spec.scale) {
    case BlockScale::kRel8: return nb * n;
    case BlockScale::kRel4: return ((nb + 1) / 2) * n;
    case BlockScale::kF16:
    case BlockScale::kRow: return 0;
  }
  return 0;
}

// ---- codec -----------------------------------------------------------------------------------------------------

bool quantize_block_rows(const float* w_rot, std::int64_t rows, std::int64_t k, const BlockSpec& spec,
                         BlockTensor& out, std::string* why) {
  return quantize_impl(w_rot, rows, k, spec, 1.0f, 0, out, why);
}

bool quantize_convrot_block_rows(const float* w, std::int64_t rows, std::int64_t k, const BlockSpec& spec,
                                 BlockTensor& out, int threads, std::string* why) {
  std::string reason;
  if (!valid_block_spec(spec, &reason)) return set_why(why, reason);
  if (rows < 0) return set_why(why, "rows must be >= 0 (got " + std::to_string(rows) + ")");
  if (k <= 0) return set_why(why, "k must be > 0 (got " + std::to_string(k) + ")");
  if (k % spec.block != 0) {
    return set_why(why, "k=" + std::to_string(k) + " is not a multiple of block " + std::to_string(spec.block));
  }
  if (k % spec.group != 0) {
    return set_why(why, "k=" + std::to_string(k) + " is not a multiple of the ConvRot group " +
                            std::to_string(spec.group));
  }
  if (rows > 0 && w == nullptr) return set_why(why, "w is null for a non-empty matrix");
  if (rows == 0) return quantize_block_rows(nullptr, 0, k, spec, out, why);

  std::vector<float> rotated(static_cast<std::size_t>(rows * k));
  if (threads > 0) {
    // Row chunks only: every row is rotated independently, so the result is deterministic.
    parallel_for(rows, threads, [&](std::int64_t begin, std::int64_t end) {
      convrot_rows(w + begin * k, end - begin, k, spec.group, rotated.data() + begin * k);
    });
  } else {
    convrot_rows(w, rows, k, spec.group, rotated.data());
  }
  return quantize_block_rows(rotated.data(), rows, k, spec, out, why);
}

void dequantize_block_rows(const BlockTensor& t, std::int64_t row0, std::int64_t rows, float* out) {
  require_tensor(t, "mi::quant::dequantize_block_rows");
  if (row0 < 0 || rows < 0 || row0 + rows > t.n) {
    throw std::invalid_argument("mi::quant::dequantize_block_rows: row range [" + std::to_string(row0) + ", " +
                                std::to_string(row0 + rows) + ") is outside [0, " + std::to_string(t.n) + ")");
  }
  if (rows > 0 && out == nullptr) throw std::invalid_argument("mi::quant::dequantize_block_rows: out is null");
  std::vector<float> steps(static_cast<std::size_t>(t.nb));
  const std::int64_t k = t.k;
  for (std::int64_t r = row0; r < row0 + rows; ++r) {
    fill_row_steps(t, r, steps.data());
    float* dst = out + (r - row0) * k;
    for (std::int64_t b = 0; b < t.nb; ++b) {
      const std::int64_t begin = b * t.spec.block;
      const std::int64_t end = begin + t.spec.block;
      const float step = steps[static_cast<std::size_t>(b)];
      const float res_step = t.spec.residual_bits == 0
                                 ? 0.0f
                                 : f16_to_f32(t.residual_scale[static_cast<std::size_t>(b * t.n + r)]);
      for (std::int64_t c = begin; c < end; ++c) {
        const int code = base_code_at(t, r, c);
        float value = code == 0 ? 0.0f : static_cast<float>(code) * step;
        if (t.spec.residual_bits > 0) {
          const int res = residual_code_at(t, r, c);
          if (res != 0) value = value + static_cast<float>(res) * res_step;
        }
        dst[c] = value;
      }
    }
  }
}

void block_steps(const BlockTensor& t, std::vector<float>& steps) {
  require_tensor(t, "mi::quant::block_steps");
  steps.assign(static_cast<std::size_t>(t.nb * t.n), 0.0f);
  for (std::int64_t r = 0; r < t.n; ++r) {
    for (std::int64_t b = 0; b < t.nb; ++b) {
      float step = 0.0f;
      if (t.spec.scale == BlockScale::kF16) {
        step = f16_to_f32(t.scale[static_cast<std::size_t>(b * t.n + r)]);
      } else if (t.spec.scale == BlockScale::kRow) {
        step = f16_to_f32(t.scale[static_cast<std::size_t>(r)]);
      } else {
        const float row_scale = f16_to_f32(t.scale[static_cast<std::size_t>(r)]);
        int index = 0;
        if (t.spec.scale == BlockScale::kRel8) {
          index = t.frac[static_cast<std::size_t>(b * t.n + r)];
          step = row_scale * (static_cast<float>(index) / 255.0f);
        } else {
          const std::int64_t stride = (t.nb + 1) / 2;
          const std::uint8_t byte = t.frac[static_cast<std::size_t>(r * stride + b / 2)];
          index = (b & 1) != 0 ? static_cast<int>((byte >> 4) & 0x0Fu) : static_cast<int>(byte & 0x0Fu);
          step = row_scale * (static_cast<float>(index) / 15.0f);
        }
      }
      steps[static_cast<std::size_t>(b * t.n + r)] = step;
    }
  }
}

// ---- merge -----------------------------------------------------------------------------------------------------

std::int64_t merge_block(const BlockTensor& pristine, BlockTensor& cur, const float* rot_delta,
                         const MergeOptions& options, bool* ok) {
  constexpr const char* kWho = "mi::quant::merge_block";
  if (ok != nullptr) *ok = false;
  require_tensor(pristine, kWho);
  require_tensor(cur, kWho);
  if (cur.spec != pristine.spec || cur.n != pristine.n || cur.k != pristine.k || cur.nb != pristine.nb) {
    throw std::invalid_argument(std::string(kWho) + ": pristine and cur have different shapes/specs");
  }
  if (!std::isfinite(options.strength)) {
    throw std::invalid_argument(std::string(kWho) + ": strength must be finite");
  }
  const bool total = options.mode == MergeOptions::Mode::kTotal || options.mode == MergeOptions::Mode::kTotalDither;
  const bool delta = options.mode == MergeOptions::Mode::kDelta || options.mode == MergeOptions::Mode::kDeltaDither;
  const bool full = options.mode == MergeOptions::Mode::kFull;
  if (!total && !delta && !full) throw std::invalid_argument(std::string(kWho) + ": unknown merge mode");
  const bool dither = options.mode == MergeOptions::Mode::kTotalDither || options.mode == MergeOptions::Mode::kDeltaDither;
  if (!full && pristine.spec.residual_bits != 0) {
    throw std::invalid_argument(std::string(kWho) +
                                ": total/delta cannot rewrite the residual plane; use kFull for this tensor");
  }
  if (delta && !std::isfinite(options.old_strength)) {
    throw std::invalid_argument(std::string(kWho) + ": old_strength must be finite");
  }
  if (full && options.refresh != MergeOptions::Refresh::kKeep &&
      options.refresh != MergeOptions::Refresh::kRefit &&
      options.refresh != MergeOptions::Refresh::kHeadroom) {
    throw std::invalid_argument(std::string(kWho) + ": unknown refresh mode");
  }
  if (full && options.refresh == MergeOptions::Refresh::kHeadroom &&
      (!std::isfinite(options.headroom) || options.headroom < 1.0f)) {
    throw std::invalid_argument(std::string(kWho) + ": headroom must be finite and >= 1");
  }
  const std::int64_t count = pristine.n * pristine.k;
  if (count > 0 && rot_delta == nullptr) throw std::invalid_argument(std::string(kWho) + ": rot_delta is null");
  for (std::int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(rot_delta[i])) return 0;  // *ok stays false; cur is untouched
  }
  const int limit = merge_clip_limit(pristine.spec, options.clip, kWho);
  const std::int64_t n = pristine.n;
  const std::int64_t k = pristine.k;

  if (total || delta) {
    if (!same_scale_and_frac(pristine, cur)) {
      throw std::invalid_argument(std::string(kWho) +
                                  ": cur's scale/frac differ from the pristine base (total/delta never write them)");
    }
    std::vector<float> steps;
    block_steps(pristine, steps);
    BlockTensor result = total ? pristine : cur;
    for (std::int64_t r = 0; r < n; ++r) {
      for (std::int64_t b = 0; b < pristine.nb; ++b) {
        const float step = steps[static_cast<std::size_t>(b * n + r)];
        const std::int64_t begin = b * pristine.spec.block;
        const std::int64_t end = begin + pristine.spec.block;
        for (std::int64_t c = begin; c < end; ++c) {
          const std::int64_t at = r * k + c;
          const float u = dither ? merge_dither(static_cast<int>(r), static_cast<int>(c)) : 0.0f;
          int step_code = 0;
          if (step > 0.0f && std::isfinite(step)) {  // a zero/!finite step has no representable update
            if (total) {
              const float scaled = (options.strength * rot_delta[at]) / step;
              step_code = rounded_step(scaled + u);
            } else {
              const float new_scaled = (options.strength * rot_delta[at]) / step;
              const float old_scaled = (options.old_strength * rot_delta[at]) / step;
              step_code = rounded_step(new_scaled + u) - rounded_step(old_scaled + u);
            }
          }
          const int base = total ? base_code_at(pristine, r, c) : base_code_at(cur, r, c);
          set_base_code(result, r, c, std::clamp(base + step_code, -limit, limit));
        }
      }
    }
    const std::int64_t changed = changed_codes(cur, result);
    cur = std::move(result);
    if (ok != nullptr) *ok = true;
    return changed;
  }

  // full: dequant(pristine) + strength*delta, re-quantized with the requested refresh.
  std::vector<float> merged(static_cast<std::size_t>(count));
  std::vector<float> base(static_cast<std::size_t>(count));
  dequantize_block_rows(pristine, 0, n, base.data());
  for (std::int64_t i = 0; i < count; ++i) {
    const float scaled = options.strength * rot_delta[i];
    const float value = base[static_cast<std::size_t>(i)] + scaled;
    if (!std::isfinite(value)) return 0;
    merged[static_cast<std::size_t>(i)] = value;
  }

  BlockTensor result;
  if (options.refresh == MergeOptions::Refresh::kKeep) {
    if (!same_scale_and_frac(pristine, cur)) {
      throw std::invalid_argument(std::string(kWho) + ": refresh=kKeep needs cur's scale/frac to be the pristine base's");
    }
    result = pristine;
    std::vector<float> steps(static_cast<std::size_t>(pristine.nb));
    const std::int64_t res_limit = pristine.spec.residual_bits == 0 ? 0 : residual_limit(pristine.spec);
    for (std::int64_t r = 0; r < n; ++r) {
      fill_row_steps(result, r, steps.data());
      const float* row = merged.data() + r * k;
      for (std::int64_t b = 0; b < pristine.nb; ++b) {
        const std::int64_t begin = b * pristine.spec.block;
        const std::int64_t end = begin + pristine.spec.block;
        const float step = steps[static_cast<std::size_t>(b)];
        for (std::int64_t c = begin; c < end; ++c) {
          set_base_code(result, r, c, quantize_value(row[c], step, limit));
        }
      }
      if (pristine.spec.residual_bits > 0) {
        for (std::int64_t b = 0; b < pristine.nb; ++b) {
          const std::int64_t begin = b * pristine.spec.block;
          const std::int64_t end = begin + pristine.spec.block;
          const float step = steps[static_cast<std::size_t>(b)];
          const float res_step =
              f16_to_f32(result.residual_scale[static_cast<std::size_t>(b * n + r)]);
          for (std::int64_t c = begin; c < end; ++c) {
            const float base_value = static_cast<float>(base_code_at(result, r, c)) * step;
            set_residual_code(result, r, c, quantize_value(row[c] - base_value, res_step, res_limit));
          }
        }
      }
    }
  } else {
    const float headroom = options.refresh == MergeOptions::Refresh::kHeadroom ? options.headroom : 1.0f;
    std::string why;
    if (!quantize_impl(merged.data(), n, k, pristine.spec, headroom, limit, result, &why)) {
      return 0;  // *ok stays false
    }
  }
  const std::int64_t changed = changed_codes(cur, result);
  cur = std::move(result);
  if (ok != nullptr) *ok = true;
  return changed;
}

}  // namespace mi::quant
