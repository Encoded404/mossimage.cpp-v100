// Block-quantized INT8 weight format (B32/B64/B128, fp16/rel8/rel4/row scales, 8/6/5/4 value bits, optional
// 2/4-bit residual) and its host reference codec + merge policies. Experimental: nothing here is a default. The
// legacy per-row INT8 ConvRot (Comfy-Org int8_tensorwise) and bf16 paths are unchanged; a linear uses this format
// only when its file says so and the build/kernel supports it (sm_70).
//
// Storage per linear (canonical module <m>; block-major scale arrays so a GEMM's per-block read is coalesced):
//   <m>.weight                  I8 [n, k] (value_bits 8) or U8 [n, ceil(k*bits/8)] packed (bits < 8)
//   <m>.weight_scale            F16 [nb, n] block step (scale f16) OR F16 [n] row scale (rel8/rel4/row)
//   <m>.weight_scale_rel        U8 [nb, n] (rel8) or U8 [n, ceil(nb/2)] nibbles (rel4)
//   <m>.weight_residual         U8 [n, ceil(k*res_bits/8)] residual codes (residual_bits > 0)
//   <m>.weight_residual_scale   F16 [nb, n] residual block step
//   <m>.comfy_quant             U8 JSON {"format":"int8_block",...}
//   nb = k / block.
//
// Scale semantics: a code q is reconstructed as q * step, with
//   f16:  step_b = block_max / range                    (scale: F16 [nb, n])
//   rel8: step_b = (row_max / range) * (idx / 255)      (scale: F16 [n]; frac: U8 [nb, n])
//   rel4: step_b = (row_max / range) * (idx / 15)       (scale: F16 [n]; frac: nibble)
//   row:  step = row_max / range                        (scale: F16 [n]; no frac)
//   value_bits < 8: step = 2 * block_max / (2^bits - 1); range is the 8-bit grid divisor only.
// The GEMM contract: y = (sum_b acc_b * f_b) * s_x * s_row (+ bias), where f16 stores f_b = step_b and s_row = 1,
// rel8/rel4 store s_row and f_b = idx/255 or idx/15, and row is the legacy per-row scale with f_b = 1.
//
// Merge policies (host reference; the device kernels mirror this bit for bit):
//   full         dequant(pristine) + strength*delta, re-quantized (refresh keep/refit/headroom)
//   total        q_pristine + rne(strength*delta/step_b); total-dither adds merge_dither() to the rounding
//   delta        q_current + rne(new*delta/step_b) - rne(old*delta/step_b); delta-dither likewise
// The total/delta never write the scale. The clip is the spec's 8-bit limit (127 or 125) or 2^(bits-1)-1.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mi::quant {

enum class BlockScale : std::uint8_t { kF16, kRel8, kRel4, kRow };
const char* block_scale_name(BlockScale s);            // "f16", "rel8", "rel4", "row"
std::optional<BlockScale> parse_block_scale(std::string_view);

struct BlockSpec {
  int block = 64;              // 32, 64, 128, 256 or 512
  BlockScale scale = BlockScale::kF16;
  int value_bits = 8;          // 8, 6, 5 or 4
  int residual_bits = 0;       // 0, 2 or 4
  float range = 127.0f;        // 127 or 125; the 8-bit grid divisor (value_bits == 8)
  int group = 256;             // ConvRot Hadamard group along K (power of 4)
  bool operator==(const BlockSpec&) const = default;
};

// Validates the parameter combination (not a particular n/k). Sets *why when false.
bool valid_block_spec(const BlockSpec& s, std::string* why = nullptr);
// "int8_block:b64:rel8:8:r0:127:g256" and back; the string is what QuantSpec::describe appends and what the
// `moss-infer quantize --block` option accepts.
std::string describe(const BlockSpec& s);
std::optional<BlockSpec> parse_block_spec(std::string_view text);

// Host storage of one blocked linear. `q` is [n, k] when value_bits == 8, else packed [n, ceil(k*bits/8)]
// (codes in K order, the low bits first, two's complement in `value_bits`). `scale` is F16 [nb, n] for kF16 or
// F16 [n] for kRel8/kRel4/kRow. `frac` is U8 [nb, n] (rel8) or [n, ceil(nb/2)] nibbles (rel4, even block low).
struct BlockTensor {
  BlockSpec spec;
  std::int64_t n = 0, k = 0, nb = 0;
  std::vector<std::int8_t> q;
  std::vector<std::uint16_t> scale;
  std::vector<std::uint8_t> frac;
  std::vector<std::uint8_t> residual;
  std::vector<std::uint16_t> residual_scale;

  std::int64_t q_bytes() const;          // n * k (8 bit) or n * ceil(k*bits/8)
  std::int64_t scale_count() const;      // nb*n (f16) or n (rel/row)
  std::int64_t frac_bytes() const;       // nb*n (rel8) or ceil(nb/2)*n (rel4)
};

// Quantize already-rotated rows (W_rot, [rows, k], row-major) into out (sized and resized here). The caller owns
// the ConvRot rotation; quantize_convrot_block_rows does it (group 256 or spec.group). Deterministic: the math is
// fp32 round-to-nearest-even and the reductions are order-independent for finite values. Returns false and sets
// *why on a non-finite row or a bad spec/shape. rows may be 0.
bool quantize_block_rows(const float* w_rot, std::int64_t rows, std::int64_t k, const BlockSpec& spec,
                         BlockTensor& out, std::string* why = nullptr);
bool quantize_convrot_block_rows(const float* w, std::int64_t rows, std::int64_t k, const BlockSpec& spec,
                                 BlockTensor& out, int threads = 0, std::string* why = nullptr);

// Rows [row0, row0 + rows) back to fp32 in the rotated basis (the inverse of quantize_block_rows):
// out[i*k+c] = q * step + residual (the residual plane, when present).
void dequantize_block_rows(const BlockTensor& t, std::int64_t row0, std::int64_t rows, float* out);

struct MergeOptions {
  enum class Mode : std::uint8_t { kFull, kTotal, kDelta, kTotalDither, kDeltaDither };
  enum class Refresh : std::uint8_t { kKeep, kRefit, kHeadroom };
  Mode mode = Mode::kTotalDither;
  float strength = 1.0f;       // the target strength
  float old_strength = 0.0f;   // kDelta/kDeltaDither: the strength the current codes hold
  int clip = 0;                // absolute code limit; 0 = the spec's (range for 8 bits, 2^(bits-1)-1 otherwise)
  Refresh refresh = Refresh::kKeep;  // kFull: keep the pristine scale, refit it, or add headroom
  float headroom = 1.0f;       // kHeadroom: the scale multiplier (>= 1)
};

// Applies one policy to `cur` (which must already be the pristine base, or the current merged state for kDelta) from
// the pristine base and the rotated delta [n, k] (the same basis as the codes). Returns the number of codes whose
// value changed. Throws std::invalid_argument on a shape/spec mismatch; a non-finite delta returns false via *ok.
std::int64_t merge_block(const BlockTensor& pristine, BlockTensor& cur, const float* rot_delta,
                         const MergeOptions& options, bool* ok = nullptr);

// The effective per-block step of a quantized tensor (used by tests and the merge): [nb, n] fp32, block-major.
void block_steps(const BlockTensor& t, std::vector<float>& steps);

}  // namespace mi::quant
