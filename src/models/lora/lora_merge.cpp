// Host merges of adapters into base weights (see lora.h). Compiled without FMA contraction or fast-math
// (cmake/modules/lora.cmake): every fp32 op is rounded on its own, as the converter's merge.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "models/lora/lora.h"
#include "models/lora/lora_dither.h"
#include "weights/quant/quant_codec.h"
#include "weights/quant/quant_convert.h"

namespace mi::lora {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw LoraError("mi::lora: " + msg); }

// Rows per merge step of one thread (bounds the fp32 scratch: rows * k floats).
constexpr std::int64_t kRowBlock = 128;
constexpr std::int64_t kDeltaRowBlock = 32;

float env_positive_float(const char* name, float fallback) {
  const char* const v = std::getenv(name);
  if (v == nullptr || *v == '\0') return fallback;
  char* end = nullptr;
  const double d = std::strtod(v, &end);
  if (end == v || *end != '\0' || !std::isfinite(d) || !(d > 0.0)) {
    throw LoraError("mi::lora: " + std::string(name) + " must be a positive number, got '" + v + "'");
  }
  return static_cast<float>(d);
}

// The row-independent factors of one adapter, read once.
struct Prepared {
  const Adapter* a = nullptr;
  float coef = 0;                     // additive: strength * alpha / rank; DoRA: alpha / rank (the delta only)
  bool dora = false;                  // a DoRA adapter: the row is decomposed, not merely added to
  float strength = 1.0f;              // DoRA: how far the decomposed row moves from the base (0: untouched)
  std::vector<float> down, w1b, w2b;  // kLowRank: down; kLoHa: w1b, w2b
  std::vector<float> kw1, kw2;        // kLoKr: w1 [a, b], w2 [c, d] (factored ones multiplied out)
  std::int64_t a1 = 0, b1 = 0, c2 = 0, d2 = 0;
  std::vector<float> bias;            // diff_b rows of the target
};

// The DoRA row norm's tiling, which three implementations share: quant::dora_row_norm_sq (this merge's rule, and a
// file baked by the converter), the bf16 device merge's CTA and the INT8 one's threads sum the row's squares in
// kDoraNormThreads blocks of ceil(k / kDoraNormThreads) columns, the blocks in ascending order, so all of them give
// the same bits.
static_assert(kDoraNormThreads == quant::kDoraNormThreads, "the DoRA norm tiling is shared with the converter");

// f32(Σ_r x[i, r] * y[r, j]) with the sum in double (a [rows, inner] times [inner, cols] product).
std::vector<float> matmul_f64(const std::vector<float>& x, const std::vector<float>& y, std::int64_t rows,
                              std::int64_t inner, std::int64_t cols) {
  std::vector<float> out(static_cast<std::size_t>(rows * cols));
  std::vector<double> acc(static_cast<std::size_t>(cols));
  for (std::int64_t i = 0; i < rows; ++i) {
    std::fill(acc.begin(), acc.end(), 0.0);
    for (std::int64_t r = 0; r < inner; ++r) {
      const double u = x[static_cast<std::size_t>(i * inner + r)];
      const float* yr = y.data() + r * cols;
      for (std::int64_t c = 0; c < cols; ++c) acc[static_cast<std::size_t>(c)] += u * static_cast<double>(yr[c]);
    }
    for (std::int64_t c = 0; c < cols; ++c) out[static_cast<std::size_t>(i * cols + c)] = static_cast<float>(acc[static_cast<std::size_t>(c)]);
  }
  return out;
}

std::vector<Prepared> prepare(const LoraStack& stack, std::string_view module, bool include_side_branch) {
  std::vector<Prepared> out;
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch && !include_side_branch) continue;
    Prepared p;
    p.a = a;
    p.dora = a->dora.has_value();
    p.coef = p.dora ? static_cast<float>(a->alpha_scale) : stack.coef(*a);
    if (!std::isfinite(p.coef)) fail("coefficient strength * alpha / rank of '" + a->source + "' is not finite");
    if (p.dora) {
      // A DoRA adapter moves the decomposed row toward the base by the strength: at 0 the row keeps its bits, whatever
      // its alpha (the magnitude still scales nothing).
      p.strength = stack.strength(a->lora);
      if (p.strength == 0.0f) continue;
    } else if (p.coef == 0.0f) {
      continue;  // strength 0: the weight stays bit-identical
    }
    switch (a->kind) {
      case AdapterKind::kLowRank: p.down = stack.read(a->parts[0]); break;
      case AdapterKind::kLoHa:
        p.w1b = stack.read(a->parts[1]);
        p.w2b = stack.read(a->parts[3]);
        break;
      case AdapterKind::kLoKr: {
        std::size_t i = 0;
        for (int w = 0; w < 2; ++w) {
          std::vector<float>& dst = w == 0 ? p.kw1 : p.kw2;
          std::int64_t& rows = w == 0 ? p.a1 : p.c2;
          std::int64_t& cols = w == 0 ? p.b1 : p.d2;
          if (a->lokr_split[w]) {
            const TensorRef& ta = a->parts[i++];
            const TensorRef& tb = a->parts[i++];
            rows = ta.shape[0];
            cols = tb.shape[1];
            dst = matmul_f64(stack.read(ta), stack.read(tb), rows, ta.shape[1], cols);
          } else {
            const TensorRef& t = a->parts[i++];
            rows = t.shape[0];
            cols = t.shape[1];
            dst = stack.read(t);
          }
        }
        break;
      }
      case AdapterKind::kFull: break;
    }
    if (a->bias_diff) p.bias = stack.read(*a->bias_diff, a->row0, a->n);
    out.push_back(std::move(p));
  }
  return out;
}

// w [rows, k] (target rows row0..row0+rows) += coef * delta for one prepared adapter; a DoRA adapter decomposes each
// row instead (the kLowRank case below).
void apply(const LoraStack& stack, const Prepared& p, std::int64_t row0, std::int64_t rows, float* w, float* bias) {
  const Adapter& a = *p.a;
  const std::int64_t k = a.k, sr0 = a.row0 + row0;  // rows of the stored delta
  switch (a.kind) {
    case AdapterKind::kLowRank: {
      const std::vector<float> up = stack.read(a.parts[1], sr0, rows);
      std::vector<double> acc(static_cast<std::size_t>(k));
      if (!p.dora) {
        for (std::int64_t i = 0; i < rows; ++i) {
          quant::lora_merge_row(w + i * k, k, up.data() + i * a.rank, p.down.data(), a.rank, p.coef, acc.data());
        }
        break;
      }
      // DoRA: e = W + (alpha / rank) B A (the delta's arithmetic as above), then the row's magnitude over its norm
      // scales e, and the base row moves toward it by the strength. Every operation is rounded on its own, and
      // strength 1 writes the decomposed row as it is (ComfyUI's weight_decompose).
      const std::vector<float> mag = stack.read(*a.dora, sr0, rows);
      std::vector<float> e(static_cast<std::size_t>(k));
      for (std::int64_t i = 0; i < rows; ++i) {
        float* const row = w + i * k;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (std::int64_t r = 0; r < a.rank; ++r) {
          const double u = up[static_cast<std::size_t>(i * a.rank + r)];
          const float* d = p.down.data() + r * k;
          for (std::int64_t c = 0; c < k; ++c) acc[static_cast<std::size_t>(c)] += u * static_cast<double>(d[c]);
        }
        for (std::int64_t c = 0; c < k; ++c) {
          e[static_cast<std::size_t>(c)] = row[c] + p.coef * static_cast<float>(acc[static_cast<std::size_t>(c)]);
        }
        const float s = dora_row_scale(e.data(), k, mag[static_cast<std::size_t>(i)]);
        if (p.strength == 1.0f) {
          for (std::int64_t c = 0; c < k; ++c) row[c] = s * e[static_cast<std::size_t>(c)];
        } else {
          for (std::int64_t c = 0; c < k; ++c) {
            const float scaled = s * e[static_cast<std::size_t>(c)];
            row[c] = row[c] + p.strength * (scaled - row[c]);
          }
        }
      }
      break;
    }
    case AdapterKind::kLoHa: {
      const std::int64_t r1 = a.parts[1].shape[0], r2 = a.parts[3].shape[0];
      const std::vector<float> m1 = matmul_f64(stack.read(a.parts[0], sr0, rows), p.w1b, rows, r1, k);
      const std::vector<float> m2 = matmul_f64(stack.read(a.parts[2], sr0, rows), p.w2b, rows, r2, k);
      for (std::int64_t i = 0; i < rows * k; ++i) {
        const std::size_t j = static_cast<std::size_t>(i);
        w[i] = w[i] + p.coef * (m1[j] * m2[j]);
      }
      break;
    }
    case AdapterKind::kLoKr: {
      // kron(w1 [a1, b1], w2 [c2, d2]) [a1 * c2, b1 * d2]: element (i1 * c2 + i2, j1 * d2 + j2) = w1[i1, j1] * w2[i2, j2].
      for (std::int64_t i = 0; i < rows; ++i) {
        const std::int64_t s = sr0 + i, i1 = s / p.c2, i2 = s % p.c2;
        float* wr = w + i * k;
        for (std::int64_t j = 0; j < k; ++j) {
          const std::int64_t j1 = j / p.d2, j2 = j % p.d2;
          const float d = p.kw1[static_cast<std::size_t>(i1 * p.b1 + j1)] * p.kw2[static_cast<std::size_t>(i2 * p.d2 + j2)];
          wr[j] = wr[j] + p.coef * d;
        }
      }
      break;
    }
    case AdapterKind::kFull: {
      if (a.parts.empty()) break;
      const std::vector<float> diff = stack.read(a.parts[0], sr0, rows);
      for (std::int64_t i = 0; i < rows * k; ++i) w[i] = w[i] + p.coef * diff[static_cast<std::size_t>(i)];
      break;
    }
  }
  if (bias != nullptr && !p.bias.empty()) {
    for (std::int64_t i = 0; i < rows; ++i) bias[i] = bias[i] + p.coef * p.bias[static_cast<std::size_t>(row0 + i)];
  }
}

const TargetModule& target(const LoraStack& stack, std::string_view module, std::int64_t n, std::int64_t k) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  if (t->n != n || t->k != k) {
    fail("module '" + std::string(module) + "' is [" + std::to_string(t->n) + ", " + std::to_string(t->k) + "], got [" +
         std::to_string(n) + ", " + std::to_string(k) + "]");
  }
  return *t;
}

}  // namespace

float dora_row_scale(const float* row, std::int64_t k, float magnitude) {
  if (row == nullptr || k <= 0) fail("DoRA row scale: empty row");
  if (!std::isfinite(magnitude)) fail("DoRA magnitude is not finite");
  const double norm2 = quant::dora_row_norm_sq(row, k);
  // An all-zero row (a broken adapter, or a module whose weights were dropped) has no direction to keep: its
  // magnitude would be applied to a zero vector and the row would silently vanish.
  if (!(norm2 > 0.0) || !std::isfinite(norm2)) fail("DoRA row norm is zero or not finite");
  const float norm = static_cast<float>(std::sqrt(norm2));
  return magnitude / norm;
}

const char* merge_scheme_name(MergeScheme s) {
  switch (s) {
    case MergeScheme::kPristine: return "pristine";
    case MergeScheme::kTotal: return "total";
    case MergeScheme::kDelta: return "delta";
    case MergeScheme::kDeltaDither: return "delta-dither";
    case MergeScheme::kTotalDither: return "total-dither";
  }
  return "pristine";
}

MergeScheme merge_scheme() {
  static const MergeScheme scheme = [] {
    const char* const v = std::getenv("MI_LORA_REMERGE");
    // The block base's default: total-dither on the file's 127 grid folds the adapter into the weights, which is the
    // fast path and the one the quality data recommends (a plain total loses the low-strength part; the row's 125
    // grid fails the range check in remerge_into and falls back to the requantizing merge, so the legacy stays put).
    if (v == nullptr || *v == '\0') {
      return MergeScheme::kTotalDither;
    }
    if (std::string(v) == "pristine" || std::string(v) == "full") {
      return MergeScheme::kPristine;
    }
    if (std::string(v) == "total") return MergeScheme::kTotal;
    if (std::string(v) == "total-dither") return MergeScheme::kTotalDither;
    if (std::string(v) == "delta") return MergeScheme::kDelta;
    if (std::string(v) == "delta-dither") return MergeScheme::kDeltaDither;
    throw LoraError(
        "mi::lora: MI_LORA_REMERGE must be pristine (or full), total, total-dither, delta or delta-dither, got '" +
        std::string(v) + "'");
  }();
  return scheme;
}

float merge_quant_range() {
  static const float range = [] {
    const float r = env_positive_float("MI_LORA_MERGE_RANGE", 125.0f);
    if (r > 127.0f) throw LoraError("mi::lora: MI_LORA_MERGE_RANGE must be at most 127 (the INT8 grid)");
    return r;
  }();
  return range;
}

int block_merge_clip() {
  static const int clip = [] {
    const char* const v = std::getenv("MI_LORA_BLOCK_CLIP");
    if (v == nullptr || *v == '\0') return 0;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 127) {
      throw LoraError("mi::lora: MI_LORA_BLOCK_CLIP must be an integer in [0, 127] (0 = the spec's limit), got '" +
                      std::string(v) + "'");
    }
    return static_cast<int>(n);
  }();
  return clip;
}

quant::MergeOptions::Refresh block_merge_refresh() {
  static const quant::MergeOptions::Refresh refresh = [] {
    const char* const v = std::getenv("MI_LORA_BLOCK_REFRESH");
    if (v == nullptr || *v == '\0' || std::string(v) == "keep") return quant::MergeOptions::Refresh::kKeep;
    if (std::string(v) == "refit") return quant::MergeOptions::Refresh::kRefit;
    if (std::string(v) == "headroom") return quant::MergeOptions::Refresh::kHeadroom;
    throw LoraError("mi::lora: MI_LORA_BLOCK_REFRESH must be keep, refit or headroom, got '" + std::string(v) + "'");
  }();
  return refresh;
}

float block_merge_headroom() {
  static const float headroom = [] {
    const char* const v = std::getenv("MI_LORA_BLOCK_HEADROOM");
    if (v == nullptr || *v == '\0') return 1.0f;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(d) || !(d >= 1.0)) {
      throw LoraError("mi::lora: MI_LORA_BLOCK_HEADROOM must be a number >= 1, got '" + std::string(v) + "'");
    }
    return static_cast<float>(d);
  }();
  return headroom;
}

namespace {

// Every adapter the integer-step re-merges can take: additive low rank without a bias delta (the same subset the
// device merge takes; DoRA is non-linear in the strength and stays on the requantizing path).
void check_integer_merge(const LoraStack& stack, std::string_view module) {
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch) continue;
    if (a->dora.has_value() || a->bias_diff || a->kind != AdapterKind::kLowRank) {
      fail("'" + std::string(module) + "' has an adapter the integer re-merge does not take (DoRA, a bias delta, or not low rank)");
    }
  }
}

// buf [rows, k] += sum over the additive low-rank adapters of strengths[a->lora] * (alpha / rank) * B A, in stack
// order, each element with quant::lora_merge_row's fp64 sum (the host merge's arithmetic).
void add_low_rank_delta(const LoraStack& stack, std::string_view module, std::int64_t row0, std::int64_t rows,
                        const float* strengths, float* buf) {
  std::vector<double> acc;
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch || a->dora.has_value() || a->kind != AdapterKind::kLowRank || a->bias_diff) continue;
    const float coef = strengths[a->lora] * static_cast<float>(a->alpha_scale);
    if (coef == 0.0f) continue;
    const std::vector<float> up = stack.read(a->parts[1], a->row0 + row0, rows);
    const std::vector<float> down = stack.read(a->parts[0]);
    acc.assign(static_cast<std::size_t>(a->k), 0.0);
    for (std::int64_t i = 0; i < rows; ++i) {
      quant::lora_merge_row(buf + i * a->k, a->k, up.data() + i * a->rank, down.data(), a->rank, coef, acc.data());
    }
  }
}

// ---- block base (quant::BlockTensor) ---------------------------------------------------------------------------

// The adapters a block merge takes: the integer-step subset (additive low rank, no bias delta). DoRA is non-linear in
// the strength and would need the row decomposition per adapter, which a block base's single total delta cannot carry.
void check_block_merge(const LoraStack& stack, std::string_view module) {
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch) continue;
    if (a->dora.has_value() || a->bias_diff || a->kind != AdapterKind::kLowRank) {
      fail("'" + std::string(module) +
           "' has an adapter a block base does not take (DoRA, a bias delta, or not low rank)");
    }
  }
}

// The merge's absolute code limit (quant::merge_block's rule): the spec's grid, capped by the storage's range.
int block_clip_limit(const quant::BlockSpec& spec, int clip) {
  const int storage_max = spec.value_bits == 8 ? 127 : (1 << (spec.value_bits - 1)) - 1;
  const int requested = clip == 0 ? (spec.value_bits == 8 ? static_cast<int>(spec.range) : storage_max) : clip;
  return std::min(requested, storage_max);
}

// A block tensor's code at (row, col), for value_bits 8 or the packed low-bit-first two's-complement layout
// (quant::BlockTensor's storage; the merge needs to add integer steps to it).
int block_code(const quant::BlockTensor& t, std::int64_t row, std::int64_t col) {
  if (t.spec.value_bits == 8) return static_cast<int>(t.q[static_cast<std::size_t>(row * t.k + col)]);
  const std::int64_t row_bytes = (t.k * t.spec.value_bits + 7) / 8;
  const auto* const base = reinterpret_cast<const std::uint8_t*>(t.q.data()) + row * row_bytes;
  const std::int64_t bit = col * t.spec.value_bits;
  const std::int64_t byte = bit >> 3;
  const int shift = static_cast<int>(bit & 7);
  std::uint32_t value = base[byte];
  if (shift + t.spec.value_bits > 8) value |= static_cast<std::uint32_t>(base[byte + 1]) << 8;
  const int bits = t.spec.value_bits;
  value = (value >> static_cast<unsigned>(shift)) & ((1u << static_cast<unsigned>(bits)) - 1u);
  return (value & (1u << static_cast<unsigned>(bits - 1))) != 0
             ? static_cast<int>(value) - (1 << bits)
             : static_cast<int>(value);
}

void set_block_code(quant::BlockTensor& t, std::int64_t row, std::int64_t col, int code) {
  if (t.spec.value_bits == 8) {
    t.q[static_cast<std::size_t>(row * t.k + col)] = static_cast<std::int8_t>(code);
    return;
  }
  const std::int64_t row_bytes = (t.k * t.spec.value_bits + 7) / 8;
  auto* const base = reinterpret_cast<std::uint8_t*>(t.q.data()) + row * row_bytes;
  const std::int64_t bit = col * t.spec.value_bits;
  const std::int64_t byte = bit >> 3;
  const int shift = static_cast<int>(bit & 7);
  const int bits = t.spec.value_bits;
  const std::uint32_t mask = ((1u << static_cast<unsigned>(bits)) - 1u) << static_cast<unsigned>(shift);
  std::uint32_t value = base[byte];
  if (shift + bits > 8) value |= static_cast<std::uint32_t>(base[byte + 1]) << 8;
  value = (value & ~mask) | ((static_cast<std::uint32_t>(code) << static_cast<unsigned>(shift)) & mask);
  base[byte] = static_cast<std::uint8_t>(value & 0xFFu);
  if (shift + bits > 8) base[byte + 1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
}

// quant::merge_block's rounded integer step (nearbyint, bounded before the int conversion).
int rounded_block_step(float scaled) {
  return static_cast<int>(std::clamp(std::nearbyint(scaled), -1.0e9f, 1.0e9f));
}

// The stack's additive low-rank delta with per-file `strengths`, rotated into the code basis (block-major over rows).
void rotated_low_rank_delta(const LoraStack& stack, std::string_view module, std::int64_t n, std::int64_t k, int group,
                            const float* strengths, std::vector<float>& out, int threads) {
  out.assign(static_cast<std::size_t>(n * k), 0.0f);
  quant::parallel_for(n, threads, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> buf(static_cast<std::size_t>(kDeltaRowBlock * k));
    std::vector<float> rot(static_cast<std::size_t>(kDeltaRowBlock * k));
    for (std::int64_t r0 = begin; r0 < end; r0 += kDeltaRowBlock) {
      const std::int64_t rows = std::min(kDeltaRowBlock, end - r0);
      std::fill(buf.begin(), buf.begin() + rows * k, 0.0f);
      add_low_rank_delta(stack, module, r0, rows, strengths, buf.data());
      quant::convrot_rows(buf.data(), rows, k, group, rot.data());
      std::copy(rot.begin(), rot.begin() + rows * k, out.begin() + r0 * k);
    }
  });
}

std::vector<float> current_strengths(const LoraStack& stack) {
  std::vector<float> s(static_cast<std::size_t>(stack.files()));
  for (int i = 0; i < stack.files(); ++i) s[static_cast<std::size_t>(i)] = stack.strength(i);
  return s;
}

}  // namespace

int add_merged_rows(const LoraStack& stack, std::string_view module, std::int64_t row0, std::int64_t rows, float* w,
                    float* bias, bool include_side_branch) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  if (row0 < 0 || rows < 0 || row0 + rows > t->n) fail("row range out of bounds for '" + std::string(module) + "'");
  const std::vector<Prepared> ps = prepare(stack, module, include_side_branch);
  for (const Prepared& p : ps) apply(stack, p, row0, rows, w, bias);
  return static_cast<int>(ps.size());
}

int merge_bf16(const LoraStack& stack, std::string_view module, std::uint16_t* w, std::int64_t n, std::int64_t k,
               std::uint16_t* bias, int threads) {
  target(stack, module, n, k);
  const std::vector<Prepared> ps = prepare(stack, module, false);
  if (ps.empty()) return 0;
  quant::parallel_for(n, threads, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> buf(static_cast<std::size_t>(std::min(kRowBlock, end - begin) * k));
    for (std::int64_t r0 = begin; r0 < end; r0 += kRowBlock) {
      const std::int64_t rows = std::min(kRowBlock, end - r0);
      std::uint16_t* src = w + r0 * k;
      for (std::int64_t i = 0; i < rows * k; ++i) buf[static_cast<std::size_t>(i)] = quant::bf16_to_float(src[i]);
      for (const Prepared& p : ps) apply(stack, p, r0, rows, buf.data(), nullptr);
      for (std::int64_t i = 0; i < rows * k; ++i) {
        const float v = buf[static_cast<std::size_t>(i)];
        if (!std::isfinite(v)) fail("merged weight of '" + std::string(module) + "' is not finite");
        src[i] = quant::float_to_bf16(v);
      }
    }
  });
  if (bias != nullptr) {
    std::vector<float> b(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = quant::bf16_to_float(bias[i]);
    for (const Prepared& p : ps) {
      if (p.bias.empty()) continue;
      for (std::int64_t i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)] + p.coef * p.bias[static_cast<std::size_t>(i)];
    }
    for (std::int64_t i = 0; i < n; ++i) {
      if (!std::isfinite(b[static_cast<std::size_t>(i)])) fail("merged bias of '" + std::string(module) + "' is not finite");
      bias[i] = quant::float_to_bf16(b[static_cast<std::size_t>(i)]);
    }
  } else {
    for (const Prepared& p : ps) {
      if (!p.bias.empty()) fail("'" + std::string(module) + "' has a bias delta but no bias was passed");
    }
  }
  return static_cast<int>(ps.size());
}

int merge_requantize_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, float* scale,
                          std::int64_t n, std::int64_t k, int group, int threads) {
  target(stack, module, n, k);
  if (group != 0 && (!quant::valid_convrot_group(group) || k % group != 0)) fail("invalid ConvRot group " + std::to_string(group));
  const std::vector<Prepared> ps = prepare(stack, module, false);
  if (ps.empty()) return 0;
  for (const Prepared& p : ps) {
    if (!p.bias.empty()) fail("bias deltas on INT8 linears are not supported ('" + std::string(module) + "')");
  }
  quant::parallel_for(n, threads, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> buf(static_cast<std::size_t>(std::min(kRowBlock, end - begin) * k));
    for (std::int64_t r0 = begin; r0 < end; r0 += kRowBlock) {
      const std::int64_t rows = std::min(kRowBlock, end - r0);
      quant::dequantize_rows(q + r0 * k, scale + r0, rows, k, group, buf.data());
      for (const Prepared& p : ps) apply(stack, p, r0, rows, buf.data(), nullptr);
      bool ok = true;
      if (group != 0) {
        ok = quant::quantize_convrot_rows(buf.data(), rows, k, group, q + r0 * k, scale + r0, merge_quant_range());
      } else {
        for (std::int64_t i = 0; i < rows * k && ok; ++i) ok = std::isfinite(buf[static_cast<std::size_t>(i)]);
        if (ok) quant::quantize_rows_int8(buf.data(), rows, k, q + r0 * k, scale + r0, merge_quant_range());
      }
      if (!ok) fail("merged weight of '" + std::string(module) + "' is not finite");
    }
  });
  return static_cast<int>(ps.size());
}

bool integer_merge_supported(const LoraStack& stack, std::string_view module) {
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch) continue;
    if (a->dora.has_value() || a->bias_diff || a->kind != AdapterKind::kLowRank) return false;
  }
  return true;
}

int merge_total_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                     std::int64_t n, std::int64_t k, int group, int threads, bool dither) {
  target(stack, module, n, k);
  if (group != 0 && (!quant::valid_convrot_group(group) || k % group != 0)) {
    fail("invalid ConvRot group " + std::to_string(group) + " for '" + std::string(module) + "'");
  }
  check_integer_merge(stack, module);
  std::vector<float> strengths(static_cast<std::size_t>(stack.files()));
  for (int i = 0; i < stack.files(); ++i) strengths[static_cast<std::size_t>(i)] = stack.strength(i);
  int adapters = 0;
  for (const Adapter* a : stack.adapters_of(module)) {
    if (!a->side_branch && !a->dora.has_value() && a->kind == AdapterKind::kLowRank && !a->bias_diff &&
        strengths[static_cast<std::size_t>(a->lora)] * static_cast<float>(a->alpha_scale) != 0.0f) {
      ++adapters;
    }
  }
  if (adapters == 0) return 0;
  quant::parallel_for(n, threads, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> buf(static_cast<std::size_t>(kDeltaRowBlock * k));
    std::vector<float> rot(group != 0 ? static_cast<std::size_t>(kDeltaRowBlock * k) : 0);
    for (std::int64_t r0 = begin; r0 < end; r0 += kDeltaRowBlock) {
      const std::int64_t rows = std::min(kDeltaRowBlock, end - r0);
      std::fill(buf.begin(), buf.begin() + rows * k, 0.0f);
      add_low_rank_delta(stack, module, r0, rows, strengths.data(), buf.data());
      const float* src = buf.data();
      if (group != 0) {
        quant::convrot_rows(buf.data(), rows, k, group, rot.data());
        src = rot.data();
      }
      for (std::int64_t i = 0; i < rows; ++i) {
        const float s = scale[r0 + i];
        if (!(std::isfinite(s) && s > 0.0f)) fail("'" + std::string(module) + "' has an invalid scale");
        for (std::int64_t c = 0; c < k; ++c) {
          const int64_t at = (r0 + i) * k + c;
          const float u = dither ? merge_dither(static_cast<int>(r0 + i), static_cast<int>(c)) : 0.0f;
          const int step = static_cast<int>(std::nearbyint(src[i * k + c] / s + u));
          const int v = std::clamp(static_cast<int>(q[at]) + step, -128, 127);
          q[at] = static_cast<std::int8_t>(v);
        }
      }
    }
  });
  return adapters;
}

int merge_delta_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                     std::int64_t n, std::int64_t k, int group, std::span<const float> old_strengths, bool dither,
                     int threads) {
  target(stack, module, n, k);
  if (group != 0 && (!quant::valid_convrot_group(group) || k % group != 0)) {
    fail("invalid ConvRot group " + std::to_string(group) + " for '" + std::string(module) + "'");
  }
  if (old_strengths.size() != static_cast<std::size_t>(stack.files())) {
    fail("merge_delta_int8: expected " + std::to_string(stack.files()) + " old strengths, got " +
         std::to_string(old_strengths.size()));
  }
  check_integer_merge(stack, module);
  std::vector<float> cur(static_cast<std::size_t>(stack.files()));
  for (int i = 0; i < stack.files(); ++i) cur[static_cast<std::size_t>(i)] = stack.strength(i);
  int adapters = 0;
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch || a->dora.has_value() || a->kind != AdapterKind::kLowRank || a->bias_diff) continue;
    const float alpha = static_cast<float>(a->alpha_scale);
    if (cur[static_cast<std::size_t>(a->lora)] * alpha != 0.0f ||
        old_strengths[static_cast<std::size_t>(a->lora)] * alpha != 0.0f) {
      ++adapters;
    }
  }
  if (adapters == 0) return 0;
  quant::parallel_for(n, threads, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> bn(static_cast<std::size_t>(kDeltaRowBlock * k)), bo(static_cast<std::size_t>(kDeltaRowBlock * k));
    std::vector<float> rn(group != 0 ? static_cast<std::size_t>(kDeltaRowBlock * k) : 0);
    std::vector<float> ro(group != 0 ? static_cast<std::size_t>(kDeltaRowBlock * k) : 0);
    for (std::int64_t r0 = begin; r0 < end; r0 += kDeltaRowBlock) {
      const std::int64_t rows = std::min(kDeltaRowBlock, end - r0);
      std::fill(bn.begin(), bn.begin() + rows * k, 0.0f);
      std::fill(bo.begin(), bo.begin() + rows * k, 0.0f);
      add_low_rank_delta(stack, module, r0, rows, cur.data(), bn.data());
      add_low_rank_delta(stack, module, r0, rows, old_strengths.data(), bo.data());
      const float* sn = bn.data();
      const float* so = bo.data();
      if (group != 0) {
        quant::convrot_rows(bn.data(), rows, k, group, rn.data());
        quant::convrot_rows(bo.data(), rows, k, group, ro.data());
        sn = rn.data();
        so = ro.data();
      }
      for (std::int64_t i = 0; i < rows; ++i) {
        const float s = scale[r0 + i];
        if (!(std::isfinite(s) && s > 0.0f)) fail("'" + std::string(module) + "' has an invalid scale");
        for (std::int64_t c = 0; c < k; ++c) {
          const float u = dither ? merge_dither(static_cast<int>(r0 + i), static_cast<int>(c)) : 0.0f;
          const int step = static_cast<int>(std::nearbyint(sn[i * k + c] / s + u)) -
                           static_cast<int>(std::nearbyint(so[i * k + c] / s + u));
          const std::int64_t at = (r0 + i) * k + c;
          const int v = std::clamp(static_cast<int>(q[at]) + step, -128, 127);
          q[at] = static_cast<std::int8_t>(v);
        }
      }
    }
  });
  return adapters;
}

BlockBase block_base(const quant::BlockTensor& t) {
  BlockBase b;
  b.spec = t.spec;
  b.n = t.n;
  b.k = t.k;
  b.nb = t.nb;
  b.q = const_cast<std::int8_t*>(t.q.data());
  b.scale = const_cast<std::uint16_t*>(t.scale.data());
  b.frac = t.frac.empty() ? nullptr : const_cast<std::uint8_t*>(t.frac.data());
  b.residual = t.residual.empty() ? nullptr : const_cast<std::uint8_t*>(t.residual.data());
  b.residual_scale = t.residual_scale.empty() ? nullptr : const_cast<std::uint16_t*>(t.residual_scale.data());
  return b;
}

int merge_requantize_block(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                           quant::BlockTensor& cur, int threads) {
  target(stack, module, pristine.n, pristine.k);
  check_block_merge(stack, module);
  const std::vector<Prepared> ps = prepare(stack, module, false);
  cur = pristine;
  if (ps.empty()) return 0;
  std::vector<float> rot;
  const std::vector<float> strengths = current_strengths(stack);
  rotated_low_rank_delta(stack, module, pristine.n, pristine.k, pristine.spec.group, strengths.data(), rot, threads);
  quant::MergeOptions options;
  options.mode = quant::MergeOptions::Mode::kFull;
  options.strength = 1.0f;  // the coefficients (strengths included) are in the delta already
  options.clip = block_merge_clip();
  options.refresh = block_merge_refresh();
  options.headroom = block_merge_headroom();
  bool ok = false;
  quant::merge_block(pristine, cur, rot.data(), options, &ok);
  if (!ok) fail("merged weight of '" + std::string(module) + "' is not finite");
  return static_cast<int>(ps.size());
}

int merge_total_block(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                      quant::BlockTensor& cur, bool dither, int threads) {
  target(stack, module, pristine.n, pristine.k);
  check_block_merge(stack, module);
  const std::vector<Prepared> ps = prepare(stack, module, false);
  if (pristine.spec.residual_bits != 0) fail("'" + std::string(module) + "' has a residual plane: the total block merge cannot rewrite it");
  cur = pristine;
  if (ps.empty()) return 0;
  std::vector<float> rot;
  const std::vector<float> strengths = current_strengths(stack);
  rotated_low_rank_delta(stack, module, pristine.n, pristine.k, pristine.spec.group, strengths.data(), rot, threads);
  quant::MergeOptions options;
  options.mode = dither ? quant::MergeOptions::Mode::kTotalDither : quant::MergeOptions::Mode::kTotal;
  options.strength = 1.0f;
  options.clip = block_merge_clip();
  bool ok = false;
  quant::merge_block(pristine, cur, rot.data(), options, &ok);
  if (!ok) fail("merged weight of '" + std::string(module) + "' is not finite");
  return static_cast<int>(ps.size());
}

int merge_delta_block(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                      quant::BlockTensor& cur, std::span<const float> old_strengths, bool dither, int threads) {
  target(stack, module, pristine.n, pristine.k);
  check_block_merge(stack, module);
  if (old_strengths.size() != static_cast<std::size_t>(stack.files())) {
    fail("merge_delta_block: expected " + std::to_string(stack.files()) + " old strengths, got " +
         std::to_string(old_strengths.size()));
  }
  if (cur.spec != pristine.spec || cur.n != pristine.n || cur.k != pristine.k) {
    fail("merge_delta_block: '" + std::string(module) + "' has a different spec/shape than its pristine copy");
  }
  if (pristine.spec.residual_bits != 0) fail("'" + std::string(module) + "' has a residual plane: the delta block merge cannot rewrite it");
  const std::vector<float> cur_strengths = current_strengths(stack);
  int adapters = 0;
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch || a->dora.has_value() || a->kind != AdapterKind::kLowRank || a->bias_diff) continue;
    const float alpha = static_cast<float>(a->alpha_scale);
    if (cur_strengths[static_cast<std::size_t>(a->lora)] * alpha != 0.0f ||
        old_strengths[static_cast<std::size_t>(a->lora)] * alpha != 0.0f) {
      ++adapters;
    }
  }
  if (adapters == 0) return 0;
  std::vector<float> rnew, rold;
  rotated_low_rank_delta(stack, module, cur.n, cur.k, cur.spec.group, cur_strengths.data(), rnew, threads);
  rotated_low_rank_delta(stack, module, cur.n, cur.k, cur.spec.group, old_strengths.data(), rold, threads);
  std::vector<float> steps;
  quant::block_steps(cur, steps);
  const int limit = block_clip_limit(cur.spec, block_merge_clip());
  quant::parallel_for(cur.n, threads, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t r = begin; r < end; ++r) {
      for (std::int64_t b = 0; b < cur.nb; ++b) {
        const float step = steps[static_cast<std::size_t>(b * cur.n + r)];
        const std::int64_t first = b * cur.spec.block;
        const std::int64_t last = first + cur.spec.block;
        for (std::int64_t c = first; c < last; ++c) {
          const float u = dither ? merge_dither(static_cast<int>(r), static_cast<int>(c)) : 0.0f;
          const std::int64_t at = r * cur.k + c;
          int step_code = 0;
          if (step > 0.0f && std::isfinite(step)) {  // a zero/non-finite step has no representable update
            step_code = rounded_block_step(rnew[static_cast<std::size_t>(at)] / step + u) -
                        rounded_block_step(rold[static_cast<std::size_t>(at)] / step + u);
          }
          const int value = std::clamp(block_code(cur, r, c) + step_code, -limit, limit);
          set_block_code(cur, r, c, value);
        }
      }
    }
  });
  return adapters;
}

namespace {

// The scheme PristineWeights::remerge_block runs: the total policies where the block takes them (no residual plane),
// else the requantizing one. kDelta is not a load-time policy here (it needs the old strengths, which remerge_lora_modules
// carries), so it falls back to the requantizing merge as the INT8 paths do.
int block_remerge(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                  quant::BlockTensor& cur, int threads) {
  const MergeScheme scheme = merge_scheme();
  if ((scheme == MergeScheme::kTotal || scheme == MergeScheme::kTotalDither) && pristine.spec.residual_bits == 0) {
    return merge_total_block(stack, module, pristine, cur, scheme == MergeScheme::kTotalDither, threads);
  }
  return merge_requantize_block(stack, module, pristine, cur, threads);
}

}  // namespace

void PristineWeights::keep_bf16(const std::string& module, const std::uint16_t* w, std::int64_t n, std::int64_t k,
                                const std::uint16_t* bias) {
  if (has(module)) fail("pristine weights of '" + module + "' already kept");
  if (w == nullptr || n <= 0 || k <= 0) fail("keep_bf16: empty weight for '" + module + "'");
  Entry e;
  e.n = n;
  e.k = k;
  e.kind = Entry::Kind::kBf16;
  e.w.assign(w, w + n * k);
  if (bias != nullptr) e.bias.assign(bias, bias + n);
  entries_.emplace_back(module, std::move(e));
}

void PristineWeights::keep_int8(const std::string& module, const std::int8_t* q, const float* scale, std::int64_t n,
                                std::int64_t k, int group) {
  if (has(module)) fail("pristine weights of '" + module + "' already kept");
  if (q == nullptr || scale == nullptr || n <= 0 || k <= 0) fail("keep_int8: empty weight for '" + module + "'");
  Entry e;
  e.n = n;
  e.k = k;
  e.group = group;
  e.kind = Entry::Kind::kInt8;
  e.q.assign(q, q + n * k);
  e.scale.assign(scale, scale + n);
  entries_.emplace_back(module, std::move(e));
}

void PristineWeights::keep_block(const std::string& module, const BlockBase& b) {
  if (has(module)) fail("pristine weights of '" + module + "' already kept");
  std::string why;
  if (!quant::valid_block_spec(b.spec, &why)) fail("keep_block: " + why);
  if (b.q == nullptr || b.scale == nullptr || b.n <= 0 || b.k <= 0 || b.nb != b.k / b.spec.block) {
    fail("keep_block: empty or inconsistent block weight for '" + module + "'");
  }
  Entry e;
  e.n = b.n;
  e.k = b.k;
  e.group = b.spec.group;
  e.kind = Entry::Kind::kBlock;
  e.block.spec = b.spec;
  e.block.n = b.n;
  e.block.k = b.k;
  e.block.nb = b.nb;
  e.block.q.assign(static_cast<const std::int8_t*>(b.q),
                   static_cast<const std::int8_t*>(b.q) + e.block.q_bytes());
  e.block.scale.assign(static_cast<const std::uint16_t*>(b.scale),
                       static_cast<const std::uint16_t*>(b.scale) + e.block.scale_count());
  if (e.block.frac_bytes() > 0) {
    if (b.frac == nullptr) fail("keep_block: missing frac bytes for '" + module + "'");
    e.block.frac.assign(static_cast<const std::uint8_t*>(b.frac),
                        static_cast<const std::uint8_t*>(b.frac) + e.block.frac_bytes());
  }
  const std::int64_t residual_bytes =
      b.spec.residual_bits == 0 ? 0 : (b.n * ((b.k * b.spec.residual_bits + 7) / 8));
  if (residual_bytes > 0) {
    if (b.residual == nullptr || b.residual_scale == nullptr) fail("keep_block: missing residual plane for '" + module + "'");
    e.block.residual.assign(static_cast<const std::uint8_t*>(b.residual),
                            static_cast<const std::uint8_t*>(b.residual) + residual_bytes);
    e.block.residual_scale.assign(static_cast<const std::uint16_t*>(b.residual_scale),
                                  static_cast<const std::uint16_t*>(b.residual_scale) + b.nb * b.n);
  }
  entries_.emplace_back(module, std::move(e));
}

void PristineWeights::keep_block(const std::string& module, const quant::BlockTensor& t) {
  keep_block(module, block_base(t));
}

bool PristineWeights::has(std::string_view module) const {
  return std::any_of(entries_.begin(), entries_.end(), [&](const auto& e) { return e.first == module; });
}

void PristineWeights::drop(std::string_view module) {
  std::erase_if(entries_, [&](const auto& e) { return e.first == module; });
}

namespace {
std::size_t block_bytes(const quant::BlockTensor& t) {
  return t.q.size() + t.scale.size() * 2 + t.frac.size() + t.residual.size() + t.residual_scale.size() * 2;
}
}  // namespace

std::size_t PristineWeights::host_bytes() const {
  std::size_t b = 0;
  for (const auto& [m, e] : entries_) {
    b += e.w.size() * 2 + e.bias.size() * 2 + e.q.size() + e.scale.size() * 4 + block_bytes(e.block);
  }
  return b;
}

std::size_t PristineWeights::host_bytes(std::string_view module) const {
  for (const auto& [m, e] : entries_) {
    if (m == module) return e.w.size() * 2 + e.bias.size() * 2 + e.q.size() + e.scale.size() * 4 + block_bytes(e.block);
  }
  return 0;
}

const PristineWeights::Entry& PristineWeights::entry(std::string_view module, Entry::Kind kind) const {
  for (const auto& [m, e] : entries_) {
    if (m != module) continue;
    if (e.kind != kind) {
      const char* const kept = e.kind == Entry::Kind::kBf16 ? "bf16" : e.kind == Entry::Kind::kInt8 ? "INT8" : "a block base";
      fail("pristine weights of '" + std::string(module) + "' were kept as " + kept);
    }
    return e;
  }
  fail("no pristine weights kept for '" + std::string(module) + "'");
}

void PristineWeights::restore_bf16(std::string_view module, std::uint16_t* dst, std::uint16_t* dst_bias) const {
  const Entry& e = entry(module, Entry::Kind::kBf16);
  if (dst == nullptr || (dst_bias != nullptr) != !e.bias.empty()) fail("restore_bf16: destination does not match '" + std::string(module) + "'");
  std::copy(e.w.begin(), e.w.end(), dst);
  if (dst_bias != nullptr) std::copy(e.bias.begin(), e.bias.end(), dst_bias);
}

int PristineWeights::remerge_bf16(const LoraStack& stack, std::string_view module, std::uint16_t* dst,
                                  std::uint16_t* dst_bias, int threads) const {
  const Entry& e = entry(module, Entry::Kind::kBf16);
  if (dst == nullptr || (dst_bias != nullptr) != !e.bias.empty()) fail("remerge_bf16: destination does not match '" + std::string(module) + "'");
  restore_bf16(module, dst, dst_bias);
  return merge_bf16(stack, module, dst, e.n, e.k, dst_bias, threads);
}

void PristineWeights::restore_int8(std::string_view module, std::int8_t* q, float* scale) const {
  const Entry& e = entry(module, Entry::Kind::kInt8);
  if (q == nullptr || scale == nullptr) fail("restore_int8: null destination for '" + std::string(module) + "'");
  std::copy(e.q.begin(), e.q.end(), q);
  std::copy(e.scale.begin(), e.scale.end(), scale);
}

int PristineWeights::remerge_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, float* scale,
                                  int threads) const {
  const Entry& e = entry(module, Entry::Kind::kInt8);
  if (q == nullptr || scale == nullptr) fail("remerge_int8: null destination for '" + std::string(module) + "'");
  std::copy(e.q.begin(), e.q.end(), q);
  std::copy(e.scale.begin(), e.scale.end(), scale);
  return merge_requantize_int8(stack, module, q, scale, e.n, e.k, e.group, threads);
}

void PristineWeights::restore_block(std::string_view module, const BlockBase& dst) const {
  const Entry& e = entry(module, Entry::Kind::kBlock);
  const quant::BlockTensor& t = e.block;
  if (dst.spec != t.spec || dst.n != t.n || dst.k != t.k || dst.nb != t.nb) {
    fail("restore_block: destination does not match '" + std::string(module) + "'");
  }
  if (dst.q == nullptr || dst.scale == nullptr ||
      (t.frac_bytes() > 0 && dst.frac == nullptr) ||
      (t.spec.residual_bits > 0 && (dst.residual == nullptr || dst.residual_scale == nullptr))) {
    fail("restore_block: null destination for '" + std::string(module) + "'");
  }
  std::copy(t.q.begin(), t.q.end(), static_cast<std::int8_t*>(dst.q));
  std::copy(t.scale.begin(), t.scale.end(), static_cast<std::uint16_t*>(dst.scale));
  if (!t.frac.empty()) std::copy(t.frac.begin(), t.frac.end(), static_cast<std::uint8_t*>(dst.frac));
  if (!t.residual.empty()) std::copy(t.residual.begin(), t.residual.end(), static_cast<std::uint8_t*>(dst.residual));
  if (!t.residual_scale.empty()) {
    std::copy(t.residual_scale.begin(), t.residual_scale.end(), static_cast<std::uint16_t*>(dst.residual_scale));
  }
}

int PristineWeights::remerge_block(const LoraStack& stack, std::string_view module, quant::BlockTensor& dst,
                                   int threads) const {
  const Entry& e = entry(module, Entry::Kind::kBlock);
  if (dst.spec != e.block.spec || dst.n != e.block.n || dst.k != e.block.k || dst.nb != e.block.nb) {
    fail("remerge_block: destination does not match '" + std::string(module) + "'");
  }
  return block_remerge(stack, module, e.block, dst, threads);
}

int PristineWeights::remerge_block(const LoraStack& stack, std::string_view module, const BlockBase& dst,
                                   int threads) const {
  const Entry& e = entry(module, Entry::Kind::kBlock);
  const quant::BlockTensor& t = e.block;
  if (dst.spec != t.spec || dst.n != t.n || dst.k != t.k || dst.nb != t.nb) {
    fail("remerge_block: destination does not match '" + std::string(module) + "'");
  }
  if (dst.q == nullptr || dst.scale == nullptr || (t.frac_bytes() > 0 && dst.frac == nullptr) ||
      (t.spec.residual_bits > 0 && (dst.residual == nullptr || dst.residual_scale == nullptr))) {
    fail("remerge_block: null destination for '" + std::string(module) + "'");
  }
  quant::BlockTensor cur = t;  // the current rows (a delta policy starts from them; restore copies the base over)
  const int adapters = block_remerge(stack, module, t, cur, threads);
  BlockBase out = dst;
  std::copy(cur.q.begin(), cur.q.end(), static_cast<std::int8_t*>(out.q));
  std::copy(cur.scale.begin(), cur.scale.end(), static_cast<std::uint16_t*>(out.scale));
  if (!cur.frac.empty()) std::copy(cur.frac.begin(), cur.frac.end(), static_cast<std::uint8_t*>(out.frac));
  if (!cur.residual.empty()) std::copy(cur.residual.begin(), cur.residual.end(), static_cast<std::uint8_t*>(out.residual));
  if (!cur.residual_scale.empty()) {
    std::copy(cur.residual_scale.begin(), cur.residual_scale.end(), static_cast<std::uint16_t*>(out.residual_scale));
  }
  return adapters;
}

}  // namespace mi::lora
