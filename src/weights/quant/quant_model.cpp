#include "weights/quant/quant_model.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/checked_math.h"
#include "util/json.h"
#include "util/path.h"
#include "util/regular_file.h"
#include "weights/file_reader.h"
#include "weights/quant/block_format.h"
#include "weights/quant/nvfp4_codec.h"
#include "weights/quant/quant_codec.h"
#include "weights/safetensors.h"
#include "weights/supported_model.h"
#include "weights/test_seams.h"

namespace mi::quant {

namespace fs = std::filesystem;
using weights::DType;
using weights::IndexedTensor;

namespace {

// A comfy_quant JSON is ~70 bytes; anything this large is not a config.
constexpr std::uint64_t kMaxConfigBytes = 4096;
constexpr std::size_t kMaxConfigValues = 256;
constexpr std::size_t kMaxQuantMetadataValues = 1'000'000;
constexpr std::int64_t kMaxGroupSize = 4096;
// The comfy_quant formats the reader reads; Builder::quantized has one branch per entry.
constexpr std::string_view kFormats[] = {"int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8", "w6a8_int8", "nvfp4",
                                         "int8_block"};
// The only convrot_w4a4 quant_group_size comfy-kitchen @dba9fac accepts (_INT4_GROUP_SIZE).
constexpr int kW4A4QuantGroup = 64;

[[noreturn]] void fail(const std::string& msg) { throw QuantError("mi::quant: " + msg); }

// "<digits>." at the front of `rest`; advances past it.
bool take_index(std::string_view& rest) {
  int n = 0;
  return weights::take_layer_index(rest, n);
}

std::string shape_str(const std::vector<std::int64_t>& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
  return out + "]";
}

// ---- Names -------------------------------------------------------------------------------------------------

struct Canon {
  std::string name;     // canonical name (empty when excluded)
  std::string exclude;  // exclusion prefix
};

// `raw` is a tensor name, or a module name (a config key) when `module`. Text-encoder exclusions are
// weights::classify_tensor's (a module is probed as its weight); a name it cannot route throws IndexError.
Canon canonical(ModelKind kind, std::string_view raw, bool module) {
  Canon c;
  std::string_view n = raw;
  if (kind == ModelKind::kDiT) {
    for (std::string_view p : {"model.diffusion_model.", "diffusion_model."}) {
      if (n.starts_with(p)) {
        n.remove_prefix(p.size());
        break;
      }
    }
    std::string_view rest = n;
    if (rest.starts_with("layers.")) {
      rest.remove_prefix(7);
      // ComfyUI's per-block attention backend choice ({"attention": "comfy_kitchen_int8"}): not a weight.
      if (take_index(rest) && rest.starts_with("comfy_attention.")) {
        c.exclude = "comfy_attention.";
        return c;
      }
    }
  } else {
    if (n.starts_with("model.")) n.remove_prefix(6);
    c.exclude = weights::classify_tensor(weights::Component::kTextEncoder, std::string(n) + (module ? ".weight" : "")).exclude;
    if (!c.exclude.empty()) return c;
  }
  c.name = std::string(n);
  return c;
}

constexpr std::string_view kDitGemms[] = {"q", "k", "v", "o", "ffn_up_gate", "ffn_down"};
constexpr std::string_view kTeGemms[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
                                         "linear_attn.in_proj_b",   "linear_attn.out_proj",  "self_attn.q_proj",
                                         "self_attn.k_proj",        "self_attn.v_proj",      "self_attn.o_proj",
                                         "mlp.gate_proj",           "mlp.up_proj",           "mlp.down_proj"};

bool is_fused_qkv(ModelKind kind, std::string_view module) {
  if (kind != ModelKind::kDiT || !module.starts_with("layers.")) return false;
  module.remove_prefix(7);
  return take_index(module) && module == "proj.qkv";
}

// ---- Configs -----------------------------------------------------------------------------------------------

struct Config {
  std::string format;
  bool convrot = false;
  std::int64_t convrot_groupsize = 256;
  std::int64_t group_size = 16;
  std::int64_t quant_group_size = 0;
  std::string linear_dtype;
  bool full_precision_mm = false;
  // int8_block fields (BlockSpec defaults when absent; the JSON in docs/block-format.md always carries them).
  std::int64_t block_size = 64;
  std::string block_scale = "f16";
  std::int64_t value_bits = 8;
  std::int64_t residual_bits = 0;
  std::int64_t range = 127;
  std::optional<BlockSpec> block_spec;  // validated combination, set for format int8_block
  std::set<std::string, std::less<>> present;  // the fields above that the config sets
  std::string text;  // canonical JSON text, for conflict checks
};

// Field of the config or, as ComfyUI also accepts, of its "params" object.
const json::Value* field(const json::Value& conf, std::string_view key) {
  if (const json::Value* v = conf.find(key)) return v;
  const json::Value* p = conf.find("params");
  return p != nullptr && p->is_object() ? p->find(key) : nullptr;
}

Config parse_config(const json::Value& conf, const std::string& module) {
  if (!conf.is_object()) fail("quantization config of '" + module + "' is not a JSON object");
  Config c;
  const json::Value* f = conf.find("format");
  if (f == nullptr || !f->is_string()) fail("quantization config of '" + module + "' has no format");
  c.format = f->as_string();
  auto get_bool = [&](std::string_view key, bool& out) {
    if (const json::Value* v = field(conf, key)) {
      c.present.emplace(key);
      if (!v->is_bool()) fail("'" + module + "': config field " + std::string(key) + " is not a boolean");
      out = v->as_bool();
    }
  };
  auto get_int = [&](std::string_view key, std::int64_t& out) {
    if (const json::Value* v = field(conf, key)) {
      c.present.emplace(key);
      if (!v->is_int() || v->as_int() < 1 || v->as_int() > kMaxGroupSize) {
        fail("'" + module + "': config field " + std::string(key) + " must be an integer in [1, 4096]");
      }
      out = v->as_int();
    }
  };
  // int8_block fields: a wider range, validated as a combination only for that format.
  auto get_int_range = [&](std::string_view key, std::int64_t lo, std::int64_t hi, std::int64_t& out) {
    if (const json::Value* v = field(conf, key)) {
      c.present.emplace(key);
      if (!v->is_int() || v->as_int() < lo || v->as_int() > hi) {
        fail("'" + module + "': config field " + std::string(key) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
      }
      out = v->as_int();
    }
  };
  get_bool("convrot", c.convrot);
  get_bool("full_precision_matrix_mult", c.full_precision_mm);
  get_int("convrot_groupsize", c.convrot_groupsize);
  get_int("group_size", c.group_size);
  get_int("quant_group_size", c.quant_group_size);
  if (const json::Value* v = field(conf, "linear_dtype")) {
    if (!v->is_string()) fail("'" + module + "': config field linear_dtype is not a string");
    c.present.emplace("linear_dtype");
    c.linear_dtype = v->as_string();
  }
  get_int_range("block_size", 1, kMaxGroupSize, c.block_size);
  get_int_range("value_bits", 1, 16, c.value_bits);
  get_int_range("residual_bits", 0, 16, c.residual_bits);
  get_int_range("range", 1, 4096, c.range);
  if (const json::Value* v = field(conf, "scale")) {
    if (!v->is_string()) fail("'" + module + "': config field scale is not a string");
    c.present.emplace("scale");
    c.block_scale = v->as_string();
  }
  if (c.format == "int8_block") {
    BlockSpec spec;
    spec.block = static_cast<int>(c.block_size);
    const std::optional<BlockScale> scale = parse_block_scale(c.block_scale);
    if (!scale) fail("'" + module + "': int8_block scale '" + c.block_scale + "' is not f16, rel8, rel4 or row");
    spec.scale = *scale;
    spec.value_bits = static_cast<int>(c.value_bits);
    spec.residual_bits = static_cast<int>(c.residual_bits);
    spec.range = static_cast<float>(c.range);
    std::string why;
    if (!valid_block_spec(spec, &why)) fail("'" + module + "': invalid int8_block config (" + why + ")");
    c.block_spec = spec;
  }
  c.text = c.format + "|" + std::to_string(c.convrot) + "|" + std::to_string(c.convrot_groupsize) + "|" + std::to_string(c.group_size) +
           "|" + std::to_string(c.quant_group_size) + "|" + c.linear_dtype + "|" + std::to_string(c.full_precision_mm) + "|blk:" +
           std::to_string(c.block_size) + ":" + c.block_scale + ":" + std::to_string(c.value_bits) + ":" +
           std::to_string(c.residual_bits) + ":" + std::to_string(c.range);
  return c;
}

// ---- Tensors -----------------------------------------------------------------------------------------------

struct Raw {
  IndexedTensor t;  // t.name = name in the file
  bool used = false;
};

bool is_float(DType d) { return d == DType::kBF16 || d == DType::kF16 || d == DType::kF32; }

// IEEE binary16 -> fp32 (the format the int8_block scales are stored in).
float f16_to_float(std::uint16_t h) {
  const int e = (h >> 10) & 0x1F, m = h & 0x3FF;
  const float mag = e == 0    ? std::ldexp(static_cast<float>(m), -24)
                    : e == 31 ? (m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity())
                              : std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, e - 15);
  return (h & 0x8000) ? -mag : mag;
}

// The int8_block config fields are not part of any other format.
void reject_block_fields(const Config& c, const std::string& module) {
  for (const char* key : {"block_size", "scale", "value_bits", "residual_bits", "range"}) {
    if (c.present.count(key) != 0) fail("'" + module + "': config field " + key + " does not belong to the " + c.format + " format");
  }
}

// Rows [r0, r0 + rows) of a tensor whose dim 0 is the row dimension.
IndexedTensor slice_rows(const IndexedTensor& t, std::int64_t r0, std::int64_t rows) {
  if (t.shape.empty() || t.shape[0] <= 0 || r0 < 0 || rows < 0 || r0 + rows > t.shape[0]) {
    fail("row slice [" + std::to_string(r0) + ", " + std::to_string(r0 + rows) + ") outside tensor '" + t.name + "' " + shape_str(t.shape));
  }
  const std::uint64_t row_bytes = t.nbytes / static_cast<std::uint64_t>(t.shape[0]);
  IndexedTensor s = t;
  s.shape[0] = rows;
  s.offset = t.offset + static_cast<std::uint64_t>(r0) * row_bytes;
  s.nbytes = static_cast<std::uint64_t>(rows) * row_bytes;
  return s;
}

std::int64_t numel(const IndexedTensor& t) { return t.numel(); }

// F32 holding one value per row: [n] or [n, 1].
bool per_row(const IndexedTensor& t, std::int64_t n) {
  return t.dtype == DType::kF32 && numel(t) == n && (t.shape == std::vector<std::int64_t>{n} || t.shape == std::vector<std::int64_t>{n, 1});
}

class Builder {
 public:
  Builder(ModelKind kind, std::vector<Raw>& raws, std::unordered_map<std::string, std::size_t>& by_name)
      : kind_(kind), raws_(raws), by_name_(by_name) {}

  Raw* find(const std::string& name) {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &raws_[it->second];
  }
  IndexedTensor take(const std::string& name) {
    Raw* r = find(name);
    if (r == nullptr) fail("tensor '" + name + "' missing");
    r->used = true;
    return r->t;
  }
  std::optional<IndexedTensor> take_opt(const std::string& name) {
    Raw* r = find(name);
    if (r == nullptr) return std::nullopt;
    r->used = true;
    return r->t;
  }

  // A module quantized per `c`; `m` is its canonical name, the file's tensors are looked up by canonical name too.
  QuantLinear quantized(const std::string& m, const Config& c) {
    QuantLinear l;
    l.name = l.source_module = m;
    l.full_precision_mm = c.full_precision_mm;
    l.weight = take(m + ".weight");
    // Before any layout check, so a format the engine does not read is named as such (not as a wrong dtype).
    if (std::find(std::begin(kFormats), std::end(kFormats), c.format) == std::end(kFormats)) {
      fail("'" + m + "': quantization format '" + c.format + "' is not supported (see docs/integration.md#supported-models)");
    }
    if (c.format == "nvfp4") {
      nvfp4(l, c);
      attach_bias(l);
      return l;
    }
    if (c.format == "int8_block") {
      int8_block(l, c);
      attach_bias(l);
      return l;
    }
    reject_block_fields(c, m);
    const IndexedTensor& w = l.weight;
    if (w.dtype != DType::kI8 || w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0) {
      fail("'" + m + "': " + c.format + " weight must be I8 [N, C], got " + weights::dtype_name(w.dtype) + " " + shape_str(w.shape));
    }
    l.n = w.shape[0];
    const std::int64_t cols = w.shape[1];
    auto convrot_spec = [&](std::int64_t k) {
      if (!valid_convrot_group(c.convrot_groupsize) || k % c.convrot_groupsize != 0) {
        fail("'" + m + "': convrot_groupsize " + std::to_string(c.convrot_groupsize) + " is not a power of 4 in [4, 1024] dividing K=" + std::to_string(k));
      }
      return QuantSpec::int8_convrot(static_cast<int>(c.convrot_groupsize));
    };
    if (c.format == "int8_tensorwise") {
      l.k = cols;
      l.spec = c.convrot ? convrot_spec(l.k) : QuantSpec::int8_plain();
      l.scale = take(m + ".weight_scale");
      if (per_row(*l.scale, l.n)) l.encoding = Encoding::kRaw;
      else if (l.scale->dtype == DType::kF32 && numel(*l.scale) == 1) l.encoding = Encoding::kScalarScale;
      else fail("'" + m + "': weight_scale must be F32 [N], [N, 1] or a scalar, got " + weights::dtype_name(l.scale->dtype) + " " + shape_str(l.scale->shape));
    } else if (c.format == "convrot_w4a4") {
      if (!util::checked_mul(static_cast<std::uint64_t>(cols), 2)) fail("'" + m + "': K overflows");
      l.k = cols * 2;
      l.spec = convrot_spec(l.k);
      l.encoding = Encoding::kW4A4;
      if (c.quant_group_size != 0 && l.k % c.quant_group_size != 0) fail("'" + m + "': quant_group_size does not divide K");
      if (!c.linear_dtype.empty() && c.linear_dtype != "int4" && c.linear_dtype != "int8") fail("'" + m + "': unknown linear_dtype '" + c.linear_dtype + "'");
      l.int8_activations = c.linear_dtype == "int8";
      l.quant_group = static_cast<int>(c.quant_group_size);
      l.scale = take(m + ".weight_scale");
      if (!per_row(*l.scale, l.n)) fail("'" + m + "': convrot_w4a4 weight_scale must be F32 [N]");
    } else {  // asym_w4a8_int8 or w6a8_int8, the rest of kFormats
      const int bits = c.format == "w6a8_int8" ? 6 : 4;
      if ((cols * 8) % bits != 0) fail("'" + m + "': packed width " + std::to_string(cols) + " is not a whole number of " + std::to_string(bits) + "-bit codes");
      l.k = cols * 8 / bits;
      l.encoding = bits == 6 ? Encoding::kW6A8 : Encoding::kW4A8;
      const std::int64_t gs = c.group_size;
      // comfy-kitchen's layout contract (validate_w4a8_operands / _check_six_bit_layout).
      if (gs < 4 || (16 % gs != 0 && gs % 16 != 0) || l.k % 16 != 0 || l.k % gs != 0 || (bits == 6 && (l.k % 32 != 0 || gs % 16 != 0))) {
        fail("'" + m + "': group_size " + std::to_string(gs) + " / K=" + std::to_string(l.k) + " violate the " + c.format + " layout");
      }
      l.quant_group = static_cast<int>(gs);
      l.spec = convrot_spec(l.k);
      l.s_rel = take(m + ".weight_s_rel");
      if ((l.s_rel->dtype != DType::kF8E4M3 && l.s_rel->dtype != DType::kU8) || l.s_rel->shape != std::vector<std::int64_t>{l.n, l.k / gs}) {
        fail("'" + m + "': weight_s_rel must be F8_E4M3 " + shape_str({l.n, l.k / gs}) + ", got " + weights::dtype_name(l.s_rel->dtype) + " " + shape_str(l.s_rel->shape));
      }
      l.s_channel = take(m + ".weight_s_channel");
      if (!per_row(*l.s_channel, l.n)) fail("'" + m + "': weight_s_channel must be F32 [N]");
      l.codebook = take_opt(m + ".weight_codebook");
      if (l.codebook && (bits == 6 || l.codebook->dtype != DType::kF32 || l.codebook->shape != std::vector<std::int64_t>{16})) {
        fail("'" + m + "': weight_codebook must be F32 [16] and only with 4-bit codes");
      }
    }
    attach_bias(l);
    return l;
  }

  // comfy_quant {"format": "nvfp4"} (ComfyUI QUANT_ALGOS["nvfp4"]): weight U8 [N, K/2], weight_scale F8_E4M3 (or U8)
  // swizzled [round_up(N,128), round_up(K/16,4)], weight_scale_2 F32 scalar, optional input_scale.
  void nvfp4(QuantLinear& l, const Config& c) {
    const std::string& m = l.name;
    reject_block_fields(c, m);
    const IndexedTensor& w = l.weight;
    if (w.dtype != DType::kU8 || w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0) {
      fail("'" + m + "': nvfp4 weight must be U8 [N, K/2], got " + weights::dtype_name(w.dtype) + " " + shape_str(w.shape));
    }
    if (c.convrot) fail("'" + m + "': nvfp4 has no rotation; a convrot flag is not part of the format");
    for (const char* key : {"convrot_groupsize", "quant_group_size", "linear_dtype"}) {
      if (c.present.count(key) != 0) fail("'" + m + "': config field " + key + " does not belong to the nvfp4 format");
    }
    // ComfyUI would dequantize such a layer and run it in bf16; the engine has no such path for NVFP4.
    if (c.full_precision_mm) fail("'" + m + "': nvfp4 with full_precision_matrix_mult is not supported");
    if (c.present.count("group_size") != 0 && c.group_size != kNvfp4Block) {
      fail("'" + m + "': nvfp4 group_size must be 16, got " + std::to_string(c.group_size));
    }
    if (!util::checked_mul(static_cast<std::uint64_t>(w.shape[1]), 2)) fail("'" + m + "': K overflows");
    l.n = w.shape[0];
    l.k = w.shape[1] * 2;
    if (l.k % kNvfp4Block != 0) fail("'" + m + "': nvfp4 K=" + std::to_string(l.k) + " is not a multiple of 16");
    l.spec = QuantSpec::nvfp4();
    l.encoding = Encoding::kNvfp4Raw;
    l.quant_group = kNvfp4Block;
    l.scale = take(m + ".weight_scale");
    const std::vector<std::int64_t> sf_shape{nvfp4_scale_rows(l.n), nvfp4_scale_cols(l.k / kNvfp4Block)};
    if ((l.scale->dtype != DType::kF8E4M3 && l.scale->dtype != DType::kU8) || l.scale->shape != sf_shape) {
      fail("'" + m + "': nvfp4 weight_scale must be F8_E4M3 " + shape_str(sf_shape) + " (the swizzled block scales), got " +
           weights::dtype_name(l.scale->dtype) + " " + shape_str(l.scale->shape));
    }
    l.scale_2 = take(m + ".weight_scale_2");
    if (l.scale_2->dtype != DType::kF32 || numel(*l.scale_2) != 1 || l.scale_2->shape.size() > 1) {
      fail("'" + m + "': nvfp4 weight_scale_2 must be an F32 scalar, got " + weights::dtype_name(l.scale_2->dtype) + " " + shape_str(l.scale_2->shape));
    }
    l.input_scale = take_opt(m + ".input_scale");
    if (l.input_scale && (l.input_scale->dtype != DType::kF32 || numel(*l.input_scale) != 1)) fail("'" + m + "': input_scale must be an F32 scalar");
    if (find(m + ".pre_quant_scale") != nullptr) {
      fail("'" + m + "': nvfp4 with pre_quant_scale (AWQ-style smoothing) is not supported; use a file without it");
    }
  }

  // comfy_quant {"format": "int8_block", ...} (docs/block-format.md). Codes <m>.weight (I8 [n, k] for 8 bits, else
  // U8 [n, ceil(k*bits/8)]), step .weight_scale (F16 [nb, n] for scale f16, else F16 [n]), fraction .weight_scale_rel
  // (rel8 [nb, n] / rel4 [n, ceil(nb/2)]) and the optional residual sidecars. A fused proj.qkv stores the block-major
  // sidecars part-major ([3*nb, rows]) so unfuse() can slice whole q/k/v byte ranges.
  void int8_block(QuantLinear& l, const Config& c) {
    const std::string& m = l.name;
    const BlockSpec& spec = *c.block_spec;
    const IndexedTensor& w = l.weight;
    const bool fused = is_fused_qkv(kind_, m);
    const std::int64_t bits = spec.value_bits;
    if (bits != 8 && bits != 6 && bits != 5 && bits != 4) {
      fail("'" + m + "': int8_block value_bits must be 8, 6, 5 or 4, got " + std::to_string(bits));
    }
    std::int64_t n = 0, k = 0;
    if (bits == 8) {
      if (w.dtype != DType::kI8 || w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0) {
        fail("'" + m + "': int8_block with value_bits 8 needs an I8 [N, K] weight, got " + weights::dtype_name(w.dtype) + " " + shape_str(w.shape));
      }
      n = w.shape[0];
      k = w.shape[1];
    } else {
      if (w.dtype != DType::kU8 || w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0) {
        fail("'" + m + "': int8_block with value_bits " + std::to_string(bits) + " needs a U8 [N, ceil(K * bits / 8)] packed weight, got " +
             weights::dtype_name(w.dtype) + " " + shape_str(w.shape));
      }
      n = w.shape[0];
      if (!util::checked_mul(static_cast<std::uint64_t>(w.shape[1]), 8)) fail("'" + m + "': packed width overflows");
      if ((w.shape[1] * 8) % bits != 0) fail("'" + m + "': packed width " + std::to_string(w.shape[1]) + " is not a whole number of " + std::to_string(bits) + "-bit codes");
      k = w.shape[1] * 8 / bits;
    }
    if (fused && n % 3 != 0) fail("'" + m + "': fused qkv has " + std::to_string(n) + " rows, not a multiple of 3");
    if (k % spec.block != 0) {
      fail("'" + m + "': K=" + std::to_string(k) + " is not a multiple of block_size " + std::to_string(spec.block));
    }
    if (!valid_convrot_group(spec.group) || k % spec.group != 0) {
      fail("'" + m + "': int8_block ConvRot group " + std::to_string(spec.group) + " is not a power of 4 in [4, 1024] dividing K=" + std::to_string(k));
    }
    for (const char* key : {"convrot", "convrot_groupsize", "group_size", "quant_group_size", "linear_dtype", "full_precision_matrix_mult"}) {
      if (c.present.count(key) != 0) fail("'" + m + "': config field " + key + " does not belong to the int8_block format");
    }
    l.n = n;
    l.k = k;
    l.spec = QuantSpec::int8_block(spec);
    l.encoding = Encoding::kInt8BlockRaw;
    const std::int64_t nb = k / spec.block;
    const std::int64_t parts = fused ? 3 : 1;
    const std::int64_t rows = n / parts;
    auto want = [&](const IndexedTensor& t, DType d, std::vector<std::int64_t> shape, const char* what) {
      if (t.dtype != d || t.shape != shape) {
        fail("'" + m + "': " + what + " must be " + weights::dtype_name(d) + " " + shape_str(shape) + ", got " + weights::dtype_name(t.dtype) + " " +
             shape_str(t.shape));
      }
    };
    auto block_major_shape = [&](std::int64_t blocks) { return std::vector<std::int64_t>{parts * blocks, rows}; };
    l.scale = take(m + ".weight_scale");
    if (spec.scale == BlockScale::kF16) {
      want(*l.scale, DType::kF16, block_major_shape(nb), "weight_scale");
    } else {
      want(*l.scale, DType::kF16, {n}, "weight_scale");
    }
    if (spec.scale == BlockScale::kRel8) {
      l.block_frac = take(m + ".weight_scale_rel");
      want(*l.block_frac, DType::kU8, block_major_shape(nb), "weight_scale_rel");
    } else if (spec.scale == BlockScale::kRel4) {
      l.block_frac = take(m + ".weight_scale_rel");
      want(*l.block_frac, DType::kU8, {n, (nb + 1) / 2}, "weight_scale_rel");
    } else if (find(m + ".weight_scale_rel") != nullptr) {
      fail("'" + m + "': weight_scale_rel does not belong to int8_block scale '" + block_scale_name(spec.scale) + "'");
    }
    if (spec.residual_bits > 0) {
      l.residual = take(m + ".weight_residual");
      want(*l.residual, DType::kU8, {n, (k * spec.residual_bits + 7) / 8}, "weight_residual");
      l.residual_scale = take(m + ".weight_residual_scale");
      want(*l.residual_scale, DType::kF16, block_major_shape(nb), "weight_residual_scale");
    } else {
      for (const char* suffix : {".weight_residual", ".weight_residual_scale"}) {
        if (find(m + suffix) != nullptr) {
          fail("'" + m + "': " + suffix + " is present but the config declares residual_bits 0");
        }
      }
    }
  }

  QuantLinear unquantized(const std::string& m) {
    QuantLinear l;
    l.name = l.source_module = m;
    // NVFP4 tensors without a comfy_quant config: NVIDIA ModelOpt's export convention. Its defaults (low nibble
    // first, linear [N, K/16] scales) differ from ComfyUI's and cannot be told apart by shape, so it is refused.
    if (find(m + ".weight_scale_2") != nullptr) {
      fail("'" + m + "' holds NVFP4 tensors (weight_scale, weight_scale_2) but no comfy_quant config: an NVIDIA ModelOpt-"
           "convention file, whose default nibble order and scale layout differ from ComfyUI's and cannot be told apart by "
           "shape; only ComfyUI comfy_quant nvfp4 files are supported");
    }
    for (const char* suffix : {".weight_scale_rel", ".weight_residual", ".weight_residual_scale"}) {
      if (find(m + suffix) != nullptr) {
        fail("'" + m + "' holds int8_block tensor '" + m + suffix + "' but no comfy_quant config; every int8_block linear needs "
             "{\"format\": \"int8_block\", ...} (weight_scale_rel / weight_residual are block sidecars)");
      }
    }
    l.weight = take(m + ".weight");
    if (l.weight.dtype != DType::kBF16 || l.weight.shape.size() != 2 || l.weight.shape[0] <= 0 || l.weight.shape[1] <= 0) {
      fail("'" + m + "': unquantized GEMM weight must be BF16 [N, K], got " + weights::dtype_name(l.weight.dtype) + " " + shape_str(l.weight.shape));
    }
    l.n = l.weight.shape[0];
    l.k = l.weight.shape[1];
    attach_bias(l);
    return l;
  }

  void attach_bias(QuantLinear& l) {
    l.bias = take_opt(l.name + ".bias");
    if (l.bias && (!is_float(l.bias->dtype) || l.bias->shape != std::vector<std::int64_t>{l.n})) {
      fail("'" + l.name + "': bias must be a float [N] tensor, got " + shape_str(l.bias->shape));
    }
  }

  // proj.qkv -> proj.q / proj.k / proj.v by row thirds.
  std::vector<QuantLinear> unfuse(const QuantLinear& f) {
    if (f.n % 3 != 0) fail("'" + f.name + "': fused qkv has " + std::to_string(f.n) + " rows, not a multiple of 3");
    const std::int64_t rows = f.n / 3;
    const std::string base = f.name.substr(0, f.name.size() - 3);
    std::vector<QuantLinear> out;
    const char* parts[] = {"q", "k", "v"};
    for (int i = 0; i < 3; ++i) {
      QuantLinear l = f;
      l.name = base + parts[i];
      l.n = rows;
      l.fused_slice = true;
      const std::int64_t r0 = i * rows;
      l.weight = slice_rows(f.weight, r0, rows);
      if (f.spec.format == QuantFormat::kInt8Block) {
        // Block-major sidecars are stored part-major ([3*nb, rows]); the per-output-row ones slice like the weight.
        const BlockSpec& bs = *f.spec.block;
        const std::int64_t nb = f.k / bs.block;
        auto block_rows = [&](const IndexedTensor& t) { return slice_rows(t, i * nb, nb); };
        l.scale = bs.scale == BlockScale::kF16 ? block_rows(*f.scale) : slice_rows(*f.scale, r0, rows);
        if (f.block_frac) {
          l.block_frac = bs.scale == BlockScale::kRel8 ? block_rows(*f.block_frac) : slice_rows(*f.block_frac, r0, rows);
        }
        if (f.residual) l.residual = slice_rows(*f.residual, r0, rows);
        if (f.residual_scale) l.residual_scale = block_rows(*f.residual_scale);
      } else if (f.encoding == Encoding::kNvfp4Raw) {
        // Whole 128-row tiles of the swizzled scales are contiguous [128 * cols] byte runs: rows slice as rows.
        if (rows % 128 != 0) fail("'" + f.name + "': nvfp4 fused qkv thirds of " + std::to_string(rows) + " rows are not whole 128-row scale tiles");
        l.scale = slice_rows(*f.scale, r0, rows);
      } else if (f.scale && f.encoding != Encoding::kScalarScale) {
        l.scale = slice_rows(*f.scale, r0, rows);
      }
      if (f.s_rel) l.s_rel = slice_rows(*f.s_rel, r0, rows);
      if (f.s_channel) l.s_channel = slice_rows(*f.s_channel, r0, rows);
      if (f.bias) l.bias = slice_rows(*f.bias, r0, rows);
      out.push_back(std::move(l));
    }
    return out;
  }

 private:
  ModelKind kind_;
  std::vector<Raw>& raws_;
  std::unordered_map<std::string, std::size_t>& by_name_;
};

// A linear must be one of the model's with its shape (DiT: weights::moss_dit_linears, a fused proj.qkv being proj.q / k
// / v by rows; text encoder: the linears of weights::qwen35_text_tensors), checked before any of its bytes are read:
// to_model_index and the text encoder read every scale whole, so a hostile I8 [N, 1] weight with an F32 [N] scale
// would make them read and copy 4N bytes. Builder checked the scale tensors against [n, k] per layout, so with the
// canonical [n, k] they are bounded too.
void check_linear_shape(ModelKind kind, const QuantLinear& l) {
  if (weights::testing::any_model_shapes()) return;
  bool known = false;
  std::int64_t n = 0, k = 0;
  if (kind == ModelKind::kDiT) {
    const bool fused = is_fused_qkv(kind, l.name);
    const std::string module = fused ? l.name.substr(0, l.name.size() - 3) + "q" : l.name;  // a fused part's rows
    if (const weights::DitLinear* t = weights::find_moss_dit_linear(module)) {
      known = true;
      n = fused ? 3 * t->n : t->n;
      k = t->k;
    }
  } else if (const weights::TeTensor* t = weights::find_qwen35_text_tensor(l.name + ".weight");
             t != nullptr && t->linear) {
    known = true;
    n = t->shape[0];
    k = t->shape[1];
  }
  if (known && l.n == n && l.k == k) return;
  const std::string found =
      "tensor '" + l.weight.name + "' " + weights::dtype_name(l.weight.dtype) + " " + shape_str(l.weight.shape);
  const char* model = kind == ModelKind::kDiT ? "DiT" : "text encoder";
  if (!known) fail("'" + l.name + "' is not a linear of the MOSS-Image " + model + " (" + found + ")");
  // [n, k] as the layout stores it: packed codes are narrower.
  std::int64_t cols = k;
  if (l.encoding == Encoding::kW4A4 || l.encoding == Encoding::kW4A8 || l.encoding == Encoding::kNvfp4Raw) {
    cols = k / 2;
  } else if (l.encoding == Encoding::kW6A8) {
    cols = k * 3 / 4;
  } else if (l.encoding == Encoding::kInt8BlockRaw && l.spec.block) {
    cols = l.k * l.spec.block->value_bits / 8;
  }
  const std::string layout = !l.spec.quantized()            ? std::string("bf16")
                             : l.encoding == Encoding::kRaw ? describe(l.spec)
                                                            : std::string(encoding_name(l.encoding));
  fail(found + " (MOSS-Image: " + shape_str({n, cols}) + " as " + layout + ")");
}

// Every other kept tensor of a text encoder (norms, conv1d, A_log, dt_bias, a bf16 embedding table) must be one of
// weights::qwen35_text_tensors with its shape, before any is read (the text encoder reads the F32 ones whole).
void check_text_tensor(const IndexedTensor& t) {
  if (weights::testing::any_model_shapes()) return;
  const weights::TeTensor* e = weights::find_qwen35_text_tensor(t.name);
  if (e != nullptr && e->shape == t.shape) return;
  const std::string found = "tensor '" + t.name + "' " + weights::dtype_name(t.dtype) + " " + shape_str(t.shape);
  if (e == nullptr) fail(found + " is not a tensor of the MOSS-Image text encoder");
  fail(found + " (MOSS-Image: " + shape_str(e->shape) + ")");
}

std::vector<fs::path> component_files(const fs::path& dir) {
  std::vector<fs::path> files;
  std::vector<util::DirEntry> entries;
  if (!util::list_directory(dir, entries)) fail(util::path_utf8(dir) + ": cannot list the folder");
  for (const util::DirEntry& e : entries) {
    // A link is followed by file_info (its open carries SQOS); a plain entry's type comes from the listing.
    const bool regular = e.link ? util::file_info(dir / e.name).regular() : e.info.regular();
    if (util::path_utf8(e.name).ends_with(".safetensors") && regular) files.push_back(dir / e.name);
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) fail(util::path_utf8(dir) + ": no .safetensors files");
  return files;
}

std::string read_config_text(const fs::path& path, const weights::TensorInfo& t) {
  if (t.dtype != DType::kU8 || t.shape.size() != 1 || t.nbytes == 0 || t.nbytes > kMaxConfigBytes) {
    throw weights::FormatError(path, t.name, "comfy_quant must be a U8 vector of 1.." + std::to_string(kMaxConfigBytes) + " bytes");
  }
  std::string s(static_cast<std::size_t>(t.nbytes), '\0');
  weights::FileReader(path).read_at(t.offset, s.data(), s.size());
  return s;
}

}  // namespace

const char* format_name(QuantFormat f) {
  switch (f) {
    case QuantFormat::kBF16: return "bf16";
    case QuantFormat::kInt8ConvRot: return "int8_convrot";
    case QuantFormat::kInt8Plain: return "int8_plain";
    case QuantFormat::kInt4ConvRot: return "int4_convrot";
    case QuantFormat::kNvfp4: return "nvfp4";
    case QuantFormat::kInt8Block: return "int8_block";
  }
  return "?";
}

std::string describe(const QuantSpec& s) {
  if (s.format == QuantFormat::kInt8ConvRot || s.format == QuantFormat::kInt4ConvRot) return format_name(s.format) + std::to_string(s.group);
  // quant::describe already names the format: "int8_block:b64:rel8:8:r0:127:g256".
  if (s.format == QuantFormat::kInt8Block) return s.block ? quant::describe(*s.block) : format_name(s.format);
  return format_name(s.format);
}

const char* encoding_name(Encoding e) {
  switch (e) {
    case Encoding::kRaw: return "raw";
    case Encoding::kScalarScale: return "int8_scalar_scale";
    case Encoding::kW4A8: return "w4a8";
    case Encoding::kW6A8: return "w6a8";
    case Encoding::kW4A4: return "w4a4";
    case Encoding::kNvfp4Raw: return "nvfp4";
    case Encoding::kGguf: return "gguf";
    case Encoding::kInt8BlockRaw: return "int8_block";
  }
  return "?";
}

const char* kind_name(ModelKind k) { return k == ModelKind::kDiT ? "dit" : "text_encoder"; }

bool is_gemm_module(ModelKind kind, std::string_view m) {
  if (kind == ModelKind::kDiT) {
    if (!m.starts_with("layers.")) return false;
    m.remove_prefix(7);
    if (!take_index(m) || !m.starts_with("proj.")) return false;
    m.remove_prefix(5);
    return std::find(std::begin(kDitGemms), std::end(kDitGemms), m) != std::end(kDitGemms);
  }
  if (!m.starts_with("language_model.layers.")) return false;
  m.remove_prefix(22);
  if (!take_index(m)) return false;
  return std::find(std::begin(kTeGemms), std::end(kTeGemms), m) != std::end(kTeGemms);
}

const QuantLinear* QuantModel::find_linear(std::string_view name) const {
  auto it = std::lower_bound(linears.begin(), linears.end(), name, [](const QuantLinear& l, std::string_view n) { return l.name < n; });
  return it != linears.end() && it->name == name ? &*it : nullptr;
}

const IndexedTensor* QuantModel::find_tensor(std::string_view name) const {
  auto it = std::lower_bound(tensors.begin(), tensors.end(), name, [](const IndexedTensor& t, std::string_view n) { return t.name < n; });
  return it != tensors.end() && it->name == name ? &*it : nullptr;
}

namespace {

// `parsed`: the header of the single file `path`, already read (open_quant_model(const SafetensorsFile&)).
QuantModel open_quant_model_impl(const fs::path& path, std::optional<ModelKind> kind,
                                 const weights::SafetensorsFile* parsed = nullptr) {
  QuantModel model;
  std::vector<fs::path> paths;
  if (parsed != nullptr) {
    paths.push_back(path);
    model.base_dir = path.parent_path();
  } else if (const util::FileInfo info = util::file_info(path); info.regular()) {
    if (weights::is_gguf_file(path)) {
      if (kind && *kind != ModelKind::kDiT) fail(util::path_utf8(path) + ": a GGUF file; only a DiT is read from GGUF");
      return open_gguf_dit(weights::GgufFile(path));
    }
    paths.push_back(path);
    model.base_dir = path.parent_path();
  } else if (info.directory()) {
    fs::path dir = path;
    const bool bundle = util::file_info(path / "transformer").directory() || util::file_info(path / "text_encoder").directory();
    if (bundle) {
      if (!kind) kind = ModelKind::kDiT;
      dir = path / (*kind == ModelKind::kDiT ? "transformer" : "text_encoder");
      if (!util::file_info(dir).directory()) fail(util::path_utf8(path) + ": bundle has no " + util::path_utf8(dir.filename()) + "/ directory");
    }
    if (util::file_info(dir / "hf_quant_config.json").regular()) {
      fail(util::path_utf8(dir) + ": hf_quant_config.json marks an NVIDIA ModelOpt export; only ComfyUI comfy_quant files are "
           "supported");
    }
    paths = component_files(dir);
    model.base_dir = dir;
  } else {
    fail(util::path_utf8(path) + ": no such file or directory");
  }

  // Headers and raw tensors. Configs are only collected here: whether a module is excluded (and its config ignored)
  // depends on the model kind, known once every name has been seen.
  struct PendingConfig {
    std::string module, where;
    std::optional<json::Value> value;  // legacy header entry
    fs::path file;                     // comfy_quant tensor: read when needed
    weights::TensorInfo tensor;
  };
  std::vector<Raw> raws;
  std::vector<PendingConfig> pending;
  for (const fs::path& p : paths) {
    std::optional<weights::SafetensorsFile> owned;
    const weights::SafetensorsFile& file = parsed != nullptr ? *parsed : owned.emplace(p);
    const auto id = static_cast<std::uint32_t>(model.files.size());
    model.files.push_back({util::path_utf8(p.lexically_relative(model.base_dir)), file.file_size(), util::file_info(p).mtime_ns});
    if (id == 0) model.metadata = file.metadata();
    auto md = file.metadata().find("_quantization_metadata");
    if (md != file.metadata().end()) {
      json::Value doc;
      try {
        doc = json::parse(md->second, {.max_values = kMaxQuantMetadataValues});
      } catch (const json::ParseError& e) {
        throw weights::FormatError(p, "", std::string("_quantization_metadata is not valid JSON (") + e.what() + ")");
      }
      const json::Value* layers = doc.find("layers");
      if (layers == nullptr || !layers->is_object()) throw weights::FormatError(p, "", "_quantization_metadata has no \"layers\" object");
      for (const auto& [module, conf] : layers->as_object()) pending.push_back({module, "_quantization_metadata", conf, {}, {}});
    }
    for (const weights::TensorInfo& t : file.tensors()) {
      if (t.name.ends_with(".comfy_quant")) {
        pending.push_back({t.name.substr(0, t.name.size() - 12), t.name, std::nullopt, p, t});
        continue;
      }
      raws.push_back({IndexedTensor{t.name, t.dtype, t.shape, id, t.offset, t.nbytes}, false});
    }
  }
  // Qwen3_5ForCausalLM checkpoints name the decoder `model.layers.*`; the engine's encoder reads the Qwen3_5Model
  // layout that diffusers and Comfy-Org ship.
  for (const Raw& r : raws) {
    if (r.t.name.starts_with("model.layers.") || r.t.name.starts_with("model.embed_tokens.")) {
      fail(util::path_utf8(path) + ": a text-only Qwen3.5 checkpoint ('" + r.t.name + "'); the text encoder must use the Qwen3_5Model "
           "layout (model.language_model.*, as in the diffusers bundle and Comfy-Org's qwen3.5 file)");
    }
  }
  if (!kind) {
    kind = std::any_of(raws.begin(), raws.end(), [](const Raw& r) { return r.t.name.find("language_model.") != std::string::npos; })
               ? ModelKind::kTextEncoder : ModelKind::kDiT;
  }
  model.kind = *kind;

  // Canonical names; exclusions.
  std::map<std::string, weights::ExcludedSummary> excluded;
  auto exclude = [&](const std::string& prefix, std::uint64_t bytes) {
    auto& e = excluded[prefix];
    e.component = model.kind == ModelKind::kDiT ? weights::Component::kTransformer : weights::Component::kTextEncoder;
    e.prefix = prefix;
    ++e.tensors;
    e.bytes += bytes;
  };
  std::vector<Raw> kept;
  std::unordered_map<std::string, std::size_t> by_name;
  for (Raw& r : raws) {
    Canon c = canonical(model.kind, r.t.name, false);
    if (!c.exclude.empty()) {
      exclude(c.exclude, r.t.nbytes);
      continue;
    }
    if (!by_name.emplace(c.name, kept.size()).second) fail("two tensors map to the canonical name '" + c.name + "'");
    r.t.name = c.name;
    kept.push_back(std::move(r));
  }

  // Configs of kept modules, keyed by canonical name.
  std::map<std::string, std::pair<Config, std::string>> configs;  // module -> (config, where it came from)
  for (const PendingConfig& pc : pending) {
    const Canon c = canonical(model.kind, pc.module, true);
    if (!c.exclude.empty()) {
      if (pc.value == std::nullopt) exclude(c.exclude, 0);  // a comfy_quant tensor of an excluded module
      continue;
    }
    json::Value v;
    if (pc.value) {
      v = *pc.value;
    } else {
      const std::string text = read_config_text(pc.file, pc.tensor);
      try {
        v = json::parse(text, {.max_values = kMaxConfigValues});
      } catch (const json::ParseError& e) {
        throw weights::FormatError(pc.file, pc.tensor.name, std::string("not valid JSON (") + e.what() + ")");
      }
    }
    Config cfg = parse_config(v, pc.module);
    auto [it, fresh] = configs.emplace(c.name, std::make_pair(cfg, pc.where));
    if (!fresh && it->second.first.text != cfg.text) {
      fail("module '" + c.name + "' has conflicting quantization configs (" + it->second.second + " vs " + pc.where + ")");
    }
  }

  Builder b(model.kind, kept, by_name);
  std::vector<QuantLinear> linears;
  std::set<std::string> modules_done;
  auto add = [&](QuantLinear l) {
    check_linear_shape(model.kind, l);
    if (is_fused_qkv(model.kind, l.name)) {
      for (auto& part : b.unfuse(l)) linears.push_back(std::move(part));
    } else {
      linears.push_back(std::move(l));
    }
  };
  for (const auto& [module, cw] : configs) {
    if (b.find(module + ".weight") == nullptr) fail("quantization config for '" + module + "' but no weight tensor");
    add(b.quantized(module, cw.first));
    modules_done.insert(module);
  }
  // Unquantized GEMMs (kept bf16, or a plain bf16 checkpoint).
  for (std::size_t i = 0; i < kept.size(); ++i) {
    const std::string& n = kept[i].t.name;
    if (kept[i].used || !n.ends_with(".weight")) continue;
    const std::string m = n.substr(0, n.size() - 7);
    if (modules_done.count(m) || !(is_gemm_module(model.kind, m) || is_fused_qkv(model.kind, m))) continue;
    add(b.unquantized(m));
    modules_done.insert(m);
  }
  // A quantized module's tensors are all consumed; leftovers (a correction term, an input scale) would be dropped.
  for (const std::string& m : modules_done) {
    const std::string prefix = m + ".";
    for (const Raw& r : kept) {
      if (!r.used && r.t.name.starts_with(prefix)) fail("unexpected tensor '" + r.t.name + "' in quantized module '" + m + "'");
    }
  }
  for (Raw& r : kept) {
    if (r.used) continue;
    if (model.kind == ModelKind::kTextEncoder) check_text_tensor(r.t);
    model.tensors.push_back(std::move(r.t));
  }
  std::sort(linears.begin(), linears.end(), [](const QuantLinear& a, const QuantLinear& c) { return a.name < c.name; });
  for (std::size_t i = 1; i < linears.size(); ++i) {
    if (linears[i].name == linears[i - 1].name) fail("linear '" + linears[i].name + "' is defined twice (fused and separate?)");
  }
  model.linears = std::move(linears);
  std::sort(model.tensors.begin(), model.tensors.end(), [](const IndexedTensor& a, const IndexedTensor& c) { return a.name < c.name; });
  for (const auto& t : model.tensors) {
    if (model.find_linear(t.name.substr(0, t.name.rfind('.'))) != nullptr) fail("tensor '" + t.name + "' collides with a linear");
  }
  for (auto& [p, e] : excluded) model.excluded.push_back(e);
  return model;
}

}  // namespace

QuantModel open_quant_model(const weights::SafetensorsFile& file, std::optional<ModelKind> kind) {
  try {
    return open_quant_model_impl(file.path(), kind, &file);
  } catch (const weights::IndexError& e) {
    fail(util::path_utf8(file.path()) + ": " + e.what());
  } catch (const fs::filesystem_error& e) {
    fail(util::path_utf8(file.path()) + ": cannot read (" + e.what() + ")");
  }
}

QuantModel open_quant_model(const fs::path& path, std::optional<ModelKind> kind) {
  try {
    return open_quant_model_impl(path, kind);
  } catch (const weights::IndexError& e) {
    fail(util::path_utf8(path) + ": " + e.what());
  } catch (const fs::filesystem_error& e) {
    fail(util::path_utf8(path) + ": cannot read (" + e.what() + ")");
  }
}

// ---- Engine view -------------------------------------------------------------------------------------------

const QuantSpec* QuantIndex::find_spec(std::string_view module) const {
  auto it = specs.find(module);
  return it == specs.end() ? nullptr : &it->second;
}

QuantWeights view(const QuantIndex& index, const weights::TensorMap& m, std::string_view module, const QuantSpec& expected) {
  const std::string mod(module);
  const QuantSpec* spec = index.find_spec(module);
  if (spec == nullptr) fail("'" + mod + "' is not a linear of the model");
  if (*spec != expected) fail("'" + mod + "' is stored as " + describe(*spec) + ", but the caller expects " + describe(expected));
  auto w = m.find(mod + ".weight");
  if (w == m.end()) fail("weight '" + mod + ".weight' missing");
  const Tensor& wt = w->second;
  const bool fp4 = spec->format == QuantFormat::kNvfp4;
  const bool block = spec->format == QuantFormat::kInt8Block;
  if (block && (!spec->block || !valid_block_spec(*spec->block))) fail("'" + mod + "': int8_block spec is missing or invalid");
  const bool packed_block = block && spec->block->value_bits != 8;
  const mi::DType want = fp4 || packed_block ? mi::DType::kU8 : spec->quantized() ? mi::DType::kI8 : mi::DType::kBF16;
  if (wt.dtype != want || wt.rank != 2 || !wt.is_contiguous()) fail("weight '" + mod + "' must be contiguous " + dtype_name(want) + " [N, K], got " + wt.describe());
  QuantWeights v;
  v.spec = *spec;
  v.n = wt.dim(0);
  if (spec->format == QuantFormat::kInt4ConvRot || fp4) {
    v.k = 2 * wt.dim(1);  // packed: two values per byte
  } else if (block && spec->block->value_bits != 8) {
    if ((wt.dim(1) * 8) % spec->block->value_bits != 0) {
      fail("weight '" + mod + "' packed width " + std::to_string(wt.dim(1)) + " is not a whole number of " +
           std::to_string(spec->block->value_bits) + "-bit codes");
    }
    v.k = wt.dim(1) * 8 / spec->block->value_bits;
  } else {
    v.k = wt.dim(1);
  }
  v.weight = wt.data;
  v.device = wt.device;
  if (reinterpret_cast<std::uintptr_t>(v.weight) % mi::dtype_size(wt.dtype) != 0) fail("weight '" + mod + "' is not aligned in memory");
  if ((spec->format == QuantFormat::kInt8ConvRot || spec->format == QuantFormat::kInt4ConvRot) &&
      (!valid_convrot_group(spec->group) || v.k % spec->group != 0)) {
    fail("'" + mod + "': bad ConvRot group");
  }
  if (block && (v.k % spec->block->block != 0 || !valid_convrot_group(spec->block->group) || v.k % spec->block->group != 0)) {
    fail("'" + mod + "': int8_block K=" + std::to_string(v.k) + " does not fit block_size " + std::to_string(spec->block->block) +
         " / ConvRot group " + std::to_string(spec->block->group));
  }
  if (fp4) {
    auto s = m.find(mod + ".weight_scale");
    if (s == m.end()) fail("block scales '" + mod + ".weight_scale' missing");
    const Tensor& st = s->second;
    const std::int64_t rows = nvfp4_scale_rows(v.n), cols = nvfp4_scale_cols(v.k / kNvfp4Block);
    if (v.k % kNvfp4Block != 0 || st.dtype != mi::DType::kU8 || st.rank != 2 || st.dim(0) != rows || st.dim(1) != cols || !st.is_contiguous()) {
      fail("block scales '" + mod + "' must be contiguous U8 [" + std::to_string(rows) + ", " + std::to_string(cols) + "], got " + st.describe());
    }
    if (st.device != v.device) fail("block scales '" + mod + "' are on another device than the weight");
    auto ts = index.tensor_scales.find(mod);
    if (ts == index.tensor_scales.end()) fail("'" + mod + "': nvfp4 tensor scale missing from the index");
    v.block_scale = st.ptr<const std::uint8_t>();
    v.tensor_scale = ts->second;
    // The sm_120a GEMMs read both operands with 128-bit TMA accesses (kernels/nvfp4/nvfp4.h).
    if (v.k % 32 != 0) fail("'" + mod + "': nvfp4 K=" + std::to_string(v.k) + " is not a multiple of 32, which the NVFP4 GEMMs need");
    if (reinterpret_cast<std::uintptr_t>(v.weight) % 16 != 0 || reinterpret_cast<std::uintptr_t>(v.block_scale) % 16 != 0) {
      fail("'" + mod + "': nvfp4 weight and block scales must be 16-byte aligned in memory");
    }
  } else if (block) {
    const BlockSpec& bs = *spec->block;
    const std::int64_t nb = v.k / bs.block;
    auto f16_plane = [&](const char* suffix, std::vector<std::int64_t> shape, const std::uint16_t** out) {
      const std::string name = mod + suffix;
      auto it = m.find(name);
      if (it == m.end()) fail("'" + name + "' missing");
      const Tensor& t = it->second;
      if (t.dtype != mi::DType::kF16 || t.rank != static_cast<int>(shape.size()) || !t.is_contiguous()) {
        fail("'" + name + "' must be contiguous F16 " + shape_str(shape) + ", got " + t.describe());
      }
      for (std::size_t d = 0; d < shape.size(); ++d) {
        if (t.dim(static_cast<int>(d)) != shape[d]) fail("'" + name + "' must be F16 " + shape_str(shape) + ", got " + t.describe());
      }
      if (t.device != v.device) fail("'" + name + "' is on another device than the weight");
      *out = t.ptr<const std::uint16_t>();
      if (reinterpret_cast<std::uintptr_t>(*out) % alignof(std::uint16_t) != 0) fail("'" + name + "' is not 2-byte aligned in memory");
    };
    v.block = bs;
    v.block_scale_kind = bs.scale;
    if (bs.scale == BlockScale::kF16) {
      f16_plane(".weight_scale", {nb, v.n}, &v.block_scale_f16);
    } else {
      f16_plane(".weight_scale", {v.n}, &v.block_scale_f16);
    }
    if (bs.scale == BlockScale::kRel8 || bs.scale == BlockScale::kRel4) {
      const std::vector<std::int64_t> shape =
          bs.scale == BlockScale::kRel8 ? std::vector<std::int64_t>{nb, v.n} : std::vector<std::int64_t>{v.n, (nb + 1) / 2};
      auto it = m.find(mod + ".weight_scale_rel");
      if (it == m.end()) fail("fraction '" + mod + ".weight_scale_rel' missing");
      const Tensor& t = it->second;
      if (t.dtype != mi::DType::kU8 || t.rank != 2 || !t.is_contiguous() || t.dim(0) != shape[0] || t.dim(1) != shape[1]) {
        fail("fraction '" + mod + "' must be contiguous U8 " + shape_str(shape) + ", got " + t.describe());
      }
      if (t.device != v.device) fail("fraction '" + mod + "' is on another device than the weight");
      v.block_frac = t.ptr<const std::uint8_t>();
    } else if (m.find(mod + ".weight_scale_rel") != m.end()) {
      fail("'" + mod + "': weight_scale_rel does not belong to scale '" + block_scale_name(bs.scale) + "'");
    }
    if (bs.residual_bits > 0) {
      const std::int64_t qbytes = (v.k * bs.residual_bits + 7) / 8;
      auto it = m.find(mod + ".weight_residual");
      if (it == m.end()) fail("residual '" + mod + ".weight_residual' missing");
      const Tensor& t = it->second;
      if (t.dtype != mi::DType::kU8 || t.rank != 2 || !t.is_contiguous() || t.dim(0) != v.n || t.dim(1) != qbytes) {
        fail("residual '" + mod + "' must be contiguous U8 " + shape_str({v.n, qbytes}) + ", got " + t.describe());
      }
      if (t.device != v.device) fail("residual '" + mod + "' is on another device than the weight");
      v.residual = t.ptr<const std::uint8_t>();
      f16_plane(".weight_residual_scale", {nb, v.n}, &v.residual_scale);
    } else {
      for (const char* suffix : {".weight_residual", ".weight_residual_scale"}) {
        if (m.find(mod + suffix) != m.end()) fail("'" + mod + suffix + "' is present but the spec declares residual_bits 0");
      }
    }
  } else if (spec->quantized()) {
    auto s = m.find(mod + ".weight_scale");
    if (s == m.end()) fail("scale '" + mod + ".weight_scale' missing");
    const Tensor& st = s->second;
    if (st.dtype != mi::DType::kF32 || st.numel() != v.n || !st.is_contiguous()) fail("scale '" + mod + "' must be contiguous F32 [N], got " + st.describe());
    if (st.device != v.device) fail("scale '" + mod + "' is on another device than its weight");
    v.scale = st.ptr<const float>();
    if (reinterpret_cast<std::uintptr_t>(v.scale) % alignof(float) != 0) fail("scale '" + mod + "' is not 4-byte aligned in memory");
  }
  auto b = m.find(mod + ".bias");
  if (b != m.end()) {
    const Tensor& bt = b->second;
    if (bt.dtype != mi::DType::kBF16 && bt.dtype != mi::DType::kF16 && bt.dtype != mi::DType::kF32) fail("bias '" + mod + "' must be bf16, f16 or f32, got " + bt.describe());
    if (bt.rank != 1 || bt.dim(0) != v.n || !bt.is_contiguous()) fail("bias '" + mod + "' must be contiguous [N], got " + bt.describe());
    if (bt.device != v.device) fail("bias '" + mod + "' is on another device than its weight");
    v.bias = bt.data;
    if (reinterpret_cast<std::uintptr_t>(v.bias) % mi::dtype_size(bt.dtype) != 0) fail("bias '" + mod + "' is not aligned in memory");
    v.bias_dtype = bt.dtype;
  }
  return v;
}

namespace {

// An int8_block F16 scale plane (block step or row scale): every value finite and non-negative (an all-zero block
// legitimately has step 0; negative or NaN steps would make the GEMM's dequantization meaningless).
void check_block_f16(const QuantModel& model, const IndexedTensor& t, const std::string& name, const char* what) {
  if (t.dtype != DType::kF16) fail("'" + name + "': " + what + " must be F16, got " + weights::dtype_name(t.dtype));
  const std::vector<std::byte> raw = read_tensor(model, t);
  if (raw.size() % 2 != 0) fail("'" + name + "': " + what + " has an odd byte count");
  const auto* p = reinterpret_cast<const std::uint16_t*>(raw.data());
  for (std::size_t i = 0; i < raw.size() / 2; ++i) {
    const float v = f16_to_float(p[i]);
    if (!std::isfinite(v) || v < 0.0f) fail("'" + name + "': " + what + " holds a value that is NaN, infinite or negative");
  }
}

}  // namespace

QuantIndex to_model_index(const QuantModel& model, const IndexOptions& options) {
  QuantIndex qi;
  weights::ModelIndex& index = qi.index;
  index.bundle_dir = model.base_dir;
  index.files = model.files;
  index.excluded = model.excluded;
  const bool dit = model.kind == ModelKind::kDiT;
  const weights::Component comp = dit ? weights::Component::kTransformer : weights::Component::kTextEncoder;

  std::map<std::string, weights::WeightGroup> groups;
  auto put = [&](IndexedTensor t) {
    weights::TensorRoute r;
    try {
      r = weights::classify_tensor(comp, t.name);
    } catch (const weights::IndexError& e) {
      fail(e.what());
    }
    if (!r.exclude.empty()) fail("internal: kept tensor '" + t.name + "' routes to exclusion " + r.exclude);
    weights::WeightGroup& g = groups[r.group];
    if (!r.layer_kind.empty()) {
      if (!g.layer_type.empty() && g.layer_type != r.layer_kind) fail(r.group + " mixes linear_attn and self_attn tensors");
      g.layer_type = r.layer_kind;
    }
    g.tensors.push_back(std::move(t));
  };
  for (const QuantLinear& l : model.linears) {
    // Native INT4: the packed nibbles and per-row scales as stored (the same bytes decode_rows reads).
    // comfy-kitchen (every backend) runs convrot_w4a4 only with quant_group_size 64 (its default when absent), a
    // layout requirement on K that does not enter the per-row math; other values keep the decode path.
    const bool int4 = options.native_int4 && l.encoding == Encoding::kW4A4 && !l.int8_activations &&
                      (l.quant_group == 0 || l.quant_group == kW4A4QuantGroup) && l.k % kW4A4QuantGroup == 0;
    if (l.needs_decode() && !int4) fail("linear '" + l.name + "' is stored as " + encoding_name(l.encoding) + " and needs decoding; convert the file with `moss-infer quantize` first");
    const QuantSpec spec = int4 ? QuantSpec::int4_convrot(l.spec.group) : l.spec;
    qi.specs.emplace(l.name, spec);
    IndexedTensor w = l.weight;
    w.name = l.name + ".weight";
    put(std::move(w));
    if (spec.format == QuantFormat::kNvfp4) {
      const std::int64_t sfk = l.k / kNvfp4Block;
      const std::vector<std::byte> sf = read_tensor(model, *l.scale);
      if (const char* why = nvfp4_scales_problem(reinterpret_cast<const std::uint8_t*>(sf.data()), l.n, sfk)) {
        fail("'" + l.name + "': nvfp4 weight_scale holds " + why);
      }
      const std::vector<std::byte> s2 = read_tensor(model, *l.scale_2);
      float v;
      std::memcpy(&v, s2.data(), sizeof v);
      if (!valid_scales(&v, 1)) fail("'" + l.name + "': nvfp4 weight_scale_2 is not finite and > 0");
      qi.tensor_scales.emplace(l.name, v);
      IndexedTensor s = *l.scale;
      s.name = l.name + ".weight_scale";
      s.dtype = DType::kU8;  // UE4M3 bytes: the GEMMs read them as raw scale factors
      put(std::move(s));
    } else if (spec.format == QuantFormat::kInt8Block) {
      // Keep every stored shape (the [nb, n] block step stays [nb, n], never {n}); the sidecars are the file's.
      IndexedTensor s = *l.scale;
      check_block_f16(model, s, l.name, "weight_scale");
      s.name = l.name + ".weight_scale";
      put(std::move(s));
      if (l.block_frac) {
        IndexedTensor f = *l.block_frac;
        f.name = l.name + ".weight_scale_rel";
        put(std::move(f));
      }
      if (l.residual) {
        IndexedTensor r = *l.residual;
        r.name = l.name + ".weight_residual";
        put(std::move(r));
      }
      if (l.residual_scale) {
        IndexedTensor r = *l.residual_scale;
        check_block_f16(model, r, l.name, "weight_residual_scale");
        r.name = l.name + ".weight_residual_scale";
        put(std::move(r));
      }
    } else if (spec.quantized()) {
      IndexedTensor s = *l.scale;
      const std::vector<std::byte> bytes = read_tensor(model, s);
      std::vector<float> v(static_cast<std::size_t>(l.n));
      std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
      if (!valid_scales(v.data(), l.n)) fail("'" + l.name + "': weight_scale holds a value that is not finite and > 0");
      s.name = l.name + ".weight_scale";
      s.shape = {l.n};
      put(std::move(s));
    }
    if (l.bias) {
      IndexedTensor b = *l.bias;
      b.name = l.name + ".bias";
      put(std::move(b));
    }
  }
  for (const IndexedTensor& t : model.tensors) put(t);
  // Group order as weights::build_index declares them.
  std::vector<std::string> order = dit ? std::vector<std::string>{"globals", "text_embedder"} : std::vector<std::string>{"embed_tokens"};
  std::vector<std::pair<int, std::string>> numbered;
  for (const auto& [name, g] : groups) {
    if (std::find(order.begin(), order.end(), name) != order.end() || name == "final_norm") continue;
    // "block.N" / "layers.N" as classify_tensor builds them from a parsed int.
    int n = 0;
    std::from_chars(name.data() + name.find('.') + 1, name.data() + name.size(), n);
    numbered.emplace_back(n, name);
  }
  std::sort(numbered.begin(), numbered.end());
  for (auto& [n, name] : numbered) order.push_back(name);
  if (!dit) order.push_back("final_norm");
  for (const std::string& name : order) {
    auto it = groups.find(name);
    if (it == groups.end()) continue;
    weights::WeightGroup g = std::move(it->second);
    g.component = comp;
    g.name = name;
    std::sort(g.tensors.begin(), g.tensors.end(), [](const IndexedTensor& a, const IndexedTensor& c) {
      return a.file != c.file ? a.file < c.file : a.offset < c.offset;
    });
    for (const auto& t : g.tensors) {
      g.total_bytes += t.nbytes;
      g.total_params += t.numel();
    }
    index.groups.push_back(std::move(g));
  }
  return qi;
}

// ---- CPU decode --------------------------------------------------------------------------------------------

std::vector<std::byte> read_tensor(const QuantModel& model, const IndexedTensor& t) {
  std::vector<std::byte> out(static_cast<std::size_t>(t.nbytes));
  weights::FileReader(model.file_path(t.file)).read_at(t.offset, out.data(), out.size());
  return out;
}

namespace {

// Bytes of rows [r0, r0 + rows) of a row-major tensor.
std::vector<std::byte> read_rows(const QuantModel& model, const IndexedTensor& t, std::int64_t r0, std::int64_t rows) {
  return read_tensor(model, slice_rows(t, r0, rows));
}

}  // namespace

void decode_rows(const QuantModel& model, const QuantLinear& l, std::int64_t row0, std::int64_t rows, std::int8_t* q,
                 float* scale) {
  if (!l.spec.quantized()) fail("linear '" + l.name + "' is not quantized");
  if (l.encoding == Encoding::kNvfp4Raw) fail("linear '" + l.name + "' is nvfp4, which has no INT8 grid (dequantize it instead)");
  if (l.encoding == Encoding::kInt8BlockRaw) fail("linear '" + l.name + "' is int8_block, which has no per-row scale (dequantize it instead)");
  if (row0 < 0 || rows < 0 || row0 + rows > l.n) fail("rows out of range for '" + l.name + "'");
  if (rows == 0) return;
  const auto n_elems = static_cast<std::size_t>(rows * l.k);
  const std::vector<std::byte> w = read_rows(model, l.weight, row0, rows);
  const auto* wp = reinterpret_cast<const std::uint8_t*>(w.data());
  switch (l.encoding) {
    case Encoding::kRaw:
    case Encoding::kScalarScale:
      std::copy(wp, wp + n_elems, reinterpret_cast<std::uint8_t*>(q));
      break;
    case Encoding::kW4A4:
      decode_int4_rows(wp, rows, l.k, q);
      break;
    case Encoding::kNvfp4Raw:
    case Encoding::kGguf:
    case Encoding::kInt8BlockRaw:
      break;  // refused above (a GGUF linear's spec is bf16)
    case Encoding::kW4A8:
    case Encoding::kW6A8: {
      const std::vector<std::byte> sr = read_rows(model, *l.s_rel, row0, rows);
      std::vector<float> cb;
      if (l.codebook) {
        const std::vector<std::byte> raw = read_tensor(model, *l.codebook);
        cb.resize(16);
        std::memcpy(cb.data(), raw.data(), 16 * sizeof(float));
        for (float v : cb) {
          if (!std::isfinite(v)) fail("'" + l.name + "': non-finite codebook entry");
        }
      }
      if (!decode_grouped_rows(wp, reinterpret_cast<const std::uint8_t*>(sr.data()), l.codebook ? cb.data() : nullptr, rows, l.k,
                               l.encoding == Encoding::kW6A8 ? 6 : 4, l.quant_group, q)) {
        fail("'" + l.name + "': NaN or negative group scale");
      }
      break;
    }
  }
  if (l.encoding == Encoding::kScalarScale) {
    const std::vector<std::byte> s = read_tensor(model, *l.scale);
    float v;
    std::memcpy(&v, s.data(), sizeof v);
    std::fill(scale, scale + rows, v);
  } else {
    const IndexedTensor& st = (l.encoding == Encoding::kW4A8 || l.encoding == Encoding::kW6A8) ? *l.s_channel : *l.scale;
    const std::vector<std::byte> s = read_rows(model, st, row0, rows);
    std::memcpy(scale, s.data(), static_cast<std::size_t>(rows) * sizeof(float));
  }
  if (!valid_scales(scale, rows)) fail("'" + l.name + "': a stored per-row scale is not finite and > 0");
}

void decode_linear(const QuantModel& model, const QuantLinear& l, std::int8_t* q, float* scale, int threads) {
  if (!l.spec.quantized()) fail("linear '" + l.name + "' is not quantized");
  // Fixed chunks of rows keep each read a few MB and the work balanced across threads.
  const std::int64_t chunk = std::max<std::int64_t>(1, (std::int64_t{4} << 20) / std::max<std::int64_t>(1, l.k));
  const std::int64_t chunks = (l.n + chunk - 1) / chunk;
  parallel_for(chunks, threads, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t c = b; c < e; ++c) {
      const std::int64_t r0 = c * chunk, rows = std::min(chunk, l.n - r0);
      decode_rows(model, l, r0, rows, q + r0 * l.k, scale + r0);
    }
  });
}

namespace {

// One int8_block linear's rows in the rotated basis, as the codec's BlockTensor: the weight rows [row0, row0+rows)
// and the column slice [row0, row0+rows) of every block-major plane (scale f16 / rel8 fraction / residual scale) or
// the row range of a per-output-row plane (row scale / rel4 fraction / residual).
BlockTensor block_rows(const QuantModel& model, const QuantLinear& l, std::int64_t row0, std::int64_t rows) {
  const BlockSpec& bs = *l.spec.block;
  const std::int64_t k = l.k, nb = k / bs.block;
  BlockTensor t;
  t.spec = bs;
  t.k = k;
  t.n = rows;
  t.nb = nb;
  const std::vector<std::byte> wb = read_rows(model, l.weight, row0, rows);
  t.q.resize(wb.size());
  std::memcpy(t.q.data(), wb.data(), wb.size());
  // F16 [blocks, l.n] -> [blocks, rows], taking the columns of the rows asked for.
  auto f16_columns = [&](const IndexedTensor& src, std::int64_t blocks, std::vector<std::uint16_t>& dst) {
    const std::vector<std::byte> raw = read_tensor(model, src);
    if (raw.size() % 2 != 0) fail("'" + l.name + "': block scale has an odd byte count");
    const auto* p = reinterpret_cast<const std::uint16_t*>(raw.data());
    dst.resize(static_cast<std::size_t>(blocks * rows));
    for (std::int64_t b = 0; b < blocks; ++b) {
      for (std::int64_t r = 0; r < rows; ++r) dst[static_cast<std::size_t>(b * rows + r)] = p[b * l.n + row0 + r];
    }
  };
  auto u8_columns = [&](const IndexedTensor& src, std::int64_t blocks, std::vector<std::uint8_t>& dst) {
    const std::vector<std::byte> raw = read_tensor(model, src);
    const auto* p = reinterpret_cast<const std::uint8_t*>(raw.data());
    dst.resize(static_cast<std::size_t>(blocks * rows));
    for (std::int64_t b = 0; b < blocks; ++b) {
      for (std::int64_t r = 0; r < rows; ++r) dst[static_cast<std::size_t>(b * rows + r)] = p[b * l.n + row0 + r];
    }
  };
  if (bs.scale == BlockScale::kF16) {
    f16_columns(*l.scale, nb, t.scale);
  } else {
    const std::vector<std::byte> raw = read_rows(model, *l.scale, row0, rows);
    t.scale.resize(static_cast<std::size_t>(rows));
    std::memcpy(t.scale.data(), raw.data(), raw.size());
  }
  if (l.block_frac) {
    if (bs.scale == BlockScale::kRel8) {
      u8_columns(*l.block_frac, nb, t.frac);
    } else {  // rel4: [n, ceil(nb/2)] nibbles, output-row major
      const std::vector<std::byte> raw = read_rows(model, *l.block_frac, row0, rows);
      t.frac.resize(raw.size());
      std::memcpy(t.frac.data(), raw.data(), raw.size());
    }
  }
  if (l.residual) {
    const std::vector<std::byte> raw = read_rows(model, *l.residual, row0, rows);
    t.residual.resize(raw.size());
    std::memcpy(t.residual.data(), raw.data(), raw.size());
  }
  if (l.residual_scale) f16_columns(*l.residual_scale, nb, t.residual_scale);
  for (const std::vector<std::uint16_t>* plane : {&t.scale, &t.residual_scale}) {
    for (std::uint16_t h : *plane) {
      const float v = f16_to_float(h);
      if (!std::isfinite(v) || v < 0.0f) fail("'" + l.name + "': a stored int8_block scale is NaN, infinite or negative");
    }
  }
  return t;
}

void dequantize_block_linear_rows(const QuantModel& model, const QuantLinear& l, std::int64_t row0, std::int64_t rows, float* out) {
  if (row0 < 0 || rows < 0 || row0 + rows > l.n) fail("rows out of range for '" + l.name + "'");
  if (rows == 0) return;
  const BlockTensor t = block_rows(model, l, row0, rows);
  std::vector<float> rot(static_cast<std::size_t>(rows * l.k));
  dequantize_block_rows(t, 0, rows, rot.data());
  convrot_rows(rot.data(), rows, l.k, l.spec.block->group, out);
}

}  // namespace

void dequantize_linear_rows(const QuantModel& model, const QuantLinear& l, std::int64_t row0, std::int64_t rows, float* out) {
  if (!l.spec.quantized()) {
    if (row0 < 0 || rows < 0 || row0 + rows > l.n) fail("rows out of range for '" + l.name + "'");
    const std::vector<std::byte> w = read_rows(model, l.weight, row0, rows);
    if (l.encoding == Encoding::kGguf) {
      weights::dequantize_gguf_rows(model.gguf_types.at(l.weight.name), w.data(), rows, l.k, out);
      return;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(rows * l.k); ++i) {
      std::uint16_t v;
      std::memcpy(&v, w.data() + 2 * i, 2);
      out[i] = bf16_to_float(v);
    }
    return;
  }
  if (l.encoding == Encoding::kNvfp4Raw) {
    dequantize_nvfp4_linear_rows(model, l, row0, rows, out, nullptr);
    return;
  }
  if (l.encoding == Encoding::kInt8BlockRaw) {
    dequantize_block_linear_rows(model, l, row0, rows, out);
    return;
  }
  std::vector<std::int8_t> q(static_cast<std::size_t>(rows * l.k));
  std::vector<float> s(static_cast<std::size_t>(rows));
  decode_rows(model, l, row0, rows, q.data(), s.data());
  dequantize_rows(q.data(), s.data(), rows, l.k, l.spec.format == QuantFormat::kInt8ConvRot ? l.spec.group : 0, out);
}

void dequantize_nvfp4_linear_rows(const QuantModel& model, const QuantLinear& l, std::int64_t row0, std::int64_t rows,
                                  float* out, std::uint16_t* out_bf16) {
  if (l.encoding != Encoding::kNvfp4Raw) fail("linear '" + l.name + "' is not nvfp4");
  if (row0 < 0 || rows < 0 || row0 + rows > l.n) fail("rows out of range for '" + l.name + "'");
  if (rows == 0) return;
  const std::int64_t sfk = l.k / kNvfp4Block;
  const std::vector<std::byte> w = read_rows(model, l.weight, row0, rows);
  // The 128-row scale tiles covering the rows (each tile row is one contiguous run of the swizzled tensor).
  const std::int64_t t0 = row0 / 128, t1 = (row0 + rows + 127) / 128;
  const std::vector<std::byte> sf = read_rows(model, *l.scale, t0 * 128, (t1 - t0) * 128);
  const std::vector<std::byte> s2b = read_tensor(model, *l.scale_2);
  float s2;
  std::memcpy(&s2, s2b.data(), sizeof s2);
  const auto* sfp = reinterpret_cast<const std::uint8_t*>(sf.data());
  if (!valid_scales(&s2, 1)) fail("'" + l.name + "': nvfp4 weight_scale_2 is not finite and > 0");
  if (const char* why = nvfp4_scales_problem(sfp, std::min<std::int64_t>((t1 - t0) * 128, l.n - t0 * 128), sfk)) {
    fail("'" + l.name + "': nvfp4 weight_scale holds " + why);
  }
  const auto* wp = reinterpret_cast<const std::uint8_t*>(w.data());
  if (out != nullptr) dequantize_nvfp4_rows(wp, sfp, row0 - t0 * 128, rows, l.k, s2, out);
  if (out_bf16 != nullptr) dequantize_nvfp4_rows_bf16(wp, sfp, row0 - t0 * 128, rows, l.k, s2, out_bf16);
}

void gather_embedding_rows_bf16(const QuantModel& model, const QuantLinear& table, std::span<const std::int64_t> ids,
                                std::uint16_t* out) {
  const auto k = static_cast<std::size_t>(table.k);
  std::vector<std::int8_t> q(k);
  std::vector<float> row(k);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const std::int64_t id = ids[i];
    if (id < 0 || id >= table.n) fail("'" + table.name + "': token id " + std::to_string(id) + " outside [0, " + std::to_string(table.n) + ")");
    std::uint16_t* dst = out + i * k;
    if (!table.spec.quantized()) {
      const std::vector<std::byte> w = read_rows(model, table.weight, id, 1);
      std::memcpy(dst, w.data(), k * sizeof(std::uint16_t));
      continue;
    }
    float s = 0;
    decode_rows(model, table, id, 1, q.data(), &s);
    dequantize_rows(q.data(), &s, 1, table.k, table.spec.format == QuantFormat::kInt8ConvRot ? table.spec.group : 0, row.data());
    for (std::size_t c = 0; c < k; ++c) dst[c] = float_to_bf16(row[c]);
  }
}

std::vector<std::uint16_t> read_tensor_bf16(const QuantModel& model, const IndexedTensor& t) {
  if (t.dtype != DType::kBF16 && t.dtype != DType::kF32) fail("'" + t.name + "': expected BF16 or F32, got " + weights::dtype_name(t.dtype));
  const std::vector<std::byte> raw = read_tensor(model, t);
  const std::size_t es = weights::dtype_size(t.dtype);
  std::vector<std::uint16_t> out(raw.size() / es);
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (t.dtype == DType::kBF16) {
      std::memcpy(&out[i], raw.data() + 2 * i, 2);
    } else {
      float v;
      std::memcpy(&v, raw.data() + 4 * i, 4);
      out[i] = float_to_bf16(v);
    }
    if (!std::isfinite(bf16_to_float(out[i]))) fail("'" + t.name + "' holds a value that is or rounds to a NaN or infinity in bf16");
  }
  return out;
}

}  // namespace mi::quant
