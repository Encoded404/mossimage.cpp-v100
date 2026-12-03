// src/weights/quant: the experimental int8_block format through the reader, the engine view, the CPU dequantizer and
// the converter. Synthetic shapes (weights::testing::allow_any_model_shapes); the codec itself is tested by
// test_block_format.cpp. See docs/block-format.md.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "test_util.h"
#include "weights/file_reader.h"
#include "weights/quant/block_format.h"
#include "weights/quant/quant_codec.h"
#include "weights/quant/quant_convert.h"
#include "weights/quant/quant_model.h"
#include "weights/safetensors.h"
#include "weights/upload.h"

namespace {

namespace fs = std::filesystem;
using mi::quant::BlockScale;
using mi::quant::BlockSpec;
using mi::quant::BlockTensor;
using mi::quant::Encoding;
using mi::quant::QuantFormat;
using mi::quant::QuantSpec;
using mi::weights::DType;

// ---- Synthetic safetensors (the same layout the library writes: larger dtypes first, header padded to 8) ----------

struct T {
  std::string name;
  DType dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> data;
};

template <typename V>
T make(std::string name, DType d, std::vector<std::int64_t> shape, const std::vector<V>& v) {
  T t{std::move(name), d, std::move(shape), {}};
  t.data.resize(v.size() * sizeof(V));
  std::memcpy(t.data.data(), v.data(), t.data.size());
  return t;
}
T make_json(std::string name, const std::string& s) {
  std::vector<std::uint8_t> v(s.begin(), s.end());
  return make(std::move(name), DType::kU8, {static_cast<std::int64_t>(v.size())}, v);
}

void write_st(const fs::path& path, std::vector<T> ts, const std::string& metadata_json = "") {
  std::stable_sort(ts.begin(), ts.end(), [](const T& a, const T& b) { return mi::weights::dtype_size(a.dtype) > mi::weights::dtype_size(b.dtype); });
  std::string h = "{";
  if (!metadata_json.empty()) h += "\"__metadata__\":" + metadata_json;
  std::uint64_t off = 0;
  for (const T& t : ts) {
    if (h.size() > 1) h += ",";
    h += "\"" + t.name + "\":{\"dtype\":\"" + mi::weights::dtype_name(t.dtype) + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
    h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
    off += t.data.size();
  }
  h += "}";
  h.append((8 - h.size() % 8) % 8, ' ');
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  const std::uint64_t len = h.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>((len >> (8 * i)) & 0xFF));
  out.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (const T& t : ts) out.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
}

std::vector<std::uint16_t> rand_bf16(std::size_t n, float sigma, std::uint32_t seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.0f, sigma);
  std::vector<std::uint16_t> v(n);
  for (auto& x : v) x = mi::quant::float_to_bf16(d(g));
  return v;
}
std::vector<float> widen(const std::vector<std::uint16_t>& v) {
  std::vector<float> f(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) f[i] = mi::quant::bf16_to_float(v[i]);
  return f;
}
std::vector<std::uint8_t> as_u8(const std::vector<std::int8_t>& v) {
  std::vector<std::uint8_t> u(v.size());
  std::memcpy(u.data(), v.data(), v.size());
  return u;
}
std::vector<std::int8_t> as_i8(const std::vector<std::byte>& b) {
  std::vector<std::int8_t> v(b.size());
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}

std::string block_json(const BlockSpec& s) {
  return "{\"format\":\"int8_block\",\"block_size\":" + std::to_string(s.block) + ",\"scale\":\"" +
         mi::quant::block_scale_name(s.scale) + "\",\"value_bits\":" + std::to_string(s.value_bits) +
         ",\"residual_bits\":" + std::to_string(s.residual_bits) + ",\"range\":" +
         std::to_string(static_cast<int>(s.range)) + "}";
}

BlockSpec spec_of(int block, BlockScale scale, int bits, int residual, float range = 127.0f) {
  BlockSpec s;
  s.block = block;
  s.scale = scale;
  s.value_bits = bits;
  s.residual_bits = residual;
  s.range = range;
  return s;
}

constexpr std::int64_t kD = 256;  // one ConvRot group

// The tensors of one int8_block module, quantized from synthetic bf16 weights by the host codec.
struct BlockModule {
  std::vector<T> ts;
  std::vector<std::uint16_t> w16;
  BlockTensor bt;
};

BlockModule block_module(const std::string& m, std::int64_t n, std::int64_t k, const BlockSpec& spec, std::uint32_t seed) {
  BlockModule out;
  out.w16 = rand_bf16(static_cast<std::size_t>(n * k), 0.02f, seed);
  const std::vector<float> w = widen(out.w16);
  std::string why;
  if (!mi::quant::quantize_convrot_block_rows(w.data(), n, k, spec, out.bt, 2, &why)) {
    ADD_FAILURE() << "codec: " << why;
    return out;
  }
  if (spec.value_bits == 8) {
    out.ts.push_back(make(m + ".weight", DType::kI8, {n, k}, out.bt.q));
  } else {
    out.ts.push_back(make(m + ".weight", DType::kU8, {n, (k * spec.value_bits + 7) / 8}, as_u8(out.bt.q)));
  }
  const std::int64_t nb = k / spec.block;
  const std::vector<std::int64_t> scale_shape =
      spec.scale == BlockScale::kF16 ? std::vector<std::int64_t>{nb, n} : std::vector<std::int64_t>{n};
  out.ts.push_back(make(m + ".weight_scale", DType::kF16, scale_shape, out.bt.scale));
  if (spec.scale == BlockScale::kRel8) {
    out.ts.push_back(make(m + ".weight_scale_rel", DType::kU8, {nb, n}, out.bt.frac));
  } else if (spec.scale == BlockScale::kRel4) {
    out.ts.push_back(make(m + ".weight_scale_rel", DType::kU8, {n, (nb + 1) / 2}, out.bt.frac));
  }
  if (spec.residual_bits > 0) {
    out.ts.push_back(make(m + ".weight_residual", DType::kU8, {n, (k * spec.residual_bits + 7) / 8}, out.bt.residual));
    out.ts.push_back(make(m + ".weight_residual_scale", DType::kF16, {nb, n}, out.bt.residual_scale));
  }
  out.ts.push_back(make_json(m + ".comfy_quant", block_json(spec)));
  return out;
}

// A tiny DiT (one block, six GEMMs) of synthetic bf16 weights.
struct TinyDit {
  std::vector<T> ts;
  std::map<std::string, std::vector<std::uint16_t>> w;
};
TinyDit tiny_dit() {
  TinyDit d;
  std::uint32_t seed = 100;
  const char* names[] = {"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"};
  for (const char* name : names) {
    auto v = rand_bf16(static_cast<std::size_t>(kD * kD), 0.02f, seed++);
    d.ts.push_back(make(std::string("layers.0.") + name + ".weight", DType::kBF16, {kD, kD}, v));
    d.w[std::string("layers.0.") + name] = std::move(v);
  }
  d.ts.push_back(make("layers.0.norm1.weight", DType::kBF16, {kD}, rand_bf16(kD, 1, seed++)));
  d.ts.push_back(make("final_norm_video.weight", DType::kBF16, {kD}, rand_bf16(kD, 1, seed++)));
  return d;
}

std::vector<T> without(const std::vector<T>& ts, const std::string& name) {
  std::vector<T> out;
  for (const T& t : ts) {
    if (t.name != name) out.push_back(t);
  }
  return out;
}
void replace(std::vector<T>& ts, const std::string& name, T value) {
  for (T& t : ts) {
    if (t.name == name) {
      t = std::move(value);
      return;
    }
  }
  ADD_FAILURE() << "no tensor " << name;
}

double max_rel_diff(const std::vector<float>& got, const std::vector<float>& want) {
  double scale = 0;
  for (float v : want) scale = std::max(scale, static_cast<double>(std::fabs(v)));
  double m = 0;
  for (std::size_t i = 0; i < got.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(got[i]) - want[i]) / scale);
  return m;
}

// ---- Reader, index, view and dequantizer ------------------------------------------------------------------------

TEST(QuantFormat, BlockReaderIndexViewAndDequant) {
  const mi::testing::AnyModelShapes any_shapes;
  const std::vector<std::tuple<BlockSpec, double>> cases = {
      {spec_of(32, BlockScale::kF16, 8, 0), 0.01},
      {spec_of(64, BlockScale::kRel8, 8, 0), 0.02},
      {spec_of(64, BlockScale::kRel4, 8, 0), 0.05},
      {spec_of(64, BlockScale::kRow, 8, 0), 0.01},
      {spec_of(64, BlockScale::kRel8, 6, 0), 0.03},
      {spec_of(64, BlockScale::kRel8, 5, 0), 0.06},
      {spec_of(128, BlockScale::kF16, 4, 0), 0.15},
      {spec_of(64, BlockScale::kRel8, 8, 2), 0.02},
      {spec_of(64, BlockScale::kF16, 8, 4), 0.01},
  };
  for (const auto& [spec, tolerance] : cases) {
    SCOPED_TRACE(mi::quant::describe(spec));
    const std::string mod = "layers.0.proj.o";
    mi::testing::TempDir dir("quant_block_reader");
    BlockModule bm = block_module(mod, 8, kD, spec, 7);
    write_st(dir.path() / "m.safetensors", bm.ts);

    const auto m = mi::quant::open_quant_model(dir.path() / "m.safetensors");
    ASSERT_EQ(m.linears.size(), 1u);
    const auto* l = m.find_linear(mod);
    ASSERT_NE(l, nullptr);
    EXPECT_EQ(l->spec, QuantSpec::int8_block(spec));
    EXPECT_EQ(l->encoding, Encoding::kInt8BlockRaw);
    EXPECT_FALSE(l->needs_decode());
    EXPECT_EQ(l->n, 8);
    EXPECT_EQ(l->k, kD);
    EXPECT_EQ(mi::quant::describe(l->spec), mi::quant::describe(spec));
    EXPECT_EQ(mi::quant::describe(spec), "int8_block:b" + std::to_string(spec.block) + ":" +
                                             mi::quant::block_scale_name(spec.scale) + ":" + std::to_string(spec.value_bits) +
                                             ":r" + std::to_string(spec.residual_bits) + ":" +
                                             (spec.range == 125.0f ? "125" : "127") + ":g256");
    ASSERT_TRUE(l->scale.has_value());
    const std::int64_t nb = kD / spec.block;
    EXPECT_EQ(l->scale->shape, (spec.scale == BlockScale::kF16 ? std::vector<std::int64_t>{nb, 8} : std::vector<std::int64_t>{8}));
    EXPECT_EQ(l->scale->dtype, DType::kF16);
    EXPECT_EQ(l->block_frac.has_value(), spec.scale == BlockScale::kRel8 || spec.scale == BlockScale::kRel4);
    EXPECT_EQ(l->residual.has_value(), spec.residual_bits > 0);
    EXPECT_EQ(l->residual_scale.has_value(), spec.residual_bits > 0);

    // to_model_index: the stored shapes (not {n}) and no tensor_scales entry.
    const auto qi = mi::quant::to_model_index(m);
    ASSERT_EQ(qi.specs.size(), 1u);
    EXPECT_TRUE(qi.tensor_scales.empty());
    EXPECT_EQ(*qi.find_spec(mod), QuantSpec::int8_block(spec));
    const auto* group = qi.index.find_group(mi::weights::Component::kTransformer, "block.0");
    ASSERT_NE(group, nullptr);
    std::set<std::string> names;
    for (const auto& t : group->tensors) names.insert(t.name);
    std::set<std::string> want{mod + ".weight", mod + ".weight_scale"};
    if (l->block_frac) want.insert(mod + ".weight_scale_rel");
    if (l->residual) {
      want.insert(mod + ".weight_residual");
      want.insert(mod + ".weight_residual_scale");
    }
    EXPECT_EQ(names, want);
    for (const auto& t : group->tensors) {
      if (t.name == mod + ".weight_scale") {
        EXPECT_EQ(t.dtype, DType::kF16);
        EXPECT_EQ(t.shape, l->scale->shape);
      }
    }

    // The engine view.
    mi::weights::ReaderCache readers(qi.index, false);
    const auto host = mi::weights::load_group_to_host(readers, *group);
    const auto v = mi::quant::view(qi, host.tensors, mod, QuantSpec::int8_block(spec));
    EXPECT_EQ(v.n, 8);
    EXPECT_EQ(v.k, kD);
    ASSERT_TRUE(v.block.has_value());
    EXPECT_EQ(*v.block, spec);
    EXPECT_EQ(v.block_scale_kind, spec.scale);
    ASSERT_NE(v.block_scale_f16, nullptr);
    EXPECT_EQ(v.block_frac == nullptr, !l->block_frac.has_value());
    EXPECT_EQ(v.residual == nullptr, !l->residual.has_value());
    EXPECT_EQ(v.residual_scale == nullptr, !l->residual_scale.has_value());
    EXPECT_THROW(mi::quant::view(qi, host.tensors, mod, QuantSpec::int8_convrot(256)), mi::quant::QuantError);
    const int other_block = spec.block == 128 ? 64 : 128;
    EXPECT_THROW(mi::quant::view(qi, host.tensors, mod, QuantSpec::int8_block(spec_of(other_block, spec.scale, spec.value_bits, spec.residual_bits))),
                 mi::quant::QuantError);

    // decode_rows has no per-row scale for this format.
    {
      std::vector<std::int8_t> q(8 * kD);
      std::vector<float> s(8);
      EXPECT_THROW(mi::quant::decode_rows(m, *l, 0, 8, q.data(), s.data()), mi::quant::QuantError);
    }

    // dequantize_linear_rows: all rows, and a row slice that starts inside a block.
    std::vector<float> got(static_cast<std::size_t>(8 * kD));
    mi::quant::dequantize_linear_rows(m, *l, 0, 8, got.data());
    const std::vector<float> want_f32 = widen(bm.w16);
    EXPECT_LT(max_rel_diff(got, want_f32), tolerance);
    {
      std::vector<float> part(static_cast<std::size_t>(3 * kD));
      mi::quant::dequantize_linear_rows(m, *l, 1, 3, part.data());
      EXPECT_LT(max_rel_diff(part, std::vector<float>(want_f32.begin() + kD, want_f32.begin() + 4 * kD)), tolerance);
    }
  }
}

// The config defaults, the describe/parse round trip, and the spec's old initializers.
TEST(QuantFormat, BlockSpecAndConfigDefaults) {
  const BlockSpec spec = spec_of(64, BlockScale::kRel8, 8, 0);
  const auto round = mi::quant::parse_block_spec(mi::quant::describe(spec));
  ASSERT_TRUE(round.has_value());
  EXPECT_EQ(*round, spec);
  EXPECT_EQ(QuantSpec::int8_block(spec), (QuantSpec{QuantFormat::kInt8Block, 0, spec}));
  EXPECT_EQ((QuantSpec{QuantFormat::kInt8ConvRot, 256}), QuantSpec::int8_convrot(256));
  EXPECT_EQ((QuantSpec{QuantFormat::kInt4ConvRot, 64}), QuantSpec::int4_convrot(64));
  EXPECT_EQ(QuantSpec::bf16(), QuantSpec{});
  EXPECT_FALSE((QuantSpec{QuantFormat::kInt8ConvRot, 256}).block.has_value());

  // A config without block parameters uses BlockSpec's defaults (64 / f16 / 8 / 0 / 127).
  const mi::testing::AnyModelShapes any_shapes;
  mi::testing::TempDir dir("quant_block_defaults");
  BlockModule bm = block_module("layers.0.proj.o", 8, kD, spec_of(64, BlockScale::kF16, 8, 0), 3);
  bm.ts = without(bm.ts, "layers.0.proj.o.comfy_quant");
  bm.ts.push_back(make_json("layers.0.proj.o.comfy_quant", R"({"format":"int8_block"})"));
  write_st(dir.path() / "m.safetensors", bm.ts);
  const auto m = mi::quant::open_quant_model(dir.path() / "m.safetensors");
  ASSERT_EQ(m.linears.size(), 1u);
  EXPECT_EQ(m.linears[0].spec, QuantSpec::int8_block(spec_of(64, BlockScale::kF16, 8, 0)));
}

TEST(QuantFormat, BlockConfigRejections) {
  const mi::testing::AnyModelShapes any_shapes;
  mi::testing::TempDir dir("quant_block_bad");
  int n = 0;
  auto expect_reject = [&](std::vector<T> ts, const std::string& md, const char* what) {
    const fs::path p = dir.path() / ("bad" + std::to_string(n++) + ".safetensors");
    write_st(p, ts, md);
    EXPECT_ANY_THROW(mi::quant::open_quant_model(p)) << what;
  };
  const BlockSpec rel8 = spec_of(64, BlockScale::kRel8, 8, 0);
  const BlockModule base = block_module("layers.0.proj.o", 8, kD, rel8, 1);

  // Parameter combinations the codec refuses.
  {
    auto ts = base.ts;
    replace(ts, "layers.0.proj.o.comfy_quant", make_json("layers.0.proj.o.comfy_quant", block_json(spec_of(48, BlockScale::kRel8, 8, 0))));
    expect_reject(ts, "", "block_size 48");
  }
  {
    auto ts = base.ts;
    replace(ts, "layers.0.proj.o.comfy_quant", make_json("layers.0.proj.o.comfy_quant", block_json(spec_of(64, BlockScale::kRel8, 4, 0, 125))));
    expect_reject(ts, "", "range 125 with 4 bits");
  }
  {
    auto ts = base.ts;
    replace(ts, "layers.0.proj.o.comfy_quant", make_json("layers.0.proj.o.comfy_quant", block_json(spec_of(64, BlockScale::kRel8, 8, 3))));
    expect_reject(ts, "", "residual_bits 3");
  }
  {
    auto ts = base.ts;
    replace(ts, "layers.0.proj.o.comfy_quant", make_json("layers.0.proj.o.comfy_quant", R"({"format":"int8_block","scale":"rel9"})"));
    expect_reject(ts, "", "unknown block scale");
  }
  // Shape/dtype disagreements with the declared layout.
  {
    auto ts = base.ts;
    replace(ts, "layers.0.proj.o.weight_scale", make("layers.0.proj.o.weight_scale", DType::kF16, {4, 8}, base.bt.scale));
    expect_reject(ts, "", "f16 scale not [nb, n]");
  }
  {
    auto ts = base.ts;
    replace(ts, "layers.0.proj.o.weight_scale", make("layers.0.proj.o.weight_scale", DType::kF32, {4, 8}, std::vector<float>(32, 1)));
    expect_reject(ts, "", "scale not F16");
  }
  expect_reject(without(base.ts, "layers.0.proj.o.weight_scale_rel"), "", "missing fraction");
  {
    auto f16 = block_module("layers.0.proj.o", 8, kD, spec_of(64, BlockScale::kF16, 8, 0), 2);
    f16.ts.push_back(make("layers.0.proj.o.weight_scale_rel", DType::kU8, {4, 8}, std::vector<std::uint8_t>(32, 255)));
    expect_reject(f16.ts, "", "weight_scale_rel with scale f16");
  }
  {
    auto res = block_module("layers.0.proj.o", 8, kD, spec_of(64, BlockScale::kRel8, 8, 2), 4);
    expect_reject(without(res.ts, "layers.0.proj.o.weight_residual"), "", "missing residual");
    expect_reject(without(res.ts, "layers.0.proj.o.weight_residual_scale"), "", "missing residual scale");
    auto ts = base.ts;
    ts.push_back(make("layers.0.proj.o.weight_residual", DType::kU8, {8, kD / 4}, std::vector<std::uint8_t>(8 * (kD / 4))));
    expect_reject(ts, "", "residual with residual_bits 0");
  }
  {
    std::vector<T> ts;  // a bf16 GEMM with block sidecars but no comfy_quant config
    ts.push_back(make("layers.0.proj.o.weight", DType::kBF16, {8, kD}, rand_bf16(8 * kD, 0.02f, 9)));
    ts.push_back(make("layers.0.proj.o.weight_scale_rel", DType::kU8, {4, 8}, std::vector<std::uint8_t>(32)));
    expect_reject(ts, "", "block sidecars without a config");
  }
  {
    auto ts = base.ts;  // K not a multiple of the block
    replace(ts, "layers.0.proj.o.weight", make("layers.0.proj.o.weight", DType::kI8, {8, 96}, std::vector<std::int8_t>(8 * 96)));
    replace(ts, "layers.0.proj.o.weight_scale", make("layers.0.proj.o.weight_scale", DType::kF16, {1, 8}, std::vector<std::uint16_t>(8)));
    replace(ts, "layers.0.proj.o.weight_scale_rel", make("layers.0.proj.o.weight_scale_rel", DType::kU8, {1, 8}, std::vector<std::uint8_t>(8)));
    expect_reject(ts, "", "K % block != 0");
  }
  // Block fields do not belong to another format.
  {
    std::vector<T> ts;
    ts.push_back(make("layers.0.proj.o.weight", DType::kI8, {8, kD}, std::vector<std::int8_t>(8 * kD)));
    ts.push_back(make("layers.0.proj.o.weight_scale", DType::kF32, {8, 1}, std::vector<float>(8, 1)));
    ts.push_back(make_json("layers.0.proj.o.comfy_quant", R"({"format":"int8_tensorwise","block_size":64})"));
    expect_reject(ts, "", "block_size on int8_tensorwise");
  }
  {
    std::vector<T> ts;
    ts.push_back(make("layers.0.proj.o.weight", DType::kI8, {8, kD}, std::vector<std::int8_t>(8 * kD)));
    ts.push_back(make("layers.0.proj.o.weight_scale", DType::kF32, {8, 1}, std::vector<float>(8, 1)));
    ts.push_back(make_json("layers.0.proj.o.comfy_quant", R"({"format":"int8_tensorwise","scale":"rel8"})"));
    expect_reject(ts, "", "scale on int8_tensorwise");
  }
  // Two configs of one module differing only in block parameters conflict.
  expect_reject(base.ts,
                R"({"_quantization_metadata":"{\"layers\": {\"layers.0.proj.o\": {\"format\": \"int8_block\", \"block_size\": 32, \"scale\": \"rel8\", \"value_bits\": 8, \"residual_bits\": 0, \"range\": 127}}}"})",
                "conflicting block configs");
  // Invalid stored scales are caught when the index reads them (the header is fine).
  for (const std::uint16_t bad : {std::uint16_t{0x7E00}, std::uint16_t{0xBC00}, std::uint16_t{0x7C00}}) {
    mi::testing::TempDir scales("quant_block_scales");
    auto bm = block_module("layers.0.proj.o", 8, kD, rel8, 5);
    std::vector<std::uint16_t> s = bm.bt.scale;
    s[3] = bad;
    std::vector<std::int64_t> scale_shape;
    for (const T& t : bm.ts) {
      if (t.name == "layers.0.proj.o.weight_scale") scale_shape = t.shape;
    }
    ASSERT_FALSE(scale_shape.empty());
    replace(bm.ts, "layers.0.proj.o.weight_scale", make("layers.0.proj.o.weight_scale", DType::kF16, scale_shape, s));
    write_st(scales.path() / "m.safetensors", bm.ts);
    const auto m = mi::quant::open_quant_model(scales.path() / "m.safetensors");
    EXPECT_THROW(mi::quant::to_model_index(m), mi::quant::QuantError) << bad;
  }
}

TEST(QuantFormat, BlockViewRejectsBadLayout) {
  constexpr std::int64_t n = 4, k = 256;  // block 32: nb = 8 (K must be a multiple of the 256 ConvRot group)
  constexpr std::int64_t nb = k / 32;
  const BlockSpec spec = spec_of(32, BlockScale::kF16, 8, 0);
  alignas(16) std::int8_t w[n * k] = {};
  alignas(16) std::uint16_t scale[nb * n] = {};
  alignas(16) std::uint16_t short_scale[3] = {1, 1, 1};
  alignas(16) std::uint8_t frac[nb * n] = {};
  const QuantSpec want = QuantSpec::int8_block(spec);
  mi::quant::QuantIndex qi;
  qi.specs.emplace("m", want);

  auto tensors = [&](void* wt, mi::DType wd, void* st, mi::DType sd, std::vector<std::int64_t> sshape, void* fr, mi::Device dev) {
    mi::weights::TensorMap m;
    m["m.weight"] = mi::Tensor::view(wt, wd, mi::Device::kCPU, {n, k});
    m["m.weight_scale"] = mi::Tensor::view(st, sd, dev, sshape.data(), static_cast<int>(sshape.size()));
    if (fr != nullptr) m["m.weight_scale_rel"] = mi::Tensor::view(fr, mi::DType::kU8, mi::Device::kCPU, {nb, n});
    return m;
  };
  EXPECT_NO_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, scale, mi::DType::kF16, {nb, n}, nullptr, mi::Device::kCPU), "m", want));
  // 8-bit codes are I8, not U8.
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kU8, scale, mi::DType::kF16, {nb, n}, nullptr, mi::Device::kCPU), "m", want),
               mi::quant::QuantError);
  // The scale is F16.
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, scale, mi::DType::kF32, {nb, n}, nullptr, mi::Device::kCPU), "m", want),
               mi::quant::QuantError);
  // The scale shape is [nb, n].
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, short_scale, mi::DType::kF16, {3}, nullptr, mi::Device::kCPU), "m", want),
               mi::quant::QuantError);
  // A fraction does not belong to scale f16.
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, scale, mi::DType::kF16, {nb, n}, frac, mi::Device::kCPU), "m", want),
               mi::quant::QuantError);
  // Same device as the weight.
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, scale, mi::DType::kF16, {nb, n}, nullptr, mi::Device::kCUDA), "m", want),
               mi::quant::QuantError);
  // 2-byte aligned.
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, reinterpret_cast<std::byte*>(scale) + 1, mi::DType::kF16, {nb, n}, nullptr,
                                               mi::Device::kCPU),
                               "m", want),
               mi::quant::QuantError);
  // Strict spec equality.
  EXPECT_THROW(mi::quant::view(qi, tensors(w, mi::DType::kI8, scale, mi::DType::kF16, {nb, n}, nullptr, mi::Device::kCPU), "m",
                               QuantSpec::int8_convrot(256)),
               mi::quant::QuantError);
}

// ---- Converter ---------------------------------------------------------------------------------------------------

TEST(QuantFormat, BlockConverterRoundTrip) {
  const mi::testing::AnyModelShapes any_shapes;
  mi::testing::TempDir dir("quant_block_convert");
  TinyDit d = tiny_dit();
  write_st(dir.path() / "transformer" / "diffusion_pytorch_model.safetensors", d.ts);
  const BlockSpec spec = spec_of(64, BlockScale::kRel8, 8, 0);

  mi::quant::ConvertOptions opt;
  opt.block = spec;
  opt.threads = 3;
  const fs::path out = dir.path() / "out.safetensors";
  const auto st = mi::quant::convert(dir.path(), out, opt);
  EXPECT_EQ(st.quantized, 6);
  EXPECT_EQ(st.block, 6);
  EXPECT_EQ(st.copied, 0);
  EXPECT_EQ(st.kept_bf16, 0);

  const mi::weights::SafetensorsFile f(out);
  EXPECT_EQ(f.metadata().at("mossinfer_block"), block_json(spec));
  const std::string& conv = f.metadata().at("mossinfer_converter");
  EXPECT_NE(conv.find("moss-infer quantize 1"), std::string::npos) << conv;  // the converter version is unchanged
  EXPECT_NE(conv.find(mi::quant::describe(spec) + " x6"), std::string::npos) << conv;
  for (const auto& [key, value] : f.metadata()) {
    if (key.starts_with("mossinfer_")) {
      EXPECT_NE(key, "mossinfer_nvfp4");
    }
  }

  // The exact per-module metadata, and the planned tensors.
  for (const char* mod : {"layers.0.proj.q", "layers.0.proj.k", "layers.0.proj.v", "layers.0.proj.o", "layers.0.proj.ffn_up_gate",
                          "layers.0.proj.ffn_down"}) {
    const std::string m = mod;
    const auto* cfg = f.find(m + ".comfy_quant");
    ASSERT_NE(cfg, nullptr) << m;
    ASSERT_EQ(cfg->nbytes, block_json(spec).size());
    std::string text(static_cast<std::size_t>(cfg->nbytes), '\0');
    mi::weights::FileReader(out).read_at(cfg->offset, text.data(), text.size());
    EXPECT_EQ(text, block_json(spec)) << m;
    const auto* w = f.find(m + ".weight");
    const auto* s = f.find(m + ".weight_scale");
    const auto* fr = f.find(m + ".weight_scale_rel");
    const auto* r = f.find(m + ".weight_residual");
    ASSERT_NE(w, nullptr);
    ASSERT_NE(s, nullptr);
    ASSERT_NE(fr, nullptr);
    EXPECT_EQ(r, nullptr);
    EXPECT_EQ(w->dtype, DType::kI8);
    EXPECT_EQ(w->shape, (std::vector<std::int64_t>{kD, kD}));
    EXPECT_EQ(s->dtype, DType::kF16);
    EXPECT_EQ(s->shape, (std::vector<std::int64_t>{kD}));  // rel8: the per-row max (not the block step)
    EXPECT_EQ(fr->dtype, DType::kU8);
    EXPECT_EQ(fr->shape, (std::vector<std::int64_t>{4, kD}));
  }

  // The codes and sidecars are exactly what the host codec produces from the widened bf16 weights.
  const auto m = mi::quant::open_quant_model(out);
  ASSERT_EQ(m.linears.size(), 6u);
  for (const auto& [mod, w16] : d.w) {
    SCOPED_TRACE(mod);
    const auto* l = m.find_linear(mod);
    ASSERT_NE(l, nullptr);
    EXPECT_EQ(l->spec, QuantSpec::int8_block(spec));
    EXPECT_EQ(l->encoding, Encoding::kInt8BlockRaw);
    BlockTensor bt;
    const std::vector<float> w = widen(w16);
    ASSERT_TRUE(mi::quant::quantize_convrot_block_rows(w.data(), kD, kD, spec, bt, 2, nullptr));
    EXPECT_EQ(as_i8(mi::quant::read_tensor(m, l->weight)), bt.q);
    const std::vector<std::byte> sb = mi::quant::read_tensor(m, *l->scale);
    ASSERT_EQ(sb.size(), bt.scale.size() * 2);
    EXPECT_EQ(std::memcmp(sb.data(), bt.scale.data(), sb.size()), 0);
    ASSERT_TRUE(l->block_frac.has_value());
    const std::vector<std::byte> fb = mi::quant::read_tensor(m, *l->block_frac);
    EXPECT_EQ(std::memcmp(fb.data(), bt.frac.data(), fb.size()), 0);
    // The round trip through the reader's dequantizer is close to the bf16 source.
    std::vector<float> got(static_cast<std::size_t>(kD * kD));
    mi::quant::dequantize_linear_rows(m, *l, 0, kD, got.data());
    EXPECT_LT(max_rel_diff(got, w), 0.02);
  }

  // Fused qkv: the weight is concatenated, and the block-major sidecars are stored part-major so q/k/v stay exact.
  mi::quant::ConvertOptions fused_opt = opt;
  fused_opt.fuse_qkv = true;
  const fs::path fused = dir.path() / "fused.safetensors";
  const auto st_fused = mi::quant::convert(dir.path(), fused, fused_opt);
  EXPECT_EQ(st_fused.block, 6);
  EXPECT_EQ(st_fused.quantized, 6);
  const mi::weights::SafetensorsFile ff(fused);
  const auto* fw = ff.find("layers.0.proj.qkv.weight");
  const auto* fs = ff.find("layers.0.proj.qkv.weight_scale");
  const auto* ffr = ff.find("layers.0.proj.qkv.weight_scale_rel");
  ASSERT_NE(fw, nullptr);
  ASSERT_NE(fs, nullptr);
  ASSERT_NE(ffr, nullptr);
  EXPECT_EQ(fw->shape, (std::vector<std::int64_t>{3 * kD, kD}));
  EXPECT_EQ(fs->shape, (std::vector<std::int64_t>{3 * kD}));  // rel8 row scale: concatenated along output rows
  EXPECT_EQ(ffr->shape, (std::vector<std::int64_t>{3 * 4, kD}));  // rel8 fraction: part-major [3*nb, rows]
  const auto mf = mi::quant::open_quant_model(fused);
  for (const char* part : {"q", "k", "v"}) {
    const std::string mod = std::string("layers.0.proj.") + part;
    SCOPED_TRACE(mod);
    const auto* lf = mf.find_linear(mod);
    const auto* ln = m.find_linear(mod);
    ASSERT_NE(lf, nullptr);
    ASSERT_NE(ln, nullptr);
    EXPECT_TRUE(lf->fused_slice);
    // Byte-identical to the unfused output: weight rows and the whole stored scale/fraction slice.
    EXPECT_EQ(mi::quant::read_tensor(mf, lf->weight), mi::quant::read_tensor(m, ln->weight));
    EXPECT_EQ(mi::quant::read_tensor(mf, *lf->scale), mi::quant::read_tensor(m, *ln->scale));
    EXPECT_EQ(mi::quant::read_tensor(mf, *lf->block_frac), mi::quant::read_tensor(m, *ln->block_frac));
  }
  // The fused output is usable through the engine view for each part.
  const auto qif = mi::quant::to_model_index(mf);
  const auto* group = qif.index.find_group(mi::weights::Component::kTransformer, "block.0");
  ASSERT_NE(group, nullptr);
  mi::weights::ReaderCache readers(qif.index, false);
  const auto host = mi::weights::load_group_to_host(readers, *group);
  for (const char* part : {"q", "k", "v"}) {
    const std::string mod = std::string("layers.0.proj.") + part;
    const auto v = mi::quant::view(qif, host.tensors, mod, QuantSpec::int8_block(spec));
    EXPECT_EQ(v.n, kD);
    EXPECT_EQ(v.k, kD);
    EXPECT_EQ(*v.block, spec);
    EXPECT_NE(v.block_scale_f16, nullptr);
    EXPECT_NE(v.block_frac, nullptr);
  }
}

// A fused qkv with the f16 block step and a residual plane: the block-major sidecars are part-major, so every q/k/v
// slice is a contiguous byte range and the loaded per-part tensors have the unfused shapes.
TEST(QuantFormat, BlockFusedF16ResidualRoundTrip) {
  const mi::testing::AnyModelShapes any_shapes;
  mi::testing::TempDir dir("quant_block_fused_f16");
  TinyDit d = tiny_dit();
  write_st(dir.path() / "transformer" / "diffusion_pytorch_model.safetensors", d.ts);
  const BlockSpec spec = spec_of(32, BlockScale::kF16, 8, 2);
  const std::int64_t nb = kD / spec.block;
  mi::quant::ConvertOptions opt;
  opt.block = spec;
  opt.fuse_qkv = true;
  opt.threads = 2;
  const fs::path out = dir.path() / "fused.safetensors";
  const auto st = mi::quant::convert(dir.path(), out, opt);
  EXPECT_EQ(st.block, 6);
  const mi::weights::SafetensorsFile f(out);
  const auto* w = f.find("layers.0.proj.qkv.weight");
  const auto* s = f.find("layers.0.proj.qkv.weight_scale");
  const auto* r = f.find("layers.0.proj.qkv.weight_residual");
  const auto* rs = f.find("layers.0.proj.qkv.weight_residual_scale");
  ASSERT_NE(w, nullptr);
  ASSERT_NE(s, nullptr);
  ASSERT_NE(r, nullptr);
  ASSERT_NE(rs, nullptr);
  EXPECT_EQ(w->shape, (std::vector<std::int64_t>{3 * kD, kD}));
  EXPECT_EQ(s->shape, (std::vector<std::int64_t>{3 * nb, kD}));
  EXPECT_EQ(r->shape, (std::vector<std::int64_t>{3 * kD, kD * spec.residual_bits / 8}));
  EXPECT_EQ(rs->shape, (std::vector<std::int64_t>{3 * nb, kD}));

  const auto m = mi::quant::open_quant_model(out);
  for (const char* part : {"q", "k", "v"}) {
    const std::string mod = std::string("layers.0.proj.") + part;
    SCOPED_TRACE(mod);
    const auto* l = m.find_linear(mod);
    ASSERT_NE(l, nullptr);
    EXPECT_TRUE(l->fused_slice);
    EXPECT_EQ(l->spec, QuantSpec::int8_block(spec));
    EXPECT_EQ(l->scale->shape, (std::vector<std::int64_t>{nb, kD}));
    ASSERT_TRUE(l->residual.has_value());
    ASSERT_TRUE(l->residual_scale.has_value());
    EXPECT_EQ(l->residual->shape, (std::vector<std::int64_t>{kD, kD * spec.residual_bits / 8}));
    EXPECT_EQ(l->residual_scale->shape, (std::vector<std::int64_t>{nb, kD}));
    // Byte-identical to quantizing that part alone.
    BlockTensor bt;
    const std::vector<float> part_w = widen(d.w[mod]);
    ASSERT_TRUE(mi::quant::quantize_convrot_block_rows(part_w.data(), kD, kD, spec, bt, 2, nullptr));
    EXPECT_EQ(as_i8(mi::quant::read_tensor(m, l->weight)), bt.q);
    const std::vector<std::byte> sb = mi::quant::read_tensor(m, *l->scale);
    EXPECT_EQ(std::memcmp(sb.data(), bt.scale.data(), sb.size()), 0);
    const std::vector<std::byte> rb = mi::quant::read_tensor(m, *l->residual);
    EXPECT_EQ(std::memcmp(rb.data(), bt.residual.data(), rb.size()), 0);
    const std::vector<std::byte> rsb = mi::quant::read_tensor(m, *l->residual_scale);
    EXPECT_EQ(std::memcmp(rsb.data(), bt.residual_scale.data(), rsb.size()), 0);
    std::vector<float> got(static_cast<std::size_t>(kD * kD));
    mi::quant::dequantize_linear_rows(m, *l, 0, kD, got.data());
    EXPECT_LT(max_rel_diff(got, part_w), 0.02);
  }
  // Every part is consumable through the engine view.
  const auto qi = mi::quant::to_model_index(m);
  const auto* group = qi.index.find_group(mi::weights::Component::kTransformer, "block.0");
  ASSERT_NE(group, nullptr);
  mi::weights::ReaderCache readers(qi.index, false);
  const auto host = mi::weights::load_group_to_host(readers, *group);
  for (const char* part : {"q", "k", "v"}) {
    const auto v = mi::quant::view(qi, host.tensors, std::string("layers.0.proj.") + part, QuantSpec::int8_block(spec));
    EXPECT_EQ(*v.block, spec);
    EXPECT_NE(v.block_scale_f16, nullptr);
    EXPECT_NE(v.residual, nullptr);
    EXPECT_NE(v.residual_scale, nullptr);
  }
}

TEST(QuantFormat, BlockConverterRefusals) {
  const mi::testing::AnyModelShapes any_shapes;
  mi::testing::TempDir dir("quant_block_refuse");
  TinyDit d = tiny_dit();
  write_st(dir.path() / "transformer" / "diffusion_pytorch_model.safetensors", d.ts);
  const fs::path out = dir.path() / "out.safetensors";

  // A stored-quantized input never accepts the block options; a block-encoded input is not requantized to INT8.
  mi::quant::convert(dir.path(), out, mi::quant::ConvertOptions{});
  mi::quant::ConvertOptions block_opt;
  block_opt.block = spec_of(64, BlockScale::kRel8, 8, 0);
  EXPECT_THROW(mi::quant::convert(out, dir.path() / "again.safetensors", block_opt), mi::quant::QuantError);  // int8 input
  EXPECT_FALSE(fs::exists(dir.path() / "again.safetensors"));
  const fs::path block_out = dir.path() / "block.safetensors";
  mi::quant::convert(dir.path(), block_out, block_opt);
  EXPECT_THROW(mi::quant::convert(block_out, dir.path() / "again2.safetensors", mi::quant::ConvertOptions{}), mi::quant::QuantError);
  EXPECT_THROW(mi::quant::convert(block_out, dir.path() / "again3.safetensors", block_opt), mi::quant::QuantError);
  EXPECT_FALSE(fs::exists(dir.path() / "again2.safetensors"));
  EXPECT_FALSE(fs::exists(dir.path() / "again3.safetensors"));

  // int8_block cannot be combined with the other output modes, nor a policy.
  mi::quant::ConvertOptions bad = block_opt;
  bad.int4 = true;
  EXPECT_THROW(mi::quant::convert(dir.path(), out, bad), mi::quant::QuantError);
  bad = block_opt;
  bad.policy = [](const mi::quant::QuantLinear&) { return QuantSpec::int8_convrot(256); };
  EXPECT_THROW(mi::quant::convert(dir.path(), out, bad), mi::quant::QuantError);
  bad = block_opt;
  bad.block->group = 64;
  EXPECT_THROW(mi::quant::convert(dir.path(), out, bad), mi::quant::QuantError);
  EXPECT_FALSE(mi::testing::temporary_left(out));
}

}  // namespace
